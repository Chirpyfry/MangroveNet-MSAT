import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm  # For displaying progress bars
import provider  # Custom module containing data augmentation functions
import importlib  # For dynamic module importing
import shutil  # For file operations like copying
import hydra  # For configuration file management
import omegaconf  # Part of Hydra, for handling configuration objects
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, classification_report  # For evaluation metrics
from weighted_loss import create_weighted_loss, WeightedCrossEntropyLoss  # Import weighted loss functions

# --- Unified Evaluation Function ---
def evaluate_model(model, loader, logger, num_class, detailed_report=False):
    """
    Evaluate the model on the given data loader.
    
    Args:
        model (nn.Module): The model to evaluate.
        loader (DataLoader): Data loader for evaluation.
        logger (Logger): Logger for outputting results.
        num_class (int): Number of classes.
        detailed_report (bool): If True, log detailed report including F1 scores and confusion matrix.
    
    Returns:
        tuple: A tuple containing instance accuracy and mean class accuracy.
    """
    all_preds = []  # Store all predicted labels
    all_targets = []  # Store all true labels
    
    # Set model to evaluation mode
    model.eval()
    
    # Iterate through evaluation dataset
    for j, data in tqdm(enumerate(loader), total=len(loader), desc="Evaluating"):
        points, target = data
        target = target[:, 0]
        # Move data to GPU
        points = points.transpose(2, 1).cuda()
        target = target.cuda()
        # Perform inference in no_grad context to save memory and speed up computation
        with torch.no_grad():
            pred, _ = model(points)
        
        # Get the class with highest probability from predictions
        pred_choice = pred.data.max(1)[1]
        # Collect predictions and true labels
        all_preds.extend(pred_choice.cpu().numpy())
        all_targets.extend(target.cpu().numpy())
    
    # --- Calculate Core Metrics ---
    # Calculate instance accuracy (proportion of correctly predicted samples)
    instance_acc = accuracy_score(all_targets, all_preds)
    # Calculate confusion matrix
    confusion_mat = confusion_matrix(all_targets, all_preds, labels=list(range(num_class)))
    
    # Calculate accuracy for each class from confusion matrix, then take average
    # Diagonal elements are correctly predicted counts for each class, row sums are total samples per class
    class_acc_per_class = confusion_mat.diagonal() / (confusion_mat.sum(axis=1) + 1e-9)  # Add 1e-9 to prevent division by zero
    class_acc = np.nanmean(class_acc_per_class)  # Use nanmean to ignore possible NaN values
    
    # --- Optional Detailed Report ---
    if detailed_report:
        # Generate detailed classification report (including precision, recall, F1-score)
        report = classification_report(all_targets, all_preds, target_names=[f'Class_{i}' for i in range(num_class)])
        # Calculate weighted F1 score
        f1 = f1_score(all_targets, all_preds, average='weighted')
        
        logger.info("--- Detailed Evaluation Report ---")
        logger.info(f'Classification Report:\n{report}')
        logger.info(f'Confusion Matrix:\n{str(confusion_mat)}')
        logger.info(f"Weighted F1-Score: {f1:.4f}")
    
    return instance_acc, class_acc

# --- Independent Test Function ---
def test_model(args, logger=None):
    """
    Independent test function that can be called separately for model testing
    
    Args:
        args: Configuration parameters
        logger: Logger, if None, create a new one
    
    Returns:
        tuple: Instance accuracy and class accuracy
    """
    if logger is None:
        import logging
        logger = logging.getLogger(__name__)
    
    logger.info('--- Starting Model Testing ---')
    
    # Dynamically load dataset class
    try:
        dataset_module = importlib.import_module('dataset')
        dataset_class = getattr(dataset_module, args.data.name)
    except AttributeError:
        logger.error(f"Error: Class '{args.data.name}' not found in dataset.py. Please check your configuration file.")
        return None, None
    
    # Set data path
    data_path = os.path.abspath(args.data.root)
    
    # Create test dataset
    TEST_DATASET = dataset_class(root=data_path, npoints=args.num_point, split='test', normal_channel=args.normal)
    testDataLoader = DataLoader(TEST_DATASET, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # Set model parameters
    args.input_dim = 6 if args.normal else 3
    args.num_class = len(TEST_DATASET.classes)
    
    # Load model
    try:
        model_module = importlib.import_module(f'models.{args.model.name}.{args.model.script_name}')
        model = model_module.PointTransformerCls(args).cuda()
    except Exception as e:
        logger.error(f"Model loading failed: {e}")
        return None, None
    
    # Load pretrained weights
    try:
        savepath = f'{args.model.name}_{args.model.script_name}_best.pth'
        checkpoint = torch.load(savepath)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f'Successfully loaded pretrained model: {savepath}')
        if 'epoch' in checkpoint:
            logger.info(f'Model training epoch: {checkpoint["epoch"]}')
        if 'instance_acc' in checkpoint:
            logger.info(f'Model training best instance accuracy: {checkpoint["instance_acc"]:.5f}')
        if 'class_acc' in checkpoint:
            logger.info(f'Model training best class accuracy: {checkpoint["class_acc"]:.5f}')
    except Exception as e:
        logger.error(f'Failed to load pretrained model: {e}')
        return None, None
    
    # Perform testing
    instance_acc, class_acc = evaluate_model(model, testDataLoader, logger, args.num_class, detailed_report=True)
    
    logger.info('--- Testing Complete ---')
    if instance_acc is not None:
        logger.info('Final test results -> Instance Accuracy: %.5f, Class Accuracy: %.5f' % (instance_acc, class_acc))
    
    return instance_acc, class_acc

# --- Contrastive Loss Function ---
def contrastive_loss(z1, z2, temperature=0.5):
    """
    Calculate contrastive loss (InfoNCE loss).
    z1, z2 are feature representations of the same batch data after different augmentations.
    """
    # L2 normalize feature vectors
    z1 = torch.nn.functional.normalize(z1, dim=1)
    z2 = torch.nn.functional.normalize(z2, dim=1)
    
    # Calculate similarity matrix between features
    similarity_matrix = torch.matmul(z1, z2.T) / temperature
    
    # Labels for positive pairs (i.e., diagonal elements)
    labels = torch.arange(z1.size(0)).cuda()
    # Use cross-entropy loss to calculate contrastive loss
    loss = torch.nn.functional.cross_entropy(similarity_matrix, labels)
    
    return loss

# --- Main Function ---
@hydra.main(config_path="config", config_name="cls", version_base=None)
def main(args):
    # Allow modification of Hydra configuration objects in code
    omegaconf.OmegaConf.set_struct(args, False)
    
    '''Hyperparameters'''
    logger = hydra.utils.get_logger(__name__)
    
    # 1. Read training switch from configuration file (trainable)
    trainable = args.trainable
    
    '''Data Loading'''
    logger.info('Loading dataset ...')
    
    # 2. Dynamically load dataset class (e.g., 'MangroveDataset')
    try:
        # Get class from 'dataset' module based on args.data.name in configuration file
        dataset_module = importlib.import_module('dataset')
        dataset_class = getattr(dataset_module, args.data.name)
    except AttributeError:
        logger.error(f"Error: Class '{args.data.name}' not found in dataset.py. Please check your configuration file.")
        return
    
    # 3. Dynamically set data path
    # Convert relative path in configuration file to absolute path
    data_path = os.path.abspath(args.data.root)
    
    # Instantiate training and test datasets, add error handling
    try:
        TRAIN_DATASET = dataset_class(root=data_path, npoints=args.num_point, split='train', normal_channel=args.normal)
        TEST_DATASET = dataset_class(root=data_path, npoints=args.num_point, split='test', normal_channel=args.normal)
        logger.info(f'Successfully loaded dataset: Training set {len(TRAIN_DATASET)} samples, Test set {len(TEST_DATASET)} samples')
    except Exception as e:
        logger.error(f"Dataset loading failed: {e}")
        return
    
    # Create data loaders, add error handling
    try:
        trainDataLoader = DataLoader(TRAIN_DATASET, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True)
        testDataLoader = DataLoader(TEST_DATASET, batch_size=args.batch_size, shuffle=False, num_workers=4)
        
        # Verify data loaders work properly
        logger.info('Validating data loaders...')
        for points, labels in trainDataLoader:
            logger.info(f'Data validation successful: Point cloud shape {points.shape}, Label shape {labels.shape}')
            break
        
        # Verify input dimensions match configuration
        expected_dim = 6 if args.normal else 3
        actual_dim = points.shape[-1]
        if actual_dim != expected_dim:
            logger.error(f"Data dimension mismatch: Expected {expected_dim} dimensions, got {actual_dim} dimensions")
            raise ValueError(f"Data dimension mismatch: Expected {expected_dim} dimensions, got {actual_dim} dimensions")
        
    except Exception as e:
        logger.error(f"Data loader creation or validation failed: {e}")
        return
    
    '''Model Loading'''
    # 4. Dynamically set model parameters and script name
    # If using normals, input dimension is 6 (x,y,z,nx,ny,nz), otherwise 3 (x,y,z)
    args.input_dim = 6 if args.normal else 3
    args.num_class = len(TRAIN_DATASET.classes)
    
    # Copy model definition file to current working directory, this is a common practice for Hydra to save snapshots
    shutil.copy(f'models/{args.model.name}/{args.model.script_name}.py', '.')
    
    # Dynamically import specified model script (e.g., 'pct' or 'my_model')
    # Get 'PointTransformerCls' class from 'models.model_name.script_name' module and instantiate, then move to GPU
    model_module = importlib.import_module(f'models.{args.model.name}.{args.model.script_name}')
    model = model_module.PointTransformerCls(args).cuda()
    
    # Define loss function for classification task
    # Choose loss function based on configuration
    loss_type = args.loss_function.type  # Read loss function type from configuration file
    use_weighted_cls_loss = args.loss_function.get('use_weighted_cls_loss', False)  # Whether to use weighting in classification loss
    
    logger.info(f"=== Loss Function Configuration ===")
    logger.info(f"Loss function type: {loss_type}")
    logger.info(f"Use weighted classification loss: {use_weighted_cls_loss}")
    
    # Data augmentation configuration confirmation
    data_aug_enabled = args.data_augmentation.get('enabled', True)
    data_aug_in_model = args.data_augmentation.get('apply_in_model', False)
    
    logger.info(f"=== Data Augmentation Configuration ===")
    logger.info(f"Data augmentation enabled: {data_aug_enabled}")
    logger.info(f"Model-internal data augmentation: {data_aug_in_model}")
    
    if loss_type == "weighted_cross_entropy":
        # Option 2: Use only weighted cross-entropy loss (for ablation studies)
        logger.info("Using weighted cross-entropy loss function to address class imbalance in mangrove point cloud classification...")
        criterion = create_weighted_loss(TRAIN_DATASET, args.num_class, loss_type='standard')
        criterion = criterion.cuda()
        logger.info("Weighted cross-entropy loss function initialization complete")
    elif loss_type == "contrastive":
        # Option 1: Your original contrastive learning loss (default)
        logger.info("Using contrastive learning loss function (classification loss + contrastive loss)...")
        if use_weighted_cls_loss:
            logger.info("  - Classification loss part uses weighted cross-entropy")
            cls_criterion = create_weighted_loss(TRAIN_DATASET, args.num_class, loss_type='standard')
            cls_criterion = cls_criterion.cuda()
        else:
            logger.info("  - Classification loss part uses standard cross-entropy")
            cls_criterion = torch.nn.CrossEntropyLoss().cuda()
        
        logger.info(f"  - Contrastive loss weight: {args.lambda_contrast}")
    else:
        logger.warning(f"Unknown loss function type: {loss_type}, using default standard cross-entropy")
        criterion = torch.nn.CrossEntropyLoss().cuda()
    
    # Define model save path
    savepath = f'{args.model.name}_{args.model.script_name}_best.pth'
    
    # Try to load pretrained model
    try:
        checkpoint = torch.load(savepath)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f'Successfully loaded pretrained model: {savepath}')
    except:
        logger.info('No pretrained model found, starting training from scratch...')
        checkpoint = None
    
    # Choose optimizer based on configuration
    if args.optimizer == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-08, weight_decay=args.weight_decay)
    elif args.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    
    # Define learning rate scheduler, using cosine annealing here
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epoch, eta_min=args.learning_rate)
    
    # If in training mode
    if trainable:
        global_epoch = 0
        best_instance_acc = 0.0
        best_class_acc = 0.0
        best_epoch = 0
        
        logger.info('--- Starting Training ---')
        # Iterate training for specified number of epochs
        for epoch in range(args.epoch):
            logger.info(f'Epoch {epoch + 1} ({epoch + 1}/{args.epoch}):')
            global_epoch += 1
            
            # Set model to training mode
            model.train()
            # Iterate through training data loader
            train_instance_acc = 0.0
            count = 0.0
            
            for batch_id, data in tqdm(enumerate(trainDataLoader), total=len(trainDataLoader), desc=f"Training Epoch {epoch + 1}"):
                points, target = data
                # Move data to GPU
                points, target = points.cuda(), target[:, 0].cuda()
                points = points.transpose(2, 1)
                # Clear gradients
                optimizer.zero_grad()
                
                # --- Loss Calculation Logic ---
                if loss_type == "weighted_cross_entropy":
                    # Option 2: Pure weighted cross-entropy loss (no contrastive learning and data augmentation)
                    # Use original data directly for training
                    pred, feature = model(points)
                    loss = criterion(pred, target)
                    cls_loss = loss  # For logging
                    con_loss = torch.tensor(0.0).cuda()  # Contrastive loss is 0
                    
                elif loss_type == "contrastive":
                    # Option 1: Contrastive learning loss (requires data augmentation)
                    # --- Data Augmentation Logic for Contrastive Learning ---
                    # Create first augmented view
                    points_aug1 = points.clone()
                    points_aug1 = provider.random_point_dropout(points_aug1)  # Random point dropout
                    
                    # Check data dimensions, support 3D (XYZ), 6D (XYZ+RGB) data
                    if points_aug1.shape[-1] == 6:  # XYZ+RGB
                        # Geometric transformations should only apply to XYZ coordinates
                        points_aug1[:, :3, :] = provider.random_scale_point_cloud(points_aug1[:, :3, :])
                        points_aug1[:, :3, :] = provider.shift_point_cloud(points_aug1[:, :3, :])
                        points_aug1[:, :3, :] = provider.rotate_point_cloud(points_aug1[:, :3, :])
                        # RGB information remains unchanged, or color enhancement can be added
                        points_aug1 = provider.random_color_jitter(points_aug1)  # RGB color enhancement
                    elif points_aug1.shape[-1] == 3:  # XYZ only
                        points_aug1 = provider.random_scale_point_cloud(points_aug1)
                        points_aug1 = provider.shift_point_cloud(points_aug1)
                        points_aug1 = provider.rotate_point_cloud(points_aug1)
                    else:
                        raise ValueError(f"Unsupported data dimension: {points_aug1.shape[-1]}, only 3D (XYZ) or 6D (XYZ+RGB) supported")
                    
                    points_aug1 = provider.jitter_point_cloud(points_aug1)
                    points_aug1 = provider.random_point_dropout(points_aug1)
                    
                    # Create second augmented view
                    points_aug2 = points.clone()
                    points_aug2 = provider.random_point_dropout(points_aug2)
                    
                    # Same dimension check and processing
                    if points_aug2.shape[-1] == 6:  # XYZ+RGB
                        points_aug2[:, :3, :] = provider.random_scale_point_cloud(points_aug2[:, :3, :])
                        points_aug2[:, :3, :] = provider.shift_point_cloud(points_aug2[:, :3, :])
                        points_aug2[:, :3, :] = provider.rotate_point_cloud(points_aug2[:, :3, :])
                        # RGB information remains unchanged or different color enhancement
                        points_aug2 = provider.random_color_jitter(points_aug2)
                    elif points_aug2.shape[-1] == 3:  # XYZ only
                        points_aug2 = provider.random_scale_point_cloud(points_aug2)
                        points_aug2 = provider.shift_point_cloud(points_aug2)
                        points_aug2 = provider.rotate_point_cloud(points_aug2)
                    else:
                        raise ValueError(f"Unsupported data dimension: {points_aug2.shape[-1]}, only 3D (XYZ) or 6D (XYZ+RGB) supported")
                    
                    points_aug2 = provider.jitter_point_cloud(points_aug2)
                    points_aug2 = provider.random_point_dropout(points_aug2)
                    # --- Data Augmentation End ---
                    
                    # Get prediction results and features for both augmented views through model
                    pred1, feature1 = model(points_aug1)
                    pred2, feature2 = model(points_aug2)
                    
                    # Classification loss: average of classification losses from two views
                    cls_loss = (cls_criterion(pred1, target) + cls_criterion(pred2, target)) / 2
                    
                    # Contrastive loss: calculate contrastive loss between features of two views
                    con_loss = contrastive_loss(feature1, feature2, temperature=0.5)
                    
                    # Total loss = classification loss + lambda * contrastive loss
                    loss = cls_loss + args.lambda_contrast * con_loss
                    
                    # Prediction results for accuracy calculation (use first view)
                    pred = pred1
                    
                else:
                    # Default case: standard cross-entropy loss
                    pred, feature = model(points)
                    loss = criterion(pred, target)
                    cls_loss = loss
                    con_loss = torch.tensor(0.0).cuda()
                
                # --- Loss Calculation End ---
                
                # Backpropagation
                loss.backward()
                # Update optimizer
                optimizer.step()
                
                # Calculate accuracy for current batch
                pred_choice = pred.data.max(1)[1]
                correct = pred_choice.eq(target.data).cpu().sum()
                train_instance_acc += correct.item() / float(points.size()[0])
                count += 1
            
            # Update learning rate
            scheduler.step()
            # Calculate average instance accuracy for entire epoch
            train_instance_acc = train_instance_acc / count
            
            # After each epoch, evaluate on test set
            model.eval()
            # Use unified evaluation function for quick monitoring, no detailed report
            instance_acc, class_acc = evaluate_model(model, testDataLoader, logger, args.num_class, detailed_report=False)
            
            # Output concise epoch metrics
            logger.info(f'Train Instance Accuracy: {train_instance_acc:.5f}')
            logger.info(f'Test Instance Accuracy: {instance_acc:.5f}, Class Accuracy: {class_acc:.5f}')
            logger.info(f'Best Instance Accuracy: {best_instance_acc:.5f}, Class Accuracy: {best_class_acc:.5f}')
            
            # Save model if current model has higher instance accuracy
            if instance_acc >= best_instance_acc:
                best_instance_acc = instance_acc
                # Only update best class accuracy when instance accuracy is higher
                best_class_acc = class_acc
                best_epoch = epoch + 1
                
                logger.info('Saving model...')
                # Define state dictionary to save
                savepath = f'{args.model.name}_{args.model.script_name}_best.pth'
                state = {
                    'epoch': best_epoch,
                    'instance_acc': best_instance_acc,
                    'class_acc': best_class_acc,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                }
                torch.save(state, savepath)
        
        logger.info('--- Training Complete ---')
        logger.info('Best Instance Accuracy: %.5f, Best Class Accuracy: %.5f (at Epoch %d)' % (best_instance_acc, best_class_acc, best_epoch))
        
        # Generate detailed report after training completion
        logger.info('--- Generating Final Detailed Report ---')
        # Load best model for final evaluation
        try:
            checkpoint = torch.load(savepath)
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f'Loaded best model (Epoch {best_epoch})')
            
            # Generate detailed report on test set
            model.eval()
            instance_acc, class_acc = evaluate_model(model, testDataLoader, logger, args.num_class, detailed_report=True)
            
            logger.info('--- Final Test Results ---')
            logger.info('Final test results -> Instance Accuracy: %.5f, Class Accuracy: %.5f' % (instance_acc, class_acc))
        except Exception as e:
            logger.error(f'Error generating final detailed report: {e}')
    
    else:  # Test-only mode
        # Call independent test function
        test_model(args, logger)

# Program entry point
if __name__ == '__main__':
    main()