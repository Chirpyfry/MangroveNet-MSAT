import torch
import torch.nn as nn
import numpy as np
from collections import Counter
import logging

def calculate_class_weights(dataset, num_classes):
    """
    Calculate class weights for each category in the training set
    
    Args:
        dataset: Training dataset
        num_classes: Total number of classes
    
    Returns:
        torch.Tensor: Class weight tensor with shape (num_classes,)
    """
    # Count samples for each class
    class_counts = np.zeros(num_classes)
    
    print("Counting samples for each class in the training set...")
    for i in range(len(dataset)):
        _, label = dataset[i]
        if isinstance(label, torch.Tensor):
            label = label.item()
        class_counts[label] += 1
    
    # Calculate total number of samples
    total_samples = np.sum(class_counts)
    
    # Calculate weights: wc = N_total / N_c 
    class_weights = np.zeros(num_classes)
    for c in range(num_classes):
        if class_counts[c] > 0:
            class_weights[c] = total_samples / class_counts[c]
        else:
            # If a class has no samples, set a large weight
            class_weights[c] = total_samples
    
    # Print class distribution information
    print("\n=== Class Distribution Statistics ===")
    for c in range(num_classes):
        print(f"Class {c}: {int(class_counts[c])} samples, weight: {class_weights[c]:.4f}")
    print(f"Total samples: {int(total_samples)}")
    print("=" * 30)
    
    return torch.FloatTensor(class_weights)


class WeightedCrossEntropyLoss(nn.Module):
    """
    Weighted Cross-Entropy Loss Function
    
    Implements Formula 4.11: L_wCE = -1/(B*N) * Σ_i Σ_j Σ_c w_c * y_{i,j,c} * log(ŷ_{i,j,c})
    where weights w_c = N_total / N_c (Formula 4.12)
    """
    
    def __init__(self, class_weights=None, reduction='mean'):
        """
        Args:
            class_weights (torch.Tensor): Class weight tensor with shape (num_classes,)
            reduction (str): Loss reduction method, 'mean' or 'sum' or 'none'
        """
        super(WeightedCrossEntropyLoss, self).__init__()
        self.class_weights = class_weights
        self.reduction = reduction
        
        if class_weights is not None:
            self.register_buffer('weight', class_weights)
        else:
            self.weight = None
    
    def forward(self, input, target):
        """
        Args:
            input (torch.Tensor): Model prediction output with shape (B, C) or (B, N, C)
            target (torch.Tensor): Ground truth labels with shape (B,) or (B, N)
        
        Returns:
            torch.Tensor: Weighted cross-entropy loss
        """
        # Use PyTorch's built-in CrossEntropyLoss which already implements weighting
        criterion = nn.CrossEntropyLoss(weight=self.weight, reduction=self.reduction)
        return criterion(input, target)


class PointCloudWeightedCrossEntropyLoss(nn.Module):
    """
    Weighted Cross-Entropy Loss Function specifically for point cloud classification
    
    Implements the complete version of Formula 4.11, suitable for cases where each point in the point cloud has a label
    """
    
    def __init__(self, class_weights=None, reduction='mean'):
        super(PointCloudWeightedCrossEntropyLoss, self).__init__()
        self.class_weights = class_weights
        self.reduction = reduction
        
        if class_weights is not None:
            self.register_buffer('weight', class_weights)
        else:
            self.weight = None
    
    def forward(self, input, target):
        """
        Args:
            input (torch.Tensor): Model prediction output
                - For global classification: shape (B, C), where B is batch size, C is number of classes
                - For point-level classification: shape (B, N, C), where N is number of points
            target (torch.Tensor): Ground truth labels
                - For global classification: shape (B,)
                - For point-level classification: shape (B, N)
        
        Returns:
            torch.Tensor: Weighted cross-entropy loss
        """
        if self.weight is not None:
            # Ensure weights are on the correct device
            if input.device != self.weight.device:
                self.weight = self.weight.to(input.device)
        
        # Calculate log_softmax
        log_probs = torch.log_softmax(input, dim=-1)
        
        if input.dim() == 2:  # Global classification (B, C)
            B, C = input.shape
            # Convert target to one-hot encoding
            target_one_hot = torch.zeros(B, C, device=input.device)
            target_one_hot.scatter_(1, target.unsqueeze(1), 1)
            
            # Calculate weighted loss
            if self.weight is not None:
                # Expand weight dimensions to match batch
                weights_expanded = self.weight.unsqueeze(0).expand(B, -1)  # (B, C)
                weighted_log_probs = log_probs * weights_expanded
            else:
                weighted_log_probs = log_probs
            
            # Calculate loss: -Σ_c w_c * y_c * log(ŷ_c)
            loss = -torch.sum(target_one_hot * weighted_log_probs, dim=1)  # (B,)
            
        elif input.dim() == 3:  # Point-level classification (B, N, C)
            B, N, C = input.shape
            # Convert target to one-hot encoding
            target_one_hot = torch.zeros(B, N, C, device=input.device)
            target_one_hot.scatter_(2, target.unsqueeze(2), 1)
            
            # Calculate weighted loss
            if self.weight is not None:
                # Expand weight dimensions to match batch and point count
                weights_expanded = self.weight.unsqueeze(0).unsqueeze(0).expand(B, N, -1)  # (B, N, C)
                weighted_log_probs = log_probs * weights_expanded
            else:
                weighted_log_probs = log_probs
            
            # Calculate loss: -1/(B*N) * Σ_i Σ_j Σ_c w_c * y_{i,j,c} * log(ŷ_{i,j,c})
            loss = -torch.sum(target_one_hot * weighted_log_probs, dim=2)  # (B, N)
            loss = torch.mean(loss, dim=1)  # Average over points (B,)
        
        else:
            raise ValueError(f"Unsupported input tensor dimension: {input.dim()}, expected 2D or 3D")
        
        # Process final output according to reduction parameter
        if self.reduction == 'mean':
            return torch.mean(loss)
        elif self.reduction == 'sum':
            return torch.sum(loss)
        elif self.reduction == 'none':
            return loss
        else:
            raise ValueError(f"Unsupported reduction type: {self.reduction}")


def create_weighted_loss(dataset, num_classes, loss_type='standard'):
    """
    Convenience function to create weighted loss function
    
    Args:
        dataset: Training dataset
        num_classes (int): Total number of classes
        loss_type (str): Loss function type, 'standard' or 'pointcloud'
    
    Returns:
        nn.Module: Configured weighted loss function
    """
    # Calculate class weights
    class_weights = calculate_class_weights(dataset, num_classes)
    
    # Create loss function
    if loss_type == 'standard':
        return WeightedCrossEntropyLoss(class_weights)
    elif loss_type == 'pointcloud':
        return PointCloudWeightedCrossEntropyLoss(class_weights)
    else:
        raise ValueError(f"Unsupported loss function type: {loss_type}")


if __name__ == "__main__":
    # Test code
    print("Testing weighted cross-entropy loss function...")
    
    # Create test data
    batch_size, num_classes = 4, 3
    input_tensor = torch.randn(batch_size, num_classes)
    target_tensor = torch.randint(0, num_classes, (batch_size,))
    
    # Create class weights (simulate imbalanced dataset)
    class_weights = torch.tensor([1.0, 2.0, 5.0])  # Class 2 has highest weight, indicating fewest samples
    
    # Test standard weighted loss
    weighted_loss = WeightedCrossEntropyLoss(class_weights)
    loss = weighted_loss(input_tensor, target_tensor)
    print(f"Weighted cross-entropy loss: {loss.item():.4f}")
    
    # Compare with standard cross-entropy loss
    standard_loss = nn.CrossEntropyLoss()
    std_loss = standard_loss(input_tensor, target_tensor)
    print(f"Standard cross-entropy loss: {std_loss.item():.4f}")