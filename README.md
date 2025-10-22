# MangroveNet-MSAT - Point Cloud Classification Framework

<div align="center">

![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-1.8+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

*A deep learning framework for point cloud classification with multi-stage attention fusion and class token mechanism*

</div>

---

## 📋 Project Overview

This project presents **PTC_ours_improve**, a deep learning framework designed to address the key challenges of point cloud classification. This method is built upon a novel architecture integrating multi-stage attention fusion and a class token mechanism.

The framework is designed to effectively extract and fuse both local geometric features and global semantic information from complex point cloud data. The model employs a hierarchical feature extraction architecture. At the input stage, robust data augmentation strategies (including random dropout, scaling, translation, and rotation) are utilized to enhance model generalization and robustness.

## ✨ Key Features

- 🚀 **Hierarchical & Multi-Stage Architecture**: A hierarchical structure that progressively extracts features at multiple scales
- 🔑 **Class Token Mechanism**: Employs a Class Token that iteratively interacts with point features via attention stages to accumulate comprehensive global semantic information
- 🔄 **Local-Global Attention Fusion (LocalSA_Layer)**: Features the novel LocalSA_Layer, which simultaneously processes local attention for regular points and global attention for the class token
- 🗺️ **Multi-Scale Local Extractor (Local_op)**: Includes a multi-scale local convolutional extractor that uses hierarchical sampling, kNN, convolution, and pooling
- ⚖️ **Imbalance-Aware Loss**: Utilizes a Weighted Cross-Entropy Loss to effectively address the class imbalance problem
- ⚙️ **Config-Driven Framework**: Powered by Hydra, allowing for flexible configuration of all model parameters, loss functions, and training settings

## 🚀 Quick Start

### 📦 Install Dependencies

```bash
git clone <repository-url>
cd PTC_ours_improve
pip install -r requirements.txt
```

### 📁 Data Preparation

Organize your point cloud data in the following format:

```
data/Mangrove/
├── mangrove_shape_names.txt     # Class names file
├── mangrove_train.txt           # Training set file list
├── mangrove_test.txt            # Test set file list
└── [class_name]/
    └── [filename].txt           # Point cloud data files (CSV format)
```

### 🏋️ Train Model

```bash
# Train with default configuration (config/cls.yaml)
python train.py

# Override parameters from command line
python train.py batch_size=64 epoch=150
```

### 🧪 Test Model

```bash
# This will load the best saved model and run evaluation
python train.py trainable=False
```

## 📂 Project Structure

```
PTC_ours_improve/
├── config/                           # Configuration files directory
│   ├── cls.yaml                      # Main configuration file
│   ├── partseg.yaml                  # Part segmentation configuration
│   └── model/
│       └── Menghao.yaml              # Model configuration
├── models/                           # Model implementation directory
│   └── Menghao/
│       ├── model_constra.py          # Main model implementation
│       ├── model_constra_without_localsa.py  # Model variant without LocalSA
│       └── model_constra_without_token.py    # Model variant without token
├── dataset.py                        # Dataset loader
├── train.py                          # Training and testing main script
├── provider.py                       # Data augmentation tools
├── pointnet_util.py                  # Point cloud processing utilities
├── weighted_loss.py                  # Loss function implementations
├── requirements.txt                  # Dependency list
└── README.md                         # Project documentation
```

## ⚙️ Configuration

### Main Configuration Parameters (`config/cls.yaml`)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `batch_size` | Batch size | 32 |
| `epoch` | Training epochs | 200 |
| `learning_rate` | Learning rate | 1e-4 |
| `num_point` | Number of points in point cloud | 1024 |
| `num_class` | Number of classification classes | 3 |
| `loss_function.type` | Loss function type | `weighted_ce`, `cross_entropy` |
| `data_augmentation.enabled` | Whether to enable data augmentation | `true` |

For detailed configuration instructions, please refer to `cls.yaml`.

## 📊 Output Examples

### Training Log

The console will display the training progress, including accuracies for monitoring:

```
Epoch [1/200]: Train Instance Accuracy: ...
Test Instance Accuracy: ..., Class Accuracy: ...
Best Instance Accuracy: ..., Class Accuracy: ...
```

### Test Results

When testing (`trainable=False`), the script will generate a detailed classification report, including:

- ✅ **Instance Accuracy** and **Mean Class Accuracy**
- 📊 **Confusion Matrix**
- 📈 **Per-class Precision, Recall, and F1-Scores**

## 💻 System Requirements

| Component | Requirement |
|-----------|-------------|
| **Python** | >= 3.7 |
| **PyTorch** | >= 1.8.0 |
| **CUDA** | >= 10.2 (optional, for GPU acceleration) |
| **Memory** | >= 8GB RAM |
| **Storage** | >= 2GB available space |

## 🤝 Contributing

Issues and Pull Requests are welcome to improve the project! Please ensure:

1. Code follows the project style
2. Add necessary tests
3. Update relevant documentation

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📞 Contact

For questions or suggestions, please:
- 📧 Submit an Issue
- 💬 Contact the project maintainers

---

<div align="center">

**⭐ If you find this project helpful, please consider giving it a star! ⭐**

</div>