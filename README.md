# Vision Transformer & Temporal Action Recognition

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-completed-success.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![ViT](https://img.shields.io/badge/Vision%20Transformer-CIFAR--10-yellow)
![CNN-LSTM](https://img.shields.io/badge/CNN--LSTM-UCF11-green)

A comprehensive computer vision project implementing two state-of-the-art deep learning architectures: Vision Transformer (ViT) for image classification and CNN-LSTM hybrid model for video action recognition.

## 🎯 Project Overview

This project demonstrates the implementation of modern computer vision techniques through two distinct components:

1. **Vision Transformer (ViT)** - Built from scratch for CIFAR-10 image classification
2. **CNN-LSTM Model** - Hybrid architecture for temporal action recognition on UCF11 dataset

## 🏗️ Architecture Details

### Vision Transformer (ViT)
- **Custom Implementation**: Built from scratch without using `nn.TransformerEncoderLayer`
- **Multi-Head Self-Attention**: Implements scaled dot-product attention mechanism
- **Patch Embedding**: Converts 32×32 CIFAR-10 images into non-overlapping patches
- **Positional Encoding**: Learnable positional embeddings for spatial awareness
- **Classification Head**: Maps transformer output to 10 CIFAR-10 classes

**Key Components:**
- Multi-Head Self-Attention (MHSA)
- Transformer Encoder Blocks with residual connections
- Layer normalization and GELU activation
- Class token for classification

### CNN-LSTM Action Recognition
- **Feature Extraction**: Modified ResNet-18 for grayscale video frames
- **Temporal Modeling**: LSTM with 256 hidden dimensions for sequence processing
- **Frame Processing**: Extracts 16 frames per video, resized to 64×64 pixels
- **Classification**: 11-class action recognition on UCF11 dataset

## 📊 Results

### Vision Transformer Performance
- **Dataset**: CIFAR-10 (50,000 training + 10,000 test images)
- **Training**: 25 epochs with Adam optimizer (lr=3e-4)
- **Test Accuracy**: 58.49%
- **Architecture**: 2 transformer blocks, 4 attention heads, 64 embedding dimensions

### CNN-LSTM Performance
- **Dataset**: UCF11 (1,191 training + 133 validation + 313 test videos)
- **Training**: 20 epochs with Adam optimizer (lr=0.001)
- **Test Accuracy**: 41.21%
- **Features**: Frozen ResNet-18 features with trainable LSTM

## 🚀 Getting Started

### Prerequisites
```

pip install -r requirements.txt

```

### Dataset Setup

#### CIFAR-10 (Automatic Download)
The CIFAR-10 dataset will be automatically downloaded when running the ViT code.

#### UCF11 Dataset
1. Download UCF11 from: https://www.crcv.ucf.edu/data/UCF11_updated_mpg.rar
2. Extract to create the following structure:
```

UCF11/
├── walking/
├── volleyball_spiking/
└── ... (other action classes)

```
3. Run `ucf11_helper.ipynb` to generate train/val/test CSV mappings

### Running the Models

#### Vision Transformer
```

jupyter notebook visiontransformer.ipynb

```

#### CNN-LSTM Action Recognition
```

jupyter notebook ucf11_helper.ipynb

```

## 📁 Project Structure

```

vision-transformer-action-recognition/
├── README.md
├── requirements.txt
├── .gitignore
├── visiontransformer.ipynb      \# ViT implementation and training
└── ucf11_helper.ipynb           \# CNN-LSTM implementation and UCF11 preprocessing

```

## 🔧 Implementation Details

### Vision Transformer Features
- **Patch Size**: 4×4 patches for 32×32 CIFAR-10 images
- **Attention Mechanism**: Multi-head self-attention with 4 heads
- **Architecture**: 2 transformer encoder blocks
- **Normalization**: Layer normalization applied before attention and MLP
- **Activation**: GELU activation in feed-forward networks

### CNN-LSTM Features
- **Backbone**: ResNet-18 modified for single-channel grayscale input
- **Temporal Processing**: 16 frames per video with uniform sampling
- **Training Strategy**: Frozen CNN features, trainable LSTM layers
- **Data Preprocessing**: Grayscale conversion and 64×64 resizing

## 📈 Training Curves

Both models include comprehensive training visualization:
- Training loss progression
- Training and validation accuracy curves
- Performance metrics tracking

## 🛠️ Technical Highlights

- **From-Scratch Implementation**: Custom ViT without pre-built transformer layers
- **Hybrid Architecture**: Combining CNN spatial features with LSTM temporal modeling
- **Data Pipeline**: Efficient video preprocessing and frame extraction
- **Model Evaluation**: Comprehensive testing and performance analysis

## 📚 Key Technologies

- **PyTorch**: Deep learning framework
- **Computer Vision**: Image and video processing
- **Attention Mechanisms**: Transformer architecture
- **Sequence Modeling**: LSTM for temporal data
- **Transfer Learning**: Pre-trained ResNet-18 features

## 🎓 Learning Outcomes

This project demonstrates:
- Understanding of modern transformer architectures
- Implementation of attention mechanisms from scratch
- Video processing and temporal modeling techniques
- Hybrid model design for complex tasks
- Performance evaluation and analysis

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
This project is developed for educational purposes as part of academic coursework Advanced Deep Learning for Image Processing and Computer Vision (ADIPCV).

## 🤝 Contributing

Feel free to fork this repository and submit pull requests for improvements.

## 📧 Contact

Madhumita Gayen - madhumitagayen07@gmail.com

Project Link: [https://github.com/madhumita77/PyTorch-Video-Image-Transformers](https://github.com/madhumita77/PyTorch-Video-Image-Transformers)
```


