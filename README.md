# CNN Image Classification (From Scratch)

## 📌 Overview
This project builds a Convolutional Neural Network (CNN) **from scratch** (no pre-trained models) to classify images from the CIFAR-10 dataset.

## 📂 Dataset
- CIFAR-10
- 10 classes
- 32x32 RGB images
- 60,000 images

## 🧠 Model Architecture
- 3 Convolution Blocks (Conv + BatchNorm + MaxPool)
- Dense Layer with Dropout
- Output Layer (Softmax)

## 🏋️ Training
- Optimizer: Adam (lr=0.001)
- Loss: SparseCategoricalCrossentropy
- Epochs: 10
- Batch Size: 64

## 📊 Evaluation Metrics
- Accuracy
- Precision (macro)
- Recall (macro)
- Confusion Matrix

## 📈 Visualizations
- Training/Validation Accuracy & Loss Graphs
- Misclassified image samples

## 🚀 How to Run
```bash
pip install -r requirements.txt
python main.py
