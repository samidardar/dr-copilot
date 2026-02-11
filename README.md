# Diabetic Retinopathy AI Copilot

🩺 **AI-powered diabetic retinopathy detection from fundus images**

⚠️ **DISCLAIMER: This is a decision support tool, not a medical diagnosis. Always consult a qualified healthcare professional for medical decisions.**

---

## 📋 Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Dataset](#dataset)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Training](#training)
- [Inference](#inference)
- [Metrics & Evaluation](#metrics--evaluation)
- [License](#license)

---

## 🎯 Overview

This project implements a deep learning solution for diabetic retinopathy (DR) detection using PyTorch. It supports:

- **Binary classification**: DR present / DR absent
- **Multi-class classification**: 5 severity levels (0-4)
- **Transfer learning** with ResNet50 or EfficientNet-B0
- **Class imbalance handling** via weighted sampling and Focal Loss
- **Interpretability** via Grad-CAM heatmaps
- **Clinical focus**: Prioritizes sensitivity (recall) to minimize false negatives

### Key Features

✅ Modular PyTorch architecture  
✅ Automated data preprocessing and augmentation  
✅ Configurable via YAML files  
✅ Early stopping based on validation sensitivity  
✅ Comprehensive metrics (AUC-ROC, confusion matrix, false negative analysis)  
✅ Command-line interface for inference  
✅ Grad-CAM visualization for model interpretability  

---

## 🚀 Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/dr-copilot.git
cd dr-copilot

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

Key packages:
- PyTorch >= 1.12.0
- torchvision >= 0.13.0
- albumentations >= 1.3.0
- opencv-python >= 4.7.0
- scikit-learn >= 1.2.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0
- grad-cam >= 1.4.6
- PyYAML >= 6.0
- pandas >= 1.5.0
- numpy >= 1.24.0

---

## 📊 Dataset

### Recommended Dataset: APTOS 2019

The project is designed to work with the **APTOS 2019 Blindness Detection** dataset from Kaggle.

**Download:**
```bash
# Download from Kaggle
kaggle competitions download -c aptos2019-blindness-detection

# Or use the pre-resized version (224x224):
# https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-2019-data
```

### Dataset Structure

```
data/
├── train_images/
│   ├── 000c1434d8d7.png
│   ├── 001639a390f4.png
│   └── ...
├── test_images/
│   └── ...
├── train.csv          # Columns: id_code, diagnosis
└── test.csv
```

### CSV Format

The `train.csv` should contain:
- `id_code`: Image filename (without extension)
- `diagnosis`: Label (0-4)
  - 0: No DR
  - 1: Mild
  - 2: Moderate
  - 3: Severe
  - 4: Proliferative DR

---

## ⚙️ Configuration

All hyperparameters and paths are configured via YAML files in `configs/`.

### Binary Classification (2 classes)

```yaml
# configs/aptos_binary.yaml
task:
  name: "aptos_binary"
  num_classes: 2
  class_names: ["No DR", "DR Present"]
  
  # Map original 5-class labels to binary
  label_mapping:
    0: 0  # No DR -> No DR
    1: 1  # Mild -> DR Present
    2: 1  # Moderate -> DR Present
    3: 1  # Severe -> DR Present
    4: 1  # Proliferative -> DR Present
```

### Multi-class Classification (5 classes)

```yaml
# configs/aptos_multiclass.yaml
task:
  name: "aptos_multiclass"
  num_classes: 5
  class_names: ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
  label_mapping: null  # Use original labels
```

### Key Configuration Options

See `configs/default.yaml` for all available options:

- **Model**: Backbone (ResNet50/EfficientNet), dropout rate, freeze layers
- **Training**: Batch size, learning rate, epochs, optimizer, scheduler
- **Data**: Image size, augmentation, class balancing strategy
- **Metrics**: Early stopping criteria, save best model threshold

---

## 🏋️ Training

### Prepare Data

1. Download APTOS 2019 dataset
2. Extract to `data/aptos2019/`
3. Update paths in config file

### Launch Training

```bash
# Binary classification
python -m src.training.train --config configs/aptos_binary.yaml

# Multi-class classification
python -m src.training.train --config configs/aptos_multiclass.yaml

# With specific GPU
CUDA_VISIBLE_DEVICES=0 python -m src.training.train --config configs/aptos_binary.yaml
```

### Training Output

Training artifacts are saved to `outputs/{task_name}/{timestamp}/`:
- `checkpoints/best_model.pth`: Best model (based on validation sensitivity)
- `checkpoints/last_model.pth`: Last epoch model
- `logs/training.log`: Detailed training logs
- `metrics/`: CSV files with epoch-by-epoch metrics
- `plots/`: Training curves (loss, accuracy, etc.)

---

## 🔍 Inference

### Single Image Prediction

```bash
python -m src.inference.predict \
    --image_path path/to/image.jpg \
    --config configs/aptos_binary.yaml \
    --checkpoint outputs/aptos_binary/20240115_120000/checkpoints/best_model.pth \
    --output_dir predictions/
```

**Output:**
- `prediction.json`: Class prediction, probabilities, confidence scores
- `gradcam.jpg`: Grad-CAM heatmap overlay

### Batch Inference

```bash
python -m src.inference.predict \
    --image_dir path/to/images/ \
    --config configs/aptos_binary.yaml \
    --checkpoint outputs/aptos_binary/20240115_120000/checkpoints/best_model.pth \
    --output_dir predictions/
```

### Python API

```python
from src.inference.predict import Predictor

predictor = Predictor(
    config_path="configs/aptos_binary.yaml",
    checkpoint_path="outputs/aptos_binary/.../best_model.pth"
)

result = predictor.predict("path/to/image.jpg")
print(f"Prediction: {result['class']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Grad-CAM saved to: {result['gradcam_path']}")
```

---

## 📈 Metrics & Evaluation

### Evaluate on Test Set

```bash
python -m src.training.eval \
    --config configs/aptos_binary.yaml \
    --checkpoint outputs/aptos_binary/20240115_120000/checkpoints/best_model.pth \
    --output_dir evaluation_results/
```

### Generated Reports

- `metrics.json`: Accuracy, precision, recall, F1, AUC-ROC
- `confusion_matrix.png`: Normalized confusion matrix
- `roc_curve.png`: ROC curve with AUC score
- `false_negatives.csv`: Detailed analysis of missed cases

### Clinical Metrics Focus

The model prioritizes:
1. **Sensitivity (Recall)**: Ability to detect DR when present (minimize false negatives)
2. **AUC-ROC**: Overall discrimination ability
3. **Specificity**: Ability to correctly identify healthy patients

---

## 📁 Project Structure

```
dr-copilot/
├── configs/                    # Configuration files
│   ├── default.yaml
│   ├── aptos_binary.yaml
│   └── aptos_multiclass.yaml
├── src/
│   ├── data/
│   │   ├── dataset.py         # PyTorch Dataset classes
│   │   └── transforms.py      # Data augmentation
│   ├── models/
│   │   ├── backbone.py        # Pretrained backbones
│   │   └── classifier.py      # Classification heads
│   ├── training/
│   │   ├── train.py           # Training loop
│   │   ├── eval.py            # Evaluation script
│   │   └── metrics.py         # Metrics computation
│   ├── inference/
│   │   └── predict.py         # Inference & Grad-CAM
│   └── utils/
│       ├── config.py          # Config loader
│       └── logging_utils.py   # Logging utilities
├── notebooks/                  # Jupyter notebooks
├── outputs/                    # Training outputs (auto-created)
├── data/                       # Dataset (user-provided)
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🎓 Citation

If you use this project in your research, please cite:

```bibtex
@software{dr_copilot2024,
  title={Diabetic Retinopathy AI Copilot},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/dr-copilot}
}
```

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- APTOS 2019 dataset by Asia Pacific Tele-Ophthalmology Society
- PyTorch team for the deep learning framework
- torchvision for pretrained models

---

## ⚠️ Medical Disclaimer

**This software is provided for educational and research purposes only. It is not intended to be used as a medical device or to replace professional medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition.**

The model's predictions should be considered as decision support only. Final diagnosis must always be made by qualified healthcare professionals.

---

**Made with ❤️ for better healthcare AI**
