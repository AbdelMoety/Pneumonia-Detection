# RetinaNet Pneumonia Detection

A deep learning pipeline for pneumonia detection using the [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) dataset. The project trains a **RetinaNet** (ResNet50-FPN backbone) object detector to localize pneumonia regions in chest X-rays, and benchmarks deep learning feature representations against traditional radiomics using XGBoost classifiers.

---

## Table of Contents

- [Overview](#overview)
- [Pipeline](#pipeline)
- [Results](#results)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Configuration](#configuration)

---

## Overview

The notebook implements two parallel tracks:

1. **Object Detection** — A fine-tuned RetinaNet model detects and localizes pneumonia bounding boxes in chest X-ray DICOM images.
2. **Radiomics Comparison** — Features extracted from a decapitated ResNet50 are compared against hand-crafted GLCM (Gray-Level Co-occurrence Matrix) texture features using XGBoost classifiers, evaluated via ROC/AUC.

---

## Pipeline

```
DICOM Images
     │
     ▼
DICOM → JPG Conversion (balanced pos/neg sampling)
     │
     ├──────────────────────────────────────────────┐
     │                                              │
     ▼                                              ▼
RetinaNet Detection                     Feature Extraction
(ResNet50-FPN backbone)                    │             │
     │                                    ▼             ▼
     ▼                             ResNet50        GLCM +
Submission CSV                   (2048-d vec)   Statistical
(bounding boxes                        │         Features
 + confidence scores)                  └────┬────┘
                                            ▼
                                     XGBoost Classifiers
                                            │
                                            ▼
                                     ROC / AUC Evaluation
```

### Steps

| Step | Description |
|---|---|
| **1. Environment Preparation** | Load labels CSV, identify positive/negative cases |
| **2. DICOM → JPG Conversion** | Convert DICOM X-rays to JPGs with balanced class sampling (equal positive/negative patients) |
| **3. Data Preparation** | Custom PyTorch `Dataset` with CLAHE augmentation and horizontal flip; Pascal VOC bounding box format |
| **4. Model Training** | Fine-tune RetinaNet-ResNet50-FPN for 50 epochs with SGD, AMP (mixed precision), gradient clipping, and `ReduceLROnPlateau` scheduler |
| **5. Model Inference** | TTA (Test-Time Augmentation) with horizontal flip + NMS post-processing; outputs Kaggle-format submission CSV |
| **6. NN Feature Extraction** | Extract 2048-d embedding vectors from a headless ResNet50 for each training image |
| **7. Traditional Feature Extraction** | Compute GLCM texture features (contrast, dissimilarity, homogeneity, energy, correlation) + pixel statistics (mean, std, skew, kurtosis) |
| **8. XGBoost Classification** | Train XGBoost on both feature sets (GPU-accelerated), evaluate with classification reports and ROC curves |

---

## Results

The ROC curves below compare the discriminative power of deep learning (ResNet50) features vs. traditional GLCM radiomics features when used as input to an XGBoost classifier.

![ROC Curve: Deep Learning vs Traditional Radiomics](assets/roc_curve.png)

| Feature Set | AUC |
|---|---|
| ResNet50 Deep Features | **0.807** |
| Traditional GLCM Features | 0.700 |

Deep learning features extracted from ResNet50 outperform hand-crafted GLCM texture features by **~10.7 AUC points**, demonstrating the superior representational capacity of neural network embeddings for pneumonia classification.

### Kaggle Leaderboard

The RetinaNet model was evaluated on the official Kaggle competition using the generated `submission_tta2.csv` file (IoU-based mAP metric).

| Model | Kaggle Score (mAP) |
|---|---|
| RetinaNet-ResNet50-FPN (this project) | 0.1515 |
| Competition Best Score | 0.2547 |

The model scores **0.1515** compared to the competition high of **0.2547**, a gap of ~0.103. Potential areas for improvement include longer training, larger input resolution, stronger augmentation, ensemble methods, or a heavier backbone.

---

## Project Structure

```
.
├── RetinaNet.ipynb                   # Main notebook
├── requirements.txt                  # Python dependencies
├── assets/roc_curve.png              # ROC curve comparison chart
├── best_retinanet.pt                 # Saved model weights (generated after training)
├── nn_extracted_features.csv         # ResNet50 feature vectors (generated)
├── traditional_extracted_features.csv# GLCM feature vectors (generated)
├── submission_tta2.csv               # Kaggle submission file (generated)
└── rsna-pneumonia-detection-challenge/
    ├── stage_2_train_labels.csv
    ├── stage_2_train_images/         # DICOM training images
    ├── stage_2_test_images/          # DICOM test images
    └── train_jpgs/                   # Converted JPGs (generated)
```

---

## Setup

### Prerequisites

- Python 3.9+
- CUDA-capable GPU (strongly recommended; RTX 4060 or better for AMP + XGBoost GPU training)
- [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) dataset downloaded from Kaggle

### Installation

```bash
# Clone the repo
git clone https://github.com/your-username/retinanet-pneumonia.git
cd retinanet-pneumonia

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Dataset

Place the downloaded Kaggle dataset under `rsna-pneumonia-detection-challenge/`:

```
rsna-pneumonia-detection-challenge/
├── stage_2_train_labels.csv
├── stage_2_train_images/   ← DICOM train files
└── stage_2_test_images/    ← DICOM test files
```

---

## Usage

Run the notebook cells in order:

```bash
jupyter notebook RetinaNet.ipynb
```

Or execute all cells non-interactively:

```bash
jupyter nbconvert --to notebook --execute RetinaNet.ipynb --output RetinaNet_executed.ipynb
```

**Execution order:**
1. Environment Preparation
2. DICOM to JPG Conversion *(one-time; skips existing files)*
3. Data Preparation
4. Model Training *(saves `best_retinanet.pt` on improvement)*
5. Model Inference *(produces `submission_tta2.csv`)*
6. NN Feature Extraction *(produces `nn_extracted_features.csv`)*
7. Traditional Feature Extraction *(produces `traditional_extracted_features.csv`)*
8. XGBoost Training on Extracted Features *(produces ROC curve)*

---

## Configuration

Key constants you may want to adjust:

| Variable | Location | Default | Description |
|---|---|---|---|
| `base_dir` | Environment Prep | `rsna-pneumonia-detection-challenge` | Root dataset directory |
| `epochs` | Model Training | `50` | Number of training epochs |
| `batch_size` | Data Preparation | `4` | DataLoader batch size |
| `lr` | Model Training | `0.001` | SGD learning rate |
| `confidence_threshold` | Model Inference | `0.25` | Minimum detection confidence |
| `nms_iou_threshold` | Model Inference | `0.40` | NMS IoU threshold |
| `model_path` | Model Inference | `best_retinanet.pt` | Path to trained weights |
| `submission_path` | Model Inference | `submission_tta2.csv` | Output submission file |