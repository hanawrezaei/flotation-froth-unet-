# Froth Flotation Bubble Segmentation with U-Net

> MSc Thesis Project — University of Tabriz, Faculty of Electrical & Computer Engineering  
> Supervisor: Prof. Abdol Hamid Moallemi Khiavi

## Overview

This project implements a **U-Net encoder-decoder network** for automatic segmentation of individual bubbles in copper froth flotation images collected from the **Sungun Copper Plant** (Varzaghan, East Azerbaijan, Iran).

The key novelty is a **single-bubble extraction strategy**: instead of training on full froth images, each annotated bubble is cropped individually and used as an independent training sample. This increases the training set from **254 images → 12,394 bubble instances**.

---

## Results

| Metric | Score |
|---|---|
| Accuracy | **92.12%** |
| Precision | **88.78%** |
| Recall | **91.95%** |
| F1-Score | **90.34%** |
| IoU | **82.38%** |

> Achieved on standard **CPU hardware** (no GPU required).  
> Comparable to Mask R-CNN trained on 5× larger datasets with a high-end GPU.

---

## Dataset

| Split | Original Images | Extracted Bubbles |
|---|---|---|
| Train | 144 | 12,394 |
| Test | 110 | 15,101 |
| **Total** | **254** | **27,495** |

Images were annotated using **LabelMe** with polygon shapes labeled `froth`.  
Dataset is not publicly available due to industrial confidentiality.

---

## Model Architecture

```
Input (3, 128, 128)
    │
    ▼
Encoder 1 → Conv(32) + BN + ReLU → MaxPool
Encoder 2 → Conv(64) + BN + ReLU → MaxPool
Encoder 3 → Conv(128) + BN + ReLU → MaxPool
Encoder 4 → Conv(256) + BN + ReLU → MaxPool
    │
Bottleneck → Conv(512) + BN + ReLU
    │
Decoder 4 ← UpConv + Skip(enc4) + Conv(256)
Decoder 3 ← UpConv + Skip(enc3) + Conv(128)
Decoder 2 ← UpConv + Skip(enc2) + Conv(64)
Decoder 1 ← UpConv + Skip(enc1) + Conv(32)
    │
Output → Conv(1, kernel=1) → Binary Mask (1, 128, 128)
```

**Total trainable parameters: ~3.1M**

---

## Project Structure

```
flotation-froth-unet/
│
├── src/
│   ├── model.py        # U-Net architecture
│   ├── dataset.py      # PyTorch Dataset & DataLoader
│   ├── preprocess.py   # Bubble extraction from LabelMe annotations
│   ├── train.py        # Training loop
│   └── evaluate.py     # Metrics & visualisation
│
├── notebooks/
│   └── demo.ipynb      # End-to-end walkthrough
│
├── results/
│   ├── training_curves.png
│   └── sample_predictions.png
│
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/hanawrezaei/flotation-froth-unet.git
cd flotation-froth-unet

# 2. Install dependencies
pip install -r requirements.txt

# 3. Extract bubbles from your dataset
python src/preprocess.py

# 4. Train the model
python src/train.py

# 5. Evaluate
python src/evaluate.py
```

---

## Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Batch size | 64 |
| Epochs | 30 |
| Loss function | BCEWithLogitsLoss (pos_weight=3) |
| Input size | 128 × 128 |
| Framework | PyTorch 2.5.1 |

---

## Comparison with Related Work

| Method | Dataset | Accuracy | Hardware |
|---|---|---|---|
| **This work (U-Net)** | **27,495 bubbles** | **92.12%** | **CPU** |
| Karkari et al. 2023 (Mask R-CNN) | 150,000 bubbles | 92.82% | GPU RTX 3080 |
| Watershed (classical) | — | ~40.9% | CPU |

---

## References

1. Ronneberger et al. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI.
2. Karkari et al. (2023). *Flotation Froth Image Segmentation Using Mask R-CNN.* Minerals Engineering, 192.
3. Russell et al. (2008). *LabelMe: A Database and Web-Based Tool for Image Annotation.* IJCV.

---

## Author

**Hannaneh Rezaei Farkoush**  
MSc in Computer Engineering (Artificial Intelligence)  
University of Tabriz, Iran  

[![LinkedIn](https://img.shields.io/badge/LinkedIn-blue?style=flat&logo=linkedin)](https://linkedin.com/in/hana-rezaei-2459b2244)
