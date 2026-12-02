# 🌳 Visual Deforestation & Canopy Loss Monitoring from Multi-Temporal Feeds

AI-powered satellite image analysis system that detects forest loss, logging roads, and human encroachment using a **Siamese U-Net** dual-input change detection CNN trained on the **Kaggle Planet Amazon** dataset.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Cost](https://img.shields.io/badge/Cost-100%25%20Free-brightgreen)

## 🎯 Project Overview

This project implements an environmental remote sensing model that:
- **Detects deforestation** at the pixel level from bi-temporal satellite imagery
- **Identifies** logging roads, agriculture, mining, and human encroachment
- **Estimates** forest loss area in hectares and km²
- **Visualizes** results through a modern web application

## 🏗️ Architecture

### Siamese U-Net — Dual-Input Change Detection CNN

```
T1 (Before — Forest)  ──→  [Shared Encoder]  ──┐
                                                 ├──→  |F1 - F2|  ──→  [Decoder]  ──→  Change Mask
T2 (After — Changed)  ──→  [Shared Encoder]  ──┘
```

- **Dual shared-weight encoders** process both temporal images identically
- **Feature differencing** at each scale captures what changed between T1 and T2
- **U-Net decoder** with skip connections reconstructs pixel-level change masks
- **Loss function**: Combined BCE + Dice loss for handling class imbalance

## 📊 Dataset

**Kaggle Planet: Understanding the Amazon from Space**
- 40,000+ satellite image chips (256×256) with 17 multi-labels
- We generate bi-temporal pairs: forest-only chips (T1) vs. deforested chips (T2)
- Pseudo ground-truth masks created via vegetation index differencing + Otsu thresholding

## 📁 Project Structure

```
CV/
├── data/                   # Dataset directory
│   ├── raw/                # Raw Planet Amazon images
│   ├── pairs/              # Generated bi-temporal pairs
│   │   ├── t1/             # Before images (forest)
│   │   ├── t2/             # After images (deforested)
│   │   └── masks/          # Pseudo ground-truth masks
│   └── splits/             # Train/val/test CSV splits
├── src/                    # Source code
│   ├── config.py           # Configuration & hyperparameters
│   ├── model.py            # Siamese U-Net architecture
│   ├── dataset.py          # PyTorch Dataset & DataLoader
│   ├── pair_generator.py   # Bi-temporal pair creation
│   ├── losses.py           # BCE + Dice + Focal losses
│   ├── metrics.py          # IoU, F1, area estimation
│   ├── train.py            # Training loop (AMP, TensorBoard)
│   ├── evaluate.py         # Test evaluation & visualization
│   └── visualize.py        # Publication-ready figures
├── webapp/                 # Web application
│   ├── app.py              # Flask backend
│   ├── templates/          # HTML templates
│   └── static/             # CSS, JS, assets
├── outputs/                # Training outputs
│   ├── checkpoints/        # Model weights
│   ├── logs/               # TensorBoard logs
│   └── predictions/        # Visual prediction overlays
└── requirements.txt        # Python dependencies
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Bi-Temporal Dataset Pairs

`src/pair_generator.py` automatically downloads and streams the Planet Amazon dataset (`timm/amazon-from-space` Hugging Face mirror) and generates paired `T1`/`T2` chips, pseudo ground-truth masks, and train/val/test CSV splits:

```bash
python src/pair_generator.py
```

### 3. Train the Model

> **Note:** Trained model weights (`outputs/checkpoints/best_model.pth`, ~355 MB) are excluded from Git tracking due to GitHub's 100 MB file limit. Run training below to reproduce `best_model.pth`, or place a pre-trained checkpoint into `outputs/checkpoints/best_model.pth`.

```bash
python src/train.py --epochs 50 --batch-size 8 --lr 0.0001
```

### 4. Evaluate

```bash
python src/evaluate.py
```

### 5. Launch Web App

```bash
python webapp/app.py
# Open http://localhost:5000
```

## 📏 Benchmark & Performance

Evaluated on 180 independent, multi-temporal PlanetScope test pairs:

| Metric | Result | Context |
|---|---|---|
| **Deforestation Recall** | **70.95%** | High sensitivity capturing active logging fronts & incursions |
| **Deforestation IoU** | **0.3249** | Pixel-level Jaccard index on challenging Amazonian terrain |
| **F1-Score** | **0.4846** | Harmonic mean of boundary precision and spatial recall |
| **Model Footprint** | **31,037,633** | Dual shared-weight Siamese encoders + skip decoder |
| **Spatial Resolution** | **3.7 m/px** | $13.69\text{ m}^2/\text{px}$ native Planet ground sample distance |
| **Tile Surface Area** | **89.72 ha** | Standard $256 \times 256$ chip covers $947.2\text{m} \times 947.2\text{m}$ ($0.8972\text{ km}^2$) |
| **Carbon Density** | **145.0 t/ha** | Tropical moist rainforest above-ground biomass carbon benchmark |

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Framework | PyTorch 2.0+ (Mixed-Precision AMP) |
| Architecture | Siamese U-Net (31M parameters) |
| Data Augmentation | Albumentations (Affine, Flips, ColorJitter) |
| Loss Function | Compound BCE + Soft Dice Loss |
| Web Application | Flask, Vanilla JS, Minimalist CSS (Light/Dark mode) |
| Spatial Calibration | PlanetScope 3.7m GSD Remote Sensing Telemetry |
| Verification | Automated zero-dummy endpoint test suite |

## 📋 How It Works

1. **Data Preparation**: Planet Amazon chips are filtered into forest (T1) and deforested (T2) categories
2. **Mask Generation**: Pseudo ground-truth masks are created using vegetation index differencing
3. **Training**: Siamese U-Net learns to detect pixel-level changes between temporal pairs
4. **Inference**: Upload any before/after satellite image pair to get a deforestation prediction
5. **Area Estimation**: Changed pixels are converted to real-world area measurements

---

*100% free implementation using PyTorch and publicly available satellite data*
