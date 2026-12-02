"""
Interactive Walkthrough Script for Deforestation Detection.
Runs the complete demonstration without needing Jupyter Notebook.
"""
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Add src to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(project_root, "src"))

from config import DEVICE, BEST_MODEL_PATH, METERS_PER_PIXEL
from model import SiameseUNet, count_parameters
from dataset import DeforestationDataset
from metrics import pixel_iou, precision_recall_f1, estimate_forest_loss_area

print("=" * 60)
print("🌳 Deforestation & Canopy Loss Monitoring — Walkthrough")
print("=" * 60)
print(f"Device:          {DEVICE}")
print(f"PyTorch Version: {torch.__version__}")

# 1. Model Inspection
print("\n[1/4] Inspecting Siamese U-Net Architecture...")
model = SiameseUNet(in_channels=3, out_channels=1).to(DEVICE)
total_params, trainable_params = count_parameters(model)
print(f"  Total Parameters:     {total_params:,}")
print(f"  Trainable Parameters: {trainable_params:,}")

if os.path.exists(BEST_MODEL_PATH):
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"  ✓ Loaded weights from: {BEST_MODEL_PATH}")
    if "best_iou" in checkpoint:
        print(f"  Validation IoU: {checkpoint['best_iou']:.4f}")
model.eval()

# 2. Dataset Sampling
print("\n[2/4] Loading Validation Dataset...")
dataset = DeforestationDataset(split="val", augment=False)
print(f"  Loaded {len(dataset)} validation samples")

# 3. Inference on Sample
print("\n[3/4] Running Model Inference on Sample Pair...")
sample_idx = 10
t1, t2, mask, pair_id = dataset[sample_idx]

t1_input = t1.unsqueeze(0).to(DEVICE)
t2_input = t2.unsqueeze(0).to(DEVICE)

with torch.no_grad():
    output = model(t1_input, t2_input)
    pred_mask = (output.squeeze().cpu().numpy() > 0.5).astype(float)

# 4. Metrics & Area Estimation
print("\n[4/4] Computing Quantitative Metrics & Area Estimates...")
area_stats = estimate_forest_loss_area(output.cpu(), threshold=0.5, meters_per_pixel=METERS_PER_PIXEL)
iou = pixel_iou(output.cpu(), mask.unsqueeze(0))
p, r, f1 = precision_recall_f1(output.cpu(), mask.unsqueeze(0))

print(f"  Sample ID:             {pair_id}")
print(f"  Pixel-Level IoU:       {iou:.4f}")
print(f"  F1-Score:              {f1:.4f}")
print(f"  Precision:             {p:.4f}")
print(f"  Recall:                {r:.4f}")
print(f"  Deforested Area:       {area_stats['area_hectares']} hectares")
print(f"  Deforested Area (km²): {area_stats['area_sq_km']} km²")
print(f"  Canopy Loss Ratio:     {area_stats['change_percentage']}%")

# Save visual figure
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
t1_disp = torch.clamp(t1 * std + mean, 0, 1).permute(1, 2, 0).numpy()
t2_disp = torch.clamp(t2 * std + mean, 0, 1).permute(1, 2, 0).numpy()

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
axes[0].imshow(t1_disp)
axes[0].set_title("T1 (Before - Forest)", fontsize=11, fontweight="bold")
axes[0].axis("off")

axes[1].imshow(t2_disp)
axes[1].set_title("T2 (After - Deforested)", fontsize=11, fontweight="bold")
axes[1].axis("off")

axes[2].imshow(mask.squeeze().numpy(), cmap="Reds")
axes[2].set_title("Ground Truth Mask", fontsize=11, fontweight="bold")
axes[2].axis("off")

axes[3].imshow(pred_mask, cmap="Reds")
axes[3].set_title(f"Predicted Change Mask\n(IoU: {iou:.3f})", fontsize=11, fontweight="bold")
axes[3].axis("off")

output_fig = os.path.join(project_root, "outputs", "predictions", "walkthrough_demo.png")
plt.tight_layout()
plt.savefig(output_fig, dpi=150, bbox_inches="tight")
plt.close()

print(f"\n✓ Walkthrough comparison figure saved to: {output_fig}")
print("=" * 60)
