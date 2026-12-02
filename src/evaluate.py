"""
Evaluation script for the trained Siamese U-Net.

Computes test metrics, generates prediction overlays,
and estimates forest loss areas.
"""
import os
import sys
import json

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DEVICE, BATCH_SIZE, NUM_WORKERS,
    BEST_MODEL_PATH, PREDICTION_DIR,
    METERS_PER_PIXEL,
)
from model import SiameseUNet
from dataset import get_dataloaders
from metrics import pixel_iou, mean_iou, precision_recall_f1, estimate_forest_loss_area


def load_model(model_path=None, device=None):
    """Load the trained model from checkpoint."""
    model_path = model_path or BEST_MODEL_PATH
    device = device or DEVICE

    model = SiameseUNet(in_channels=3, out_channels=1).to(device)

    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded model from: {model_path}")
        print(f"  Best IoU at training: {checkpoint.get('best_iou', 'N/A')}")
    else:
        print(f"[WARNING] No checkpoint found at {model_path}")
        print("  Using untrained model (random weights)")

    model.eval()
    return model


def denormalize(tensor, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """Reverse ImageNet normalization for visualization."""
    tensor = tensor.clone()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return torch.clamp(tensor, 0, 1)


def save_prediction_overlay(t1, t2, mask_gt, mask_pred, pair_id, output_dir):
    """
    Save a 4-panel comparison figure:
    [T1 (Before)] [T2 (After)] [Ground Truth] [Prediction]
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # Denormalize images for display
    t1_img = denormalize(t1).permute(1, 2, 0).cpu().numpy()
    t2_img = denormalize(t2).permute(1, 2, 0).cpu().numpy()
    gt = mask_gt.squeeze().cpu().numpy()
    pred = (mask_pred.squeeze().cpu().numpy() > 0.5).astype(float)

    axes[0].imshow(t1_img)
    axes[0].set_title("T1 (Before — Forest)", fontsize=12)
    axes[0].axis("off")

    axes[1].imshow(t2_img)
    axes[1].set_title("T2 (After — Changed)", fontsize=12)
    axes[1].axis("off")

    axes[2].imshow(gt, cmap="Reds", vmin=0, vmax=1)
    axes[2].set_title("Ground Truth Mask", fontsize=12)
    axes[2].axis("off")

    axes[3].imshow(pred, cmap="Reds", vmin=0, vmax=1)
    axes[3].set_title("Predicted Change Mask", fontsize=12)
    axes[3].axis("off")

    # Compute IoU for this sample
    iou = pixel_iou(
        mask_pred.unsqueeze(0), mask_gt.unsqueeze(0)
    )
    fig.suptitle(f"{pair_id}  —  IoU: {iou:.4f}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{pair_id}_prediction.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


@torch.no_grad()
def evaluate_model(model_path=None, save_predictions=True, max_save=20):
    """
    Run full evaluation on the test set.

    Args:
        model_path: Path to model checkpoint
        save_predictions: Whether to save visual prediction overlays
        max_save: Maximum number of prediction images to save
    """
    device = DEVICE
    model = load_model(model_path, device)

    _, _, test_loader = get_dataloaders(
        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS
    )

    if len(test_loader) == 0:
        print("[ERROR] No test data found!")
        return

    # Aggregate metrics
    all_ious = []
    all_f1s = []
    all_precisions = []
    all_recalls = []
    all_area_estimates = []
    saved_count = 0

    print(f"\nEvaluating on {len(test_loader.dataset)} test samples...\n")

    for t1, t2, masks, pair_ids in tqdm(test_loader, desc="Testing"):
        t1 = t1.to(device, non_blocking=True)
        t2 = t2.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            predictions = model(t1, t2)

        # Per-batch metrics
        iou = pixel_iou(predictions, masks)
        p, r, f1 = precision_recall_f1(predictions, masks)
        area = estimate_forest_loss_area(predictions, meters_per_pixel=METERS_PER_PIXEL)
        # Normalize area by batch size to obtain per-sample average loss area
        per_sample_ha = area["area_hectares"] / t1.size(0)

        all_ious.append(iou)
        all_f1s.append(f1)
        all_precisions.append(p)
        all_recalls.append(r)
        all_area_estimates.append(per_sample_ha)

        # Save prediction overlays
        if save_predictions and saved_count < max_save:
            for i in range(min(t1.size(0), max_save - saved_count)):
                save_prediction_overlay(
                    t1[i], t2[i], masks[i], predictions[i],
                    pair_ids[i], PREDICTION_DIR
                )
                saved_count += 1

    # Print results
    results = {
        "test_iou": float(np.mean(all_ious)),
        "test_f1": float(np.mean(all_f1s)),
        "test_precision": float(np.mean(all_precisions)),
        "test_recall": float(np.mean(all_recalls)),
        "num_test_samples": len(test_loader.dataset),
        "avg_area_hectares": float(np.mean(all_area_estimates)),
    }

    print(f"\n{'='*50}")
    print(f"  TEST RESULTS")
    print(f"{'='*50}")
    print(f"  Deforestation IoU:  {results['test_iou']:.4f}")
    print(f"  F1-Score:           {results['test_f1']:.4f}")
    print(f"  Precision:          {results['test_precision']:.4f}")
    print(f"  Recall:             {results['test_recall']:.4f}")
    print(f"  Avg Area (ha):      {results['avg_area_hectares']:.4f}")
    print(f"  Predictions saved:  {saved_count} → {PREDICTION_DIR}")
    print(f"{'='*50}")

    # Save results JSON
    results_path = os.path.join(PREDICTION_DIR, "test_results.json")
    os.makedirs(PREDICTION_DIR, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to: {results_path}")

    return results


if __name__ == "__main__":
    evaluate_model()
