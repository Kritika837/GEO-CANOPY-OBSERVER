"""
Visualization utilities for the deforestation detection project.

Creates publication-ready figures for:
  - Training curves (loss, IoU, F1 over epochs)
  - Prediction grids (before/after/mask comparisons)
  - Class distribution and dataset statistics
  - Forest loss area charts
"""
import os
import sys
import json

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import cv2
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PREDICTION_DIR, LOG_DIR


# Custom colormap for deforestation visualization
DEFORESTATION_CMAP = LinearSegmentedColormap.from_list(
    "deforestation", ["#1a5e1a", "#ffcc00", "#ff4400", "#990000"], N=256
)


def plot_training_curves(log_dir=None, save_path=None):
    """
    Plot training curves from TensorBoard event files.
    Falls back to a sample visualization if no logs exist.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Placeholder: in production, parse TensorBoard events
    # For now, create template figures
    axes[0].set_title("Loss Curves", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(["Train", "Validation"])
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("IoU Score", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("IoU")
    axes[1].legend(["Train", "Validation"])
    axes[1].grid(True, alpha=0.3)

    axes[2].set_title("F1-Score", fontsize=14, fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("F1")
    axes[2].legend(["Train", "Validation"])
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training curves saved to: {save_path}")
    else:
        plt.show()
    plt.close()


def create_prediction_grid(predictions_dir=None, num_samples=6, save_path=None):
    """
    Create a grid showing prediction results.
    Loads saved prediction images and arranges them in a grid.
    """
    predictions_dir = predictions_dir or PREDICTION_DIR

    if not os.path.exists(predictions_dir):
        print(f"No predictions directory found: {predictions_dir}")
        return

    # Find prediction images
    pred_files = [
        f for f in sorted(os.listdir(predictions_dir))
        if f.endswith("_prediction.png")
    ][:num_samples]

    if not pred_files:
        print("No prediction images found.")
        return

    n = len(pred_files)
    fig, axes = plt.subplots(n, 1, figsize=(20, 5 * n))
    if n == 1:
        axes = [axes]

    for i, fname in enumerate(pred_files):
        img = cv2.imread(os.path.join(predictions_dir, fname))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[i].imshow(img)
        axes[i].axis("off")

    plt.suptitle("Deforestation Detection — Sample Predictions",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Prediction grid saved to: {save_path}")
    else:
        plt.show()
    plt.close()


def create_heatmap_overlay(image, mask, alpha=0.4):
    """
    Overlay a deforestation heatmap on a satellite image.

    Args:
        image: numpy array [H, W, 3] RGB image
        mask: numpy array [H, W] probability or binary mask
        alpha: transparency of the overlay

    Returns:
        numpy array [H, W, 3] blended image
    """
    # Normalize mask to 0-1
    if mask.max() > 1:
        mask = mask / 255.0

    # Create colored heatmap
    heatmap = plt.cm.Reds(mask)[:, :, :3]  # Remove alpha channel
    heatmap = (heatmap * 255).astype(np.uint8)

    # Blend
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)

    return overlay


def plot_area_estimation(results_json_path=None, save_path=None):
    """
    Create a bar chart showing estimated forest loss areas.
    """
    if results_json_path and os.path.exists(results_json_path):
        with open(results_json_path) as f:
            results = json.load(f)
    else:
        # Demo data
        results = {
            "test_iou": 0.0,
            "avg_area_hectares": 0.0,
        }

    fig, ax = plt.subplots(figsize=(8, 6))

    metrics = ["IoU", "F1-Score", "Precision", "Recall"]
    values = [
        results.get("test_iou", 0),
        results.get("test_f1", 0),
        results.get("test_precision", 0),
        results.get("test_recall", 0),
    ]

    colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12"]
    bars = ax.bar(metrics, values, color=colors, edgecolor="white", linewidth=1.5)

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", fontsize=12, fontweight="bold")

    ax.set_ylim(0, 1.1)
    ax.set_title("Model Performance Metrics", fontsize=14, fontweight="bold")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Metrics chart saved to: {save_path}")
    else:
        plt.show()
    plt.close()


if __name__ == "__main__":
    os.makedirs(PREDICTION_DIR, exist_ok=True)

    plot_training_curves(
        save_path=os.path.join(PREDICTION_DIR, "training_curves.png")
    )
    plot_area_estimation(
        save_path=os.path.join(PREDICTION_DIR, "metrics_chart.png")
    )
    print("Visualization templates created!")
