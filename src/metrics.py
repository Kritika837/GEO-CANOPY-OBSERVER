"""
Evaluation metrics for deforestation change detection.

Computes pixel-level IoU, F1-score, precision, recall,
and forest loss area estimation.
"""
import numpy as np
import torch


def pixel_iou(predictions, targets, threshold=0.5):
    """
    Compute Intersection over Union (IoU) for binary segmentation.

    IoU = TP / (TP + FP + FN)

    Args:
        predictions: Tensor [B, 1, H, W] — sigmoid probabilities
        targets: Tensor [B, 1, H, W] — binary ground truth
        threshold: Float — probability threshold for binarization

    Returns:
        Float — IoU score
    """
    preds = (predictions > threshold).float()
    targets = targets.float()

    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum() - intersection

    if union == 0:
        return 1.0  # Both empty → perfect match

    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.item()


def mean_iou(predictions, targets, threshold=0.5):
    """
    Compute Mean IoU across both classes (change and no-change).

    Args:
        predictions: Tensor [B, 1, H, W]
        targets: Tensor [B, 1, H, W]
        threshold: Float

    Returns:
        Float — mean IoU
    """
    # IoU for the change class
    iou_change = pixel_iou(predictions, targets, threshold)

    # IoU for the no-change class (invert both)
    iou_no_change = pixel_iou(1 - predictions, 1 - targets, threshold=1 - threshold)

    return (iou_change + iou_no_change) / 2.0


def precision_recall_f1(predictions, targets, threshold=0.5):
    """
    Compute precision, recall, and F1-score.

    Args:
        predictions: Tensor [B, 1, H, W]
        targets: Tensor [B, 1, H, W]
        threshold: Float

    Returns:
        Tuple of (precision, recall, f1)
    """
    preds = (predictions > threshold).float().view(-1)
    targets = targets.float().view(-1)

    tp = (preds * targets).sum()
    fp = (preds * (1 - targets)).sum()
    fn = ((1 - preds) * targets).sum()

    precision = (tp + 1e-6) / (tp + fp + 1e-6)
    recall = (tp + 1e-6) / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)

    return precision.item(), recall.item(), f1.item()


def estimate_forest_loss_area(predictions, threshold=0.5,
                               meters_per_pixel=3.7):
    """
    Estimate the area of forest loss from the predicted change mask.

    Args:
        predictions: Tensor [B, 1, H, W] — sigmoid probabilities
        threshold: Float — probability threshold
        meters_per_pixel: Float — spatial resolution in meters

    Returns:
        Dict with area statistics:
          - total_changed_pixels: int
          - total_pixels: int
          - change_percentage: float
          - area_sq_meters: float
          - area_hectares: float
          - area_sq_km: float
    """
    preds = (predictions > threshold).float()

    total_changed = preds.sum().item()
    total_pixels = preds.numel()
    change_pct = (total_changed / total_pixels) * 100

    pixel_area = meters_per_pixel ** 2  # sq meters per pixel
    area_sq_m = total_changed * pixel_area
    area_ha = area_sq_m * 1e-4
    area_sq_km = area_sq_m * 1e-6

    return {
        "total_changed_pixels": int(total_changed),
        "total_pixels": total_pixels,
        "change_percentage": round(change_pct, 2),
        "area_sq_meters": round(area_sq_m, 2),
        "area_hectares": round(area_ha, 4),
        "area_sq_km": round(area_sq_km, 6),
    }


class MetricTracker:
    """
    Tracks metrics across batches during training/validation.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.losses = []
        self.ious = []
        self.f1s = []
        self.precisions = []
        self.recalls = []

    def update(self, loss, predictions, targets, threshold=0.5):
        """Update metrics with a new batch."""
        self.losses.append(loss)
        self.ious.append(pixel_iou(predictions, targets, threshold))
        p, r, f1 = precision_recall_f1(predictions, targets, threshold)
        self.precisions.append(p)
        self.recalls.append(r)
        self.f1s.append(f1)

    def get_averages(self):
        """Return average metrics."""
        return {
            "loss": np.mean(self.losses) if self.losses else 0,
            "iou": np.mean(self.ious) if self.ious else 0,
            "f1": np.mean(self.f1s) if self.f1s else 0,
            "precision": np.mean(self.precisions) if self.precisions else 0,
            "recall": np.mean(self.recalls) if self.recalls else 0,
        }
