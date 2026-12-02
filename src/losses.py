"""
Loss functions for change detection training.

Combines Binary Cross-Entropy and Dice Loss to handle the severe
class imbalance typical in deforestation detection (most pixels
are unchanged forest).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.

    Dice = 2 * |A ∩ B| / (|A| + |B|)
    Loss = 1 - Dice

    Handles class imbalance by focusing on overlap rather than
    per-pixel accuracy.
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):
        """
        Args:
            predictions: [B, 1, H, W] sigmoid probabilities
            targets: [B, 1, H, W] binary ground truth
        """
        predictions = predictions.view(-1)
        targets = targets.view(-1)

        intersection = (predictions * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            predictions.sum() + targets.sum() + self.smooth
        )
        return 1.0 - dice


class FocalLoss(nn.Module):
    """
    Focal Loss for handling extreme class imbalance.

    Focuses training on hard-to-classify pixels by down-weighting
    easy (well-classified) examples.

    FL(p) = -α(1-p)^γ * log(p)
    """

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, predictions, targets):
        """
        Args:
            predictions: [B, 1, H, W] sigmoid probabilities
            targets: [B, 1, H, W] binary ground truth
        """
        bce = F.binary_cross_entropy(predictions, targets, reduction="none")
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


class CombinedLoss(nn.Module):
    """
    Combined BCE + Dice Loss.

    This combination works well for segmentation tasks:
    - BCE provides stable pixel-wise gradients
    - Dice Loss directly optimizes the IoU-like metric
    """

    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, predictions, targets):
        """
        Args:
            predictions: [B, 1, H, W] sigmoid probabilities
            targets: [B, 1, H, W] binary ground truth

        Returns:
            Combined loss scalar
        """
        bce_loss = self.bce(predictions, targets)
        dice_loss = self.dice(predictions, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class BCEDiceFocalLoss(nn.Module):
    """
    Triple combined loss: BCE + Dice + Focal.
    For when class imbalance is extremely severe.
    """

    def __init__(self, bce_weight=0.3, dice_weight=0.4, focal_weight=0.3):
        super().__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
        self.focal = FocalLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, predictions, targets):
        bce_loss = self.bce(predictions, targets)
        dice_loss = self.dice(predictions, targets)
        focal_loss = self.focal(predictions, targets)
        return (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
            + self.focal_weight * focal_loss
        )
