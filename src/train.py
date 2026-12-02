"""
Training script for the Siamese U-Net deforestation detector.

Features:
  - Mixed precision training (AMP) for RTX 3050 efficiency
  - Learning rate scheduling (Cosine Annealing or ReduceLROnPlateau)
  - Early stopping on validation IoU
  - TensorBoard logging
  - Checkpoint saving (best + periodic)
"""
import os
import sys
import time
import argparse
from datetime import datetime

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DEVICE, BATCH_SIZE, NUM_WORKERS, NUM_EPOCHS,
    LEARNING_RATE, WEIGHT_DECAY, EARLY_STOPPING_PATIENCE,
    BCE_WEIGHT, DICE_WEIGHT, CHECKPOINT_DIR, LOG_DIR,
    BEST_MODEL_PATH, SCHEDULER,
)
from model import SiameseUNet, count_parameters
from dataset import get_dataloaders
from losses import CombinedLoss
from metrics import MetricTracker, pixel_iou, precision_recall_f1


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    """Train for one epoch with mixed precision."""
    model.train()
    tracker = MetricTracker()

    pbar = tqdm(loader, desc="  Train", leave=False)
    for t1, t2, masks, _ in pbar:
        t1 = t1.to(device, non_blocking=True)
        t2 = t2.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad()

        # Mixed precision forward
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            predictions = model(t1, t2)
            loss = criterion(predictions, masks)

        # Backward
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Track metrics
        with torch.no_grad():
            tracker.update(loss.item(), predictions, masks)

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return tracker.get_averages()


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Validate the model."""
    model.eval()
    tracker = MetricTracker()

    for t1, t2, masks, _ in tqdm(loader, desc="  Val  ", leave=False):
        t1 = t1.to(device, non_blocking=True)
        t2 = t2.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            predictions = model(t1, t2)
            loss = criterion(predictions, masks)

        tracker.update(loss.item(), predictions, masks)

    return tracker.get_averages()


def train(args=None):
    """Main training function."""
    # Parse arguments
    if args is None:
        parser = argparse.ArgumentParser(description="Train Siamese U-Net")
        parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
        parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
        parser.add_argument("--lr", type=float, default=LEARNING_RATE)
        parser.add_argument("--resume", type=str, default=None,
                           help="Path to checkpoint to resume from")
        args = parser.parse_args()

    # Setup
    device = DEVICE
    print(f"\n{'='*60}")
    print(f"  Deforestation Detection — Siamese U-Net Training")
    print(f"{'='*60}")
    print(f"  Device:       {device}")
    print(f"  Epochs:       {args.epochs}")
    print(f"  Batch size:   {args.batch_size}")
    print(f"  Learning rate:{args.lr}")
    print(f"  Scheduler:    {SCHEDULER}")
    print(f"{'='*60}\n")

    # Data
    print("Loading data...")
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=NUM_WORKERS,
    )

    if len(train_loader) == 0:
        print("[ERROR] No training data found! Run pair_generator.py first.")
        return

    # Model
    model = SiameseUNet(in_channels=3, out_channels=1).to(device)
    total_params, trainable_params = count_parameters(model)
    print(f"Model parameters: {trainable_params:,} trainable / {total_params:,} total\n")

    # Loss, optimizer, scheduler
    criterion = CombinedLoss(bce_weight=BCE_WEIGHT, dice_weight=DICE_WEIGHT)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY
    )

    if SCHEDULER == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", patience=5, factor=0.5, verbose=True
        )

    # Mixed precision
    scaler = GradScaler(enabled=(device.type == "cuda"))

    # Resume if requested
    start_epoch = 0
    best_iou = 0
    if args.resume and os.path.exists(args.resume):
        print(f"Resuming from: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_iou = checkpoint.get("best_iou", 0)

    # TensorBoard
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(os.path.join(LOG_DIR, run_name))

    # Early stopping
    patience_counter = 0

    # ============ Training Loop ============
    print("Starting training...\n")
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch [{epoch+1}/{args.epochs}]  (lr={current_lr:.2e})")

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device
        )

        # Validate
        val_metrics = validate(model, val_loader, criterion, device)

        # Scheduler step
        if SCHEDULER == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_metrics["iou"])

        # Logging
        elapsed = time.time() - epoch_start
        print(f"  Train — Loss: {train_metrics['loss']:.4f}  "
              f"IoU: {train_metrics['iou']:.4f}  F1: {train_metrics['f1']:.4f}")
        print(f"  Val   — Loss: {val_metrics['loss']:.4f}  "
              f"IoU: {val_metrics['iou']:.4f}  F1: {val_metrics['f1']:.4f}  "
              f"({elapsed:.1f}s)")

        # TensorBoard
        writer.add_scalars("Loss", {
            "train": train_metrics["loss"],
            "val": val_metrics["loss"],
        }, epoch)
        writer.add_scalars("IoU", {
            "train": train_metrics["iou"],
            "val": val_metrics["iou"],
        }, epoch)
        writer.add_scalars("F1", {
            "train": train_metrics["f1"],
            "val": val_metrics["f1"],
        }, epoch)
        writer.add_scalar("LearningRate", current_lr, epoch)

        # Save best model
        if val_metrics["iou"] > best_iou:
            best_iou = val_metrics["iou"]
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_iou": best_iou,
                "val_metrics": val_metrics,
            }, BEST_MODEL_PATH)
            print(f"  ★ New best model! IoU: {best_iou:.4f} → saved to {BEST_MODEL_PATH}")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"\n  ⛔ Early stopping triggered (patience={EARLY_STOPPING_PATIENCE})")
                break

        # Periodic checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(
                CHECKPOINT_DIR, f"checkpoint_epoch_{epoch+1}.pth"
            )
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_iou": best_iou,
            }, checkpoint_path)

        print()

    writer.close()
    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Best Validation IoU: {best_iou:.4f}")
    print(f"  Best model saved to: {BEST_MODEL_PATH}")
    print(f"  TensorBoard logs:    {LOG_DIR}/{run_name}")
    print(f"{'='*60}")


if __name__ == "__main__":
    train()
