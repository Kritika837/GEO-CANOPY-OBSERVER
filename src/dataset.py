"""
PyTorch Dataset for bi-temporal satellite image pairs.

Loads T1 (before), T2 (after), and change mask triplets
with joint spatial augmentations.
"""
import os
import csv

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import T1_DIR, T2_DIR, MASKS_DIR, SPLITS_DIR, IMAGE_SIZE


class DeforestationDataset(Dataset):
    """
    Dataset for bi-temporal change detection.

    Each sample returns:
        t1: Tensor [3, H, W] — before image (forest)
        t2: Tensor [3, H, W] — after image (deforested)
        mask: Tensor [1, H, W] — binary change mask
        pair_id: str — identifier for the pair
    """

    def __init__(self, split="train", t1_dir=None, t2_dir=None,
                 masks_dir=None, splits_dir=None, image_size=256,
                 augment=True):
        """
        Args:
            split: "train", "val", or "test"
            t1_dir: Directory containing T1 images
            t2_dir: Directory containing T2 images
            masks_dir: Directory containing change masks
            splits_dir: Directory containing split CSV files
            image_size: Target image size
            augment: Whether to apply data augmentation
        """
        self.t1_dir = t1_dir or T1_DIR
        self.t2_dir = t2_dir or T2_DIR
        self.masks_dir = masks_dir or MASKS_DIR
        self.image_size = image_size or IMAGE_SIZE
        self.augment = augment and (split == "train")

        # Load split file
        splits_dir = splits_dir or SPLITS_DIR
        split_file = os.path.join(splits_dir, f"{split}.csv")

        self.pair_ids = []
        if os.path.exists(split_file):
            with open(split_file, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.pair_ids.append(row["pair_id"])
        else:
            # Fallback: load all files from t1_dir
            if os.path.exists(self.t1_dir):
                self.pair_ids = [
                    os.path.splitext(f)[0]
                    for f in sorted(os.listdir(self.t1_dir))
                    if f.endswith((".jpg", ".png"))
                ]

        # Define augmentation pipeline
        self.transform = self._get_transforms()

    def _get_transforms(self):
        """Get augmentation transforms (applied jointly to T1, T2, and mask)."""
        if self.augment:
            return A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    scale=(0.9, 1.1), translate_percent=(-0.05, 0.05),
                    rotate=(-15, 15), p=0.3,
                    border_mode=cv2.BORDER_REFLECT
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.15, contrast_limit=0.15, p=0.3
                ),
                A.GaussNoise(p=0.2),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
                ToTensorV2(),
            ],
            additional_targets={"image2": "image"}  # Apply same spatial transforms to T2
            )
        else:
            return A.Compose([
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
                ToTensorV2(),
            ],
            additional_targets={"image2": "image"}
            )

    def __len__(self):
        return len(self.pair_ids)

    def __getitem__(self, idx):
        pair_id = self.pair_ids[idx]

        # Load images (try .jpg then .png)
        t1_path = os.path.join(self.t1_dir, f"{pair_id}.jpg")
        t2_path = os.path.join(self.t2_dir, f"{pair_id}.jpg")
        mask_path = os.path.join(self.masks_dir, f"{pair_id}.png")

        t1 = cv2.imread(t1_path)
        t2 = cv2.imread(t2_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if t1 is None or t2 is None or mask is None:
            # Return a black placeholder if file is missing
            t1 = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
            t2 = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
            mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)

        # Ensure correct size
        t1 = cv2.resize(t1, (self.image_size, self.image_size))
        t2 = cv2.resize(t2, (self.image_size, self.image_size))
        mask = cv2.resize(mask, (self.image_size, self.image_size))

        # Convert BGR to RGB
        t1 = cv2.cvtColor(t1, cv2.COLOR_BGR2RGB)
        t2 = cv2.cvtColor(t2, cv2.COLOR_BGR2RGB)

        # Normalize mask to [0, 1]
        mask = (mask > 127).astype(np.float32)

        # Apply joint transforms
        augmented = self.transform(image=t1, image2=t2, mask=mask)
        t1_tensor = augmented["image"]          # [3, H, W]
        t2_tensor = augmented["image2"]         # [3, H, W]
        mask_tensor = augmented["mask"]         # [H, W]

        # Add channel dimension to mask: [H, W] → [1, H, W]
        mask_tensor = mask_tensor.unsqueeze(0).float()

        return t1_tensor, t2_tensor, mask_tensor, pair_id


def get_dataloaders(batch_size=8, num_workers=4, **kwargs):
    """Create train, validation, and test dataloaders."""
    from torch.utils.data import DataLoader

    train_dataset = DeforestationDataset(split="train", augment=True, **kwargs)
    val_dataset = DeforestationDataset(split="val", augment=False, **kwargs)
    test_dataset = DeforestationDataset(split="test", augment=False, **kwargs)

    use_pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=use_pin, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=use_pin,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=use_pin,
    )

    print(f"Dataset sizes — Train: {len(train_dataset)}, "
          f"Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Quick dataset test
    dataset = DeforestationDataset(split="train", augment=True)
    print(f"Dataset size: {len(dataset)}")

    if len(dataset) > 0:
        t1, t2, mask, pair_id = dataset[0]
        print(f"T1 shape: {t1.shape}, dtype: {t1.dtype}")
        print(f"T2 shape: {t2.shape}, dtype: {t2.dtype}")
        print(f"Mask shape: {mask.shape}, dtype: {mask.dtype}")
        print(f"Mask range: [{mask.min():.1f}, {mask.max():.1f}]")
        print(f"Pair ID: {pair_id}")
