"""
Bi-temporal pair generator and pseudo-mask creator.

Loads the Planet Amazon dataset directly from the local Hugging Face cache,
filters pristine forest (T1) and deforested/encroached (T2) chips,
and creates paired samples with pixel-level pseudo ground-truth change masks.
"""
import os
import random
import csv
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from datasets import load_dataset

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    T1_DIR, T2_DIR, MASKS_DIR, SPLITS_DIR,
    DEFORESTATION_TAGS, FOREST_TAGS, EXCLUDE_TAGS,
    MASK_MORPH_KERNEL, TRAIN_RATIO, VAL_RATIO, IMAGE_SIZE,
)


def compute_pseudo_mask(t1_rgb, t2_rgb):
    """
    Generate a pseudo ground-truth change mask from two RGB images.

    Method:
      1. Normalize RGB to float32 [0, 1]
      2. Greenness Index: GI = (2*G - R - B) / (R + G + B + 1e-6)
      3. Vegetation Loss = max(0, GI_T1 - GI_T2)
      4. Otsu adaptive thresholding + Morphological filtering
    """
    t1_f = t1_rgb.astype(np.float32) / 255.0
    t2_f = t2_rgb.astype(np.float32) / 255.0

    def greenness_index(img):
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        gi = (2.0 * g - r - b) / (r + g + b + 1e-6)
        return gi

    gi_t1 = greenness_index(t1_f)
    gi_t2 = greenness_index(t2_f)

    # Vegetation loss: where T1 was lush canopy but T2 is cleared
    veg_loss = np.clip(gi_t1 - gi_t2, 0, 1)

    # Scale to 0-255 for Otsu thresholding
    veg_loss_uint8 = (veg_loss * 255).astype(np.uint8)

    # Otsu thresholding
    _, binary_mask = cv2.threshold(
        veg_loss_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Morphological cleanup
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (MASK_MORPH_KERNEL, MASK_MORPH_KERNEL)
    )
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    return binary_mask


def generate_dataset_pairs(max_pairs=1200, seed=42):
    """
    Generate bi-temporal pairs and pseudo-masks directly from timm/amazon-from-space.
    """
    random.seed(seed)
    np.random.seed(seed)

    print("Loading Planet Amazon dataset from cache...")
    ds = load_dataset("timm/amazon-from-space", split="train")
    print(f"Loaded {len(ds)} total satellite chips.")

    deforest_set = set(DEFORESTATION_TAGS)
    exclude_set = set(EXCLUDE_TAGS)

    forest_indices = []
    deforested_indices = []

    print("Filtering pristine forest and deforested chips...")
    for idx, sample in enumerate(ds):
        tags = set(sample["label_names"])
        if "primary" in tags and "clear" in tags and not (tags & deforest_set) and not (tags & exclude_set):
            forest_indices.append(idx)
        elif (tags & deforest_set) and "clear" in tags and not (tags & exclude_set):
            deforested_indices.append(idx)

    print(f"  Pristine Forest (T1 pool):    {len(forest_indices)} images")
    print(f"  Deforested / Altered (T2 pool): {len(deforested_indices)} images")

    # Ensure output directories exist
    for d in [T1_DIR, T2_DIR, MASKS_DIR, SPLITS_DIR]:
        os.makedirs(d, exist_ok=True)

    random.shuffle(forest_indices)
    random.shuffle(deforested_indices)

    pairs_metadata = []
    valid_count = 0
    target_pairs = min(max_pairs, len(forest_indices), len(deforested_indices))

    print(f"\nSynthesizing {target_pairs} bi-temporal change detection pairs...")
    pbar = tqdm(total=target_pairs, desc="Generating pairs")

    f_idx = 0
    d_idx = 0

    while valid_count < target_pairs and f_idx < len(forest_indices) and d_idx < len(deforested_indices):
        s_forest = ds[forest_indices[f_idx]]
        s_deforest = ds[deforested_indices[d_idx]]
        f_idx += 1
        d_idx += 1

        img_t1 = np.array(s_forest["image"].convert("RGB"))
        img_t2 = np.array(s_deforest["image"].convert("RGB"))

        if img_t1.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            img_t1 = cv2.resize(img_t1, (IMAGE_SIZE, IMAGE_SIZE))
        if img_t2.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            img_t2 = cv2.resize(img_t2, (IMAGE_SIZE, IMAGE_SIZE))

        # Compute change mask
        mask = compute_pseudo_mask(img_t1, img_t2)

        # Filter out trivial cases (less than 5% or more than 80% change)
        change_ratio = np.sum(mask > 0) / mask.size
        if change_ratio < 0.05 or change_ratio > 0.80:
            continue

        pair_id = f"pair_{valid_count:05d}"

        # Save files
        t1_path = os.path.join(T1_DIR, f"{pair_id}.jpg")
        t2_path = os.path.join(T2_DIR, f"{pair_id}.jpg")
        mask_path = os.path.join(MASKS_DIR, f"{pair_id}.png")

        # Convert RGB to BGR for cv2 saving
        cv2.imwrite(t1_path, cv2.cvtColor(img_t1, cv2.COLOR_RGB2BGR))
        cv2.imwrite(t2_path, cv2.cvtColor(img_t2, cv2.COLOR_RGB2BGR))
        cv2.imwrite(mask_path, mask)

        # Metadata
        deforest_tags = [t for t in s_deforest["label_names"] if t in DEFORESTATION_TAGS]
        pairs_metadata.append({
            "pair_id": pair_id,
            "t1_source": s_forest.get("image_id", f"idx_{forest_indices[f_idx-1]}"),
            "t2_source": s_deforest.get("image_id", f"idx_{deforested_indices[d_idx-1]}"),
            "change_ratio": round(change_ratio, 4),
            "deforestation_type": "|".join(deforest_tags),
        })

        valid_count += 1
        pbar.update(1)

    pbar.close()
    print(f"\nSuccessfully generated {valid_count} paired samples.")

    # Create train / val / test splits
    print("Creating stratified data splits...")
    random.shuffle(pairs_metadata)
    n = len(pairs_metadata)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_data = pairs_metadata[:n_train]
    val_data = pairs_metadata[n_train:n_train + n_val]
    test_data = pairs_metadata[n_train + n_val:]

    splits = [("train", train_data), ("val", val_data), ("test", test_data)]
    for split_name, split_list in splits:
        csv_file = os.path.join(SPLITS_DIR, f"{split_name}.csv")
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["pair_id", "t1_source", "t2_source", "change_ratio", "deforestation_type"])
            writer.writeheader()
            writer.writerows(split_list)
        print(f"  {split_name.capitalize()} split: {len(split_list)} samples -> {csv_file}")

    return valid_count


if __name__ == "__main__":
    generate_dataset_pairs(max_pairs=1200)
