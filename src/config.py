"""
Configuration file for the Deforestation Monitoring project.
All hyperparameters, paths, and settings in one place.
"""
import os
import torch

# ============================================================
# Paths
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PAIRS_DIR = os.path.join(DATA_DIR, "pairs")
T1_DIR = os.path.join(PAIRS_DIR, "t1")
T2_DIR = os.path.join(PAIRS_DIR, "t2")
MASKS_DIR = os.path.join(PAIRS_DIR, "masks")
SPLITS_DIR = os.path.join(DATA_DIR, "splits")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
PREDICTION_DIR = os.path.join(OUTPUT_DIR, "predictions")

# Raw dataset paths (after Kaggle download)
RAW_IMAGES_DIR = os.path.join(RAW_DIR, "train-jpg")
RAW_LABELS_CSV = os.path.join(RAW_DIR, "train_v2.csv")

# ============================================================
# Dataset
# ============================================================
IMAGE_SIZE = 256                # Planet chips are 256x256
NUM_CHANNELS = 3                # RGB
NUM_CLASSES = 1                 # Binary: change / no-change

# Labels that indicate deforestation / human activity
DEFORESTATION_TAGS = [
    "agriculture", "slash_burn", "selective_logging",
    "road", "habitation", "conventional_mine",
    "artisanal_mine", "bare_ground"
]

# Labels that indicate pristine forest
FOREST_TAGS = ["primary"]

# Tags to exclude (atmospheric conditions that make masks unreliable)
EXCLUDE_TAGS = ["cloudy", "partly_cloudy", "haze"]

# Train / Val / Test split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ============================================================
# Model
# ============================================================
MODEL_NAME = "SiameseUNet"
ENCODER_CHANNELS = [64, 128, 256, 512]
BRIDGE_CHANNELS = 1024

# ============================================================
# Training
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 8                  # Tuned for RTX 3050 (4GB VRAM)
NUM_WORKERS = 0                 # 0 avoids Windows multiprocessing overhead
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
SCHEDULER = "cosine"            # "cosine" or "plateau"
EARLY_STOPPING_PATIENCE = 10

# Loss weights
BCE_WEIGHT = 0.5
DICE_WEIGHT = 0.5

# ============================================================
# Data Augmentation
# ============================================================
AUGMENTATION_PROB = 0.5         # Probability of applying each augmentation

# ============================================================
# Pseudo-mask generation
# ============================================================
GREENNESS_THRESHOLD = 0.15      # Threshold for green-channel differencing
MASK_MORPH_KERNEL = 5           # Morphological kernel size for mask cleanup

# ============================================================
# Spatial resolution (for area estimation)
# ============================================================
# Planet imagery: ~3.7m/pixel, but chips are resampled
# We'll use an approximate value for demonstration
METERS_PER_PIXEL = 3.7
HECTARES_PER_SQ_METER = 1e-4

# ============================================================
# Web App
# ============================================================
WEBAPP_HOST = "0.0.0.0"
WEBAPP_PORT = 5000
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")
