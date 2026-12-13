
from pathlib import Path

# Root directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset directories
RAW_DATASET = BASE_DIR / "dataset" / "raw"
PROCESSED_DATASET = BASE_DIR / "dataset" / "processed"

# Data directories
DATA_DIR = BASE_DIR / "data"
LANDMARK_DIR = DATA_DIR / "landmarks"
FEATURE_DIR = DATA_DIR / "features"
SPLIT_DIR = DATA_DIR / "splits"

# Model directories
MODEL_DIR = BASE_DIR / "models"

POSE_MODEL = (
    MODEL_DIR
    / "pretrained"
    / "pose_landmarker_full.task"
)

TRAINED_MODEL_DIR = MODEL_DIR / "trained"

# Results
RESULTS_DIR = BASE_DIR / "results"

# Database
DATABASE_PATH = (
    BASE_DIR / "database" / "yoga_sessions.db"
)

# Reproducibility
RANDOM_STATE = 42

# Dataset splitting targets
TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

# Supported image formats
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp"
}

# Target yoga asanas
ASANAS = [
    "Anantasana",
    "Ardhakati Chakrasana",
    "Bhujangasana",
    "Kati Chakrasana",
    "Marjariasana",
    "Parvatasana",
    "Sarvangasana",
    "Tadasana",
    "Vajrasana",
    "Viparita Karani"
]

# Correctness labels
POSTURE_LABELS = ["Right", "Wrong"]
