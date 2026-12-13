
from pathlib import Path

# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset"

RAW_DATASET_DIR = DATASET_DIR / "raw"

IMAGE_DIR = RAW_DATASET_DIR / "Images"

PROCESSED_DATASET_DIR = DATASET_DIR / "processed"

DATA_DIR = PROJECT_ROOT / "data"

MODEL_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = PROJECT_ROOT / "results"

REPORTS_DIR = RESULTS_DIR / "reports"

FIGURES_DIR = RESULTS_DIR / "figures"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


# ==================================================
# DATASET CONFIGURATION
# ==================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png"
}

ASANA_CLASSES = [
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

CORRECTNESS_CLASSES = [
    "Right",
    "Wrong"
]


# ==================================================
# REFERENCE DATASET COUNTS
# ==================================================

EXPECTED_COUNTS = {
    "Anantasana": {
        "Right": 640,
        "Wrong": 535
    },

    "Ardhakati Chakrasana": {
        "Right": 507,
        "Wrong": 420
    },

    "Bhujangasana": {
        "Right": 684,
        "Wrong": 479
    },

    "Kati Chakrasana": {
        "Right": 320,
        "Wrong": 225
    },

    "Marjariasana": {
        "Right": 845,
        "Wrong": 748
    },

    "Parvatasana": {
        "Right": 1375,
        "Wrong": 1402
    },

    "Sarvangasana": {
        "Right": 347,
        "Wrong": 359
    },

    "Tadasana": {
        "Right": 854,
        "Wrong": 718
    },

    "Vajrasana": {
        "Right": 65,
        "Wrong": 86
    },

    "Viparita Karani": {
        "Right": 376,
        "Wrong": 359
    }
}

EXPECTED_TOTAL_IMAGES = 11344

RANDOM_STATE = 42


# ==================================================
# OUTPUT FILES
# ==================================================

MANIFEST_PATH = DATA_DIR / "dataset_manifest.csv"

COUNT_COMPARISON_PATH = (
    REPORTS_DIR / "dataset_count_comparison.csv"
)

ISSUES_PATH = REPORTS_DIR / "dataset_issues.csv"

AUDIT_SUMMARY_PATH = REPORTS_DIR / "audit_summary.json"


# ==================================================
# CREATE REQUIRED DIRECTORIES
# ==================================================

def create_directories():

    directories = [
        DATA_DIR,
        MODEL_DIR,
        RESULTS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        PROCESSED_DATASET_DIR,
        NOTEBOOKS_DIR
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )



# ==================================================
# PHASE 3: EXPLORATORY DATA ANALYSIS
# ==================================================

EDA_FIGURES_DIR = FIGURES_DIR / "eda"

EDA_SUMMARY_PATH = (
    REPORTS_DIR / "eda_summary.json"
)

CLASS_IMBALANCE_PATH = (
    REPORTS_DIR / "class_imbalance_report.csv"
)

STEP_DISTRIBUTION_PATH = (
    REPORTS_DIR / "step_distribution.csv"
)

IMAGE_RESOLUTION_PATH = (
    REPORTS_DIR / "image_resolution_report.csv"
)

IMAGE_QUALITY_PATH = (
    DATA_DIR / "image_quality_features.csv"
)

IMAGE_QUALITY_SUMMARY_PATH = (
    REPORTS_DIR / "image_quality_summary.csv"
)

PERCEPTUAL_HASH_GROUPS_PATH = (
    REPORTS_DIR / "perceptual_hash_groups.csv"
)

# Standardized image size for quality analysis

QUALITY_ANALYSIS_SIZE = 256

# Exploratory quality thresholds
# These are heuristic values, not validated cutoffs.

DARK_IMAGE_THRESHOLD = 50

BRIGHT_IMAGE_THRESHOLD = 205

LOW_CONTRAST_THRESHOLD = 30

BLUR_THRESHOLD = 100

PHASH_SIZE = 8

EDA_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# PHASE 4: DATASET CLEANING AND PREPROCESSING
# ==================================================

CLEANED_DATA_DIR = DATA_DIR / "cleaned"

CLEANING_FIGURES_DIR = FIGURES_DIR / "cleaning"

ASANA_MANIFEST_PATH = (
    CLEANED_DATA_DIR / "asana_manifest.csv"
)

CORRECTNESS_MANIFEST_PATH = (
    CLEANED_DATA_DIR / "correctness_manifest.csv"
)

CONDITIONED_CORRECTNESS_MANIFEST_PATH = (
    CLEANED_DATA_DIR / "conditioned_correctness_manifest.csv"
)

STEP_MANIFEST_PATH = (
    CLEANED_DATA_DIR / "step_manifest.csv"
)

CLEANING_SUMMARY_PATH = (
    REPORTS_DIR / "cleaning_summary.json"
)

CLEANING_DECISIONS_PATH = (
    REPORTS_DIR / "cleaning_decisions.csv"
)

CLEANED_CLASS_DISTRIBUTION_PATH = (
    REPORTS_DIR / "cleaned_class_distribution.csv"
)

NEAR_DUPLICATE_PAIRS_PATH = (
    REPORTS_DIR / "near_duplicate_pairs.csv"
)

SIMILARITY_GROUPS_PATH = (
    REPORTS_DIR / "similarity_groups.csv"
)

NEAR_DUPLICATE_SUMMARY_PATH = (
    REPORTS_DIR / "near_duplicate_summary.json"
)

# Initial exploratory threshold for 64-bit pHash
PHASH_DISTANCE_THRESHOLD = 4

RANDOM_STATE = 42

CLEANED_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CLEANING_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# PHASE 5: GROUP-AWARE DATASET SPLITTING
# ============================================================

SPLITS_DIR = DATA_DIR / "splits"

SPLITTING_FIGURES_DIR = FIGURES_DIR / "splitting"

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

SPLIT_NAMES = ["train", "validation", "test"]

SPLIT_RATIOS = {
    "train": TRAIN_RATIO,
    "validation": VALIDATION_RATIO,
    "test": TEST_RATIO
}

SPLIT_RANDOM_STATE = 42
SPLIT_SEARCH_ATTEMPTS = 10

SIMILARITY_GROUPS_PATH = (
    REPORTS_DIR / "similarity_groups.csv"
)

MASTER_SPLIT_PATH = (
    SPLITS_DIR / "master_split_assignment.csv"
)

SPLIT_SUMMARY_PATH = (
    REPORTS_DIR / "split_summary.json"
)

SPLIT_CLASS_DISTRIBUTION_PATH = (
    REPORTS_DIR / "split_class_distribution.csv"
)

SPLIT_GROUP_DISTRIBUTION_PATH = (
    REPORTS_DIR / "split_group_distribution.csv"
)

SPLIT_VALIDATION_SUMMARY_PATH = (
    REPORTS_DIR / "split_validation_summary.json"
)

SPLIT_MANIFESTS = {
    "asana":
        CLEANED_DATA_DIR / "asana_manifest.csv",

    "correctness":
        CLEANED_DATA_DIR / "correctness_manifest.csv",

    "conditioned_correctness":
        CLEANED_DATA_DIR /
        "conditioned_correctness_manifest.csv",

    "supervised_correctness":
        CLEANED_DATA_DIR /
        "supervised_correctness_manifest.csv",

    "reference":
        CLEANED_DATA_DIR /
        "reference_posture_manifest.csv",

    "step":
        CLEANED_DATA_DIR / "step_manifest.csv"
}

SPLITS_DIR.mkdir(parents=True, exist_ok=True)

SPLITTING_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for dataset_name in SPLIT_MANIFESTS:
    (SPLITS_DIR / dataset_name).mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# PHASE 6: MEDIAPIPE POSE LANDMARK EXTRACTION
# ============================================================

MEDIAPIPE_MODEL_DIR = MODEL_DIR / "mediapipe"

POSE_MODEL_PATH = (
    MEDIAPIPE_MODEL_DIR / "pose_landmarker_full.task"
)

LANDMARKS_DIR = DATA_DIR / "landmarks"

POSE_FIGURES_DIR = FIGURES_DIR / "pose_estimation"

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/"
    "float16/1/pose_landmarker_full.task"
)

NUM_POSE_LANDMARKS = 33

NUM_POSES = 1

MIN_POSE_DETECTION_CONFIDENCE = 0.5

MIN_POSE_PRESENCE_CONFIDENCE = 0.5

LANDMARK_VISIBILITY_THRESHOLD = 0.5

LANDMARK_PRESENCE_THRESHOLD = 0.5

CHECKPOINT_INTERVAL = 100

POSE_LANDMARKS_PATH = (
    LANDMARKS_DIR / "pose_landmarks.csv"
)

POSE_WORLD_LANDMARKS_PATH = (
    LANDMARKS_DIR / "pose_world_landmarks.csv"
)

POSE_FAILURES_PATH = (
    LANDMARKS_DIR / "pose_detection_failures.csv"
)

POSE_CHECKPOINT_PATH = (
    LANDMARKS_DIR / "pose_extraction_checkpoint.jsonl"
)

POSE_CHECKPOINT_METADATA_PATH = (
    LANDMARKS_DIR / "checkpoint_metadata.json"
)

POSE_EXTRACTION_SUMMARY_PATH = (
    REPORTS_DIR / "pose_extraction_summary.json"
)

POSE_DETECTION_BY_CLASS_PATH = (
    REPORTS_DIR / "pose_detection_by_class.csv"
)

LANDMARK_VISIBILITY_REPORT_PATH = (
    REPORTS_DIR / "landmark_visibility_report.csv"
)

LANDMARK_VALIDATION_SUMMARY_PATH = (
    REPORTS_DIR / "landmark_validation_summary.json"
)

LANDMARK_CLASS_COVERAGE_PATH = (
    REPORTS_DIR / "landmark_class_coverage.csv"
)

LANDMARK_TASK_DIR = LANDMARKS_DIR / "tasks"

LANDMARK_ATTRIBUTES = [
    "x",
    "y",
    "z",
    "visibility",
    "presence"
]

POSE_LANDMARK_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index"
]

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21),
    (17, 19),
    (16, 18), (16, 20), (16, 22),
    (18, 20),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (24, 26), (26, 28),
    (27, 29), (29, 31), (27, 31),
    (28, 30), (30, 32), (28, 32)
]

for directory in [
    MEDIAPIPE_MODEL_DIR,
    LANDMARKS_DIR,
    POSE_FIGURES_DIR,
    LANDMARK_TASK_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# PHASE 6B: POSE DETECTION RECOVERY AND OPTIMIZATION
# ============================================================

POSE_RECOVERY_DIR = DATA_DIR / "landmarks" / "recovery"

POSE_RECOVERY_FIGURES_DIR = FIGURES_DIR / "pose_recovery"

POSE_RECOVERY_MODEL_PATH = (
    MODEL_DIR / "mediapipe" / "pose_landmarker_full.task"
)

# Existing Phase 6 baseline files

BASELINE_NORMALIZED_LANDMARKS_PATH = (
    DATA_DIR / "landmarks" / "pose_landmarks.csv"
)

BASELINE_WORLD_LANDMARKS_PATH = (
    DATA_DIR / "landmarks" / "pose_world_landmarks.csv"
)

BASELINE_CHECKPOINT_PATH = (
    DATA_DIR / "landmarks" / "pose_extraction_checkpoint.jsonl"
)

BASELINE_EXTRACTION_SUMMARY_PATH = (
    REPORTS_DIR / "pose_extraction_summary.json"
)

BASELINE_VALIDATION_SUMMARY_PATH = (
    REPORTS_DIR / "landmark_validation_summary.json"
)

# Recovery analysis files

RECOVERY_FAILURE_MANIFEST_PATH = (
    POSE_RECOVERY_DIR / "failure_manifest.csv"
)

RECOVERY_TRAIN_FAILURES_PATH = (
    POSE_RECOVERY_DIR / "train_failures.csv"
)

RECOVERY_VALIDATION_FAILURES_PATH = (
    POSE_RECOVERY_DIR / "validation_failures.csv"
)

RECOVERY_TEST_FAILURES_PATH = (
    POSE_RECOVERY_DIR / "test_failures.csv"
)

POSE_FAILURE_ANALYSIS_PATH = (
    REPORTS_DIR / "pose_failure_analysis.json"
)

POSE_FAILURE_CLASS_DISTRIBUTION_PATH = (
    REPORTS_DIR / "pose_failure_class_distribution.csv"
)

# Recovery experiment configuration

RECOVERY_ROTATIONS = [0, 90, 180, 270]

RECOVERY_PADDING_RATIOS = [0.0, 0.10, 0.20]

RECOVERY_DETECTION_THRESHOLDS = [0.5, 0.4, 0.3]

RECOVERY_PRESENCE_THRESHOLD = 0.5

RECOVERY_VISIBILITY_THRESHOLD = 0.5

RECOVERY_MIN_RELIABLE_LANDMARKS = 20

RECOVERY_EXPECTED_LANDMARKS = 33

RECOVERY_RANDOM_STATE = 42

RECOVERY_PILOT_SIZE = 100

RECOVERY_TARGET_DETECTION_RATE = 85.0

# Recovery experiment outputs

RECOVERY_EXPERIMENT_RESULTS_PATH = (
    POSE_RECOVERY_DIR / "recovery_experiments.csv"
)

RECOVERY_SELECTED_CONFIG_PATH = (
    POSE_RECOVERY_DIR / "selected_recovery_config.json"
)

RECOVERED_NORMALIZED_LANDMARKS_PATH = (
    POSE_RECOVERY_DIR / "recovered_pose_landmarks.csv"
)

RECOVERED_WORLD_LANDMARKS_PATH = (
    POSE_RECOVERY_DIR / "recovered_pose_world_landmarks.csv"
)

RECOVERY_CHECKPOINT_PATH = (
    POSE_RECOVERY_DIR / "recovery_checkpoint.jsonl"
)

# Optimized dataset outputs

OPTIMIZED_NORMALIZED_LANDMARKS_PATH = (
    POSE_RECOVERY_DIR / "optimized_pose_landmarks.csv"
)

OPTIMIZED_WORLD_LANDMARKS_PATH = (
    POSE_RECOVERY_DIR / "optimized_pose_world_landmarks.csv"
)

POSE_RECOVERY_SUMMARY_PATH = (
    REPORTS_DIR / "pose_recovery_summary.json"
)

RECOVERY_VALIDATION_SUMMARY_PATH = (
    REPORTS_DIR / "recovery_validation_summary.json"
)

# Create required directories

POSE_RECOVERY_DIR.mkdir(
    parents=True,
    exist_ok=True
)

POSE_RECOVERY_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# PHASE 7: LANDMARK NORMALIZATION CONFIGURATION
# ============================================================

NORMALIZATION_DATA_DIR = DATA_DIR / "normalized"

NORMALIZATION_FIGURES_DIR = (
    FIGURES_DIR / "normalization"
)

BASELINE_IMAGE_LANDMARK_PATH = (
    DATA_DIR / "landmarks" / "pose_landmarks.csv"
)

BASELINE_WORLD_LANDMARK_PATH = (
    DATA_DIR / "landmarks" / "pose_world_landmarks.csv"
)

FINAL_LANDMARK_POLICY_PATH = (
    REPORTS_DIR / "final_landmark_dataset_policy.json"
)

LANDMARK_SCHEMA_REPORT_PATH = (
    REPORTS_DIR / "landmark_schema_summary.json"
)

LANDMARK_COLUMN_REPORT_PATH = (
    REPORTS_DIR / "landmark_column_schema.csv"
)

NORMALIZATION_SUMMARY_PATH = (
    REPORTS_DIR / "normalization_summary.json"
)

NORMALIZATION_VALIDATION_PATH = (
    REPORTS_DIR / "normalization_validation_summary.json"
)

NORMALIZATION_VISIBILITY_THRESHOLD = 0.5

NORMALIZATION_PRESENCE_THRESHOLD = 0.5

NORMALIZATION_EPSILON = 1e-8

NORMALIZATION_EXPECTED_LANDMARKS = 33

NORMALIZATION_EXPECTED_ATTRIBUTES = 5

NORMALIZATION_EXPECTED_IMAGES = 6920

NORMALIZATION_LEFT_SHOULDER = 11
NORMALIZATION_RIGHT_SHOULDER = 12

NORMALIZATION_LEFT_HIP = 23
NORMALIZATION_RIGHT_HIP = 24

NORMALIZATION_CORE_JOINTS = [
    11, 12,
    13, 14,
    15, 16,
    23, 24,
    25, 26,
    27, 28
]

NORMALIZATION_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

NORMALIZATION_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# PHASE 7.2: LANDMARK RELIABILITY ANALYSIS
# ============================================================

POSE_LANDMARK_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index"
]

POSE_LANDMARK_ATTRIBUTES = [
    "x",
    "y",
    "z",
    "visibility",
    "presence"
]

NORMALIZATION_ANCHOR_INDICES = [
    11, 12, 23, 24
]

RELIABILITY_ANALYSIS_THRESHOLDS = [
    0.3, 0.5, 0.7
]

LANDMARK_RELIABILITY_REPORT_PATH = (
    REPORTS_DIR / "landmark_reliability_report.csv"
)

LANDMARK_RELIABILITY_SUMMARY_PATH = (
    REPORTS_DIR / "landmark_reliability_summary.json"
)

LANDMARK_THRESHOLD_REPORT_PATH = (
    REPORTS_DIR / "landmark_threshold_analysis.csv"
)

LANDMARK_ATTRIBUTE_REPORT_PATH = (
    REPORTS_DIR / "landmark_attribute_statistics.csv"
)

LANDMARK_IMAGE_RELIABILITY_PATH = (
    NORMALIZATION_DATA_DIR /
    "training_image_reliability.csv"
)

LANDMARK_ANCHOR_REPORT_PATH = (
    REPORTS_DIR / "normalization_anchor_analysis.csv"
)

LANDMARK_CLASS_RELIABILITY_PATH = (
    REPORTS_DIR / "landmark_class_reliability.csv"
)

# ============================================================
# PHASE 7.3: NORMALIZATION CONFIGURATION
# ============================================================

NORMALIZATION_POLICY_PATH = (
    REPORTS_DIR / "normalization_policy.json"
)

NORMALIZATION_SCALE_CANDIDATES_PATH = (
    REPORTS_DIR /
    "normalization_scale_candidates.csv"
)

NORMALIZATION_SCALE_CLASS_REPORT_PATH = (
    REPORTS_DIR /
    "normalization_scale_class_analysis.csv"
)

NORMALIZATION_EXCEPTION_REPORT_PATH = (
    REPORTS_DIR /
    "normalization_training_exceptions.csv"
)

NORMALIZATION_CONFIG_SUMMARY_PATH = (
    REPORTS_DIR /
    "normalization_config_summary.json"
)

IMAGE_TORSO_SCALE_CANDIDATES = [
    0.01,
    0.02,
    0.03,
    0.05
]

WORLD_TORSO_SCALE_CANDIDATES = [
    0.05,
    0.10,
    0.15,
    0.20
]

PROPOSED_IMAGE_MIN_TORSO_SCALE = 0.02

PROPOSED_WORLD_MIN_TORSO_SCALE = 0.10

NORMALIZATION_HIP_INDICES = [
    23, 24
]

NORMALIZATION_SHOULDER_INDICES = [
    11, 12
]

NORMALIZATION_MISSING_VALUE = float("nan")

NORMALIZATION_PRESERVE_ORIENTATION = True

NORMALIZATION_ROTATION_ALIGNMENT = False

NORMALIZATION_LEFT_RIGHT_MIRRORING = False

NORMALIZATION_CLIP_COORDINATES = False

NORMALIZATION_DROP_UNRELIABLE_IMAGES = False

NORMALIZATION_USE_ANCHOR_FALLBACK = False

# ============================================================
# PHASE 7.3B: FINAL NORMALIZATION POLICY
# ============================================================

IMAGE_MIN_TORSO_SCALE = 0.02

WORLD_MIN_TORSO_SCALE = 0.10

FINAL_NORMALIZATION_POLICY_PATH = (
    REPORTS_DIR / "final_normalization_policy.json"
)

NORMALIZATION_POLICY_FREEZE_SUMMARY_PATH = (
    REPORTS_DIR /
    "normalization_policy_freeze_summary.json"
)

# ============================================================
# PHASE 7.4: HIP-CENTRED TRANSLATION
# ============================================================

HIP_TRANSLATION_SUMMARY_PATH = (
    REPORTS_DIR / "hip_translation_summary.json"
)

HIP_TRANSLATION_VALIDATION_PATH = (
    REPORTS_DIR / "hip_translation_validation.csv"
)

HIP_TRANSLATION_TOLERANCE = 1e-8

HIP_TRANSLATION_FIGURES_DIR = (
    FIGURES_DIR / "normalization" / "hip_translation"
)

# ============================================================
# PHASE 7.5: BODY-SCALE NORMALIZATION
# ============================================================

BODY_SCALE_SUMMARY_PATH = (
    REPORTS_DIR /
    "body_scale_normalization_summary.json"
)

BODY_SCALE_VALIDATION_PATH = (
    REPORTS_DIR /
    "body_scale_normalization_validation.csv"
)

BODY_SCALE_FIGURES_DIR = (
    FIGURES_DIR /
    "normalization" /
    "body_scale"
)

BODY_SCALE_TOLERANCE = 1e-8

# ============================================================
# PHASE 7.6: WORLD LANDMARK NORMALIZATION
# ============================================================

WORLD_NORMALIZATION_SUMMARY_PATH = (
    REPORTS_DIR /
    "world_normalization_summary.json"
)

WORLD_NORMALIZATION_VALIDATION_PATH = (
    REPORTS_DIR /
    "world_normalization_validation.csv"
)

NORMALIZATION_SOURCE_COMPARISON_PATH = (
    REPORTS_DIR /
    "normalization_source_comparison.csv"
)

WORLD_NORMALIZATION_FIGURES_DIR = (
    FIGURES_DIR /
    "normalization" /
    "world_normalization"
)

WORLD_NORMALIZATION_TOLERANCE = 1e-8

# ============================================================
# PHASE 7.7: LANDMARK RELIABILITY MASKING
# ============================================================

RELIABILITY_MASK_SUMMARY_PATH = (
    REPORTS_DIR /
    "reliability_mask_summary.json"
)

RELIABILITY_MASK_VALIDATION_PATH = (
    REPORTS_DIR /
    "reliability_mask_validation.csv"
)

RELIABILITY_MASK_LANDMARK_REPORT_PATH = (
    REPORTS_DIR /
    "reliability_mask_landmark_statistics.csv"
)

RELIABILITY_MASK_CLASS_REPORT_PATH = (
    REPORTS_DIR /
    "reliability_mask_class_statistics.csv"
)

RELIABILITY_MASK_FIGURES_DIR = (
    FIGURES_DIR /
    "normalization" /
    "reliability_masking"
)

RELIABILITY_MASK_TOLERANCE = 1e-8

# ============================================================
# PHASE 7.8: NORMALIZED DATASET GENERATION
# ============================================================

NORMALIZED_IMAGE_LANDMARK_PATH = (
    NORMALIZATION_DATA_DIR /
    "normalized_image_landmarks.csv"
)

NORMALIZED_WORLD_LANDMARK_PATH = (
    NORMALIZATION_DATA_DIR /
    "normalized_world_landmarks.csv"
)

NORMALIZATION_METADATA_PATH = (
    NORMALIZATION_DATA_DIR /
    "normalization_metadata.csv"
)

NORMALIZATION_GENERATION_SUMMARY_PATH = (
    REPORTS_DIR /
    "normalization_generation_summary.json"
)

NORMALIZATION_FEATURE_SCHEMA_PATH = (
    REPORTS_DIR /
    "normalized_feature_schema.csv"
)

NORMALIZATION_SPLIT_DATA_DIR = (
    NORMALIZATION_DATA_DIR /
    "splits"
)

NORMALIZATION_EXPECTED_SPLIT_COUNTS = {
    "train": 4846,
    "validation": 1058,
    "test": 1016
}

NORMALIZATION_EXPECTED_TOTAL_IMAGES = 6920

NORMALIZATION_SPLIT_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# PHASE 7.9: INDEPENDENT NUMERICAL VALIDATION
# ============================================================

NORMALIZATION_NUMERICAL_SUMMARY_PATH = (
    REPORTS_DIR /
    "normalization_numerical_validation_summary.json"
)

NORMALIZATION_NUMERICAL_DETAILS_PATH = (
    REPORTS_DIR /
    "normalization_numerical_validation.csv"
)

NORMALIZATION_NUMERICAL_SOURCE_PATH = (
    REPORTS_DIR /
    "normalization_numerical_source_summary.csv"
)

NORMALIZATION_NUMERICAL_FIGURES_DIR = (
    NORMALIZATION_FIGURES_DIR /
    "numerical_validation"
)

NORMALIZATION_NUMERICAL_TOLERANCE = 1e-8

NORMALIZATION_NUMERICAL_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# PHASE 7.10: NORMALIZED SKELETON VISUALIZATION AND EDA
# ============================================================

NORMALIZED_SKELETON_FIGURES_DIR = (
    NORMALIZATION_FIGURES_DIR /
    "skeleton_visualization"
)

NORMALIZED_EDA_FIGURES_DIR = (
    NORMALIZATION_FIGURES_DIR /
    "normalized_eda"
)

NORMALIZED_VISUALIZATION_SUMMARY_PATH = (
    REPORTS_DIR /
    "normalized_visualization_summary.json"
)

NORMALIZED_CLASS_ANALYSIS_PATH = (
    REPORTS_DIR /
    "normalized_class_analysis.csv"
)

NORMALIZED_LANDMARK_ANALYSIS_PATH = (
    REPORTS_DIR /
    "normalized_landmark_analysis.csv"
)

NORMALIZED_VISUALIZATION_SAMPLES_PATH = (
    REPORTS_DIR /
    "normalized_visualization_samples.csv"
)

NORMALIZED_COORDINATE_STATISTICS_PATH = (
    REPORTS_DIR /
    "normalized_coordinate_statistics.csv"
)

NORMALIZED_VISUALIZATION_SAMPLES_PER_CLASS = 3

NORMALIZED_SKELETON_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

NORMALIZED_EDA_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# PHASE 7.11: FINAL NORMALIZATION AND TASK COVERAGE VALIDATION
# ============================================================

FINAL_NORMALIZATION_VALIDATION_SUMMARY_PATH = (
    REPORTS_DIR /
    "final_normalization_validation_summary.json"
)

NORMALIZED_TASK_COVERAGE_PATH = (
    REPORTS_DIR /
    "normalized_task_coverage.csv"
)

NORMALIZED_TASK_CLASS_COVERAGE_PATH = (
    REPORTS_DIR /
    "normalized_task_class_coverage.csv"
)

NORMALIZED_TASK_EXCEPTION_PATH = (
    REPORTS_DIR /
    "normalized_task_exceptions.csv"
)

FINAL_NORMALIZATION_FIGURES_DIR = (
    NORMALIZATION_FIGURES_DIR /
    "final_validation"
)

NORMALIZATION_TASK_SPLITS_DIR = (
    DATA_DIR / "splits"
)

NORMALIZATION_TASKS = [
    "asana",
    "correctness",
    "conditioned_correctness",
    "supervised_correctness",
    "reference",
    "step"
]

NORMALIZATION_SPLIT_NAMES = [
    "train",
    "validation",
    "test"
]

FINAL_NORMALIZATION_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# PHASE 7.12: NORMALIZATION PHASE COMPLETION
# ============================================================

NORMALIZATION_COMPLETION_SUMMARY_PATH = (
    REPORTS_DIR /
    "normalization_phase_completion_summary.json"
)

NORMALIZATION_COMPLETION_REPORT_PATH = (
    REPORTS_DIR /
    "normalization_phase_completion_report.md"
)

FEATURE_ENGINEERING_HANDOVER_PATH = (
    REPORTS_DIR /
    "feature_engineering_handover.json"
)

NORMALIZATION_PHASE_VERSION = "1.0"

# ============================================================
# PHASE 8: JOINT-ANGLE FEATURE ENGINEERING
# ============================================================

FEATURE_DATA_DIR = DATA_DIR / "features"

FEATURE_FIGURES_DIR = FIGURES_DIR / "features"

FEATURE_SCHEMA_SUMMARY_PATH = (
    REPORTS_DIR / "feature_schema_summary.json"
)

FEATURE_INPUT_SCHEMA_PATH = (
    REPORTS_DIR / "feature_input_schema.csv"
)

FEATURE_REQUIREMENTS_PATH = (
    REPORTS_DIR / "feature_engineering_requirements.json"
)

FEATURE_FAMILY_REPORT_PATH = (
    REPORTS_DIR / "proposed_feature_families.csv"
)

FEATURE_SCHEMA_VERSION = "1.0"

FEATURE_EXPECTED_IMAGES = 6920

FEATURE_EXPECTED_LANDMARKS = 33

FEATURE_EXPECTED_ATTRIBUTES = 5

FEATURE_EXPECTED_SPLITS = {
    "train": 4846,
    "validation": 1058,
    "test": 1016
}

FEATURE_VISIBILITY_THRESHOLD = 0.5

FEATURE_PRESENCE_THRESHOLD = 0.5

# Proposed numerical safeguard.
# Will be validated before feature policy freezing.

FEATURE_VECTOR_EPSILON = 1e-8

FEATURE_ANGLE_UNIT = "degrees"

FEATURE_MISSING_VALUE = float("nan")

FEATURE_IMPUTATION_ENABLED = False

FEATURE_DROP_PRIMARY_RECORDS = False

FEATURE_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FEATURE_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# PHASE 8.2: JOINT-ANGLE DEFINITIONS
# ============================================================

JOINT_ANGLE_DEFINITION_VERSION = "1.0"

JOINT_ANGLE_DEFINITIONS_PATH = (
    REPORTS_DIR / "joint_angle_definitions.json"
)

JOINT_ANGLE_DEFINITION_REPORT_PATH = (
    REPORTS_DIR / "joint_angle_definitions.csv"
)

JOINT_ANGLE_DEFINITION_SUMMARY_PATH = (
    REPORTS_DIR / "joint_angle_definition_summary.json"
)

JOINT_ANGLE_FIGURES_DIR = (
    FEATURE_FIGURES_DIR / "joint_angle_definitions"
)

JOINT_ANGLE_NAMES = [
    "left_elbow",
    "right_elbow",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle"
]

JOINT_ANGLE_TRIPLETS = {
    "left_elbow": (11, 13, 15),
    "right_elbow": (12, 14, 16),

    "left_shoulder": (13, 11, 23),
    "right_shoulder": (14, 12, 24),

    "left_hip": (11, 23, 25),
    "right_hip": (12, 24, 26),

    "left_knee": (23, 25, 27),
    "right_knee": (24, 26, 28),

    "left_ankle": (25, 27, 31),
    "right_ankle": (26, 28, 32)
}

JOINT_ANGLE_BILATERAL_PAIRS = [
    ("left_elbow", "right_elbow"),
    ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
    ("left_knee", "right_knee"),
    ("left_ankle", "right_ankle")
]

JOINT_ANGLE_SOURCES = {
    "image": {
        "dimensions": 2,
        "coordinate_system": "aspect_corrected_xy",
        "input_prefix": "lm",
        "uses_metric_depth": False
    },

    "world": {
        "dimensions": 3,
        "coordinate_system": "estimated_world_xyz",
        "input_prefix": "world",
        "uses_estimated_metric_depth": True
    }
}

JOINT_ANGLE_EXPECTED_PER_SOURCE = 10

JOINT_ANGLE_EXPECTED_TOTAL = 20

JOINT_ANGLE_MINIMUM_DEGREES = 0.0

JOINT_ANGLE_MAXIMUM_DEGREES = 180.0

JOINT_ANGLE_REQUIRE_ALL_LANDMARKS = True

JOINT_ANGLE_REQUIRE_TORSO_NORMALIZATION = False

JOINT_ANGLE_CLIP_COSINE = True

JOINT_ANGLE_MASK_SUFFIX = "_available"

JOINT_ANGLE_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# PHASE 8.3: REUSABLE VECTOR AND ANGLE ENGINE
# ============================================================

JOINT_ANGLE_ENGINE_VERSION = "1.0"

JOINT_ANGLE_ENGINE_TOLERANCE = 1e-5

JOINT_ANGLE_ENGINE_SUMMARY_PATH = (
    REPORTS_DIR / "joint_angle_engine_summary.json"
)

JOINT_ANGLE_ENGINE_TEST_REPORT_PATH = (
    REPORTS_DIR / "joint_angle_engine_tests.csv"
)

JOINT_ANGLE_ENGINE_FIGURES_DIR = (
    FEATURE_FIGURES_DIR / "joint_angle_engine"
)

JOINT_ANGLE_ENGINE_MISSING_VALUE = float("nan")

JOINT_ANGLE_ENGINE_EXPECTED_SHAPE = (33, 5)

JOINT_ANGLE_ENGINE_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# PHASE 8.4: 2D JOINT-ANGLE EXTRACTION
# ============================================================

ANGLE_2D_DATA_DIR = DATA_DIR / "features" / "joint_angles"

ANGLE_2D_FIGURES_DIR = FEATURE_FIGURES_DIR / "joint_angles_2d"

ANGLE_2D_TRAIN_PATH = (
    ANGLE_2D_DATA_DIR / "train_2d_joint_angles.csv"
)

ANGLE_2D_FAILURE_PATH = (
    ANGLE_2D_DATA_DIR / "train_2d_angle_failures.csv"
)

ANGLE_2D_SUMMARY_PATH = (
    REPORTS_DIR / "joint_angles_2d_summary.json"
)

ANGLE_2D_AVAILABILITY_PATH = (
    REPORTS_DIR / "joint_angles_2d_availability.csv"
)

ANGLE_2D_STATISTICS_PATH = (
    REPORTS_DIR / "joint_angles_2d_statistics.csv"
)

ANGLE_2D_CLASS_REPORT_PATH = (
    REPORTS_DIR / "joint_angles_2d_class_analysis.csv"
)

ANGLE_2D_EXPECTED_TRAIN_IMAGES = 4846

ANGLE_2D_EXPECTED_FEATURES = 10

ANGLE_2D_EXTRACTION_PARTITION = "train"

ANGLE_2D_DATA_DIR.mkdir(
    parents=True, exist_ok=True
)

ANGLE_2D_FIGURES_DIR.mkdir(
    parents=True, exist_ok=True
)

# ============================================================
# PHASE 8.5: 3D JOINT-ANGLE EXTRACTION
# ============================================================

ANGLE_3D_DATA_DIR = DATA_DIR / "features" / "joint_angles"

ANGLE_3D_FIGURES_DIR = FEATURE_FIGURES_DIR / "joint_angles_3d"

ANGLE_3D_TRAIN_PATH = (
    ANGLE_3D_DATA_DIR / "train_3d_joint_angles.csv"
)

ANGLE_3D_FAILURE_PATH = (
    ANGLE_3D_DATA_DIR / "train_3d_angle_failures.csv"
)

ANGLE_3D_SUMMARY_PATH = (
    REPORTS_DIR / "joint_angles_3d_summary.json"
)

ANGLE_3D_AVAILABILITY_PATH = (
    REPORTS_DIR / "joint_angles_3d_availability.csv"
)

ANGLE_3D_STATISTICS_PATH = (
    REPORTS_DIR / "joint_angles_3d_statistics.csv"
)

ANGLE_3D_CLASS_REPORT_PATH = (
    REPORTS_DIR / "joint_angles_3d_class_analysis.csv"
)

ANGLE_2D_3D_COMPARISON_PATH = (
    REPORTS_DIR / "joint_angles_2d_3d_comparison.csv"
)

ANGLE_3D_EXPECTED_TRAIN_IMAGES = 4846
ANGLE_3D_EXPECTED_FEATURES = 10
ANGLE_3D_EXTRACTION_PARTITION = "train"

ANGLE_3D_DATA_DIR.mkdir(parents=True, exist_ok=True)
ANGLE_3D_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# PHASE 8.6: TORSO AND BODY ORIENTATION
# ============================================================

ORIENTATION_DATA_DIR = DATA_DIR / "features" / "orientation"

ORIENTATION_FIGURES_DIR = FEATURE_FIGURES_DIR / "orientation"

ORIENTATION_TRAIN_PATH = (
    ORIENTATION_DATA_DIR / "train_body_orientation.csv"
)

ORIENTATION_FAILURE_PATH = (
    ORIENTATION_DATA_DIR / "train_orientation_failures.csv"
)

ORIENTATION_SUMMARY_PATH = (
    REPORTS_DIR / "body_orientation_summary.json"
)

ORIENTATION_AVAILABILITY_PATH = (
    REPORTS_DIR / "body_orientation_availability.csv"
)

ORIENTATION_STATISTICS_PATH = (
    REPORTS_DIR / "body_orientation_statistics.csv"
)

ORIENTATION_CLASS_REPORT_PATH = (
    REPORTS_DIR / "body_orientation_class_analysis.csv"
)

ORIENTATION_EXPECTED_TRAIN_IMAGES = 4846

ORIENTATION_VISIBILITY_THRESHOLD = 0.5
ORIENTATION_PRESENCE_THRESHOLD = 0.5
ORIENTATION_VECTOR_EPSILON = 1e-8
ORIENTATION_NUMERICAL_TOLERANCE = 1e-5

ORIENTATION_EXPECTED_2D_FEATURES = 6
ORIENTATION_EXPECTED_3D_FEATURES = 7

ORIENTATION_DATA_DIR.mkdir(parents=True, exist_ok=True)
ORIENTATION_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# PHASE 8.7: BILATERAL SYMMETRY FEATURES
# ============================================================

SYMMETRY_DATA_DIR = DATA_DIR / "features" / "symmetry"

SYMMETRY_FIGURES_DIR = FEATURE_FIGURES_DIR / "symmetry"

SYMMETRY_TRAIN_PATH = (
    SYMMETRY_DATA_DIR / "train_bilateral_symmetry.csv"
)

SYMMETRY_FAILURE_PATH = (
    SYMMETRY_DATA_DIR / "train_symmetry_failures.csv"
)

SYMMETRY_SUMMARY_PATH = (
    REPORTS_DIR / "bilateral_symmetry_summary.json"
)

SYMMETRY_AVAILABILITY_PATH = (
    REPORTS_DIR / "bilateral_symmetry_availability.csv"
)

SYMMETRY_STATISTICS_PATH = (
    REPORTS_DIR / "bilateral_symmetry_statistics.csv"
)

SYMMETRY_CLASS_REPORT_PATH = (
    REPORTS_DIR / "bilateral_symmetry_class_analysis.csv"
)

SYMMETRY_EXPECTED_TRAIN_IMAGES = 4846

SYMMETRY_EXPECTED_FEATURES = 40

SYMMETRY_VISIBILITY_THRESHOLD = 0.5
SYMMETRY_PRESENCE_THRESHOLD = 0.5

SYMMETRY_VECTOR_EPSILON = 1e-8
SYMMETRY_NUMERICAL_TOLERANCE = 1e-8

SYMMETRY_JOINTS = [
    "elbow",
    "shoulder",
    "hip",
    "knee",
    "ankle"
]

SYMMETRY_LIMB_PAIRS = {
    "upper_arm": ((11, 13), (12, 14)),
    "forearm": ((13, 15), (14, 16)),
    "thigh": ((23, 25), (24, 26)),
    "lower_leg": ((25, 27), (26, 28)),
    "foot": ((27, 31), (28, 32))
}

SYMMETRY_DATA_DIR.mkdir(parents=True, exist_ok=True)
SYMMETRY_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# PHASE 8.8: SKELETAL DISTANCE AND RATIO FEATURES
# ============================================================

DISTANCE_DATA_DIR = FEATURE_DATA_DIR / "distances"
DISTANCE_FIGURES_DIR = FEATURE_FIGURES_DIR / "distances"

DISTANCE_TRAIN_PATH = (
    DISTANCE_DATA_DIR / "train_skeletal_distances.csv"
)

DISTANCE_FAILURE_PATH = (
    DISTANCE_DATA_DIR / "train_distance_failures.csv"
)

DISTANCE_SUMMARY_PATH = (
    REPORTS_DIR / "skeletal_distance_summary.json"
)

DISTANCE_AVAILABILITY_PATH = (
    REPORTS_DIR / "skeletal_distance_availability.csv"
)

DISTANCE_STATISTICS_PATH = (
    REPORTS_DIR / "skeletal_distance_statistics.csv"
)

DISTANCE_CLASS_REPORT_PATH = (
    REPORTS_DIR / "skeletal_distance_class_analysis.csv"
)

DISTANCE_EXPECTED_TRAIN_IMAGES = 4846
DISTANCE_EXPECTED_FEATURES = 52

DISTANCE_VISIBILITY_THRESHOLD = 0.5
DISTANCE_PRESENCE_THRESHOLD = 0.5

DISTANCE_VECTOR_EPSILON = 1e-8
DISTANCE_NUMERICAL_TOLERANCE = 1e-8

SKELETAL_DISTANCE_PAIRS = {
    "shoulder_width": (11, 12),
    "hip_width": (23, 24),
    "wrist_separation": (15, 16),
    "elbow_separation": (13, 14),
    "knee_separation": (25, 26),
    "ankle_separation": (27, 28),
    "left_wrist_hip": (15, 23),
    "right_wrist_hip": (16, 24),
    "left_wrist_ankle": (15, 27),
    "right_wrist_ankle": (16, 28),
    "left_hip_ankle": (23, 27),
    "right_hip_ankle": (24, 28),
    "left_shoulder_ankle": (11, 27),
    "right_shoulder_ankle": (12, 28),
    "left_wrist_right_ankle": (15, 28),
    "right_wrist_left_ankle": (16, 27),
    "left_shoulder_hip": (11, 23),
    "right_shoulder_hip": (12, 24)
}

SKELETAL_RATIO_PAIRS = {
    "shoulder_hip_width": ((11, 12), (23, 24)),
    "wrist_shoulder_width": ((15, 16), (11, 12)),
    "ankle_hip_width": ((27, 28), (23, 24)),
    "knee_hip_width": ((25, 26), (23, 24)),
    "left_arm_proportion": ((11, 13), (13, 15)),
    "right_arm_proportion": ((12, 14), (14, 16)),
    "left_leg_proportion": ((23, 25), (25, 27)),
    "right_leg_proportion": ((24, 26), (26, 28))
}

DISTANCE_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DISTANCE_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# PHASE 8.9: FEATURE RELIABILITY AND AVAILABILITY MASKING
# ============================================================

FEATURE_RELIABILITY_VERSION = "1.0"

FEATURE_RELIABILITY_DATA_DIR = (
    FEATURE_DATA_DIR / "reliability"
)

FEATURE_RELIABILITY_FIGURES_DIR = (
    FEATURE_FIGURES_DIR / "reliability"
)

UNIFIED_TRAIN_FEATURE_PATH = (
    FEATURE_RELIABILITY_DATA_DIR
    / "train_unified_features.csv"
)

FEATURE_RELIABILITY_METADATA_PATH = (
    FEATURE_RELIABILITY_DATA_DIR
    / "train_feature_reliability_metadata.csv"
)

FEATURE_RELIABILITY_SUMMARY_PATH = (
    REPORTS_DIR / "feature_reliability_summary.json"
)

UNIFIED_FEATURE_SCHEMA_PATH = (
    REPORTS_DIR / "unified_feature_schema.csv"
)

FEATURE_RELIABILITY_REPORT_PATH = (
    REPORTS_DIR / "feature_reliability_report.csv"
)

FEATURE_FAMILY_RELIABILITY_PATH = (
    REPORTS_DIR / "feature_family_reliability.csv"
)

FEATURE_CLASS_RELIABILITY_PATH = (
    REPORTS_DIR / "feature_class_reliability.csv"
)

FEATURE_MISSINGNESS_PATH = (
    REPORTS_DIR / "feature_missingness_patterns.csv"
)

FEATURE_RELIABILITY_EXPECTED_IMAGES = 4846

FEATURE_RELIABILITY_EXPECTED_FEATURES = 125

FEATURE_RELIABILITY_EXPECTED_MASKS = 125

FEATURE_RELIABILITY_IDENTITY_COLUMNS = [
    "sha256",
    "image_path",
    "similarity_group_id",
    "split"
]

FEATURE_RELIABILITY_FAMILY_COUNTS = {
    "joint_angles_2d": 10,
    "joint_angles_3d": 10,
    "body_orientation": 13,
    "bilateral_symmetry": 40,
    "skeletal_distances": 52
}

FEATURE_RELIABILITY_DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FEATURE_RELIABILITY_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# PHASE 8.10: TRAINING FEATURE AVAILABILITY ANALYSIS
# ============================================================

FEATURE_ANALYSIS_VERSION = "1.0"

FEATURE_ANALYSIS_FIGURES_DIR = (
    FEATURE_FIGURES_DIR / "availability_analysis"
)

FEATURE_ANALYSIS_SUMMARY_PATH = (
    REPORTS_DIR / "feature_availability_analysis_summary.json"
)

FEATURE_STATISTICS_PATH = (
    REPORTS_DIR / "training_feature_statistics.csv"
)

FEATURE_OUTLIER_REPORT_PATH = (
    REPORTS_DIR / "training_feature_outliers.csv"
)

FEATURE_PEARSON_CORRELATION_PATH = (
    REPORTS_DIR / "training_pearson_correlation.csv"
)

FEATURE_SPEARMAN_CORRELATION_PATH = (
    REPORTS_DIR / "training_spearman_correlation.csv"
)

FEATURE_CORRELATION_SUPPORT_PATH = (
    REPORTS_DIR / "feature_correlation_support.csv"
)

FEATURE_REDUNDANCY_REPORT_PATH = (
    REPORTS_DIR / "feature_redundancy_candidates.csv"
)

FEATURE_CLASS_AVAILABILITY_PATH = (
    REPORTS_DIR / "training_class_feature_availability.csv"
)

FEATURE_THRESHOLD_ANALYSIS_PATH = (
    REPORTS_DIR / "feature_threshold_sensitivity.csv"
)

FEATURE_RECOMMENDATION_PATH = (
    REPORTS_DIR / "feature_configuration_recommendations.json"
)

FEATURE_ANALYSIS_EXPECTED_IMAGES = 4846

FEATURE_ANALYSIS_EXPECTED_FEATURES = 125

FEATURE_AVAILABILITY_THRESHOLDS = [
    25.0,
    50.0,
    60.0,
    70.0,
    75.0,
    80.0,
    90.0,
    95.0,
    100.0
]

FEATURE_CORRELATION_THRESHOLDS = [
    0.90,
    0.95,
    0.99
]

FEATURE_MINIMUM_CORRELATION_SUPPORT = 100

FEATURE_NEAR_CONSTANT_RELATIVE_TOLERANCE = 1e-8

FEATURE_IQR_MULTIPLIER = 1.5

FEATURE_CLASS_AVAILABILITY_GAP_THRESHOLD = 25.0

FEATURE_ANALYSIS_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# PHASE 8.11: FEATURE CONFIGURATION FREEZING
# ============================================================

FINAL_FEATURE_CONFIGURATION_VERSION = "1.0"

FINAL_FEATURE_CONFIGURATION_PATH = (
    REPORTS_DIR / "final_feature_configuration.json"
)

FINAL_FEATURE_SCHEMA_PATH = (
    REPORTS_DIR / "final_feature_schema.csv"
)

FEATURE_CONFIGURATION_FREEZE_SUMMARY_PATH = (
    REPORTS_DIR
    / "feature_configuration_freeze_summary.json"
)

FEATURE_GENERATION_HANDOVER_PATH = (
    REPORTS_DIR / "feature_generation_handover.json"
)

FINAL_FEATURE_EXPECTED_IMAGES = 6920

FINAL_FEATURE_EXPECTED_SPLITS = {
    "train": 4846,
    "validation": 1058,
    "test": 1016
}

FINAL_GEOMETRIC_FEATURE_COUNT = 125

FINAL_AVAILABILITY_MASK_COUNT = 125

FINAL_CANDIDATE_PREDICTOR_COUNT = 250

FINAL_FEATURE_VISIBILITY_THRESHOLD = 0.5

FINAL_FEATURE_PRESENCE_THRESHOLD = 0.5

FINAL_FEATURE_VECTOR_EPSILON = 1e-8

FINAL_FEATURE_ANGLE_UNIT = "degrees"

FINAL_FEATURE_MISSING_VALUE = float("nan")

FINAL_FEATURE_FAMILY_COUNTS = {
    "joint_angles_2d": 10,
    "joint_angles_3d": 10,
    "body_orientation": 13,
    "bilateral_symmetry": 40,
    "skeletal_distances": 52
}

FINAL_FEATURE_IDENTITY_COLUMNS = [
    "sha256",
    "image_path",
    "similarity_group_id",
    "split"
]

FINAL_FEATURE_REMOVE_OUTLIERS = False

FINAL_FEATURE_AUTOMATIC_SELECTION = False

FINAL_FEATURE_IMPUTATION_ENABLED = False

FINAL_FEATURE_SCALING_ENABLED = False

FINAL_FEATURE_PRESERVE_MASKS = True

FINAL_FEATURE_DROP_RECORDS = False

FINAL_FEATURE_INCLUDE_RECOVERED = False