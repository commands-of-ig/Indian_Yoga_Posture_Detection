
"""
Phase 12.1: Model Optimization Configuration.

Centralized optimization policies for:
- Probability calibration
- Confidence threshold selection
- Feature availability gating
- Final model freezing
- Held-out test evaluation

No classifier training is performed here.
"""

from pathlib import Path
from itertools import product


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OPTIMIZATION_DATA_DIR = (
    PROJECT_ROOT / "data/model_optimization"
)

VALIDATION_CACHE_DIR = (
    OPTIMIZATION_DATA_DIR / "validation"
)

OPTIMIZATION_REPORT_DIR = (
    PROJECT_ROOT / "results/reports/optimization"
)

BASELINE_REPORT_DIR = (
    OPTIMIZATION_REPORT_DIR / "baseline"
)

OPTIMIZATION_FIGURE_DIR = (
    PROJECT_ROOT / "results/figures/optimization"
)

OPTIMIZED_MODEL_DIR = (
    PROJECT_ROOT / "models/optimized"
)

PHASE11_COMPLETION_DIR = (
    PROJECT_ROOT
    / "results/reports/correctness/completion"
)

PHASE11_COMPLETION_PATH = (
    PHASE11_COMPLETION_DIR
    / "correctness_phase_completion_summary.json"
)

PHASE11_HANDOVER_PATH = (
    PHASE11_COMPLETION_DIR
    / "model_optimization_handover.json"
)

WEBCAM_SUMMARY_PATH = (
    PROJECT_ROOT
    / "results/reports/correctness/webcam"
    / "webcam_session_summary.json"
)

CONFIG_PATH = (
    OPTIMIZATION_DATA_DIR
    / "optimization_configuration.json"
)


# ============================================================
# GENERAL CONFIGURATION
# ============================================================

RANDOM_STATE = 42

MAXIMUM_THREADS = 2

CALIBRATION_FOLDS = 3

RAW_PREDICTORS = 250

GEOMETRIC_FEATURES = 125

AVAILABILITY_MASKS = 125

ABSTENTION_ID = -1

ASANA_CANDIDATE_ID = "SC001"

CORRECTNESS_CANDIDATE_ID = "CH001"

CORRECTNESS_CONDITIONING_MODE = "pooled"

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
    "Wrong",
    "Right"
]

REFERENCE_ONLY_ASANAS = [
    "Sarvangasana",
    "Viparita Karani"
]

SUPPORTED_ASANAS = [
    name
    for name in ASANA_CLASSES
    if name not in REFERENCE_ONLY_ASANAS
]

TARGET_ENCODING = {
    "Wrong": 0,
    "Right": 1
}


# ============================================================
# EXPECTED DATASET COUNTS
# ============================================================

DATASET_COUNTS = {
    "asana": {
        "train": 4515,
        "validation": 975,
        "test_reserved": 939
    },

    "supervised_correctness": {
        "train": 4416,
        "validation": 955,
        "test_reserved": 915
    }
}


# ============================================================
# HISTORICAL BASELINE PERFORMANCE
# ============================================================

HISTORICAL_BASELINE = {
    "asana_validation_accuracy":
        0.8646153846153846,

    "asana_validation_macro_f1":
        0.7708836644170617,

    "asana_validation_balanced_accuracy":
        0.7439338234472532,

    "correctness_validation_accuracy":
        0.7214659685863875,

    "correctness_validation_macro_f1":
        0.7213304074123332,

    "correctness_validation_balanced_accuracy":
        0.7197448594356354,

    "correctness_validation_false_acceptance_rate":
        0.3369330453563715,

    "joint_validation_accuracy":
        0.6450261780104712
}


# ============================================================
# PROBABILITY CALIBRATION POLICY
# ============================================================

CALIBRATION_POLICY = {
    "candidate_methods": [
        "uncalibrated",
        "temperature_scaling"
    ],

    "calibration_folds":
        CALIBRATION_FOLDS,

    "group_column":
        "similarity_group_id",

    "group_aware_cross_fitting":
        True,

    "temperature_bounds": [
        0.25,
        5.0
    ],

    "probability_clip_epsilon":
        1e-12,

    "maximum_optimizer_iterations":
        100,

    "primary_selection_metric":
        "negative_log_likelihood",

    "secondary_selection_metric":
        "brier_score",

    "additional_reporting_metrics": [
        "expected_calibration_error",
        "maximum_calibration_error",
        "accuracy",
        "macro_f1"
    ],

    "calibration_bins":
        10,

    "preserve_base_classifier":
        True,

    "preserve_preprocessing_pipeline":
        True,

    "fit_on_validation_only":
        True,

    "test_calibration_allowed":
        False,

    "evaluate_only_available_probabilities":
        True,

    "abstained_records_remain_abstained":
        True,

    "refit_selected_calibrator_on_full_validation":
        True,

    "threshold_selection_uses_cross_fitted_scores":
        True
}


# ============================================================
# THRESHOLD OPTIMIZATION POLICY
# ============================================================

THRESHOLD_POLICY = {
    "minimum_available_features": [
        1, 10, 20, 30, 40, 50
    ],

    "asana_confidence_thresholds": [
        0.00,
        0.50,
        0.60,
        0.70,
        0.80,
        0.90
    ],

    "correctness_right_thresholds": [
        0.50,
        0.60,
        0.70,
        0.80,
        0.90
    ],

    "correctness_wrong_thresholds": [
        0.50,
        0.60,
        0.70,
        0.80
    ],

    "minimum_asana_coverage":
        0.85,

    "minimum_correctness_coverage":
        0.65,

    "target_false_acceptance_rate":
        0.15,

    "maximum_preferred_asana_accuracy_drop":
        0.05,

    "primary_objective":
        "minimize_false_acceptance_rate",

    "secondary_objective":
        "maximize_full_cohort_macro_f1",

    "tertiary_objective":
        "maximize_prediction_coverage",

    "require_supported_predicted_asana":
        True,

    "reference_only_asana_correctness":
        "Unavailable",

    "insufficient_features_output":
        "Unavailable",

    "low_confidence_output":
        "Unavailable",

    "report_full_and_covered_metrics":
        True,

    "report_false_acceptance_and_wrong_abstention":
        True,

    "force_target_if_infeasible":
        False,

    "infeasible_policy":
        "report_constraint_tradeoffs",

    "test_threshold_selection_allowed":
        False
}


# ============================================================
# FEATURE AVAILABILITY ANALYSIS
# ============================================================

FEATURE_AVAILABILITY_BINS = [
    (0, 0),
    (1, 9),
    (10, 19),
    (20, 29),
    (30, 39),
    (40, 49),
    (50, 74),
    (75, 99),
    (100, 125)
]


# ============================================================
# EVALUATION POLICY
# ============================================================

EVALUATION_POLICY = {
    "abstention_id":
        ABSTENTION_ID,

    "asana_class_count":
        10,

    "correctness_class_count":
        2,

    "primary_classification_metric":
        "full_cohort_macro_f1",

    "secondary_classification_metric":
        "balanced_accuracy",

    "report_full_cohort_accuracy":
        True,

    "report_covered_accuracy":
        True,

    "report_prediction_coverage":
        True,

    "report_per_asana_metrics":
        True,

    "report_joint_accuracy":
        True,

    "report_confusion_matrices":
        True,

    "report_false_acceptance_rate":
        True,

    "false_acceptance_denominator":
        "all_actual_wrong_records",

    "report_covered_false_acceptance_rate":
        True,

    "report_wrong_recall":
        True,

    "report_right_recall":
        True,

    "report_class_specific_abstentions":
        True,

    "zero_division":
        0,

    "test_used_for_model_selection":
        False,

    "validation_results_are_development_estimates":
        True,

    "webcam_predictions_are_ground_truth":
        False,

    "clinical_safety_validated":
        False
}


# ============================================================
# COMPUTATIONAL POLICY
# ============================================================

COMPUTATIONAL_POLICY = {
    "maximum_threads":
        MAXIMUM_THREADS,

    "maximum_parallel_workers":
        2,

    "reuse_existing_classifiers":
        True,

    "reuse_fitted_preprocessing":
        True,

    "cache_validation_probabilities":
        True,

    "reuse_cached_validation_probabilities":
        True,

    "extensive_hyperparameter_search":
        False,

    "additional_classifier_fits_planned":
        0,

    "additional_preprocessing_fits_planned":
        0,

    "gpu_required":
        False,

    "mediapipe_reprocessing_required":
        False,

    "checkpointing_enabled":
        True,

    "preserve_historical_artifacts":
        True
}


# ============================================================
# FINAL FREEZE POLICY
# ============================================================

FINAL_FREEZE_POLICY = {
    "freeze_base_models":
        True,

    "freeze_calibration_parameters":
        True,

    "freeze_feature_threshold":
        True,

    "freeze_confidence_thresholds":
        True,

    "freeze_target_encoding":
        True,

    "freeze_supported_asana_policy":
        True,

    "freeze_evaluation_protocol":
        True,

    "freeze_before_test_evaluation":
        True,

    "modify_after_test_results":
        False,

    "independent_subject_validation_required":
        True
}


# ============================================================
# THRESHOLD CANDIDATE GENERATOR
# ============================================================

def generate_threshold_candidates():

    candidates = []

    combinations = product(
        THRESHOLD_POLICY[
            "minimum_available_features"
        ],

        THRESHOLD_POLICY[
            "asana_confidence_thresholds"
        ],

        THRESHOLD_POLICY[
            "correctness_right_thresholds"
        ],

        THRESHOLD_POLICY[
            "correctness_wrong_thresholds"
        ]
    )

    for index, values in enumerate(
        combinations,
        start=1
    ):

        (
            minimum_features,
            asana_threshold,
            right_threshold,
            wrong_threshold
        ) = values

        candidates.append({
            "candidate_id":
                f"TH{index:04d}",

            "minimum_available_features":
                minimum_features,

            "asana_confidence_threshold":
                asana_threshold,

            "correctness_right_threshold":
                right_threshold,

            "correctness_wrong_threshold":
                wrong_threshold
        })

    return candidates


# ============================================================
# DIRECTORY INITIALIZATION
# ============================================================

def initialize_directories():

    directories = [
        OPTIMIZATION_DATA_DIR,
        VALIDATION_CACHE_DIR,
        OPTIMIZATION_REPORT_DIR,
        BASELINE_REPORT_DIR,
        OPTIMIZATION_FIGURE_DIR,
        OPTIMIZED_MODEL_DIR
    ]

    for directory in directories:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# COMPLETE CONFIGURATION
# ============================================================

def get_optimization_configuration():

    return {
        "configuration_version":
            "1.0",

        "source_phase":
            "12.1",

        "random_state":
            RANDOM_STATE,

        "maximum_threads":
            MAXIMUM_THREADS,

        "asana_candidate_id":
            ASANA_CANDIDATE_ID,

        "correctness_candidate_id":
            CORRECTNESS_CANDIDATE_ID,

        "correctness_conditioning_mode":
            CORRECTNESS_CONDITIONING_MODE,

        "raw_predictors":
            RAW_PREDICTORS,

        "geometric_features":
            GEOMETRIC_FEATURES,

        "availability_masks":
            AVAILABILITY_MASKS,

        "asana_classes":
            ASANA_CLASSES,

        "correctness_classes":
            CORRECTNESS_CLASSES,

        "supported_asanas":
            SUPPORTED_ASANAS,

        "reference_only_asanas":
            REFERENCE_ONLY_ASANAS,

        "target_encoding":
            TARGET_ENCODING,

        "dataset_counts":
            DATASET_COUNTS,

        "historical_baseline":
            HISTORICAL_BASELINE,

        "calibration_policy":
            CALIBRATION_POLICY,

        "threshold_policy":
            THRESHOLD_POLICY,

        "feature_availability_bins":
            FEATURE_AVAILABILITY_BINS,

        "evaluation_policy":
            EVALUATION_POLICY,

        "computational_policy":
            COMPUTATIONAL_POLICY,

        "final_freeze_policy":
            FINAL_FREEZE_POLICY,

        "threshold_candidates":
            len(
                generate_threshold_candidates()
            ),

        "final_models_frozen":
            False,

        "test_records_analyzed":
            0
    }
