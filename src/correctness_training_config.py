
"""
Phase 11.1: Correctness classification configuration.

Defines the controlled experiment registry, frozen dataset
requirements and computational limits.

No model fitting is performed in this module.
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RANDOM_STATE = 42
N_JOBS = 2

TASK_NAME = "supervised_correctness"

EXPECTED_TRAINING_RECORDS = 4416
EXPECTED_VALIDATION_RECORDS = 955
EXPECTED_TEST_RECORDS = 915

EXPECTED_TRAINING_GROUPS = 3438

EXPECTED_RIGHT_RECORDS = 2238
EXPECTED_WRONG_RECORDS = 2178

EXPECTED_ZERO_FEATURE_RECORDS = 3

N_CLASSES = 2
N_CV_FOLDS = 3

N_GEOMETRIC_FEATURES = 125
N_AVAILABILITY_MASKS = 125
N_RAW_PREDICTORS = 250

MINIMUM_AVAILABLE_FEATURES = 1

CLASS_NAMES = ["Wrong", "Right"]

TARGET_ENCODING = {
    "Wrong": 0,
    "Right": 1
}

SUPPORTED_ASANAS = [
    "Anantasana",
    "Ardhakati Chakrasana",
    "Bhujangasana",
    "Kati Chakrasana",
    "Marjariasana",
    "Parvatasana",
    "Tadasana",
    "Vajrasana"
]

REFERENCE_ONLY_ASANAS = [
    "Sarvangasana",
    "Viparita Karani"
]

ASANA_CLASSES = sorted(
    SUPPORTED_ASANAS + REFERENCE_ONLY_ASANAS
)

ASANA_COMPLETION_DIR = (
    PROJECT_ROOT
    / "results/reports/asana/completion"
)

ASANA_COMPLETION_SUMMARY = (
    ASANA_COMPLETION_DIR
    / "asana_phase_completion_summary.json"
)

CORRECTNESS_HANDOVER = (
    ASANA_COMPLETION_DIR
    / "correctness_training_handover.json"
)

CORRECTNESS_POLICY = (
    ASANA_COMPLETION_DIR
    / "correctness_training_policy.json"
)

CONFIG_DIR = (
    PROJECT_ROOT
    / "data/model_training/correctness"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "results/reports/correctness"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models/correctness"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "results/figures/correctness/configuration"
)

CONFIG_PATH = (
    CONFIG_DIR
    / "experiment_configuration.json"
)

SUMMARY_PATH = (
    REPORT_DIR
    / "correctness_training_configuration_summary.json"
)

HANDOVER_PATH = (
    REPORT_DIR
    / "correctness_training_configuration_handover.json"
)


# ============================================================
# CLASSIFIER REGISTRY
# ============================================================

CLASSIFIER_REGISTRY = {

    "DUMMY": {
        "name": "Dummy Classifier",
        "native_nan_support": False,
        "diagnostic_only": True
    },

    "LR": {
        "name": "Logistic Regression",
        "native_nan_support": False,
        "diagnostic_only": False
    },

    "RF": {
        "name": "Random Forest",
        "native_nan_support": False,
        "diagnostic_only": False
    },

    "ET": {
        "name": "Extra Trees",
        "native_nan_support": False,
        "diagnostic_only": False
    },

    "SVM": {
        "name": "Support Vector Machine",
        "native_nan_support": False,
        "diagnostic_only": False
    },

    "HGB": {
        "name": "Histogram Gradient Boosting",
        "native_nan_support": True,
        "diagnostic_only": False
    },

    "XGB": {
        "name": "XGBoost",
        "native_nan_support": True,
        "diagnostic_only": False
    }

}


# ============================================================
# CONTROLLED EXPERIMENT CONFIGURATION
# ============================================================

def experiment(
    experiment_id,
    phase,
    family,
    pipeline_id,
    parameters,
    imbalance_strategy="none",
    diagnostic_only=False
):

    return {

        "experiment_id": experiment_id,

        "phase": phase,

        "family": family,

        "pipeline_id": pipeline_id,

        "parameters": parameters,

        "imbalance_strategy": imbalance_strategy,

        "diagnostic_only": diagnostic_only,

        "scope": "global",

        "cv_folds": N_CV_FOLDS,

        "expected_classifier_fits": N_CV_FOLDS,

        "random_state": RANDOM_STATE

    }


EXPERIMENTS = [

    # --------------------------------------------------------
    # PHASE 11.3: BASELINES
    # --------------------------------------------------------

    experiment(
        "CB001", "11.3", "DUMMY", "P03",
        {"strategy": "most_frequent"},
        diagnostic_only=True
    ),

    experiment(
        "CB002", "11.3", "LR", "P03",
        {"C": 1.0, "max_iter": 500},
        diagnostic_only=True
    ),

    experiment(
        "CB003", "11.3", "LR", "P09",
        {"C": 1.0, "max_iter": 500}
    ),

    # --------------------------------------------------------
    # PHASE 11.4: LOGISTIC REGRESSION
    # --------------------------------------------------------

    experiment(
        "CLR001", "11.4", "LR", "P05",
        {"C": 0.1, "max_iter": 500}
    ),

    experiment(
        "CLR002", "11.4", "LR", "P05",
        {"C": 1.0, "max_iter": 500}
    ),

    # --------------------------------------------------------
    # PHASE 11.5: RANDOM FOREST
    # --------------------------------------------------------

    experiment(
        "CRF001", "11.5", "RF", "P04",
        {
            "n_estimators": 100,
            "max_depth": 15,
            "min_samples_leaf": 1
        }
    ),

    experiment(
        "CRF002", "11.5", "RF", "P04",
        {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_leaf": 3
        }
    ),

    # --------------------------------------------------------
    # PHASE 11.5: EXTRA TREES
    # --------------------------------------------------------

    experiment(
        "CET001", "11.5", "ET", "P04",
        {
            "n_estimators": 100,
            "max_depth": 15,
            "min_samples_leaf": 1
        }
    ),

    experiment(
        "CET002", "11.5", "ET", "P04",
        {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_leaf": 3
        }
    ),

    # --------------------------------------------------------
    # PHASE 11.6: SVM
    # --------------------------------------------------------

    experiment(
        "CSVM001", "11.6", "SVM", "P05",
        {
            "C": 1.0,
            "kernel": "rbf",
            "gamma": "scale",
            "probability": False,
            "cache_size": 128
        }
    ),

    experiment(
        "CSVM002", "11.6", "SVM", "P05",
        {
            "C": 10.0,
            "kernel": "rbf",
            "gamma": "scale",
            "probability": False,
            "cache_size": 128
        }
    ),

    # --------------------------------------------------------
    # PHASE 11.7: HISTOGRAM GRADIENT BOOSTING
    # --------------------------------------------------------

    experiment(
        "CHGB001", "11.7", "HGB", "P02",
        {
            "learning_rate": 0.1,
            "max_iter": 100,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
            "max_bins": 64,
            "early_stopping": False
        }
    ),

    experiment(
        "CHGB002", "11.7", "HGB", "P01",
        {
            "learning_rate": 0.1,
            "max_iter": 100,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
            "max_bins": 64,
            "early_stopping": False
        }
    ),

    # --------------------------------------------------------
    # PHASE 11.8: XGBOOST
    # --------------------------------------------------------

    experiment(
        "CXGB001", "11.8", "XGB", "P02",
        {
            "n_estimators": 100,
            "max_depth": 4,
            "learning_rate": 0.1,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "max_bin": 64,
            "tree_method": "hist",
            "objective": "binary:logistic",
            "eval_metric": "logloss"
        }
    ),

    experiment(
        "CXGB002", "11.8", "XGB", "P02",
        {
            "n_estimators": 100,
            "max_depth": 3,
            "learning_rate": 0.1,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "max_bin": 64,
            "tree_method": "hist",
            "objective": "binary:logistic",
            "eval_metric": "logloss"
        }
    )

]


# ============================================================
# EVALUATION POLICY
# ============================================================

EVALUATION_POLICY = {

    "primary_metric": "full_macro_f1",

    "secondary_metric": "full_balanced_accuracy",

    "report_accuracy": True,

    "report_wrong_recall": True,

    "report_wrong_precision": True,

    "report_right_recall": True,

    "report_false_acceptance_rate": True,

    "report_per_asana_metrics": True,

    "report_prediction_coverage": True,

    "report_abstentions": True,

    "report_covered_record_metrics": True,

    "report_roc_auc_when_available": True,

    "cv_standard_deviation_ddof": 1,

    "abstention_label": -1,

    "test_model_selection_allowed": False

}


COMPUTATIONAL_POLICY = {

    "maximum_parallel_workers": 2,

    "maximum_threads_per_sequential_fit": 2,

    "parallel_experiment_execution": False,

    "gpu_required": False,

    "checkpointing_enabled": True,

    "preprocessing_cache_enabled": True,

    "permanent_resampling_allowed": False,

    "default_imbalance_strategy": "none",

    "reuse_existing_feature_matrices": True,

    "maximum_global_experiments": len(EXPERIMENTS),

    "planned_global_cv_fits": sum(
        item["expected_classifier_fits"]
        for item in EXPERIMENTS
    ),

    "additional_conditioned_experiments_deferred": True

}


def get_experiment_configuration():

    return {

        "phase": "11.1",

        "task": TASK_NAME,

        "random_state": RANDOM_STATE,

        "class_names": CLASS_NAMES,

        "target_encoding": TARGET_ENCODING,

        "supported_asanas": SUPPORTED_ASANAS,

        "reference_only_asanas": REFERENCE_ONLY_ASANAS,

        "dataset": {

            "training_records": EXPECTED_TRAINING_RECORDS,

            "validation_records": EXPECTED_VALIDATION_RECORDS,

            "test_records": EXPECTED_TEST_RECORDS,

            "training_groups": EXPECTED_TRAINING_GROUPS,

            "training_right_records": EXPECTED_RIGHT_RECORDS,

            "training_wrong_records": EXPECTED_WRONG_RECORDS

        },

        "features": {

            "geometric_features": N_GEOMETRIC_FEATURES,

            "availability_masks": N_AVAILABILITY_MASKS,

            "raw_predictors": N_RAW_PREDICTORS,

            "minimum_available_features":
                MINIMUM_AVAILABLE_FEATURES

        },

        "cross_validation": {

            "folds": N_CV_FOLDS,

            "preserve_frozen_assignments": True,

            "fit_preprocessing_inside_folds": True,

            "shared_per_asana_fold_assignments": True

        },

        "classifier_registry": CLASSIFIER_REGISTRY,

        "experiments": EXPERIMENTS,

        "evaluation_policy": EVALUATION_POLICY,

        "computational_policy": COMPUTATIONAL_POLICY,

        "conditioned_classification": {

            "enabled_for_future_comparison": True,

            "configuration_deferred_until_global_cv": True,

            "reference_only_supervised_prediction_allowed":
                False

        }

    }
