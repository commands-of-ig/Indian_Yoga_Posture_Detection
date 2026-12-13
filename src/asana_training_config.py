
"""
Phase 10.1 - Asana Recognition Training Configuration.

Defines classifier candidates, experiment settings,
evaluation metrics and output directories.

Does not train classifiers or modify frozen configuration.
"""

from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)
from sklearn.svm import SVC

from config import PROJECT_ROOT


# ============================================================
# 1. GENERAL CONFIGURATION
# ============================================================

RANDOM_STATE = 42

N_JOBS = 2

TASK_NAME = "asana"

EXPECTED_TRAINING_RECORDS = 4515

EXPECTED_VALIDATION_RECORDS = 975

EXPECTED_TEST_RECORDS = 939

EXPECTED_TRAINING_GROUPS = 3533

N_CLASSES = 10

N_CV_FOLDS = 5

N_GEOMETRIC_FEATURES = 125

N_AVAILABILITY_MASKS = 125

N_RAW_PREDICTORS = 250

MINIMUM_AVAILABLE_FEATURES = 1


# ============================================================
# 2. DIRECTORY CONFIGURATION
# ============================================================

DATA_DIR = PROJECT_ROOT / "data"

RESULTS_DIR = PROJECT_ROOT / "results"

ASANA_MODEL_DIR = (
    PROJECT_ROOT / "models" / "asana"
)

ASANA_TRAINING_DATA_DIR = (
    DATA_DIR / "model_training" / "asana"
)

ASANA_REPORTS_DIR = (
    RESULTS_DIR / "reports" / "asana"
)

ASANA_FIGURES_DIR = (
    RESULTS_DIR / "figures" / "asana"
)

ASANA_EXPERIMENTS_DIR = (
    RESULTS_DIR / "experiments" / "asana"
)

PHASE_9_SUMMARY_PATH = (
    RESULTS_DIR / "reports"
    / "model_preparation_completion_summary.json"
)

PHASE_9_HANDOVER_PATH = (
    RESULTS_DIR / "reports"
    / "model_training_handover.json"
)

EXPERIMENT_CONFIGURATION_PATH = (
    ASANA_TRAINING_DATA_DIR
    / "experiment_configuration.json"
)

CLASSIFIER_REGISTRY_PATH = (
    ASANA_REPORTS_DIR
    / "asana_classifier_registry.csv"
)

EXPERIMENT_PLAN_PATH = (
    ASANA_REPORTS_DIR
    / "asana_experiment_plan.csv"
)

INTEGRITY_CHECKS_PATH = (
    ASANA_REPORTS_DIR
    / "asana_training_integrity_checks.csv"
)

CONFIGURATION_SUMMARY_PATH = (
    ASANA_REPORTS_DIR
    / "asana_training_configuration_summary.json"
)

CONFIGURATION_HANDOVER_PATH = (
    ASANA_REPORTS_DIR
    / "asana_training_configuration_handover.json"
)


# ============================================================
# 3. ASANA CLASSES
# ============================================================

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

REFERENCE_ONLY_CORRECTNESS_ASANAS = [
    "Sarvangasana",
    "Viparita Karani"
]


# ============================================================
# 4. EVALUATION CONFIGURATION
# ============================================================

PRIMARY_METRIC = "macro_f1"

SECONDARY_METRIC = "balanced_accuracy"

EVALUATION_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "matthews_correlation_coefficient",
    "per_class_precision",
    "per_class_recall",
    "per_class_f1",
    "confusion_matrix",
    "prediction_coverage",
    "abstention_rate",
    "fit_time_seconds",
    "prediction_time_seconds"
]


# ============================================================
# 5. CLASSIFIER REGISTRY
# ============================================================

CLASSIFIER_REGISTRY = {

    "M01": {
        "name": "DummyClassifier",
        "family": "baseline",
        "parameters": {
            "strategy": "most_frequent",
            "random_state": RANDOM_STATE
        },
        "default_pipeline": "P03",
        "default_imbalance": "none",
        "native_nan_enabled": False,
        "scaling_recommended": False,
        "training_phase": "10.3"
    },

    "M02": {
        "name": "LogisticRegression",
        "family": "linear",
        "parameters": {
            "C": 1.0,
            "max_iter": 2000,
            "solver": "lbfgs",
            "random_state": RANDOM_STATE
        },
        "default_pipeline": "P05",
        "default_imbalance": "none",
        "native_nan_enabled": False,
        "scaling_recommended": True,
        "training_phase": "10.4"
    },

    "M03": {
        "name": "RandomForestClassifier",
        "family": "bagging",
        "parameters": {
            "n_estimators": 200,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "random_state": RANDOM_STATE,
            "n_jobs": N_JOBS
        },
        "default_pipeline": "P04",
        "default_imbalance": "none",
        "native_nan_enabled": False,
        "scaling_recommended": False,
        "training_phase": "10.5"
    },

    "M04": {
        "name": "ExtraTreesClassifier",
        "family": "randomized_ensemble",
        "parameters": {
            "n_estimators": 200,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "random_state": RANDOM_STATE,
            "n_jobs": N_JOBS
        },
        "default_pipeline": "P04",
        "default_imbalance": "none",
        "native_nan_enabled": False,
        "scaling_recommended": False,
        "training_phase": "10.6"
    },

    "M05": {
        "name": "SVC",
        "family": "kernel",
        "parameters": {
            "C": 1.0,
            "kernel": "rbf",
            "gamma": "scale",
            "probability": False,
            "random_state": RANDOM_STATE
        },
        "default_pipeline": "P05",
        "default_imbalance": "none",
        "native_nan_enabled": False,
        "scaling_recommended": True,
        "training_phase": "10.7"
    },

    "M06": {
        "name": "HistGradientBoostingClassifier",
        "family": "gradient_boosting",
        "parameters": {
            "learning_rate": 0.1,
            "max_iter": 150,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "random_state": RANDOM_STATE
        },
        "default_pipeline": "P01",
        "default_imbalance": "none",
        "native_nan_enabled": True,
        "scaling_recommended": False,
        "training_phase": "10.8"
    },

    "M07": {
        "name": "XGBClassifier",
        "family": "gradient_boosting",
        "parameters": {
            "objective": "multi:softprob",
            "num_class": N_CLASSES,
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_lambda": 1.0,
            "tree_method": "hist",
            "eval_metric": "mlogloss",
            "random_state": RANDOM_STATE,
            "n_jobs": N_JOBS
        },
        "default_pipeline": "P01",
        "default_imbalance": "none",
        "native_nan_enabled": True,
        "scaling_recommended": False,
        "training_phase": "10.9"
    }
}


# ============================================================
# 6. CLASSIFIER FACTORY
# ============================================================

def build_classifier(
    model_id,
    parameter_overrides=None
):

    if model_id not in CLASSIFIER_REGISTRY:

        raise ValueError(
            f"Unknown classifier ID: {model_id}"
        )

    parameters = CLASSIFIER_REGISTRY[
        model_id
    ]["parameters"].copy()

    if parameter_overrides:

        parameters.update(
            parameter_overrides
        )

    constructors = {
        "M01": DummyClassifier,
        "M02": LogisticRegression,
        "M03": RandomForestClassifier,
        "M04": ExtraTreesClassifier,
        "M05": SVC,
        "M06": HistGradientBoostingClassifier
    }

    if model_id == "M07":

        from xgboost import XGBClassifier

        return XGBClassifier(
            **parameters
        )

    return constructors[
        model_id
    ](**parameters)


# ============================================================
# 7. EXPERIMENT POLICIES
# ============================================================

IMBALANCE_STRATEGIES = [
    "none",
    "balanced_weights",
    "random_oversampling"
]

EXPERIMENT_POLICY = {

    "random_state": RANDOM_STATE,

    "cross_validation_folds": N_CV_FOLDS,

    "primary_metric": PRIMARY_METRIC,

    "secondary_metric": SECONDARY_METRIC,

    "fit_preprocessing_inside_cv_folds": True,

    "fit_feature_selection_inside_cv_folds": True,

    "apply_imbalance_inside_cv_folds": True,

    "preserve_original_heldout_distribution": True,

    "use_original_validation_for_shortlist": True,

    "use_test_for_model_selection": False,

    "use_test_for_threshold_selection": False,

    "minimum_available_features":
        MINIMUM_AVAILABLE_FEATURES,

    "preserve_zero_feature_records": True,

    "abstain_on_zero_feature_inference": True,

    "report_abstentions_in_full_cohort_metrics": True,

    "report_covered_record_metrics_separately": True,

    "report_per_class_coverage": True,

    "report_per_class_metrics": True,

    "compare_on_identical_folds": True,

    "include_dummy_baseline": True,

    "include_mask_only_baseline": True,

    "include_geometry_only_baseline": True,

    "include_combined_predictor_baseline": True,

    "maximum_parallel_workers": N_JOBS,

    "shortlist_size": 3,

    "final_model_selected": False,

    "final_threshold_selected": False
}


# ============================================================
# 8. CREATE OUTPUT DIRECTORIES
# ============================================================

def create_training_directories():

    directories = [
        ASANA_MODEL_DIR,
        ASANA_TRAINING_DATA_DIR,
        ASANA_REPORTS_DIR,
        ASANA_FIGURES_DIR,
        ASANA_EXPERIMENTS_DIR
    ]

    for directory in directories:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


if __name__ == "__main__":

    create_training_directories()

    print("Asana training configuration loaded.")

    print(
        "Classifier candidates:",
        len(CLASSIFIER_REGISTRY)
    )

    print(
        "Cross-validation folds:",
        N_CV_FOLDS
    )
