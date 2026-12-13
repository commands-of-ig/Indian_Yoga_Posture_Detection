"""
Phase 10.10: Optimized Preprocessing and Imbalance Comparison
Project: Indian Yoga Posture Detection

Computational policy:
    - Maximum two classifier families
    - Maximum four additional experiments
    - Maximum twenty additional classifier fits
    - Maximum two CPU threads
    - Fold-level checkpointing
    - Fold-specific preprocessing caching
    - No random oversampling
    - No validation or test partition usage
"""

# ============================================================
# 1. CPU RESOURCE CONFIGURATION
# ============================================================

import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS"
):
    os.environ[variable] = "2"


# ============================================================
# 2. IMPORT LIBRARIES
# ============================================================

import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import scipy
import xgboost

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score
)

from model_ready_dataset import (
    ModelReadyDatasetLoader
)

from asana_strategy_comparison_engine import (
    require,
    build_classifier,
    select_families,
    generate_experiments,
    AsanaStrategyComparisonEngine
)


# ============================================================
# 3. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

ASANA_DIR = (
    PROJECT_ROOT
    / "results/reports/asana"
)

PREVIOUS_DIR = (
    ASANA_DIR
    / "xgboost"
)

REPORT_DIR = (
    ASANA_DIR
    / "strategy_comparison"
)

CHECKPOINT_DIR = (
    REPORT_DIR
    / "checkpoints"
)

SUMMARY_PATH = (
    REPORT_DIR
    / "asana_strategy_comparison_summary.json"
)

HANDOVER_PATH = (
    REPORT_DIR
    / "asana_strategy_comparison_handover.json"
)

PLAN_PATH = (
    REPORT_DIR
    / "strategy_experiment_plan.json"
)


# ============================================================
# 4. CONSTANTS
# ============================================================

RANDOM_STATE = 42

N_JOBS = 2

TRAINING_RECORDS = 4515

CLASS_COUNT = 10

RAW_PREDICTORS = 250

GEOMETRIC_FEATURES = 125

AVAILABILITY_MASKS = 125

CV_FOLDS = 5

MAX_FAMILIES = 2

MAX_EXPERIMENTS = 4

MAX_CLASSIFIER_FITS = 20

ZERO_FEATURE_RECORDS = 3

EXHAUSTIVE_FIT_COUNT = 6 * 12 * 3 * 5


# ============================================================
# 5. HISTORICAL REPORT REGISTRY
# ============================================================

HISTORICAL_REPORTS = {

    "LR": {
        "directory":
            "logistic_regression",

        "handover":
            "asana_logistic_regression_handover.json",

        "registry":
            "logistic_regression_experiment_registry",

        "comparison":
            "logistic_regression_comparison.csv"
    },

    "RF": {
        "directory":
            "random_forest",

        "handover":
            "asana_random_forest_handover.json",

        "registry":
            "random_forest_experiment_registry",

        "comparison":
            "random_forest_comparison.csv"
    },

    "ET": {
        "directory":
            "extra_trees",

        "handover":
            "asana_extra_trees_handover.json",

        "registry":
            "extra_trees_experiment_registry",

        "comparison":
            "extra_trees_comparison.csv"
    },

    "SVM": {
        "directory":
            "svm",

        "handover":
            "asana_svm_handover.json",

        "registry":
            "svm_experiment_registry",

        "comparison":
            "svm_comparison.csv"
    },

    "HGB": {
        "directory":
            "histogram_gradient_boosting",

        "handover":
            "asana_hgb_handover.json",

        "registry":
            "hgb_experiment_registry",

        "comparison":
            "hgb_comparison.csv"
    },

    "XGB": {
        "directory":
            "xgboost",

        "handover":
            "asana_xgboost_handover.json",

        "registry":
            "xgboost_experiment_registry",

        "comparison":
            "xgboost_comparison.csv"
    }
}


# ============================================================
# 6. RANKING CONFIGURATION
# ============================================================

RANKING_COLUMNS = [
    "cv_macro_f1_mean",
    "cv_balanced_accuracy_mean",
    "cv_macro_f1_std",
    "experiment_id"
]

RANKING_ORDER = [
    False,
    False,
    True,
    True
]


# ============================================================
# 7. JSON SERIALIZATION UTILITIES
# ============================================================

def make_json_safe(value):

    if isinstance(value, dict):

        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):

        return make_json_safe(
            value.tolist()
        )

    if isinstance(value, np.generic):

        return make_json_safe(
            value.item()
        )

    if isinstance(value, Path):

        return str(value)

    if isinstance(value, float):

        if np.isnan(value):

            return "nan"

        if np.isposinf(value):

            return "inf"

        if np.isneginf(value):

            return "-inf"

    if value is pd.NA:

        return None

    return value


def read_json(path):

    path = Path(path)

    require(
        path.is_file(),
        f"JSON file missing: {path}"
    )

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def write_json(path, payload):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(
        ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            make_json_safe(payload),
            file,
            indent=4,
            allow_nan=False
        )

    os.replace(
        temporary_path,
        path
    )


# ============================================================
# 8. HASH AND FILE UTILITIES
# ============================================================

def sha256_file(path):

    path = Path(path)

    require(
        path.is_file(),
        f"Cannot hash missing file: {path}"
    )

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def relative_path(path):

    return Path(path).resolve().relative_to(
        PROJECT_ROOT
    ).as_posix()


def merge_registry(destination, source):

    require(
        isinstance(source, dict),
        "Invalid hash registry."
    )

    for filename, digest in source.items():

        normalized_filename = str(
            filename
        ).replace("\\", "/")

        if normalized_filename in destination:

            require(
                destination[normalized_filename]
                == digest,
                (
                    "Conflicting protected hash: "
                    f"{normalized_filename}"
                )
            )

        destination[
            normalized_filename
        ] = digest


def verify_hash_registry(registry):

    for filename, expected_hash in registry.items():

        path = PROJECT_ROOT / filename

        require(
            path.is_file(),
            f"Missing protected artifact: {filename}"
        )

        require(
            sha256_file(path) == expected_hash,
            f"Protected artifact changed: {filename}"
        )

    return len(registry)


def save_csv(frame, path, **kwargs):

    path = Path(path)

    temporary_path = path.with_suffix(
        ".tmp"
    )

    frame.to_csv(
        temporary_path,
        **kwargs
    )

    os.replace(
        temporary_path,
        path
    )


# ============================================================
# 9. VERIFY PHASE 10.9 PREREQUISITES
# ============================================================

def verify_previous_phase():

    previous_summary_path = (
        PREVIOUS_DIR
        / "asana_xgboost_summary.json"
    )

    previous_handover_path = (
        PREVIOUS_DIR
        / "asana_xgboost_handover.json"
    )

    require(
        previous_summary_path.is_file(),
        "Complete Phase 10.9 XGBoost training first."
    )

    require(
        previous_handover_path.is_file(),
        "Phase 10.9 handover is missing."
    )

    previous = read_json(
        previous_summary_path
    )

    handover = read_json(
        previous_handover_path
    )

    checks = {

        "previous_phase":
            previous["phase"] == "10.9",

        "xgboost_training_completed":
            previous["xgboost_training_completed"],

        "ready_for_phase_10_10":
            previous["ready_for_phase_10_10"],

        "handover_destination":
            handover["destination_phase"] == "10.10",

        "handover_ready":
            handover["ready_for_phase_10_10"],

        "correct_task":
            handover["task"] == "asana",

        "training_partition":
            previous["analysis_partition"] == "train",

        "training_records":
            previous["training_records"]
            == TRAINING_RECORDS,

        "asana_classes":
            previous["asana_classes"]
            == CLASS_COUNT,

        "raw_predictors":
            previous["raw_predictors"]
            == RAW_PREDICTORS,

        "valid_xgboost_experiment_count":
            previous["xgboost_experiments"] > 0,

        "cv_folds":
            previous["cv_folds"] == CV_FOLDS,

        "cv_std_convention":
            previous["cv_std_ddof"] == 1,

        "completed_classifier_fits":
            previous["classifier_fits_completed"]
            == previous["classifier_fits_expected"]
            == previous["xgboost_experiments"] * CV_FOLDS,

        "native_nan_support":
            previous["native_nan_support_verified"],

        "complete_oof_predictions":
            previous["oof_predictions_complete"],

        "oof_prediction_rows":
            previous["oof_prediction_rows"]
            == previous["xgboost_experiments"]
            * TRAINING_RECORDS,

        "zero_group_leakage":
            previous["group_leakage"] == 0,

        "independent_accuracy":
            previous["independent_accuracy_verified"],

        "independent_macro_f1":
            previous["independent_macro_f1_verified"],

        "independent_balanced_accuracy":
            previous[
                "independent_balanced_accuracy_verified"
            ],

        "independent_coverage":
            previous["independent_coverage_verified"],

        "training_matrix_preserved":
            previous["original_training_matrix_preserved"],

        "targets_preserved":
            previous["original_targets_preserved"],

        "groups_preserved":
            previous[
                "original_similarity_groups_preserved"
            ],

        "folds_preserved":
            previous["original_cv_assignments_preserved"],

        "fold_specific_preprocessing":
            previous["preprocessing_fitted_inside_cv_folds"],

        "fold_specific_imbalance":
            previous["imbalance_handling_inside_cv_folds"],

        "validation_untouched":
            previous["validation_records_analyzed"] == 0,

        "test_untouched":
            previous["test_records_analyzed"] == 0,

        "test_selection_disabled":
            not previous["test_used_for_model_selection"],

        "no_final_model":
            not previous["final_model_selected"],

        "no_permanent_models":
            previous["permanent_models_saved"] == 0,

        "protected_artifacts_unchanged":
            previous["protected_artifacts_unchanged"],

        "primary_metric":
            handover["primary_metric"] == "full_macro_f1",

        "secondary_metric":
            handover["secondary_metric"]
            == "full_balanced_accuracy",

        "availability_gate":
            handover["minimum_available_features"] == 1
    }

    print("\nPREVIOUS PHASE VERIFICATION")

    for name, passed in checks.items():

        require(
            passed,
            f"Previous phase verification failed: {name}"
        )

        print("[PASS]", name)

    protected_registry = {}

    for source in (

        handover["protected_artifact_sha256"],

        handover["source_code_sha256"],

        handover["xgboost_report_sha256"],

        previous["output_report_sha256"]
    ):

        merge_registry(
            protected_registry,
            source
        )

    protected_registry[
        relative_path(previous_summary_path)
    ] = sha256_file(
        previous_summary_path
    )

    protected_count = verify_hash_registry(
        protected_registry
    )

    print(
        "[PASS] Protected artifacts:",
        protected_count
    )

    print(
        "[PASS] Previous phase checks:",
        f"{len(checks)}/{len(checks)}"
    )

    return (
        previous,
        handover,
        protected_registry,
        len(checks)
    )


# ============================================================
# 10. NORMALIZE HISTORICAL REPORT COLUMNS
# ============================================================

def normalize_historical_report(frame):

    frame = frame.copy()

    aliases = {

        "pooled_accuracy":
            "full_accuracy",

        "pooled_macro_f1":
            "full_macro_f1",

        "pooled_balanced_accuracy":
            "full_balanced_accuracy"
    }

    for old_column, new_column in aliases.items():

        if (
            new_column not in frame.columns
            and old_column in frame.columns
        ):

            frame[new_column] = frame[
                old_column
            ]

    required_columns = [

        "experiment_id",

        "model_name",

        "pipeline_id",

        "imbalance_strategy",

        "predictor_count",

        "cv_macro_f1_mean",

        "cv_macro_f1_std",

        "cv_balanced_accuracy_mean",

        "full_accuracy",

        "full_macro_f1",

        "full_balanced_accuracy",

        "prediction_coverage",

        "fit_time_seconds"
    ]

    missing_columns = [

        column

        for column in required_columns

        if column not in frame.columns
    ]

    require(
        not missing_columns,
        (
            "Historical report missing columns: "
            f"{missing_columns}"
        )
    )

    numeric_columns = [

        "predictor_count",

        "cv_macro_f1_mean",

        "cv_macro_f1_std",

        "cv_balanced_accuracy_mean",

        "full_accuracy",

        "full_macro_f1",

        "full_balanced_accuracy",

        "prediction_coverage",

        "fit_time_seconds"
    ]

    for column in numeric_columns:

        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise"
        )

        require(
            np.isfinite(
                frame[column].to_numpy()
            ).all(),
            f"Invalid historical metric: {column}"
        )

    return frame


# ============================================================
# 11. LOAD HISTORICAL EXPERIMENTS
# ============================================================

def load_historical_configurations(
    protected_registry
):

    configurations = []

    comparison_frames = []

    print("\nHISTORICAL EXPERIMENT REUSE")

    for family, information in (
        HISTORICAL_REPORTS.items()
    ):

        directory = (
            ASANA_DIR
            / information["directory"]
        )

        handover_path = (
            directory
            / information["handover"]
        )

        comparison_path = (
            directory
            / information["comparison"]
        )

        require(
            handover_path.is_file(),
            f"Missing historical handover: {handover_path}"
        )

        require(
            comparison_path.is_file(),
            f"Missing historical comparison: {comparison_path}"
        )

        for path in (
            handover_path,
            comparison_path
        ):

            require(
                relative_path(path)
                in protected_registry,
                f"Historical file not protected: {path}"
            )

        historical_handover = read_json(
            handover_path
        )

        registry = historical_handover[
            information["registry"]
        ]

        require(
            isinstance(registry, dict),
            f"Unexpected registry format: {family}"
        )

        comparison = pd.read_csv(
            comparison_path
        )

        comparison = normalize_historical_report(
            comparison
        )

        require(
            comparison["experiment_id"].is_unique,
            f"Duplicate experiment IDs: {family}"
        )

        require(
            set(comparison["experiment_id"])
            == set(registry),
            f"Registry/report mismatch: {family}"
        )

        for experiment_id, specification in (
            registry.items()
        ):

            specification = dict(
                specification
            )

            specification.update({

                "family":
                    family,

                "experiment_id":
                    experiment_id,

                "parent_experiment_id":
                    experiment_id
            })

            configurations.append(
                specification
            )

        comparison["family"] = family

        comparison["result_origin"] = (
            "historical_reused"
        )

        comparison_frames.append(
            comparison
        )

        print(
            f"[REUSE] {family}: "
            f"{len(registry)} historical experiments"
        )

    historical = pd.concat(
        comparison_frames,
        ignore_index=True,
        sort=False
    )

    require(
        historical["experiment_id"].is_unique,
        "Duplicate historical experiment IDs."
    )

    require(
        historical["family"].nunique()
        == len(HISTORICAL_REPORTS),
        "Incomplete historical classifier families."
    )

    print(
        "[PASS] Total historical experiments:",
        len(historical)
    )

    return (
        configurations,
        historical
    )


# ============================================================
# 12. INDEPENDENT METRIC CALCULATION
# ============================================================

def independent_metrics(
    y_true,
    y_pred
):

    y_true = np.asarray(
        y_true,
        dtype=np.int64
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.int64
    )

    return {

        "full_accuracy":
            float(
                accuracy_score(
                    y_true,
                    y_pred
                )
            ),

        "full_macro_f1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    labels=np.arange(CLASS_COUNT),
                    average="macro",
                    zero_division=0
                )
            ),

        "full_balanced_accuracy":
            float(
                recall_score(
                    y_true,
                    y_pred,
                    labels=np.unique(y_true),
                    average="macro",
                    zero_division=0
                )
            ),

        "prediction_coverage":
            float(
                np.mean(y_pred != -1)
            )
    }


# ============================================================
# 13. VALIDATE NEW EXPERIMENT
# ============================================================

def validate_experiment(
    result,
    dataset
):

    summary = result["summary"]

    oof = result["oof_predictions"]

    folds = result["fold_metrics"]

    experiment_id = summary[
        "experiment_id"
    ]

    require(
        len(oof) == TRAINING_RECORDS,
        "Incomplete OOF predictions."
    )

    require(
        oof["sha256"].is_unique,
        "Duplicate OOF hashes."
    )

    require(
        oof["assignment_count"].eq(1).all(),
        "Invalid OOF assignment counts."
    )

    require(
        oof["experiment_id"].eq(
            experiment_id
        ).all(),
        "Incorrect OOF experiment ID."
    )

    expected = {

        "row_index":
            np.arange(TRAINING_RECORDS),

        "actual_id":
            dataset["y"],

        "fold":
            dataset["folds"],

        "sha256":
            dataset["metadata"]["sha256"].to_numpy(),

        "similarity_group_id":
            dataset["groups"],

        "available_features":
            dataset["available_features"]
    }

    for column, values in expected.items():

        require(
            np.array_equal(
                oof[column].to_numpy(),
                values
            ),
            f"OOF identity mismatch: {column}"
        )

    y_true = oof[
        "actual_id"
    ].to_numpy(dtype=np.int64)

    y_pred = oof[
        "predicted_id"
    ].to_numpy(dtype=np.int64)

    require(
        np.isin(
            y_pred,
            np.arange(-1, CLASS_COUNT)
        ).all(),
        "Invalid predicted labels."
    )

    require(
        np.array_equal(
            y_pred == -1,
            dataset["available_features"] == 0
        ),
        "Abstention gate changed."
    )

    require(
        int(np.sum(y_pred == -1))
        == ZERO_FEATURE_RECORDS,
        "Unexpected abstention count."
    )

    require(
        oof.groupby(
            "similarity_group_id"
        )["fold"].nunique().max() == 1,
        "OOF group leakage detected."
    )

    metrics = independent_metrics(
        y_true,
        y_pred
    )

    for metric, value in metrics.items():

        require(
            np.isclose(
                summary[metric],
                value,
                rtol=1e-8,
                atol=1e-10
            ),
            f"Independent metric mismatch: {metric}"
        )

    require(
        len(folds) == CV_FOLDS,
        "Incomplete fold metrics."
    )

    require(
        set(folds["fold"])
        == set(np.unique(dataset["folds"])),
        "Incorrect fold identifiers."
    )

    require(
        folds["fold"].is_unique,
        "Duplicate fold metrics."
    )

    require(
        len(result["fold_per_class"])
        == CV_FOLDS * CLASS_COUNT,
        "Incomplete fold per-class metrics."
    )

    require(
        len(result["pooled_per_class"])
        == CLASS_COUNT,
        "Incomplete pooled per-class metrics."
    )

    for _, row in folds.iterrows():

        mask = (
            oof["fold"].to_numpy()
            == int(row["fold"])
        )

        fold_metrics = independent_metrics(
            y_true[mask],
            y_pred[mask]
        )

        for metric, value in fold_metrics.items():

            require(
                np.isclose(
                    row[metric],
                    value,
                    rtol=1e-8,
                    atol=1e-10
                ),
                (
                    "Independent fold metric mismatch: "
                    f"{metric}"
                )
            )

    require(
        np.isclose(
            summary["cv_macro_f1_mean"],
            folds["full_macro_f1"].mean()
        ),
        "CV mean Macro F1 mismatch."
    )

    require(
        np.isclose(
            summary["cv_macro_f1_std"],
            folds["full_macro_f1"].std(ddof=1)
        ),
        "CV Macro F1 standard deviation mismatch."
    )

    require(
        np.isclose(
            summary["cv_balanced_accuracy_mean"],
            folds["full_balanced_accuracy"].mean()
        ),
        "CV balanced accuracy mismatch."
    )

    require(
        folds["predictor_count"].nunique() == 1,
        "Inconsistent predictor counts."
    )

    selected = result[
        "selected_features"
    ]

    require(
        not selected.duplicated(
            ["fold", "feature_name"]
        ).any(),
        "Duplicate selected features."
    )

    require(
        len(selected)
        == CV_FOLDS * summary["predictor_count"],
        "Incomplete selected-feature report."
    )

    require(
        set(selected["feature_name"]).issubset(
            set(dataset["predictor_names"])
        ),
        "Unknown selected feature."
    )

    require(
        selected.groupby(
            "fold"
        )["feature_name"].nunique().eq(
            summary["predictor_count"]
        ).all(),
        "Invalid selected-feature count per fold."
    )

    print(
        "[PASS] Independently validated:",
        experiment_id
    )


# ============================================================
# 14. RANK EXPERIMENTS
# ============================================================

def rank_experiments(frame):

    require(
        all(
            column in frame.columns
            for column in RANKING_COLUMNS
        ),
        "Ranking columns missing."
    )

    return frame.sort_values(
        RANKING_COLUMNS,
        ascending=RANKING_ORDER
    ).reset_index(drop=True)


# ============================================================
# 15. COMBINE EXPERIMENT REPORTS
# ============================================================

def combine_results(
    results,
    key,
    empty_columns
):

    if not results:

        return pd.DataFrame(
            columns=empty_columns
        )

    return pd.concat(
        [
            result[key]
            for result in results
        ],
        ignore_index=True
    )


# ============================================================
# 16. BUILD CV AGGREGATION
# ============================================================

def build_cv_aggregation(
    fold_metrics
):

    rows = []

    metrics = [

        "full_accuracy",

        "full_macro_f1",

        "full_balanced_accuracy",

        "prediction_coverage",

        "fit_time_seconds"
    ]

    for experiment_id, frame in fold_metrics.groupby(
        "experiment_id"
    ):

        for metric in metrics:

            values = frame[
                metric
            ]

            rows.append({

                "experiment_id":
                    experiment_id,

                "metric":
                    metric,

                "folds_available":
                    len(values),

                "mean":
                    float(values.mean()),

                "std":
                    float(values.std(ddof=1)),

                "minimum":
                    float(values.min()),

                "maximum":
                    float(values.max())
            })

    return pd.DataFrame(
        rows,
        columns=[

            "experiment_id",

            "metric",

            "folds_available",

            "mean",

            "std",

            "minimum",

            "maximum"
        ]
    )


# ============================================================
# 17. BUILD FEATURE STABILITY REPORT
# ============================================================

def build_feature_stability(
    selected_features
):

    if selected_features.empty:

        return pd.DataFrame(
            columns=[

                "experiment_id",

                "feature_name",

                "folds_selected",

                "selection_frequency"
            ]
        )

    stability = (
        selected_features.groupby(
            [
                "experiment_id",
                "feature_name"
            ],
            as_index=False
        )
        .agg(
            folds_selected=("fold", "nunique")
        )
    )

    stability["selection_frequency"] = (

        stability["folds_selected"]
        / CV_FOLDS
    )

    require(
        stability["selection_frequency"].between(
            0,
            1
        ).all(),
        "Invalid feature selection frequencies."
    )

    return stability.sort_values(
        [

            "experiment_id",

            "selection_frequency",

            "feature_name"
        ],

        ascending=[
            True,
            False,
            True
        ]

    ).reset_index(drop=True)


# ============================================================
# 18. BUILD PARENT CONFIGURATION COMPARISON
# ============================================================

def build_parent_comparison(
    results,
    experiment_registry,
    historical
):

    rows = []

    for result in results:

        current = result["summary"]

        specification = experiment_registry[
            current["experiment_id"]
        ]

        parent_id = specification[
            "parent_experiment_id"
        ]

        parent_frame = historical.loc[
            historical["experiment_id"]
            == parent_id
        ]

        require(
            len(parent_frame) == 1,
            f"Invalid parent configuration: {parent_id}"
        )

        parent = parent_frame.iloc[0]

        rows.append({

            "experiment_id":
                current["experiment_id"],

            "parent_experiment_id":
                parent_id,

            "family":
                current["family"],

            "comparison_purpose":
                specification["comparison_purpose"],

            "parent_pipeline":
                specification["parent_pipeline_id"],

            "new_pipeline":
                specification["pipeline_id"],

            "parent_imbalance":
                specification[
                    "parent_imbalance_strategy"
                ],

            "new_imbalance":
                specification["imbalance_strategy"],

            "parent_cv_macro_f1":
                float(
                    parent["cv_macro_f1_mean"]
                ),

            "new_cv_macro_f1":
                float(
                    current["cv_macro_f1_mean"]
                ),

            "macro_f1_difference":
                float(
                    current["cv_macro_f1_mean"]
                    - parent["cv_macro_f1_mean"]
                ),

            "parent_cv_balanced_accuracy":
                float(
                    parent["cv_balanced_accuracy_mean"]
                ),

            "new_cv_balanced_accuracy":
                float(
                    current["cv_balanced_accuracy_mean"]
                ),

            "balanced_accuracy_difference":
                float(
                    current["cv_balanced_accuracy_mean"]
                    - parent["cv_balanced_accuracy_mean"]
                ),

            "parent_fit_time_seconds":
                float(
                    parent["fit_time_seconds"]
                ),

            "new_fit_time_seconds":
                float(
                    current["fit_time_seconds"]
                ),

            "predictor_count":
                int(
                    current["predictor_count"]
                )
        })

    return pd.DataFrame(
        rows,
        columns=[

            "experiment_id",

            "parent_experiment_id",

            "family",

            "comparison_purpose",

            "parent_pipeline",

            "new_pipeline",

            "parent_imbalance",

            "new_imbalance",

            "parent_cv_macro_f1",

            "new_cv_macro_f1",

            "macro_f1_difference",

            "parent_cv_balanced_accuracy",

            "new_cv_balanced_accuracy",

            "balanced_accuracy_difference",

            "parent_fit_time_seconds",

            "new_fit_time_seconds",

            "predictor_count"
        ]
    )


# ============================================================
# 19. BUILD STRATEGY AGGREGATION
# ============================================================

def build_strategy_summary(
    consolidated,
    group_column
):

    return (
        consolidated.groupby(
            group_column,
            as_index=False
        )
        .agg(

            experiments=(
                "experiment_id",
                "count"
            ),

            best_macro_f1=(
                "cv_macro_f1_mean",
                "max"
            ),

            mean_macro_f1=(
                "cv_macro_f1_mean",
                "mean"
            ),

            mean_balanced_accuracy=(
                "cv_balanced_accuracy_mean",
                "mean"
            )
        )
        .sort_values(
            "best_macro_f1",
            ascending=False
        )
        .reset_index(drop=True)
    )


# ============================================================
# 20. BUILD COMPLETE CANDIDATE RECORD
# ============================================================

def build_candidate_record(
    row,
    complete_registry
):

    experiment_id = row[
        "experiment_id"
    ]

    require(
        experiment_id in complete_registry,
        f"Missing candidate configuration: {experiment_id}"
    )

    candidate = dict(
        complete_registry[experiment_id]
    )

    candidate.update({

        "experiment_id":
            experiment_id,

        "family":
            row["family"],

        "model_name":
            row["model_name"],

        "pipeline_id":
            row["pipeline_id"],

        "imbalance_strategy":
            row["imbalance_strategy"],

        "predictor_count":
            int(row["predictor_count"]),

        "cv_macro_f1_mean":
            float(row["cv_macro_f1_mean"]),

        "cv_macro_f1_std":
            float(row["cv_macro_f1_std"]),

        "cv_balanced_accuracy_mean":
            float(
                row["cv_balanced_accuracy_mean"]
            ),

        "pooled_accuracy":
            float(row["full_accuracy"]),

        "pooled_macro_f1":
            float(row["full_macro_f1"]),

        "pooled_balanced_accuracy":
            float(
                row["full_balanced_accuracy"]
            ),

        "prediction_coverage":
            float(row["prediction_coverage"]),

        "fit_time_seconds":
            float(row["fit_time_seconds"]),

        "result_origin":
            row["result_origin"]
    })

    return make_json_safe(
        candidate
    )


# ============================================================
# 21. MAIN IMPLEMENTATION
# ============================================================

def main():

    print("=" * 75)

    print(
        "PHASE 10.10: PREPROCESSING AND IMBALANCE COMPARISON"
    )

    print("=" * 75)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    require(
        not SUMMARY_PATH.exists(),
        (
            "Phase 10.10 summary already exists. "
            "Inspect the existing summary instead of "
            "overwriting completed results."
        )
    )

    # ========================================================
    # 22. VERIFY PREVIOUS PHASE
    # ========================================================

    (
        previous,
        handover,
        protected_registry,
        previous_checks
    ) = verify_previous_phase()

    # ========================================================
    # 23. LOAD HISTORICAL CONFIGURATIONS
    # ========================================================

    (
        historical_configurations,
        historical
    ) = load_historical_configurations(
        protected_registry
    )

    configuration_lookup = {

        item["experiment_id"]: item

        for item in historical_configurations
    }

    # ========================================================
    # 24. SELECT TOP TWO CLASSIFIER FAMILIES
    # ========================================================

    selected_families = select_families(
        previous
    )

    require(
        len(selected_families) == MAX_FAMILIES,
        "Incorrect selected classifier family count."
    )

    print("\nSELECTED CLASSIFIER FAMILIES")

    for candidate in selected_families:

        parent_id = candidate[
            "experiment_id"
        ]

        require(
            parent_id in configuration_lookup,
            f"Missing original configuration: {parent_id}"
        )

        original = configuration_lookup[
            parent_id
        ]

        candidate.update(
            original
        )

        historical_row = historical.loc[
            historical["experiment_id"]
            == parent_id
        ].iloc[0]

        for metric in (

            "cv_macro_f1_mean",

            "cv_macro_f1_std",

            "cv_balanced_accuracy_mean"
        ):

            require(
                np.isclose(
                    candidate[metric],
                    historical_row[metric]
                ),
                f"Historical candidate mismatch: {metric}"
            )

        print(
            "[SELECTED]",
            candidate["family"],
            parent_id,
            "Macro F1:",
            round(
                candidate["cv_macro_f1_mean"],
                6
            )
        )

    # ========================================================
    # 25. GENERATE UNIQUE ALTERNATIVE CONFIGURATIONS
    # ========================================================

    experiment_registry = generate_experiments(
        selected_families,
        historical_configurations
    )

    experiment_count = len(
        experiment_registry
    )

    require(
        experiment_count <= MAX_EXPERIMENTS,
        "Computational experiment budget exceeded."
    )

    expected_fits = (
        experiment_count * CV_FOLDS
    )

    require(
        expected_fits <= MAX_CLASSIFIER_FITS,
        "Computational classifier fit budget exceeded."
    )

    # ========================================================
    # 26. BUILD EXACT EXPERIMENT PLAN
    # ========================================================

    plan = []

    for experiment_id, specification in (
        experiment_registry.items()
    ):

        estimator = build_classifier(
            specification["family"],
            specification
        )

        specification[
            "resolved_classifier_parameters"
        ] = make_json_safe(
            estimator.get_params(
                deep=False
            )
        )

        plan.append({

            "experiment_id":
                experiment_id,

            "family":
                specification["family"],

            "parent_experiment_id":
                specification["parent_experiment_id"],

            "pipeline_id":
                specification["pipeline_id"],

            "imbalance_strategy":
                specification["imbalance_strategy"],

            "comparison_purpose":
                specification["comparison_purpose"]
        })

    plan_frame = pd.DataFrame(
        plan,
        columns=[

            "experiment_id",

            "family",

            "parent_experiment_id",

            "pipeline_id",

            "imbalance_strategy",

            "comparison_purpose"
        ]
    )

    print("\nEXPERIMENT PLAN")

    print(
        plan_frame.to_string(
            index=False
        )
    )

    print(
        "\nNew experiments:",
        experiment_count
    )

    print(
        "Additional classifier fits:",
        expected_fits
    )

    print(
        "Maximum CPU threads:",
        N_JOBS
    )

    # ========================================================
    # 27. LOAD FROZEN TRAINING DATA
    # ========================================================

    loader = ModelReadyDatasetLoader(
        verify_integrity=True
    )

    dataset = loader.load(
        task="asana",
        split="train"
    )

    original_X = dataset["X"].copy()

    original_y = dataset["y"].copy()

    original_groups = dataset["groups"].copy()

    original_folds = dataset["folds"].copy()

    original_availability = (
        dataset["available_features"].copy()
    )

    require(
        dataset["X"].shape
        == (TRAINING_RECORDS, RAW_PREDICTORS),
        "Unexpected training matrix dimensions."
    )

    require(
        dataset["split"] == "train",
        "Only training partition is permitted."
    )

    require(
        len(handover["class_names"]) == CLASS_COUNT,
        "Unexpected class name count."
    )

    # ========================================================
    # 28. SOURCE CODE HASHES
    # ========================================================

    source_hashes = {

        filename: sha256_file(
            PROJECT_ROOT / filename
        )

        for filename in (

            "src/asana_strategy_comparison_engine.py",

            "src/train_asana_strategy_comparison.py"
        )
    }

    # ========================================================
    # 29. SOFTWARE ENVIRONMENT
    # ========================================================

    software_environment = {

        "numpy":
            np.__version__,

        "pandas":
            pd.__version__,

        "scikit_learn":
            sklearn.__version__,

        "scipy":
            scipy.__version__,

        "xgboost":
            xgboost.__version__
    }

    # ========================================================
    # 30. CHECKPOINT SIGNATURE
    # ========================================================

    signature_payload = {

        "source_hashes":
            source_hashes,

        "protected_registry":
            protected_registry,

        "experiments":
            experiment_registry,

        "software_environment":
            software_environment
    }

    checkpoint_signature = hashlib.sha256(

        json.dumps(
            make_json_safe(signature_payload),
            sort_keys=True,
            allow_nan=False
        ).encode("utf-8")

    ).hexdigest()

    # ========================================================
    # 31. INITIALIZE STRATEGY ENGINE
    # ========================================================

    engine = AsanaStrategyComparisonEngine(

        loader=loader,

        class_names=handover["class_names"],

        checkpoint_dir=CHECKPOINT_DIR,

        checkpoint_signature=checkpoint_signature
    )

    engine.validate_dataset(
        dataset
    )

    print(
        "[PASS] Frozen training dataset validated"
    )

    # ========================================================
    # 32. SAVE EXPERIMENT PLAN
    # ========================================================

    write_json(
        PLAN_PATH,
        experiment_registry
    )

    print(
        "[SAVED]",
        PLAN_PATH.name
    )

    # ========================================================
    # 33. EXECUTE STRATEGY EXPERIMENTS
    # ========================================================

    results = []

    if experiment_count == 0:

        print(
            "\nNo additional configurations required."
        )

        print(
            "Existing historical experiments will be reused."
        )

    for experiment_id, specification in (
        experiment_registry.items()
    ):

        result = engine.run_experiment(
            dataset,
            specification
        )

        validate_experiment(
            result,
            dataset
        )

        results.append(
            result
        )

    engine.preprocessing_cache.clear()

    # ========================================================
    # 34. VERIFY DATASET PRESERVATION
    # ========================================================

    require(
        np.array_equal(
            original_X,
            dataset["X"],
            equal_nan=True
        ),
        "Original training matrix changed."
    )

    require(
        np.array_equal(
            original_y,
            dataset["y"]
        ),
        "Original targets changed."
    )

    require(
        np.array_equal(
            original_groups,
            dataset["groups"]
        ),
        "Original similarity groups changed."
    )

    require(
        np.array_equal(
            original_folds,
            dataset["folds"]
        ),
        "Original CV assignments changed."
    )

    require(
        np.array_equal(
            original_availability,
            dataset["available_features"]
        ),
        "Original availability values changed."
    )

    print(
        "[PASS] Original training artifacts preserved"
    )

    # ========================================================
    # 35. COMBINE EXPERIMENT COMPARISON
    # ========================================================

    comparison_columns = [

        "experiment_id",

        "model_name",

        "family",

        "pipeline_id",

        "imbalance_strategy",

        "parent_experiment_id",

        "comparison_purpose",

        "predictor_count",

        "cv_macro_f1_mean",

        "cv_macro_f1_std",

        "cv_balanced_accuracy_mean",

        "full_accuracy",

        "full_macro_f1",

        "full_balanced_accuracy",

        "prediction_coverage",

        "fit_time_seconds",

        "classifier_fits",

        "macro_f1_gain_over_parent"
    ]

    comparison = pd.DataFrame(
        [
            result["summary"]
            for result in results
        ]
    )

    if comparison.empty:

        comparison = pd.DataFrame(
            columns=comparison_columns
        )

    # ========================================================
    # 36. COMBINE FOLD METRICS
    # ========================================================

    fold_metrics = combine_results(

        results,

        "fold_metrics",

        [

            "experiment_id",

            "fold",

            "full_macro_f1",

            "full_accuracy",

            "full_balanced_accuracy",

            "prediction_coverage",

            "predictor_count",

            "fit_time_seconds",

            "preprocessing_cache_hit"
        ]
    )

    # ========================================================
    # 37. COMBINE FOLD PER-CLASS METRICS
    # ========================================================

    fold_per_class = combine_results(

        results,

        "fold_per_class",

        [

            "experiment_id",

            "fold",

            "class_id",

            "class_name",

            "precision",

            "recall",

            "f1",

            "support"
        ]
    )

    # ========================================================
    # 38. COMBINE POOLED PER-CLASS METRICS
    # ========================================================

    pooled_per_class = combine_results(

        results,

        "pooled_per_class",

        [

            "experiment_id",

            "class_id",

            "class_name",

            "precision",

            "recall",

            "f1",

            "support"
        ]
    )

    # ========================================================
    # 39. COMBINE OOF PREDICTIONS
    # ========================================================

    oof_predictions = combine_results(

        results,

        "oof_predictions",

        [

            "experiment_id",

            "row_index",

            "sha256",

            "similarity_group_id",

            "fold",

            "actual_id",

            "actual_asana",

            "predicted_id",

            "predicted_asana",

            "available_features",

            "abstained",

            "correct",

            "assignment_count"
        ]
    )

    # ========================================================
    # 40. COMBINE SELECTED FEATURES
    # ========================================================

    selected_features = combine_results(

        results,

        "selected_features",

        [

            "experiment_id",

            "fold",

            "feature_name"
        ]
    )

    # ========================================================
    # 41. RANK NEW STRATEGY EXPERIMENTS
    # ========================================================

    comparison = rank_experiments(
        comparison
    )

    comparison.insert(

        0,

        "strategy_rank",

        np.arange(
            1,
            len(comparison) + 1
        )
    )

    comparison["result_origin"] = (
        "new_strategy_experiment"
    )

    # ========================================================
    # 42. CONSOLIDATE HISTORICAL AND NEW EXPERIMENTS
    # ========================================================

    if comparison.empty:

        consolidated = historical.copy()

    else:

        consolidated = pd.concat(

            [

                historical,

                comparison
            ],

            ignore_index=True,

            sort=False
        )

    require(
        consolidated["experiment_id"].is_unique,
        "Duplicate consolidated experiment IDs."
    )

    require(
        consolidated[
            RANKING_COLUMNS
        ].notna().all().all(),
        "Missing consolidated ranking metrics."
    )

    consolidated = rank_experiments(
        consolidated
    )

    consolidated.insert(

        0,

        "overall_rank",

        np.arange(
            1,
            len(consolidated) + 1
        )
    )

    # ========================================================
    # 43. PARENT CONFIGURATION COMPARISON
    # ========================================================

    parent_comparison = build_parent_comparison(

        results,

        experiment_registry,

        historical
    )

    # ========================================================
    # 44. FEATURE SELECTION STABILITY
    # ========================================================

    feature_stability = build_feature_stability(
        selected_features
    )

    # ========================================================
    # 45. PREPROCESSING PIPELINE SUMMARY
    # ========================================================

    pipeline_summary = build_strategy_summary(

        consolidated,

        "pipeline_id"
    )

    # ========================================================
    # 46. IMBALANCE STRATEGY SUMMARY
    # ========================================================

    imbalance_summary = build_strategy_summary(

        consolidated,

        "imbalance_strategy"
    )

    # ========================================================
    # 47. BEST CONFIGURATION PER CLASSIFIER FAMILY
    # ========================================================

    best_by_family = (

        consolidated.drop_duplicates(

            subset=["family"],

            keep="first"

        ).reset_index(drop=True)
    )

    require(
        len(best_by_family)
        == len(HISTORICAL_REPORTS),
        "Incomplete classifier family comparison."
    )

    # ========================================================
    # 48. CROSS-VALIDATION AGGREGATION
    # ========================================================

    cv_aggregation = build_cv_aggregation(
        fold_metrics
    )

    # ========================================================
    # 49. VERIFY REPORT DIMENSIONS
    # ========================================================

    completed_fits = int(
        comparison["classifier_fits"].sum()
    )

    expected_feature_rows = int(

        comparison["predictor_count"].sum()
        * CV_FOLDS
    )

    report_checks = {

        "experiment_count":
            len(comparison)
            == experiment_count,

        "completed_classifier_fits":
            completed_fits
            == expected_fits,

        "fold_metric_rows":
            len(fold_metrics)
            == expected_fits,

        "fold_per_class_rows":
            len(fold_per_class)
            == expected_fits * CLASS_COUNT,

        "pooled_per_class_rows":
            len(pooled_per_class)
            == experiment_count * CLASS_COUNT,

        "oof_prediction_rows":
            len(oof_predictions)
            == experiment_count * TRAINING_RECORDS,

        "consolidated_experiment_count":
            len(consolidated)
            == len(historical) + experiment_count,

        "unique_oof_predictions":
            not oof_predictions.duplicated(
                [
                    "experiment_id",
                    "row_index"
                ]
            ).any(),

        "parent_comparison_rows":
            len(parent_comparison)
            == experiment_count,

        "selected_feature_rows":
            len(selected_features)
            == expected_feature_rows,

        "cv_aggregation_rows":
            len(cv_aggregation)
            == experiment_count * 5,

        "complete_family_comparison":
            len(best_by_family) == 6,

        "computational_budget":
            completed_fits <= MAX_CLASSIFIER_FITS
    }

    print("\nREPORT DIMENSION VERIFICATION")

    for name, passed in report_checks.items():

        require(
            passed,
            f"Report verification failed: {name}"
        )

        print(
            "[PASS]",
            name
        )

    # ========================================================
    # 50. REPORT REGISTRY
    # ========================================================

    reports = {

        "strategy_experiment_plan.csv":
            plan_frame,

        "strategy_comparison.csv":
            comparison,

        "strategy_fold_metrics.csv":
            fold_metrics,

        "strategy_fold_per_class.csv":
            fold_per_class,

        "strategy_pooled_per_class.csv":
            pooled_per_class,

        "strategy_oof_predictions.csv":
            oof_predictions,

        "strategy_selected_features.csv":
            selected_features,

        "strategy_feature_stability.csv":
            feature_stability,

        "strategy_parent_comparison.csv":
            parent_comparison,

        "strategy_pipeline_summary.csv":
            pipeline_summary,

        "strategy_imbalance_summary.csv":
            imbalance_summary,

        "strategy_cv_aggregation.csv":
            cv_aggregation,

        "strategy_consolidated_comparison.csv":
            consolidated,

        "strategy_best_by_family.csv":
            best_by_family
    }

    output_hashes = {}

    # ========================================================
    # 51. SAVE CSV REPORTS
    # ========================================================

    print("\nSAVING STRATEGY REPORTS")

    for filename, frame in reports.items():

        path = REPORT_DIR / filename

        save_csv(
            frame,
            path,
            index=False
        )

        output_hashes[
            relative_path(path)
        ] = sha256_file(path)

        print(
            "[SAVED]",
            filename
        )

    # ========================================================
    # 52. SAVE CONFUSION MATRICES
    # ========================================================

    for result in results:

        experiment_id = result[
            "summary"
        ]["experiment_id"]

        for matrix_type in (

            "confusion_matrix",

            "normalized_confusion_matrix"
        ):

            path = (

                REPORT_DIR

                / f"{experiment_id}_{matrix_type}.csv"
            )

            matrix = result[
                matrix_type
            ]

            require(
                isinstance(matrix, pd.DataFrame),
                f"Invalid confusion matrix: {matrix_type}"
            )

            require(
                matrix.shape
                == (CLASS_COUNT, CLASS_COUNT + 1),
                "Unexpected confusion matrix dimensions."
            )

            save_csv(

                matrix,

                path,

                index_label="actual_asana"
            )

            output_hashes[
                relative_path(path)
            ] = sha256_file(path)

            print(
                "[SAVED]",
                path.name
            )

    output_hashes[
        relative_path(PLAN_PATH)
    ] = sha256_file(
        PLAN_PATH
    )

    # ========================================================
    # 53. COMPLETE CONFIGURATION REGISTRY
    # ========================================================

    complete_registry = {

        item["experiment_id"]: item

        for item in historical_configurations
    }

    complete_registry.update(
        experiment_registry
    )

    require(
        set(complete_registry)
        == set(consolidated["experiment_id"]),
        "Incomplete consolidated configuration registry."
    )

    # ========================================================
    # 54. BEST OVERALL CANDIDATE
    # ========================================================

    best_overall_candidate = build_candidate_record(

        consolidated.iloc[0],

        complete_registry
    )

    # ========================================================
    # 55. BEST NEW STRATEGY CANDIDATE
    # ========================================================

    best_strategy_candidate = (

        build_candidate_record(

            comparison.iloc[0],

            complete_registry
        )

        if experiment_count > 0

        else None
    )

    # ========================================================
    # 56. BEST CANDIDATE PER CLASSIFIER FAMILY
    # ========================================================

    family_candidates = {

        row["family"]: build_candidate_record(

            row,

            complete_registry
        )

        for _, row in best_by_family.iterrows()
    }

    # ========================================================
    # 57. VERIFY PROTECTED ARTIFACTS
    # ========================================================

    protected_count = verify_hash_registry(
        protected_registry
    )

    verify_hash_registry(
        source_hashes
    )

    verify_hash_registry(
        output_hashes
    )

    print(
        "[PASS] Protected artifacts unchanged:",
        protected_count
    )

    # ========================================================
    # 58. PREPARE COMPUTATIONAL SUMMARY
    # ========================================================

    fit_reduction_percentage = (

        1 - completed_fits / EXHAUSTIVE_FIT_COUNT

    ) * 100

    preprocessing_cache_hits = int(

        fold_metrics[
            "preprocessing_cache_hit"
        ].sum()
    )

    improved_experiments = int(

        parent_comparison[
            "macro_f1_difference"
        ].gt(0).sum()
    )

    csv_report_count = (

        len(reports)

        + 2 * experiment_count
    )

    baseline_performance = previous[
        "baseline_performance"
    ]

    selected_family_names = [

        item["family"]

        for item in selected_families
    ]

    # ========================================================
    # 59. PHASE 10.11 HANDOVER
    # ========================================================

    next_handover = {

        "source_phase":
            "10.10",

        "destination_phase":
            "10.11",

        "task":
            "asana",

        "class_names":
            handover["class_names"],

        "class_count":
            CLASS_COUNT,

        "training_records":
            TRAINING_RECORDS,

        "cv_folds":
            CV_FOLDS,

        "cv_std_ddof":
            1,

        "primary_metric":
            "full_macro_f1",

        "secondary_metric":
            "full_balanced_accuracy",

        "minimum_available_features":
            1,

        "baseline_performance":
            baseline_performance,

        "selected_classifier_families":
            selected_family_names,

        "strategy_experiment_ids":
            list(experiment_registry),

        "strategy_experiment_registry":
            experiment_registry,

        "complete_classifier_registry":
            complete_registry,

        "best_overall_candidate":
            best_overall_candidate,

        "best_strategy_candidate":
            best_strategy_candidate,

        "best_candidate_by_family":
            family_candidates,

        "historical_experiments_reused":
            len(historical),

        "new_strategy_experiments":
            experiment_count,

        "consolidated_experiments":
            len(consolidated),

        "consolidated_comparison_path":
            relative_path(
                REPORT_DIR
                / "strategy_consolidated_comparison.csv"
            ),

        "strategy_oof_predictions_path":
            relative_path(
                REPORT_DIR
                / "strategy_oof_predictions.csv"
            ),

        "preserve_frozen_cv_assignments":
            True,

        "fit_preprocessing_inside_cv_folds":
            True,

        "test_model_selection_allowed":
            False,

        "final_model_selected":
            False,

        "protected_artifact_sha256":
            protected_registry,

        "source_code_sha256":
            source_hashes,

        "strategy_report_sha256":
            output_hashes.copy(),

        "strategy_comparison_completed":
            True,

        "ready_for_phase_10_11":
            True
    }

    write_json(

        HANDOVER_PATH,

        next_handover
    )

    output_hashes[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(
        HANDOVER_PATH
    )

    print(
        "[SAVED]",
        HANDOVER_PATH.name
    )

    # ========================================================
    # 60. FINAL COMPLETION SUMMARY
    # ========================================================

    summary = {

        "phase":
            "10.10",

        "phase_name":
            "Optimized Preprocessing and Imbalance Comparison",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "previous_phase_checks_total":
            previous_checks,

        "previous_phase_checks_passed":
            previous_checks,

        "report_checks_total":
            len(report_checks),

        "report_checks_passed":
            len(report_checks),

        "analysis_partition":
            "train",

        "training_records":
            TRAINING_RECORDS,

        "asana_classes":
            CLASS_COUNT,

        "raw_predictors":
            RAW_PREDICTORS,

        "geometric_features":
            GEOMETRIC_FEATURES,

        "availability_masks":
            AVAILABILITY_MASKS,

        "classifier_families_considered":
            len(HISTORICAL_REPORTS),

        "classifier_families_selected":
            len(selected_families),

        "selected_classifier_families":
            selected_family_names,

        "historical_experiments_reused":
            len(historical),

        "strategy_experiments":
            experiment_count,

        "maximum_strategy_experiments":
            MAX_EXPERIMENTS,

        "consolidated_experiments":
            len(consolidated),

        "preprocessing_pipelines_evaluated":
            int(
                consolidated[
                    "pipeline_id"
                ].nunique()
            ),

        "imbalance_strategies_evaluated":
            int(
                consolidated[
                    "imbalance_strategy"
                ].nunique()
            ),

        "random_oversampling_applied":
            False,

        "cv_folds":
            CV_FOLDS,

        "cv_std_ddof":
            1,

        "maximum_parallel_workers":
            N_JOBS,

        "fold_checkpointing_enabled":
            True,

        "fold_preprocessing_cache_enabled":
            True,

        "preprocessing_cache_hits":
            preprocessing_cache_hits,

        "classifier_fits_expected":
            expected_fits,

        "classifier_fits_completed":
            completed_fits,

        "maximum_additional_classifier_fits":
            MAX_CLASSIFIER_FITS,

        "hypothetical_exhaustive_fits":
            EXHAUSTIVE_FIT_COUNT,

        "fit_count_reduction_percentage":
            fit_reduction_percentage,

        "models_trained":
            completed_fits,

        "fold_metric_rows":
            len(fold_metrics),

        "fold_per_class_rows":
            len(fold_per_class),

        "pooled_per_class_rows":
            len(pooled_per_class),

        "oof_prediction_rows":
            len(oof_predictions),

        "selected_feature_rows":
            len(selected_features),

        "feature_stability_rows":
            len(feature_stability),

        "parent_comparison_rows":
            len(parent_comparison),

        "cv_aggregation_rows":
            len(cv_aggregation),

        "best_by_family_rows":
            len(best_by_family),

        "improved_strategy_experiments":
            improved_experiments,

        "zero_feature_training_records":
            ZERO_FEATURE_RECORDS,

        "zero_feature_abstentions_per_experiment":
            ZERO_FEATURE_RECORDS,

        "group_leakage":
            0,

        "best_overall_candidate":
            best_overall_candidate,

        "best_strategy_candidate":
            best_strategy_candidate,

        "best_candidate_by_family":
            family_candidates,

        "baseline_performance":
            baseline_performance,

        "new_experiment_metric_checks_applicable":
            experiment_count > 0,

        "independent_accuracy_verified":
            experiment_count > 0,

        "independent_macro_f1_verified":
            experiment_count > 0,

        "independent_balanced_accuracy_verified":
            experiment_count > 0,

        "independent_coverage_verified":
            experiment_count > 0,

        "oof_predictions_complete":
            True,

        "original_training_matrix_preserved":
            True,

        "original_targets_preserved":
            True,

        "original_similarity_groups_preserved":
            True,

        "original_cv_assignments_preserved":
            True,

        "original_availability_preserved":
            True,

        "preprocessing_fitted_inside_cv_folds":
            True,

        "feature_selection_fitted_inside_cv_folds":
            True,

        "imbalance_handling_inside_cv_folds":
            True,

        "permanent_resampling_applied":
            False,

        "permanent_models_saved":
            0,

        "primary_records_removed":
            0,

        "validation_records_analyzed":
            0,

        "test_records_analyzed":
            0,

        "test_used_for_model_selection":
            False,

        "final_model_selected":
            False,

        "final_hyperparameters_selected":
            False,

        "protected_artifacts_verified":
            protected_count,

        "protected_artifacts_unchanged":
            True,

        "csv_reports_generated":
            csv_report_count,

        "json_reports_generated":
            3,

        "software_environment":
            software_environment,

        "source_code_sha256":
            source_hashes,

        "output_report_sha256":
            output_hashes,

        "strategy_comparison_completed":
            True,

        "ready_for_phase_10_11":
            True
    }

    # ========================================================
    # 61. SAVE FINAL SUMMARY
    # ========================================================

    verify_hash_registry(
        output_hashes
    )

    write_json(

        SUMMARY_PATH,

        summary
    )

    print(
        "[SAVED]",
        SUMMARY_PATH.name
    )

    # ========================================================
    # 62. DISPLAY PARENT STRATEGY COMPARISON
    # ========================================================

    print("\n" + "=" * 75)

    print(
        "PARENT CONFIGURATION COMPARISON"
    )

    print("=" * 75)

    if parent_comparison.empty:

        print(
            "No additional experiments were required."
        )

    else:

        print(

            parent_comparison[[

                "experiment_id",

                "parent_experiment_id",

                "family",

                "parent_pipeline",

                "new_pipeline",

                "parent_cv_macro_f1",

                "new_cv_macro_f1",

                "macro_f1_difference"

            ]].round(6).to_string(index=False)
        )

    # ========================================================
    # 63. DISPLAY BEST CLASSIFIER PER FAMILY
    # ========================================================

    print("\n" + "=" * 75)

    print(
        "BEST CLASSIFIER CONFIGURATION PER FAMILY"
    )

    print("=" * 75)

    print(

        best_by_family[[

            "family",

            "experiment_id",

            "pipeline_id",

            "imbalance_strategy",

            "cv_macro_f1_mean",

            "cv_macro_f1_std",

            "cv_balanced_accuracy_mean"

        ]].round(6).to_string(index=False)
    )

    # ========================================================
    # 64. DISPLAY CONSOLIDATED MODEL RANKING
    # ========================================================

    print("\n" + "=" * 75)

    print(
        "TOP TEN CONSOLIDATED EXPERIMENTS"
    )

    print("=" * 75)

    print(

        consolidated[[

            "overall_rank",

            "experiment_id",

            "family",

            "pipeline_id",

            "imbalance_strategy",

            "cv_macro_f1_mean",

            "cv_macro_f1_std",

            "result_origin"

        ]].head(10).round(6).to_string(index=False)
    )

    # ========================================================
    # 65. DISPLAY BEST OVERALL CANDIDATE
    # ========================================================

    print("\n" + "=" * 75)

    print(
        "BEST OVERALL CV CANDIDATE"
    )

    print("=" * 75)

    print(

        json.dumps(

            make_json_safe(
                best_overall_candidate
            ),

            indent=4
        )
    )

    # ========================================================
    # 66. DISPLAY COMPUTATIONAL PERFORMANCE
    # ========================================================

    print("\n" + "=" * 75)

    print(
        "COMPUTATIONAL PERFORMANCE"
    )

    print("=" * 75)

    print(
        "Historical experiments reused:",
        len(historical)
    )

    print(
        "New strategy experiments:",
        experiment_count
    )

    print(
        "Consolidated experiments:",
        len(consolidated)
    )

    print(
        "Hypothetical exhaustive fits:",
        EXHAUSTIVE_FIT_COUNT
    )

    print(
        "Additional classifier fits:",
        completed_fits
    )

    print(
        "Maximum CPU threads:",
        N_JOBS
    )

    print(
        "Preprocessing cache hits:",
        preprocessing_cache_hits
    )

    print(
        "Improved strategy experiments:",
        improved_experiments
    )

    print(
        "Fit-count reduction:",
        f"{fit_reduction_percentage:.2f}%"
    )

    print(
        "Fit-count reduction is not a measured runtime reduction."
    )

    # ========================================================
    # 67. DISPLAY FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 75)

    print(
        "FINAL PHASE 10.10 SUMMARY"
    )

    print("=" * 75)

    print(

        json.dumps(

            make_json_safe(summary),

            indent=4
        )
    )

    # ========================================================
    # 68. FINAL COMPLETION MESSAGE
    # ========================================================

    print("\n" + "=" * 75)

    print(
        "PHASE 10.10 COMPLETED SUCCESSFULLY"
    )

    print(
        "Previous phase checks:",
        f"{previous_checks}/{previous_checks}"
    )

    print(
        "Report checks:",
        f"{len(report_checks)}/{len(report_checks)}"
    )

    print(
        "Classifier fits:",
        f"{completed_fits}/{expected_fits}"
    )

    print(
        "OOF prediction rows:",
        len(oof_predictions)
    )

    print(
        "CSV reports generated:",
        csv_report_count
    )

    print(
        "JSON reports generated: 3"
    )

    print(
        "Protected artifacts verified:",
        protected_count
    )

    print(
        "Group leakage: 0"
    )

    print(
        "Validation records analyzed: 0"
    )

    print(
        "Test records analyzed: 0"
    )

    print(
        "Permanent models saved: 0"
    )

    print(
        "Final model selected: False"
    )

    print(
        "READY FOR PHASE 10.11"
    )

    print("=" * 75)


# ============================================================
# 69. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()