"""
Phase 10.9: Optimized XGBoost training.

Training partition only.
Five experiments.
Twenty-five frozen CV classifier fits.
"""

import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS"
):
    os.environ[variable] = "2"


import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import scipy
import xgboost

from model_ready_dataset import (
    ModelReadyDatasetLoader
)

from asana_xgboost_engine import (
    XGB_EXPERIMENTS,
    AsanaXGBoostEngine,
    verify_native_nan_support,
    require
)

# Reuse protected, generic utility functions.
# Importing this module does not execute HGB training.

from train_asana_hgb import (
    read_json,
    write_json,
    sha256_file,
    relative_path,
    merge_registry,
    verify_hash_registry,
    calculate_independent_metrics
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

ASANA_REPORT_DIR = (
    PROJECT_ROOT / "results/reports/asana"
)

HGB_REPORT_DIR = (
    ASANA_REPORT_DIR
    / "histogram_gradient_boosting"
)

REPORT_DIR = (
    ASANA_REPORT_DIR / "xgboost"
)

CHECKPOINT_DIR = REPORT_DIR / "checkpoints"

PREVIOUS_SUMMARY_PATH = (
    HGB_REPORT_DIR
    / "asana_hgb_summary.json"
)

PREVIOUS_HANDOVER_PATH = (
    HGB_REPORT_DIR
    / "asana_hgb_handover.json"
)

SUMMARY_PATH = (
    REPORT_DIR
    / "asana_xgboost_summary.json"
)

HANDOVER_PATH = (
    REPORT_DIR
    / "asana_xgboost_handover.json"
)


# ============================================================
# 2. VERIFY PHASE 10.8
# ============================================================

def verify_previous_phase():

    require(
        PREVIOUS_SUMMARY_PATH.is_file(),
        "Complete Phase 10.8 training first."
    )

    require(
        PREVIOUS_HANDOVER_PATH.is_file(),
        "Phase 10.8 handover missing."
    )

    previous = read_json(
        PREVIOUS_SUMMARY_PATH
    )

    handover = read_json(
        PREVIOUS_HANDOVER_PATH
    )

    checks = {

        "correct_previous_phase":
            previous["phase"] == "10.8",

        "hgb_training_completed":
            previous["hgb_training_completed"],

        "ready_for_xgboost":
            previous["ready_for_phase_10_9"],

        "handover_destination":
            handover["destination_phase"] == "10.9",

        "handover_ready":
            handover["ready_for_phase_10_9"],

        "correct_task":
            handover["task"] == "asana",

        "training_partition":
            previous["analysis_partition"] == "train",

        "training_records":
            previous["training_records"] == 4515,

        "asana_classes":
            previous["asana_classes"] == 10,

        "raw_predictors":
            previous["raw_predictors"] == 250,

        "hgb_experiments":
            previous["hgb_experiments"] == 4,

        "cv_folds":
            previous["cv_folds"] == 5,

        "cv_std_convention":
            previous["cv_std_ddof"] == 1,

        "classifier_fits":
            previous["classifier_fits_completed"]
            == previous["classifier_fits_expected"]
            == 20,

        "native_nan_support":
            previous["native_nan_support_verified"],

        "native_missing_values_preserved":
            previous["native_nan_values_preserved"],

        "oof_predictions":
            previous["oof_prediction_rows"] == 18060,

        "oof_complete":
            previous["oof_predictions_complete"],

        "zero_group_leakage":
            previous["group_leakage"] == 0,

        "independent_accuracy":
            previous["independent_accuracy_verified"],

        "independent_macro_f1":
            previous["independent_macro_f1_verified"],

        "independent_balanced_accuracy":
            previous["independent_balanced_accuracy_verified"],

        "independent_coverage":
            previous["independent_coverage_verified"],

        "training_matrix_preserved":
            previous["original_training_matrix_preserved"],

        "targets_preserved":
            previous["original_targets_preserved"],

        "groups_preserved":
            previous["original_similarity_groups_preserved"],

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

        "minimum_availability_gate":
            handover["minimum_available_features"] == 1
    }

    for name, passed in checks.items():

        require(
            passed,
            f"Previous phase verification failed: {name}"
        )

        print("[PASS]", name)

    registry = {}

    for source in (
        handover["protected_artifact_sha256"],
        handover["source_code_sha256"],
        handover["hgb_report_sha256"],
        previous["output_report_sha256"]
    ):

        merge_registry(
            registry,
            source
        )

    registry[
        relative_path(PREVIOUS_SUMMARY_PATH)
    ] = sha256_file(
        PREVIOUS_SUMMARY_PATH
    )

    protected_count = verify_hash_registry(
        registry
    )

    print(
        "[PASS] Protected artifacts:",
        protected_count
    )

    return (
        previous,
        handover,
        registry,
        len(checks)
    )


# ============================================================
# 3. INDEPENDENT EXPERIMENT VERIFICATION
# ============================================================

def validate_experiment(
    result,
    dataset
):

    summary = result["summary"]

    oof = result["oof_predictions"]

    fold_metrics = result["fold_metrics"]

    importance = result["feature_importance"]

    require(
        len(oof) == 4515,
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

    expected_columns = {

        "row_index":
            np.arange(4515),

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

    for column, expected in expected_columns.items():

        require(
            np.array_equal(
                oof[column].to_numpy(),
                expected
            ),
            f"OOF identity changed: {column}"
        )

    require(
        oof.groupby(
            "similarity_group_id"
        )["fold"].nunique().max() == 1,
        "OOF group leakage detected."
    )

    y_true = oof["actual_id"].to_numpy()

    y_pred = oof["predicted_id"].to_numpy()

    require(
        np.isin(
            y_pred,
            np.arange(-1, 10)
        ).all(),
        "Invalid predicted classes."
    )

    require(
        np.array_equal(
            y_pred == -1,
            dataset["available_features"] == 0
        ),
        "Abstention policy changed."
    )

    require(
        int(np.sum(y_pred == -1)) == 3,
        "Incorrect abstention count."
    )

    independent = calculate_independent_metrics(
        y_true,
        y_pred
    )

    for metric, value in independent.items():

        require(
            np.isclose(
                summary[metric],
                value
            ),
            f"Independent metric mismatch: {metric}"
        )

    require(
        len(fold_metrics) == 5,
        "Incomplete fold metrics."
    )

    require(
        len(result["fold_per_class"]) == 50,
        "Incomplete fold per-class metrics."
    )

    require(
        len(result["pooled_per_class"]) == 10,
        "Incomplete pooled per-class metrics."
    )

    require(
        len(importance) == 1250,
        "Incomplete feature importance report."
    )

    require(
        not importance.duplicated(
            ["fold", "feature_name"]
        ).any(),
        "Duplicate feature importance entries."
    )

    require(
        importance.groupby(
            "fold"
        )["feature_name"].nunique().eq(250).all(),
        "Incomplete fold feature importance."
    )

    require(
        set(importance["feature_name"])
        == set(dataset["predictor_names"]),
        "Feature importance names changed."
    )

    require(
        np.isfinite(
            importance["importance"]
        ).all(),
        "Invalid feature importance."
    )

    require(
        importance["importance"].ge(0).all(),
        "Negative feature importance."
    )

    require(
        fold_metrics["boosting_rounds"].eq(
            summary["n_estimators"]
        ).all(),
        "Boosting round mismatch."
    )

    require(
        summary["trees_trained"]
        == summary["n_estimators"] * 10 * 5,
        "Expected tree count mismatch."
    )

    # Independently recompute fold metrics.

    for _, row in fold_metrics.iterrows():

        mask = (
            oof["fold"].to_numpy()
            == int(row["fold"])
        )

        metrics = calculate_independent_metrics(
            y_true[mask],
            y_pred[mask]
        )

        for metric, value in metrics.items():

            require(
                np.isclose(
                    row[metric],
                    value
                ),
                f"Fold metric mismatch: {metric}"
            )

    require(
        np.isclose(
            summary["cv_macro_f1_mean"],
            fold_metrics["full_macro_f1"].mean()
        ),
        "CV mean Macro F1 mismatch."
    )

    require(
        np.isclose(
            summary["cv_macro_f1_std"],
            fold_metrics["full_macro_f1"].std(ddof=1)
        ),
        "CV standard deviation mismatch."
    )

    print(
        "[PASS] Independently validated:",
        summary["experiment_id"]
    )


# ============================================================
# 4. MAIN TRAINING IMPLEMENTATION
# ============================================================

def main():

    print("=" * 75)
    print("PHASE 10.9: XGBOOST CLASSIFICATION")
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
        "Phase 10.9 already completed."
    )

    (
        previous,
        handover,
        protected_registry,
        previous_checks
    ) = verify_previous_phase()

    # --------------------------------------------------------
    # Native NaN compatibility
    # --------------------------------------------------------

    require(
        verify_native_nan_support(),
        "Native NaN compatibility failed."
    )

    print("[PASS] Native NaN support verified")

    # --------------------------------------------------------
    # Load frozen training dataset
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Source and environment signatures
    # --------------------------------------------------------

    source_hashes = {

        filename: sha256_file(
            PROJECT_ROOT / filename
        )

        for filename in (
            "src/asana_xgboost_engine.py",
            "src/train_asana_xgboost.py"
        )
    }

    software_environment = {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "xgboost": xgboost.__version__
    }

    signature_payload = {
        "source_hashes":
            source_hashes,

        "protected_registry":
            protected_registry,

        "experiments":
            XGB_EXPERIMENTS,

        "software_environment":
            software_environment
    }

    checkpoint_signature = hashlib.sha256(
        json.dumps(
            signature_payload,
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()

    # --------------------------------------------------------
    # Initialize engine
    # --------------------------------------------------------

    engine = AsanaXGBoostEngine(
        loader=loader,
        class_names=handover["class_names"],
        checkpoint_dir=CHECKPOINT_DIR,
        checkpoint_signature=checkpoint_signature
    )

    engine.validate_dataset(dataset)

    experiment_count = len(
        XGB_EXPERIMENTS
    )

    cv_folds = 5

    expected_fits = (
        experiment_count * cv_folds
    )

    expected_rounds = sum(
        specification["n_estimators"] * cv_folds
        for specification in XGB_EXPERIMENTS.values()
    )

    expected_trees = expected_rounds * 10

    print("[PASS] Frozen training dataset loaded")
    print("Training records: 4515")
    print("Experiments:", experiment_count)
    print("Classifier fits:", expected_fits)
    print("Boosting rounds:", expected_rounds)
    print("Expected trees:", expected_trees)
    print("XGBoost version:", xgboost.__version__)
    print("Device: CPU")
    print("Maximum threads: 2")

    # --------------------------------------------------------
    # Execute experiments
    # --------------------------------------------------------

    results = []

    for experiment_id in XGB_EXPERIMENTS:

        result = engine.run_experiment(
            experiment_id,
            dataset
        )

        validate_experiment(
            result,
            dataset
        )

        results.append(result)

    engine.preprocessing_cache.clear()

    # --------------------------------------------------------
    # Verify original dataset preservation
    # --------------------------------------------------------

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
        "Original groups changed."
    )

    require(
        np.array_equal(
            original_folds,
            dataset["folds"]
        ),
        "Original CV assignments changed."
    )

    # --------------------------------------------------------
    # Experiment comparison
    # --------------------------------------------------------

    comparison = pd.DataFrame([
        result["summary"]
        for result in results
    ])

    comparison = comparison.sort_values(

        by=[
            "cv_macro_f1_mean",
            "cv_balanced_accuracy_mean",
            "cv_macro_f1_std",
            "experiment_id"
        ],

        ascending=[
            False,
            False,
            True,
            True
        ]

    ).reset_index(drop=True)

    comparison.insert(
        0,
        "xgboost_rank",
        np.arange(1, experiment_count + 1)
    )

    # --------------------------------------------------------
    # Previous model candidates
    # --------------------------------------------------------

    candidate_keys = [
        "best_logistic_regression_candidate",
        "best_random_forest_candidate",
        "best_extra_trees_candidate",
        "best_svm_candidate",
        "best_hgb_candidate"
    ]

    previous_candidates = {
        key: previous[key]
        for key in candidate_keys
    }

    baseline_performance = previous[
        "baseline_performance"
    ]

    references = {
        "dummy":
            baseline_performance["E001"],

        "best_lr":
            previous_candidates[
                "best_logistic_regression_candidate"
            ],

        "best_rf":
            previous_candidates[
                "best_random_forest_candidate"
            ],

        "best_et":
            previous_candidates[
                "best_extra_trees_candidate"
            ],

        "best_svm":
            previous_candidates[
                "best_svm_candidate"
            ],

        "best_hgb":
            previous_candidates[
                "best_hgb_candidate"
            ]
    }

    for suffix, reference in references.items():

        comparison[
            f"macro_f1_gain_over_{suffix}"
        ] = (
            comparison["cv_macro_f1_mean"]
            - reference["cv_macro_f1_mean"]
        )

    # --------------------------------------------------------
    # Combine experiment reports
    # --------------------------------------------------------

    def combine(key):

        return pd.concat(
            [result[key] for result in results],
            ignore_index=True
        )

    fold_metrics = combine(
        "fold_metrics"
    )

    fold_per_class = combine(
        "fold_per_class"
    )

    pooled_per_class = combine(
        "pooled_per_class"
    )

    oof_predictions = combine(
        "oof_predictions"
    )

    feature_importance = combine(
        "feature_importance"
    )

    # --------------------------------------------------------
    # Feature importance aggregation
    # --------------------------------------------------------

    mask_names = set(
        loader.schema.mask_names
    )

    feature_importance["feature_type"] = np.where(
        feature_importance["feature_name"].isin(
            mask_names
        ),
        "availability_mask",
        "geometric_feature"
    )

    feature_summary = (

        feature_importance.groupby(
            [
                "experiment_id",
                "feature_name",
                "feature_type"
            ],
            as_index=False
        )

        .agg(
            mean_importance=("importance", "mean"),
            std_importance=("importance", "std"),
            folds_available=("fold", "nunique")
        )

        .sort_values(
            ["experiment_id", "mean_importance"],
            ascending=[True, False]
        )

        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Boosting complexity
    # --------------------------------------------------------

    complexity = fold_metrics[[
        "experiment_id",
        "fold",
        "boosting_rounds",
        "trees_trained",
        "fit_missing_values",
        "evaluation_missing_values",
        "fit_time_seconds",
        "prediction_time_seconds",
        "preprocessing_cache_hit"
    ]].copy()

    # --------------------------------------------------------
    # Cross-validation aggregation
    # --------------------------------------------------------

    aggregation_rows = []

    for experiment_id, frame in fold_metrics.groupby(
        "experiment_id"
    ):

        for metric in (
            "full_accuracy",
            "full_macro_f1",
            "full_balanced_accuracy",
            "prediction_coverage",
            "fit_time_seconds",
            "prediction_time_seconds",
            "boosting_rounds",
            "trees_trained"
        ):

            values = frame[metric]

            aggregation_rows.append({
                "experiment_id": experiment_id,
                "metric": metric,
                "folds_available": len(values),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "minimum": float(values.min()),
                "maximum": float(values.max())
            })

    cv_aggregation = pd.DataFrame(
        aggregation_rows
    )

    # --------------------------------------------------------
    # Historical model comparison
    # --------------------------------------------------------

    historical = pd.read_csv(
        HGB_REPORT_DIR
        / "hgb_model_comparison.csv",
        dtype={"source_phase": str}
    )

    require(
        len(historical)
        == previous["historical_model_comparison_rows"],
        "Historical model count mismatch."
    )

    historical_columns = [
        "experiment_id",
        "model_name",
        "source_phase",
        "cv_macro_f1_mean",
        "cv_macro_f1_std"
    ]

    current_history = comparison[[
        "experiment_id",
        "model_name",
        "cv_macro_f1_mean",
        "cv_macro_f1_std"
    ]].copy()

    current_history["source_phase"] = "10.9"

    model_comparison = pd.concat(
        [
            historical[historical_columns],
            current_history[historical_columns]
        ],
        ignore_index=True
    ).sort_values(
        "cv_macro_f1_mean",
        ascending=False
    ).reset_index(drop=True)

    require(
        model_comparison["experiment_id"].is_unique,
        "Duplicate historical experiment IDs."
    )

    # --------------------------------------------------------
    # Report dimension verification
    # --------------------------------------------------------

    completed_fits = int(
        comparison["classifier_fits"].sum()
    )

    completed_rounds = int(
        comparison["total_boosting_rounds"].sum()
    )

    completed_trees = int(
        comparison["trees_trained"].sum()
    )

    require(
        completed_fits == expected_fits == 25,
        "Classifier fit count mismatch."
    )

    require(
        completed_rounds == expected_rounds,
        "Boosting round count mismatch."
    )

    require(
        completed_trees == expected_trees,
        "Expected tree count mismatch."
    )

    require(
        len(fold_metrics) == expected_fits,
        "Fold metric count mismatch."
    )

    require(
        len(fold_per_class) == expected_fits * 10,
        "Fold per-class count mismatch."
    )

    require(
        len(pooled_per_class) == experiment_count * 10,
        "Pooled per-class count mismatch."
    )

    require(
        len(oof_predictions) == experiment_count * 4515,
        "OOF prediction count mismatch."
    )

    require(
        len(feature_importance) == expected_fits * 250,
        "Feature importance count mismatch."
    )

    require(
        len(feature_summary) == experiment_count * 250,
        "Feature summary count mismatch."
    )

    require(
        feature_summary["folds_available"].eq(5).all(),
        "Incomplete feature importance aggregation."
    )

    require(
        not oof_predictions.duplicated(
            ["experiment_id", "row_index"]
        ).any(),
        "Duplicate OOF predictions."
    )

    # --------------------------------------------------------
    # Save CSV reports
    # --------------------------------------------------------

    reports = {

        "xgboost_comparison.csv":
            comparison,

        "xgboost_fold_metrics.csv":
            fold_metrics,

        "xgboost_fold_per_class.csv":
            fold_per_class,

        "xgboost_pooled_per_class.csv":
            pooled_per_class,

        "xgboost_cv_aggregation.csv":
            cv_aggregation,

        "xgboost_oof_predictions.csv":
            oof_predictions,

        "xgboost_feature_importance.csv":
            feature_importance,

        "xgboost_feature_summary.csv":
            feature_summary,

        "xgboost_boosting_complexity.csv":
            complexity,

        "xgboost_model_comparison.csv":
            model_comparison
    }

    output_hashes = {}

    for filename, frame in reports.items():

        path = REPORT_DIR / filename

        frame.to_csv(
            path,
            index=False
        )

        output_hashes[
            relative_path(path)
        ] = sha256_file(path)

        print("[SAVED]", filename)

    # --------------------------------------------------------
    # Save confusion matrices
    # --------------------------------------------------------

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

            result[matrix_type].to_csv(
                path,
                index_label="actual_asana"
            )

            output_hashes[
                relative_path(path)
            ] = sha256_file(path)

    # --------------------------------------------------------
    # Best XGBoost candidate
    # --------------------------------------------------------

    best = comparison.iloc[0]

    best_candidate = dict(
        XGB_EXPERIMENTS[
            best["experiment_id"]
        ]
    )

    best_candidate.update({

        "predictor_count":
            250,

        "cv_macro_f1_mean":
            float(best["cv_macro_f1_mean"]),

        "cv_macro_f1_std":
            float(best["cv_macro_f1_std"]),

        "cv_balanced_accuracy_mean":
            float(best["cv_balanced_accuracy_mean"]),

        "pooled_accuracy":
            float(best["full_accuracy"]),

        "pooled_macro_f1":
            float(best["full_macro_f1"]),

        "pooled_balanced_accuracy":
            float(best["full_balanced_accuracy"]),

        "prediction_coverage":
            float(best["prediction_coverage"]),

        "total_boosting_rounds":
            int(best["total_boosting_rounds"]),

        "trees_trained":
            int(best["trees_trained"]),

        "fit_time_seconds":
            float(best["fit_time_seconds"]),

        "prediction_time_seconds":
            float(best["prediction_time_seconds"])
    })

    for suffix in references:

        metric = f"macro_f1_gain_over_{suffix}"

        best_candidate[metric] = float(
            best[metric]
        )

    # --------------------------------------------------------
    # Verify protected artifacts again
    # --------------------------------------------------------

    protected_count = verify_hash_registry(
        protected_registry
    )

    print("[PASS] Protected artifacts unchanged")

    # --------------------------------------------------------
    # Phase 10.10 handover
    # --------------------------------------------------------

    next_handover = {

        "source_phase":
            "10.9",

        "destination_phase":
            "10.10",

        "task":
            "asana",

        "class_names":
            handover["class_names"],

        "class_count":
            10,

        "training_records":
            4515,

        "cv_folds":
            5,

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

        **previous_candidates,

        "best_xgboost_candidate":
            best_candidate,

        "xgboost_experiment_ids":
            list(XGB_EXPERIMENTS),

        "xgboost_experiment_registry":
            XGB_EXPERIMENTS,

        "xgboost_comparison_path":
            relative_path(
                REPORT_DIR / "xgboost_comparison.csv"
            ),

        "xgboost_oof_predictions_path":
            relative_path(
                REPORT_DIR / "xgboost_oof_predictions.csv"
            ),

        "historical_model_comparison_path":
            relative_path(
                REPORT_DIR / "xgboost_model_comparison.csv"
            ),

        "preserve_frozen_cv_assignments":
            True,

        "fit_preprocessing_inside_cv_folds":
            True,

        "native_nan_support_verified":
            True,

        "test_model_selection_allowed":
            False,

        "final_model_selected":
            False,

        "protected_artifact_sha256":
            protected_registry,

        "source_code_sha256":
            source_hashes,

        "xgboost_report_sha256":
            output_hashes.copy(),

        "xgboost_training_completed":
            True,

        "ready_for_phase_10_10":
            True
    }

    write_json(
        HANDOVER_PATH,
        next_handover
    )

    output_hashes[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # --------------------------------------------------------
    # Final completion summary
    # --------------------------------------------------------

    summary = {

        "phase":
            "10.9",

        "phase_name":
            "Optimized XGBoost Classification",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "previous_phase_checks_total":
            previous_checks,

        "previous_phase_checks_passed":
            previous_checks,

        "analysis_partition":
            "train",

        "training_records":
            4515,

        "asana_classes":
            10,

        "raw_predictors":
            250,

        "geometric_features":
            125,

        "availability_masks":
            125,

        "xgboost_experiments":
            experiment_count,

        "preprocessing_pipelines":
            1,

        "imbalance_strategies":
            2,

        "native_nan_experiments":
            experiment_count,

        "native_nan_support_verified":
            True,

        "native_nan_values_preserved":
            True,

        "tree_method":
            "hist",

        "device":
            "cpu",

        "histogram_bins":
            64,

        "early_stopping_enabled":
            False,

        "maximum_parallel_workers":
            2,

        "cv_folds":
            5,

        "cv_std_ddof":
            1,

        "fold_checkpointing_enabled":
            True,

        "fold_preprocessing_cache_enabled":
            True,

        "preprocessing_cache_hits":
            int(
                comparison[
                    "preprocessing_cache_hits"
                ].sum()
            ),

        "classifier_fits_expected":
            expected_fits,

        "classifier_fits_completed":
            completed_fits,

        "models_trained":
            completed_fits,

        "synthetic_native_nan_probe_fits":
            1,

        "boosting_rounds_expected":
            expected_rounds,

        "boosting_rounds_completed":
            completed_rounds,

        "decision_trees_expected":
            expected_trees,

        "decision_trees_trained":
            completed_trees,

        "fold_metric_rows":
            len(fold_metrics),

        "fold_per_class_rows":
            len(fold_per_class),

        "pooled_per_class_rows":
            len(pooled_per_class),

        "oof_prediction_rows":
            len(oof_predictions),

        "feature_importance_rows":
            len(feature_importance),

        "feature_summary_rows":
            len(feature_summary),

        "boosting_complexity_rows":
            len(complexity),

        "historical_model_comparison_rows":
            len(model_comparison),

        "zero_feature_training_records":
            3,

        "zero_feature_abstentions_per_experiment":
            3,

        "group_leakage":
            0,

        "best_xgboost_candidate":
            best_candidate,

        **previous_candidates,

        "baseline_performance":
            baseline_performance,

        "independent_accuracy_verified":
            True,

        "independent_macro_f1_verified":
            True,

        "independent_balanced_accuracy_verified":
            True,

        "independent_coverage_verified":
            True,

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

        "preprocessing_fitted_inside_cv_folds":
            True,

        "feature_selection_fitted_inside_cv_folds":
            True,

        "feature_selection_applied":
            False,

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
            len(reports) + 2 * experiment_count,

        "software_environment":
            software_environment,

        "source_code_sha256":
            source_hashes,

        "output_report_sha256":
            output_hashes,

        "xgboost_training_completed":
            True,

        "ready_for_phase_10_10":
            True
    }

    write_json(
        SUMMARY_PATH,
        summary
    )

    # --------------------------------------------------------
    # Terminal completion report
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("XGBOOST CLASSIFICATION PERFORMANCE")
    print("=" * 75)

    print(
        comparison[[
            "xgboost_rank",
            "experiment_id",
            "n_estimators",
            "max_depth",
            "imbalance_strategy",
            "cv_macro_f1_mean",
            "cv_macro_f1_std",
            "full_accuracy",
            "full_balanced_accuracy",
            "fit_time_seconds"
        ]].to_string(index=False)
    )

    print("\nBEST XGBOOST CANDIDATE")

    print(
        json.dumps(
            best_candidate,
            indent=4
        )
    )

    print("\nFINAL SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("=" * 75)
    print("PHASE 10.9 COMPLETED SUCCESSFULLY")
    print("READY FOR PHASE 10.10")
    print("=" * 75)


if __name__ == "__main__":

    main()