"""
Phase 10.5: Optimized Random Forest training.

Six experiments.
Five frozen CV folds.
Thirty classifier fits.
Fold-level checkpointing.
"""

import os

# Restrict numerical-library threads before imports.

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

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score
)

from model_ready_dataset import (
    ModelReadyDatasetLoader
)

from asana_random_forest_engine import (
    RANDOM_FOREST_EXPERIMENTS,
    AsanaRandomForestEngine,
    require
)

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

ASANA_REPORT_DIR = (

    PROJECT_ROOT

    / "results/reports/asana"
)

LR_REPORT_DIR = (

    ASANA_REPORT_DIR

    / "logistic_regression"
)

REPORT_DIR = (

    ASANA_REPORT_DIR

    / "random_forest"
)

CHECKPOINT_DIR = (

    REPORT_DIR

    / "checkpoints"
)

PREVIOUS_SUMMARY_PATH = (

    LR_REPORT_DIR

    / "asana_logistic_regression_summary.json"
)

PREVIOUS_HANDOVER_PATH = (

    LR_REPORT_DIR

    / "asana_logistic_regression_handover.json"
)

SUMMARY_PATH = (

    REPORT_DIR

    / "asana_random_forest_summary.json"
)

HANDOVER_PATH = (

    REPORT_DIR

    / "asana_random_forest_handover.json"
)

# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def read_json(path):

    with Path(path).open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)

def write_json(path, payload):

    path = Path(path)

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            payload,
            file,
            indent=4,
            allow_nan=False
        )

    os.replace(
        temporary_path,
        path
    )

def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(

            lambda: file.read(1024 * 1024),

            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()

def relative_path(path):

    return Path(path).relative_to(
        PROJECT_ROOT
    ).as_posix()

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

def merge_registry(destination, source):

    for filename, expected_hash in source.items():

        if filename in destination:

            require(
                destination[filename] == expected_hash,
                f"Conflicting hash: {filename}"
            )

        destination[filename] = expected_hash

# ============================================================
# 3. VERIFY PHASE 10.4
# ============================================================

def verify_previous_phase():

    previous = read_json(
        PREVIOUS_SUMMARY_PATH
    )

    handover = read_json(
        PREVIOUS_HANDOVER_PATH
    )

    experiment_count = previous[
        "logistic_regression_experiments"
    ]

    checks = {

        "correct_previous_phase":
            previous["phase"] == "10.4",

        "previous_phase_completed":
            previous[
                "logistic_regression_training_completed"
            ],

        "previous_phase_ready":
            previous["ready_for_phase_10_5"],

        "correct_handover_destination":
            handover["destination_phase"] == "10.5",

        "handover_ready":
            handover["ready_for_phase_10_5"],

        "correct_task":
            handover["task"] == "asana",

        "training_records":
            previous["training_records"] == 4515,

        "asana_classes":
            previous["asana_classes"] == 10,

        "predictor_count":
            previous["raw_predictors"] == 250,

        "optimized_lr_experiments":
            experiment_count == 3,

        "cv_folds":
            previous["cv_folds"] == 5,

        "classifier_fits":
            previous["classifier_fits_completed"]
            == experiment_count * 5,

        "oof_prediction_count":
            previous["oof_prediction_rows"]
            == experiment_count * 4515,

        "oof_complete":
            previous["oof_predictions_complete"],

        "zero_group_leakage":
            previous["group_leakage"] == 0,

        "zero_convergence_warnings":
            previous["convergence_warnings"] == 0,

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

        "preprocessing_inside_folds":
            previous[
                "preprocessing_fitted_inside_cv_folds"
            ],

        "validation_untouched":
            previous["validation_records_analyzed"] == 0,

        "test_untouched":
            previous["test_records_analyzed"] == 0,

        "test_selection_disabled":
            not previous["test_used_for_model_selection"],

        "no_final_model":
            not previous["final_model_selected"],

        "protected_artifacts_unchanged":
            previous["protected_artifacts_unchanged"],

        "primary_metric":
            handover["primary_metric"] == "full_macro_f1",

        "secondary_metric":
            handover["secondary_metric"]
            == "full_balanced_accuracy",

        "minimum_gate":
            handover["minimum_available_features"] == 1
    }

    for name, passed in checks.items():

        require(
            bool(passed),
            f"Previous phase verification failed: {name}"
        )

        print("[PASS]", name)

    registry = {}

    for source in (

        handover["protected_artifact_sha256"],

        handover["source_code_sha256"],

        handover["logistic_regression_report_sha256"],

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
# 4. VERIFY EXPERIMENT RESULTS INDEPENDENTLY
# ============================================================

def validate_experiment(result, dataset):

    summary = result["summary"]

    oof = result["oof_predictions"]

    require(
        len(oof) == 4515,
        "Incomplete OOF predictions."
    )

    require(
        oof["row_index"].is_unique,
        "Duplicate OOF rows."
    )

    require(
        oof["assignment_count"].eq(1).all(),
        "Invalid OOF assignment counts."
    )

    require(
        np.array_equal(
            oof["actual_id"].to_numpy(),
            dataset["y"]
        ),
        "OOF targets changed."
    )

    require(
        np.array_equal(
            oof["fold"].to_numpy(),
            dataset["folds"]
        ),
        "OOF folds changed."
    )

    y_true = oof["actual_id"].to_numpy()

    y_pred = oof["predicted_id"].to_numpy()

    require(
        np.isin(
            y_pred,
            np.arange(-1, 10)
        ).all(),
        "Invalid predicted class."
    )

    require(
        np.array_equal(
            y_pred == -1,
            dataset["available_features"] == 0
        ),
        "Abstention gate changed."
    )

    independent_accuracy = accuracy_score(
        y_true,
        y_pred
    )

    independent_f1 = f1_score(

        y_true,

        y_pred,

        labels=np.arange(10),

        average="macro",

        zero_division=0
    )

    independent_ba = recall_score(

        y_true,

        y_pred,

        labels=np.arange(10),

        average="macro",

        zero_division=0
    )

    independent_coverage = float(
        np.mean(y_pred != -1)
    )

    for metric, value in {

        "full_accuracy":
            independent_accuracy,

        "full_macro_f1":
            independent_f1,

        "full_balanced_accuracy":
            independent_ba,

        "prediction_coverage":
            independent_coverage

    }.items():

        require(
            np.isclose(
                summary[metric],
                value
            ),
            f"Independent verification failed: {metric}"
        )

    require(
        len(result["fold_metrics"]) == 5,
        "Incomplete fold metrics."
    )

    require(
        len(result["fold_per_class"]) == 50,
        "Incomplete fold-level class metrics."
    )

    require(
        len(result["pooled_per_class"]) == 10,
        "Incomplete pooled class metrics."
    )

    require(
        len(result["feature_importance"]) == 1250,
        "Incomplete feature importance."
    )

    require(
        len(result["tree_statistics"])
        == summary["n_estimators"] * 5,
        "Incorrect tree count."
    )

    # Independently verify each fold's Macro F1.

    for _, row in result["fold_metrics"].iterrows():

        mask = (
            oof["fold"].to_numpy()
            == int(row["fold"])
        )

        fold_f1 = f1_score(

            y_true[mask],

            y_pred[mask],

            labels=np.arange(10),

            average="macro",

            zero_division=0
        )

        require(
            np.isclose(
                fold_f1,
                row["full_macro_f1"]
            ),
            "Fold Macro F1 verification failed."
        )

    print(
        "[PASS] Experiment validated:",
        summary["experiment_id"]
    )

# ============================================================
# 5. MAIN TRAINING IMPLEMENTATION
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 10.5: OPTIMIZED RANDOM FOREST"
    )

    print("=" * 70)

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
        "Phase 10.5 already completed."
    )

    (
        previous,
        handover,
        protected_registry,
        previous_checks

    ) = verify_previous_phase()

    # --------------------------------------------------------
    # Load training partition only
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

    source_hashes = {

        filename: sha256_file(
            PROJECT_ROOT / filename
        )

        for filename in (

            "src/asana_random_forest_engine.py",

            "src/train_asana_random_forest.py"
        )
    }

    signature_payload = {

        "source_hashes":
            source_hashes,

        "protected_registry":
            protected_registry,

        "experiments":
            RANDOM_FOREST_EXPERIMENTS,

        "numpy":
            np.__version__,

        "pandas":
            pd.__version__,

        "sklearn":
            sklearn.__version__,

        "scipy":
            scipy.__version__
    }

    checkpoint_signature = hashlib.sha256(

        json.dumps(

            signature_payload,

            sort_keys=True

        ).encode("utf-8")

    ).hexdigest()

    engine = AsanaRandomForestEngine(

        loader=loader,

        class_names=handover["class_names"],

        checkpoint_dir=CHECKPOINT_DIR,

        checkpoint_signature=checkpoint_signature
    )

    engine.validate_dataset(dataset)

    print("[PASS] Training dataset loaded")

    print("Training records: 4515")

    print("Frozen CV folds: 5")

    print("Planned classifier fits: 30")

    print("Planned decision trees: 3500")

    print("Maximum workers: 2")

    # --------------------------------------------------------
    # Execute experiments
    # --------------------------------------------------------

    results = []

    for experiment_id in RANDOM_FOREST_EXPERIMENTS:

        result = engine.run_experiment(
            experiment_id,
            dataset
        )

        validate_experiment(
            result,
            dataset
        )

        results.append(result)

    # --------------------------------------------------------
    # Preserve original dataset
    # --------------------------------------------------------

    require(
        np.array_equal(
            original_X,
            dataset["X"],
            equal_nan=True
        ),
        "Training matrix changed."
    )

    require(
        np.array_equal(
            original_y,
            dataset["y"]
        ),
        "Targets changed."
    )

    require(
        np.array_equal(
            original_groups,
            dataset["groups"]
        ),
        "Groups changed."
    )

    require(
        np.array_equal(
            original_folds,
            dataset["folds"]
        ),
        "CV folds changed."
    )

    # --------------------------------------------------------
    # Build model comparison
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

        "random_forest_rank",

        np.arange(
            1,
            len(comparison) + 1
        )
    )

    baseline_performance = previous[
        "baseline_performance"
    ]

    best_lr = previous[
        "best_logistic_regression_candidate"
    ]

    comparison["macro_f1_gain_over_dummy"] = (

        comparison["cv_macro_f1_mean"]

        - baseline_performance[
            "E001"
        ]["cv_macro_f1_mean"]
    )

    comparison["macro_f1_gain_over_best_lr"] = (

        comparison["cv_macro_f1_mean"]

        - best_lr["cv_macro_f1_mean"]
    )

    # --------------------------------------------------------
    # Combine reports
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

    tree_statistics = combine(
        "tree_statistics"
    )

    feature_summary = (

        feature_importance

        .groupby(

            [
                "experiment_id",
                "feature_name"
            ],

            as_index=False
        )

        .agg(

            mean_importance=(
                "importance",
                "mean"
            ),

            std_importance=(
                "importance",
                "std"
            ),

            selected_folds=(
                "fold",
                "nunique"
            )
        )

        .sort_values(

            [
                "experiment_id",
                "mean_importance"
            ],

            ascending=[
                True,
                False
            ]
        )
    )

    # Cross-validation aggregation

    aggregation_rows = []

    for experiment_id, frame in fold_metrics.groupby(
        "experiment_id"
    ):

        for metric in (

            "full_accuracy",

            "full_macro_f1",

            "full_balanced_accuracy",

            "prediction_coverage",

            "fit_time_seconds"
        ):

            values = frame[metric]

            aggregation_rows.append({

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

    cv_aggregation = pd.DataFrame(
        aggregation_rows
    )

    # --------------------------------------------------------
    # Historical model comparison
    # --------------------------------------------------------

    historical_rows = []

    for experiment_id, performance in (
        baseline_performance.items()
    ):

        historical_rows.append({

            "experiment_id":
                experiment_id,

            "model_name":
                performance["model_name"],

            "source_phase":
                "10.3",

            "cv_macro_f1_mean":
                performance["cv_macro_f1_mean"],

            "cv_macro_f1_std":
                performance["cv_macro_f1_std"]
        })

    lr_comparison = pd.read_csv(

        LR_REPORT_DIR

        / "logistic_regression_comparison.csv"
    )

    require(
        len(lr_comparison) == 3,
        "Unexpected Logistic Regression report count."
    )

    for _, row in lr_comparison.iterrows():

        historical_rows.append({

            "experiment_id":
                row["experiment_id"],

            "model_name":
                row["model_name"],

            "source_phase":
                "10.4",

            "cv_macro_f1_mean":
                float(row["cv_macro_f1_mean"]),

            "cv_macro_f1_std":
                float(row["cv_macro_f1_std"])
        })

    for _, row in comparison.iterrows():

        historical_rows.append({

            "experiment_id":
                row["experiment_id"],

            "model_name":
                row["model_name"],

            "source_phase":
                "10.5",

            "cv_macro_f1_mean":
                float(row["cv_macro_f1_mean"]),

            "cv_macro_f1_std":
                float(row["cv_macro_f1_std"])
        })

    model_comparison = pd.DataFrame(
        historical_rows
    ).sort_values(

        "cv_macro_f1_mean",

        ascending=False
    )

    # --------------------------------------------------------
    # Verify report counts
    # --------------------------------------------------------

    experiment_count = len(
        RANDOM_FOREST_EXPERIMENTS
    )

    expected_fits = experiment_count * 5

    expected_trees = sum(

        specification["n_estimators"] * 5

        for specification in (
            RANDOM_FOREST_EXPERIMENTS.values()
        )
    )

    completed_fits = int(
        comparison["classifier_fits"].sum()
    )

    require(
        completed_fits == expected_fits == 30,
        "Classifier fit count mismatch."
    )

    require(
        len(tree_statistics)
        == expected_trees == 3500,
        "Tree count mismatch."
    )

    require(
        len(oof_predictions) == 27090,
        "OOF prediction count mismatch."
    )

    require(
        len(fold_metrics) == 30,
        "Fold metric count mismatch."
    )

    require(
        len(fold_per_class) == 300,
        "Fold class count mismatch."
    )

    require(
        len(pooled_per_class) == 60,
        "Pooled class count mismatch."
    )

    require(
        len(feature_importance) == 7500,
        "Feature importance count mismatch."
    )

    require(
        len(model_comparison) == 12,
        "Historical comparison count mismatch."
    )

    # --------------------------------------------------------
    # Save CSV reports
    # --------------------------------------------------------

    reports = {

        "random_forest_comparison.csv":
            comparison,

        "random_forest_fold_metrics.csv":
            fold_metrics,

        "random_forest_fold_per_class.csv":
            fold_per_class,

        "random_forest_pooled_per_class.csv":
            pooled_per_class,

        "random_forest_cv_aggregation.csv":
            cv_aggregation,

        "random_forest_oof_predictions.csv":
            oof_predictions,

        "random_forest_feature_importance.csv":
            feature_importance,

        "random_forest_feature_summary.csv":
            feature_summary,

        "random_forest_tree_statistics.csv":
            tree_statistics,

        "random_forest_model_comparison.csv":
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
    # Best Random Forest candidate
    # --------------------------------------------------------

    best = comparison.iloc[0]

    best_candidate = dict(

        RANDOM_FOREST_EXPERIMENTS[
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

        "macro_f1_gain_over_dummy":
            float(best["macro_f1_gain_over_dummy"]),

        "macro_f1_gain_over_best_lr":
            float(best["macro_f1_gain_over_best_lr"]),

        "fit_time_seconds":
            float(best["fit_time_seconds"])
    })

    # --------------------------------------------------------
    # Final artifact integrity verification
    # --------------------------------------------------------

    protected_count = verify_hash_registry(
        protected_registry
    )

    print(
        "[PASS] Protected artifacts unchanged"
    )

    # --------------------------------------------------------
    # Phase 10.6 handover
    # --------------------------------------------------------

    next_handover = {

        "source_phase":
            "10.5",

        "destination_phase":
            "10.6",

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

        "best_logistic_regression_candidate":
            best_lr,

        "best_random_forest_candidate":
            best_candidate,

        "random_forest_experiment_ids":
            list(RANDOM_FOREST_EXPERIMENTS),

        "random_forest_experiment_registry":
            RANDOM_FOREST_EXPERIMENTS,

        "random_forest_comparison_path":
            relative_path(
                REPORT_DIR
                / "random_forest_comparison.csv"
            ),

        "random_forest_oof_predictions_path":
            relative_path(
                REPORT_DIR
                / "random_forest_oof_predictions.csv"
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

        "random_forest_report_sha256":
            output_hashes.copy(),

        "random_forest_training_completed":
            True,

        "ready_for_phase_10_6":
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
            "10.5",

        "phase_name":
            "Optimized Random Forest Training",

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

        "random_forest_experiments":
            experiment_count,

        "preprocessing_pipelines":
            1,

        "imbalance_strategies":
            2,

        "native_nan_experiments":
            0,

        "native_nan_support_verified":
            False,

        "cv_folds":
            5,

        "cv_std_ddof":
            1,

        "maximum_parallel_workers":
            2,

        "fold_checkpointing_enabled":
            True,

        "classifier_fits_expected":
            expected_fits,

        "classifier_fits_completed":
            completed_fits,

        "decision_trees_expected":
            expected_trees,

        "decision_trees_trained":
            len(tree_statistics),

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

        "feature_importance_rows":
            len(feature_importance),

        "tree_statistics_rows":
            len(tree_statistics),

        "historical_model_comparison_rows":
            len(model_comparison),

        "zero_feature_training_records":
            3,

        "zero_feature_abstentions_per_experiment":
            3,

        "group_leakage":
            0,

        "best_random_forest_candidate":
            best_candidate,

        "best_logistic_regression_candidate":
            best_lr,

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

        "software_environment": {

            "numpy":
                np.__version__,

            "pandas":
                pd.__version__,

            "scikit_learn":
                sklearn.__version__,

            "scipy":
                scipy.__version__
        },

        "source_code_sha256":
            source_hashes,

        "output_report_sha256":
            output_hashes,

        "random_forest_training_completed":
            True,

        "ready_for_phase_10_6":
            True
    }

    write_json(
        SUMMARY_PATH,
        summary
    )

    print("\n" + "=" * 70)

    print("RANDOM FOREST PERFORMANCE COMPARISON")

    print("=" * 70)

    print(

        comparison[[

            "random_forest_rank",

            "experiment_id",

            "n_estimators",

            "max_depth",

            "cv_macro_f1_mean",

            "cv_macro_f1_std",

            "full_accuracy",

            "full_balanced_accuracy",

            "fit_time_seconds"

        ]].to_string(index=False)
    )

    print("\nBEST RANDOM FOREST CANDIDATE")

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

    print("=" * 70)

    print("PHASE 10.5 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 10.6: EXTRA TREES")

    print("=" * 70)

if __name__ == "__main__":

    main()