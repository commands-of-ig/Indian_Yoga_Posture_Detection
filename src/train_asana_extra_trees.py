"""
Phase 10.6: Optimized Extra Trees classification.

Five experiments.
Twenty-five classifier fits.
Three thousand decision trees.
Training partition only.
"""

import os

# Restrict numerical-library parallelism.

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

from model_ready_dataset import (
    ModelReadyDatasetLoader
)

from asana_extra_trees_engine import (
    EXTRA_TREES_EXPERIMENTS,
    AsanaExtraTreesEngine,
    require
)

# Reuse verified report and metric utilities.
# Importing this module does not execute RF training.

from train_asana_random_forest import (

    read_json,

    write_json,

    sha256_file,

    relative_path,

    verify_hash_registry,

    merge_registry,

    validate_experiment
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

RF_REPORT_DIR = (

    ASANA_REPORT_DIR

    / "random_forest"
)

REPORT_DIR = (

    ASANA_REPORT_DIR

    / "extra_trees"
)

CHECKPOINT_DIR = (

    REPORT_DIR

    / "checkpoints"
)

PREVIOUS_SUMMARY_PATH = (

    RF_REPORT_DIR

    / "asana_random_forest_summary.json"
)

PREVIOUS_HANDOVER_PATH = (

    RF_REPORT_DIR

    / "asana_random_forest_handover.json"
)

SUMMARY_PATH = (

    REPORT_DIR

    / "asana_extra_trees_summary.json"
)

HANDOVER_PATH = (

    REPORT_DIR

    / "asana_extra_trees_handover.json"
)


# ============================================================
# 2. VERIFY PHASE 10.5 COMPLETION
# ============================================================

def verify_previous_phase():

    require(

        PREVIOUS_SUMMARY_PATH.is_file(),

        "Complete Phase 10.5 before executing Phase 10.6."
    )

    require(

        PREVIOUS_HANDOVER_PATH.is_file(),

        "Phase 10.5 handover not found."
    )

    previous = read_json(
        PREVIOUS_SUMMARY_PATH
    )

    handover = read_json(
        PREVIOUS_HANDOVER_PATH
    )

    checks = {

        "correct_previous_phase":
            previous["phase"] == "10.5",

        "random_forest_completed":
            previous[
                "random_forest_training_completed"
            ],

        "ready_for_extra_trees":
            previous["ready_for_phase_10_6"],

        "correct_handover_destination":
            handover["destination_phase"] == "10.6",

        "handover_ready":
            handover["ready_for_phase_10_6"],

        "correct_task":
            handover["task"] == "asana",

        "training_records":
            previous["training_records"] == 4515,

        "asana_classes":
            previous["asana_classes"] == 10,

        "raw_predictors":
            previous["raw_predictors"] == 250,

        "optimized_rf_experiments":
            previous["random_forest_experiments"] == 6,

        "cv_folds":
            previous["cv_folds"] == 5,

        "cv_std_convention":
            previous["cv_std_ddof"] == 1,

        "classifier_fits":
            previous["classifier_fits_completed"] == 30,

        "expected_fits_completed":
            previous["classifier_fits_completed"]
            == previous["classifier_fits_expected"],

        "decision_trees":
            previous["decision_trees_trained"] == 3500,

        "oof_predictions":
            previous["oof_prediction_rows"] == 27090,

        "oof_complete":
            previous["oof_predictions_complete"],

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
            previous[
                "preprocessing_fitted_inside_cv_folds"
            ],

        "fold_specific_imbalance":
            previous[
                "imbalance_handling_inside_cv_folds"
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

        "minimum_availability_gate":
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

        handover["random_forest_report_sha256"],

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
# 3. MAIN TRAINING IMPLEMENTATION
# ============================================================

def main():

    print("=" * 75)

    print("PHASE 10.6: OPTIMIZED EXTRA TREES")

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

        "Phase 10.6 already completed."
    )

    (

        previous,

        handover,

        protected_registry,

        previous_checks

    ) = verify_previous_phase()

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
    # Build checkpoint signature
    # --------------------------------------------------------

    source_hashes = {

        filename: sha256_file(

            PROJECT_ROOT / filename
        )

        for filename in (

            "src/asana_extra_trees_engine.py",

            "src/train_asana_extra_trees.py"
        )
    }

    signature_payload = {

        "source_hashes":
            source_hashes,

        "protected_registry":
            protected_registry,

        "experiments":
            EXTRA_TREES_EXPERIMENTS,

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

    # --------------------------------------------------------
    # Initialize Extra Trees engine
    # --------------------------------------------------------

    engine = AsanaExtraTreesEngine(

        loader=loader,

        class_names=handover["class_names"],

        checkpoint_dir=CHECKPOINT_DIR,

        checkpoint_signature=checkpoint_signature
    )

    engine.validate_dataset(
        dataset
    )

    experiment_count = len(
        EXTRA_TREES_EXPERIMENTS
    )

    cv_folds = 5

    expected_fits = (

        experiment_count * cv_folds
    )

    expected_trees = sum(

        specification["n_estimators"] * cv_folds

        for specification in (
            EXTRA_TREES_EXPERIMENTS.values()
        )
    )

    print("[PASS] Training dataset loaded")

    print("Training records:", len(dataset["y"]))

    print("Experiments:", experiment_count)

    print("Frozen CV folds:", cv_folds)

    print("Planned classifier fits:", expected_fits)

    print("Planned decision trees:", expected_trees)

    print("Maximum workers: 2")

    # --------------------------------------------------------
    # Train Extra Trees experiments
    # --------------------------------------------------------

    results = []

    for experiment_id in EXTRA_TREES_EXPERIMENTS:

        result = engine.run_experiment(

            experiment_id,

            dataset
        )

        # Reuse model-independent OOF validation.

        validate_experiment(

            result,

            dataset
        )

        results.append(result)

    # --------------------------------------------------------
    # Verify original dataset preservation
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

        "Similarity groups changed."
    )

    require(

        np.array_equal(
            original_folds,
            dataset["folds"]
        ),

        "Frozen CV assignments changed."
    )

    print("[PASS] Original training dataset preserved")

    # --------------------------------------------------------
    # Build comparison table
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

        "extra_trees_rank",

        np.arange(
            1,
            experiment_count + 1
        )
    )

    baseline_performance = previous[
        "baseline_performance"
    ]

    best_lr = previous[
        "best_logistic_regression_candidate"
    ]

    best_rf = previous[
        "best_random_forest_candidate"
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

    comparison["macro_f1_gain_over_best_rf"] = (

        comparison["cv_macro_f1_mean"]

        - best_rf["cv_macro_f1_mean"]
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

    tree_statistics = combine(
        "tree_statistics"
    )

    # --------------------------------------------------------
    # Feature importance summary
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # CV aggregation
    # --------------------------------------------------------

    aggregation_rows = []

    for experiment_id, frame in (
        fold_metrics.groupby("experiment_id")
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
    # Historical comparison
    # Reuse Phase 10.5 results without additional fitting.
    # --------------------------------------------------------

    historical = pd.read_csv(

        RF_REPORT_DIR

        / "random_forest_model_comparison.csv"
    )

    require(

        len(historical) == 12,

        "Unexpected historical model count."
    )

    historical_columns = [

        "experiment_id",

        "model_name",

        "source_phase",

        "cv_macro_f1_mean",

        "cv_macro_f1_std"
    ]

    extra_trees_history = comparison[[

        "experiment_id",

        "model_name",

        "cv_macro_f1_mean",

        "cv_macro_f1_std"

    ]].copy()

    extra_trees_history["source_phase"] = "10.6"

    model_comparison = pd.concat(

        [

            historical[historical_columns],

            extra_trees_history[historical_columns]
        ],

        ignore_index=True

    ).sort_values(

        "cv_macro_f1_mean",

        ascending=False

    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Validate report dimensions
    # --------------------------------------------------------

    completed_fits = int(

        comparison["classifier_fits"].sum()
    )

    require(

        completed_fits == expected_fits == 25,

        "Classifier fit count mismatch."
    )

    require(

        len(tree_statistics)
        == expected_trees == 3000,

        "Decision tree count mismatch."
    )

    require(

        len(fold_metrics) == 25,

        "Fold metric count mismatch."
    )

    require(

        len(fold_per_class) == 250,

        "Fold per-class count mismatch."
    )

    require(

        len(pooled_per_class) == 50,

        "Pooled per-class count mismatch."
    )

    require(

        len(oof_predictions) == 22575,

        "OOF prediction count mismatch."
    )

    require(

        len(feature_importance) == 6250,

        "Feature importance count mismatch."
    )

    require(

        len(model_comparison) == 17,

        "Historical comparison count mismatch."
    )

    require(

        not oof_predictions.duplicated(

            ["experiment_id", "row_index"]

        ).any(),

        "Duplicate OOF predictions."
    )

    require(

        oof_predictions["assignment_count"].eq(1).all(),

        "Invalid OOF assignments."
    )

    print("[PASS] All report dimensions verified")

    # --------------------------------------------------------
    # Save reports
    # --------------------------------------------------------

    reports = {

        "extra_trees_comparison.csv":
            comparison,

        "extra_trees_fold_metrics.csv":
            fold_metrics,

        "extra_trees_fold_per_class.csv":
            fold_per_class,

        "extra_trees_pooled_per_class.csv":
            pooled_per_class,

        "extra_trees_cv_aggregation.csv":
            cv_aggregation,

        "extra_trees_oof_predictions.csv":
            oof_predictions,

        "extra_trees_feature_importance.csv":
            feature_importance,

        "extra_trees_feature_summary.csv":
            feature_summary,

        "extra_trees_tree_statistics.csv":
            tree_statistics,

        "extra_trees_model_comparison.csv":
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
    # Identify best Extra Trees candidate
    # --------------------------------------------------------

    best = comparison.iloc[0]

    best_candidate = dict(

        EXTRA_TREES_EXPERIMENTS[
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

        "macro_f1_gain_over_best_rf":
            float(best["macro_f1_gain_over_best_rf"]),

        "fit_time_seconds":
            float(best["fit_time_seconds"])
    })

    # --------------------------------------------------------
    # Verify protected artifacts again
    # --------------------------------------------------------

    protected_count = verify_hash_registry(
        protected_registry
    )

    print("[PASS] Protected artifacts unchanged")

    # --------------------------------------------------------
    # Generate Phase 10.7 handover
    # --------------------------------------------------------

    next_handover = {

        "source_phase":
            "10.6",

        "destination_phase":
            "10.7",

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
            best_rf,

        "best_extra_trees_candidate":
            best_candidate,

        "extra_trees_experiment_ids":
            list(EXTRA_TREES_EXPERIMENTS),

        "extra_trees_experiment_registry":
            EXTRA_TREES_EXPERIMENTS,

        "extra_trees_comparison_path":
            relative_path(

                REPORT_DIR

                / "extra_trees_comparison.csv"
            ),

        "extra_trees_oof_predictions_path":
            relative_path(

                REPORT_DIR

                / "extra_trees_oof_predictions.csv"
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

        "extra_trees_report_sha256":
            output_hashes.copy(),

        "extra_trees_training_completed":
            True,

        "ready_for_phase_10_7":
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

    # --------------------------------------------------------
    # Generate completion summary
    # --------------------------------------------------------

    summary = {

        "phase":
            "10.6",

        "phase_name":
            "Optimized Extra Trees Training",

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

        "extra_trees_experiments":
            experiment_count,

        "preprocessing_pipelines":
            1,

        "imbalance_strategies":
            2,

        "native_nan_experiments":
            0,

        "native_nan_support_verified":
            False,

        "bootstrap_enabled":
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

        "best_extra_trees_candidate":
            best_candidate,

        "best_random_forest_candidate":
            best_rf,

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

        "extra_trees_training_completed":
            True,

        "ready_for_phase_10_7":
            True
    }

    write_json(

        SUMMARY_PATH,

        summary
    )

    # --------------------------------------------------------
    # Final terminal output
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("EXTRA TREES PERFORMANCE COMPARISON")

    print("=" * 75)

    print(

        comparison[[

            "extra_trees_rank",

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

    print("\nBEST EXTRA TREES CANDIDATE")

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

    print("PHASE 10.6 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 10.7: SUPPORT VECTOR MACHINE")

    print("=" * 75)


if __name__ == "__main__":

    main()