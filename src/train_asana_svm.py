"""
Phase 10.7: Optimized multiclass SVM training.

Four experiments.
Twenty classifier fits.
Training partition only.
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

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score
)

from model_ready_dataset import (
    ModelReadyDatasetLoader
)

from asana_svm_engine import (

    SVM_EXPERIMENTS,

    AsanaSVMEngine,

    require
)

from train_asana_random_forest import (

    read_json,

    write_json,

    sha256_file,

    relative_path,

    verify_hash_registry,

    merge_registry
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

ET_REPORT_DIR = (

    ASANA_REPORT_DIR

    / "extra_trees"
)

REPORT_DIR = (

    ASANA_REPORT_DIR

    / "svm"
)

CHECKPOINT_DIR = (

    REPORT_DIR

    / "checkpoints"
)

PREVIOUS_SUMMARY_PATH = (

    ET_REPORT_DIR

    / "asana_extra_trees_summary.json"
)

PREVIOUS_HANDOVER_PATH = (

    ET_REPORT_DIR

    / "asana_extra_trees_handover.json"
)

SUMMARY_PATH = (

    REPORT_DIR

    / "asana_svm_summary.json"
)

HANDOVER_PATH = (

    REPORT_DIR

    / "asana_svm_handover.json"
)


# ============================================================
# 2. VERIFY PHASE 10.6
# ============================================================

def verify_previous_phase():

    require(
        PREVIOUS_SUMMARY_PATH.is_file(),
        "Complete Phase 10.6 first."
    )

    require(
        PREVIOUS_HANDOVER_PATH.is_file(),
        "Extra Trees handover not found."
    )

    previous = read_json(
        PREVIOUS_SUMMARY_PATH
    )

    handover = read_json(
        PREVIOUS_HANDOVER_PATH
    )

    checks = {

        "correct_previous_phase":
            previous["phase"] == "10.6",

        "extra_trees_completed":
            previous["extra_trees_training_completed"],

        "ready_for_svm":
            previous["ready_for_phase_10_7"],

        "handover_destination":
            handover["destination_phase"] == "10.7",

        "handover_ready":
            handover["ready_for_phase_10_7"],

        "correct_task":
            handover["task"] == "asana",

        "training_records":
            previous["training_records"] == 4515,

        "asana_classes":
            previous["asana_classes"] == 10,

        "raw_predictors":
            previous["raw_predictors"] == 250,

        "extra_trees_experiments":
            previous["extra_trees_experiments"] == 5,

        "cv_folds":
            previous["cv_folds"] == 5,

        "cv_std_convention":
            previous["cv_std_ddof"] == 1,

        "classifier_fits":
            previous["classifier_fits_completed"] == 25,

        "decision_trees":
            previous["decision_trees_trained"] == 3000,

        "oof_predictions":
            previous["oof_prediction_rows"] == 22575,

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

        handover["extra_trees_report_sha256"],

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
# 3. INDEPENDENT EXPERIMENT VALIDATION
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
        oof["sha256"].is_unique,
        "Duplicate image hashes."
    )

    require(
        oof["assignment_count"].eq(1).all(),
        "Invalid OOF assignment counts."
    )

    require(
        np.array_equal(

            oof["row_index"].to_numpy(),

            np.arange(4515)
        ),
        "OOF row indices changed."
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

    require(
        np.array_equal(

            oof["sha256"].to_numpy(),

            dataset["metadata"]["sha256"].to_numpy()
        ),
        "OOF image identities changed."
    )

    require(
        np.array_equal(

            oof["similarity_group_id"].to_numpy(),

            dataset["groups"]
        ),
        "OOF similarity groups changed."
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
        "Abstention policy changed."
    )

    independent_metrics = {

        "full_accuracy":
            accuracy_score(y_true, y_pred),

        "full_macro_f1":
            f1_score(

                y_true,

                y_pred,

                labels=np.arange(10),

                average="macro",

                zero_division=0
            ),

        "full_balanced_accuracy":
            recall_score(

                y_true,

                y_pred,

                labels=np.arange(10),

                average="macro",

                zero_division=0
            ),

        "prediction_coverage":
            float(np.mean(y_pred != -1))
    }

    for metric, value in independent_metrics.items():

        require(

            np.isclose(
                summary[metric],
                value
            ),

            f"Independent metric verification failed: {metric}"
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
        len(result["support_statistics"]) == 50,
        "Incomplete support vector statistics."
    )

    require(
        summary["convergence_warnings"] == 0,
        "Convergence warnings detected."
    )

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

        "[PASS] Experiment independently validated:",

        summary["experiment_id"]
    )


# ============================================================
# 4. MAIN TRAINING IMPLEMENTATION
# ============================================================

def main():

    print("=" * 75)

    print("PHASE 10.7: OPTIMIZED SVM TRAINING")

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

        "Phase 10.7 already completed."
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

            "src/asana_svm_engine.py",

            "src/train_asana_svm.py"
        )
    }

    signature_payload = {

        "source_hashes":
            source_hashes,

        "protected_registry":
            protected_registry,

        "experiments":
            SVM_EXPERIMENTS,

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
    # Initialize SVM engine
    # --------------------------------------------------------

    engine = AsanaSVMEngine(

        loader=loader,

        class_names=handover["class_names"],

        checkpoint_dir=CHECKPOINT_DIR,

        checkpoint_signature=checkpoint_signature
    )

    engine.validate_dataset(dataset)

    experiment_count = len(SVM_EXPERIMENTS)

    cv_folds = 5

    expected_fits = experiment_count * cv_folds

    print("[PASS] Frozen training dataset loaded")

    print("Training records: 4515")

    print("Experiments:", experiment_count)

    print("CV folds:", cv_folds)

    print("Planned classifier fits:", expected_fits)

    print("Probability calibration: Disabled")

    print("Kernel cache: 128 MB")

    # --------------------------------------------------------
    # Execute experiments
    # --------------------------------------------------------

    results = []

    for experiment_id in SVM_EXPERIMENTS:

        result = engine.run_experiment(

            experiment_id,

            dataset
        )

        validate_experiment(

            result,

            dataset
        )

        results.append(result)

    # Release cached preprocessing matrices.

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
        "CV folds changed."
    )

    # --------------------------------------------------------
    # Build comparison report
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

        "svm_rank",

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

    best_et = previous[
        "best_extra_trees_candidate"
    ]

    for suffix, reference in {

        "dummy":
            baseline_performance["E001"],

        "best_lr":
            best_lr,

        "best_rf":
            best_rf,

        "best_et":
            best_et

    }.items():

        comparison[
            f"macro_f1_gain_over_{suffix}"
        ] = (

            comparison["cv_macro_f1_mean"]

            - reference["cv_macro_f1_mean"]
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

    support_statistics = combine(
        "support_statistics"
    )

    # --------------------------------------------------------
    # Support vector summary
    # --------------------------------------------------------

    support_summary = (

        support_statistics

        .groupby(

            [

                "experiment_id",

                "class_id",

                "class_name"
            ],

            as_index=False
        )

        .agg(

            mean_support_vectors=(

                "support_vectors",

                "mean"
            ),

            std_support_vectors=(

                "support_vectors",

                "std"
            ),

            mean_support_vector_ratio=(

                "support_vector_ratio",

                "mean"
            ),

            folds_available=(

                "fold",

                "nunique"
            )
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

            "fit_time_seconds",

            "support_vectors",

            "support_vector_ratio"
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

    historical = pd.read_csv(

        ET_REPORT_DIR

        / "extra_trees_model_comparison.csv"
    )

    require(
        len(historical) == 17,
        "Unexpected historical model count."
    )

    historical_columns = [

        "experiment_id",

        "model_name",

        "source_phase",

        "cv_macro_f1_mean",

        "cv_macro_f1_std"
    ]

    svm_history = comparison[[

        "experiment_id",

        "model_name",

        "cv_macro_f1_mean",

        "cv_macro_f1_std"

    ]].copy()

    svm_history["source_phase"] = "10.7"

    model_comparison = pd.concat(

        [

            historical[historical_columns],

            svm_history[historical_columns]
        ],

        ignore_index=True

    ).sort_values(

        "cv_macro_f1_mean",

        ascending=False

    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Verify report dimensions
    # --------------------------------------------------------

    completed_fits = int(

        comparison["classifier_fits"].sum()
    )

    require(
        completed_fits == expected_fits == 20,
        "Classifier fit count mismatch."
    )

    require(
        len(fold_metrics) == 20,
        "Fold metric count mismatch."
    )

    require(
        len(fold_per_class) == 200,
        "Fold per-class count mismatch."
    )

    require(
        len(pooled_per_class) == 40,
        "Pooled class count mismatch."
    )

    require(
        len(oof_predictions) == 18060,
        "OOF prediction count mismatch."
    )

    require(
        len(support_statistics) == 200,
        "Support vector statistics count mismatch."
    )

    require(
        len(support_summary) == 40,
        "Support vector summary count mismatch."
    )

    require(
        len(model_comparison) == 21,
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

    require(
        comparison["convergence_warnings"].sum() == 0,
        "Convergence warnings detected."
    )

    # --------------------------------------------------------
    # Save CSV reports
    # --------------------------------------------------------

    reports = {

        "svm_comparison.csv":
            comparison,

        "svm_fold_metrics.csv":
            fold_metrics,

        "svm_fold_per_class.csv":
            fold_per_class,

        "svm_pooled_per_class.csv":
            pooled_per_class,

        "svm_cv_aggregation.csv":
            cv_aggregation,

        "svm_oof_predictions.csv":
            oof_predictions,

        "svm_support_vector_statistics.csv":
            support_statistics,

        "svm_support_vector_summary.csv":
            support_summary,

        "svm_model_comparison.csv":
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
    # Best SVM candidate
    # --------------------------------------------------------

    best = comparison.iloc[0]

    best_candidate = dict(

        SVM_EXPERIMENTS[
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

        "mean_support_vectors":
            float(best["mean_support_vectors"]),

        "mean_support_vector_ratio":
            float(best["mean_support_vector_ratio"]),

        "macro_f1_gain_over_dummy":
            float(best["macro_f1_gain_over_dummy"]),

        "macro_f1_gain_over_best_lr":
            float(best["macro_f1_gain_over_best_lr"]),

        "macro_f1_gain_over_best_rf":
            float(best["macro_f1_gain_over_best_rf"]),

        "macro_f1_gain_over_best_et":
            float(best["macro_f1_gain_over_best_et"]),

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
    # Generate Phase 10.8 handover
    # --------------------------------------------------------

    next_handover = {

        "source_phase":
            "10.7",

        "destination_phase":
            "10.8",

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
            best_et,

        "best_svm_candidate":
            best_candidate,

        "svm_experiment_ids":
            list(SVM_EXPERIMENTS),

        "svm_experiment_registry":
            SVM_EXPERIMENTS,

        "svm_comparison_path":
            relative_path(

                REPORT_DIR

                / "svm_comparison.csv"
            ),

        "svm_oof_predictions_path":
            relative_path(

                REPORT_DIR

                / "svm_oof_predictions.csv"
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

        "svm_report_sha256":
            output_hashes.copy(),

        "svm_training_completed":
            True,

        "ready_for_phase_10_8":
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
    # Final completion summary
    # --------------------------------------------------------

    summary = {

        "phase":
            "10.7",

        "phase_name":
            "Optimized Support Vector Machine Training",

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

        "svm_experiments":
            experiment_count,

        "kernels":
            ["rbf"],

        "regularization_strengths":
            [0.1, 1.0, 10.0],

        "preprocessing_pipelines":
            1,

        "imbalance_strategies":
            2,

        "probability_calibration_enabled":
            False,

        "kernel_cache_mb":
            128,

        "cv_folds":
            5,

        "cv_std_ddof":
            1,

        "maximum_parallel_workers":
            2,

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

        "fold_metric_rows":
            len(fold_metrics),

        "fold_per_class_rows":
            len(fold_per_class),

        "pooled_per_class_rows":
            len(pooled_per_class),

        "oof_prediction_rows":
            len(oof_predictions),

        "support_vector_statistics_rows":
            len(support_statistics),

        "support_vector_summary_rows":
            len(support_summary),

        "historical_model_comparison_rows":
            len(model_comparison),

        "zero_feature_training_records":
            3,

        "zero_feature_abstentions_per_experiment":
            3,

        "convergence_warnings":
            0,

        "group_leakage":
            0,

        "best_svm_candidate":
            best_candidate,

        "best_extra_trees_candidate":
            best_et,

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

        "svm_training_completed":
            True,

        "ready_for_phase_10_8":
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

    print("SVM PERFORMANCE COMPARISON")

    print("=" * 75)

    print(

        comparison[[

            "svm_rank",

            "experiment_id",

            "C",

            "imbalance_strategy",

            "cv_macro_f1_mean",

            "cv_macro_f1_std",

            "full_accuracy",

            "full_balanced_accuracy",

            "mean_support_vectors",

            "fit_time_seconds"

        ]].to_string(index=False)
    )

    print("\nBEST SVM CANDIDATE")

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

    print("PHASE 10.7 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 10.8: HISTOGRAM GRADIENT BOOSTING")

    print("=" * 75)


if __name__ == "__main__":

    main()