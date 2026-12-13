
"""
Phase 10.4 - Multiclass Logistic Regression Training.

No original validation or test evaluation.
No permanent deployment classifier is saved.
"""

# PHASE 10.4 COMPUTATIONAL OPTIMIZATION
import os

for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS"
):
    os.environ[_variable] = "2"


import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn

from model_ready_dataset import (
    ModelReadyDatasetLoader
)

from asana_logistic_regression_engine import (

    AsanaLogisticRegressionEngine,

    LOGISTIC_REGRESSION_EXPERIMENTS
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

ASANA_REPORTS_DIR = (

    PROJECT_ROOT

    / "results"

    / "reports"

    / "asana"
)

BASELINE_DIR = (

    ASANA_REPORTS_DIR / "baselines"
)

REPORT_DIR = (

    ASANA_REPORTS_DIR / "logistic_regression"
)

PREVIOUS_SUMMARY_PATH = (

    BASELINE_DIR

    / "asana_baseline_training_summary.json"
)

PREVIOUS_HANDOVER_PATH = (

    BASELINE_DIR

    / "asana_baseline_training_handover.json"
)

SUMMARY_PATH = (

    REPORT_DIR

    / "asana_logistic_regression_summary.json"
)

HANDOVER_PATH = (

    REPORT_DIR

    / "asana_logistic_regression_handover.json"
)


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def require(condition, message):

    if not bool(condition):

        raise RuntimeError(message)


def read_json(path):

    require(
        path.is_file(),
        f"Missing prerequisite: {path}"
    )

    return json.loads(

        path.read_text(
            encoding="utf-8-sig"
        )
    )


def write_json(path, content):

    temporary = path.with_suffix(
        ".json.tmp"
    )

    temporary.write_text(

        json.dumps(

            content,

            indent=4,

            allow_nan=False
        ),

        encoding="utf-8"
    )

    temporary.replace(path)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(

            lambda: file.read(1024 * 1024),

            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def register_hash(
    registry,
    filename,
    expected
):

    if filename in registry:

        require(

            registry[filename] == expected,

            f"Conflicting artifact hash: {filename}"
        )

    registry[filename] = expected


def verify_hash_registry(registry):

    for filename, expected in registry.items():

        path = PROJECT_ROOT / filename

        require(
            path.is_file(),
            f"Missing protected artifact: {filename}"
        )

        require(
            sha256_file(path) == expected,
            f"Protected artifact changed: {filename}"
        )

    return len(registry)


# ============================================================
# 3. VERIFY PHASE 10.3
# ============================================================

def verify_previous_phase():

    previous = read_json(
        PREVIOUS_SUMMARY_PATH
    )

    handover = read_json(
        PREVIOUS_HANDOVER_PATH
    )

    checks = {

        "correct_previous_phase":
            previous["phase"] == "10.3",

        "previous_phase_completed":
            previous["baseline_training_completed"],

        "previous_phase_ready":
            previous["ready_for_phase_10_4"],

        "handover_destination_correct":
            handover["destination_phase"] == "10.4",

        "handover_ready":
            handover["ready_for_phase_10_4"],

        "correct_task":
            handover["task"] == "asana",

        "correct_training_records":
            previous["training_records"] == 4515,

        "correct_asana_classes":
            previous["asana_classes"] == 10,

        "correct_predictor_count":
            previous["raw_predictors"] == 250,

        "baseline_experiments_complete":
            previous["baseline_experiments"] == 3,

        "classifier_fits_complete":
            previous["classifier_fits_completed"]
            == previous["classifier_fits_expected"],

        "oof_predictions_complete":
            previous["oof_predictions_complete"],

        "correct_oof_record_count":
            previous["oof_prediction_rows"] == 13545,

        "zero_group_leakage":
            previous["group_leakage"] == 0,

        "zero_convergence_warnings":
            previous["convergence_warnings"] == 0,

        "independent_accuracy_verified":
            previous["independent_accuracy_verified"],

        "independent_macro_f1_verified":
            previous["independent_macro_f1_verified"],

        "independent_coverage_verified":
            previous["independent_coverage_verified"],

        "training_matrix_preserved":
            previous["original_training_matrix_preserved"],

        "targets_preserved":
            previous["original_targets_preserved"],

        "similarity_groups_preserved":
            previous["original_similarity_groups_preserved"],

        "cv_assignments_preserved":
            previous["original_cv_assignments_preserved"],

        "training_only_preprocessing":
            previous[
                "preprocessing_fitted_inside_cv_folds"
            ],

        "validation_not_analyzed":
            previous["validation_records_analyzed"] == 0,

        "test_not_analyzed":
            previous["test_records_analyzed"] == 0,

        "test_selection_disabled":
            not previous["test_used_for_model_selection"],

        "no_final_model_selected":
            not previous["final_model_selected"],

        "protected_artifacts_unchanged":
            previous["protected_artifacts_unchanged"],

        "primary_metric_preserved":
            handover["primary_metric"] == "full_macro_f1",

        "secondary_metric_preserved":
            handover["secondary_metric"]
            == "full_balanced_accuracy",

        "minimum_gate_preserved":
            handover["minimum_available_features"] == 1
    }

    for name, condition in checks.items():

        require(
            condition,
            f"Prerequisite failed: {name}"
        )

        print(f"[PASS] {name}")

    registry = {}

    for source in [

        handover["protected_artifact_sha256"],

        handover["source_code_sha256"],

        handover["baseline_report_sha256"],

        previous["source_code_sha256"],

        previous["output_report_sha256"]
    ]:

        for filename, expected in source.items():

            register_hash(

                registry,

                filename,

                expected
            )

    register_hash(

        registry,

        relative_path(PREVIOUS_SUMMARY_PATH),

        sha256_file(PREVIOUS_SUMMARY_PATH)
    )

    verify_hash_registry(registry)

    print(

        "[PASS] Protected artifacts:",

        len(registry)
    )

    return (

        previous,

        handover,

        registry,

        len(checks)
    )


# ============================================================
# 4. INDEPENDENT RESULT VALIDATION
# ============================================================

def validate_experiment(
    result,
    dataset,
    cv_folds
):

    summary = result["summary"]

    oof = result["oof_predictions"]

    require(
        len(oof) == 4515,
        "Incomplete OOF predictions."
    )

    require(
        oof["sha256"].is_unique,
        "Duplicate OOF image hashes."
    )

    require(
        oof["assignment_count"].eq(1).all(),
        "Invalid OOF assignment count."
    )

    require(
        np.array_equal(
            oof["actual_id"].to_numpy(),
            dataset["y"]
        ),
        "OOF target alignment failed."
    )

    require(
        np.array_equal(
            oof["fold"].to_numpy(),
            dataset["folds"]
        ),
        "OOF fold alignment failed."
    )

    require(
        summary["classifier_fits"] == cv_folds,
        "Incorrect classifier fit count."
    )

    require(
        summary["group_leakage"] == 0,
        "Group leakage detected."
    )

    require(
        summary["abstained_records"] == 3,
        "Unexpected abstention count."
    )

    require(
        summary["convergence_warnings"] == 0,
        "Logistic Regression convergence failed."
    )

    require(
        oof.loc[
            oof["available_features"] == 0,
            "predicted_id"
        ].eq(-1).all(),
        "Zero-feature abstention failed."
    )

    require(
        oof.loc[
            oof["available_features"] > 0,
            "predicted_id"
        ].between(0, 9).all(),
        "Invalid covered prediction."
    )

    matrix = result[
        "confusion_matrix"
    ].to_numpy(dtype=float)

    require(
        matrix.shape == (10, 11),
        "Incorrect confusion matrix dimensions."
    )

    require(
        matrix.sum() == 4515,
        "Confusion matrix record loss."
    )

    tp = np.diag(matrix[:, :10])

    fp = matrix[:, :10].sum(axis=0) - tp

    fn = matrix.sum(axis=1) - tp

    denominator = 2 * tp + fp + fn

    f1 = np.divide(

        2 * tp,

        denominator,

        out=np.zeros_like(tp),

        where=denominator != 0
    )

    recall = np.divide(

        tp,

        matrix.sum(axis=1),

        out=np.zeros_like(tp),

        where=matrix.sum(axis=1) != 0
    )

    require(
        np.isclose(
            f1.mean(),
            summary["full_macro_f1"]
        ),
        "Independent Macro F1 verification failed."
    )

    require(
        np.isclose(
            recall.mean(),
            summary["full_balanced_accuracy"]
        ),
        "Independent balanced accuracy verification failed."
    )

    require(
        np.isclose(
            oof["correct"].mean(),
            summary["full_accuracy"]
        ),
        "Independent accuracy verification failed."
    )

    require(
        np.isclose(
            (~oof["abstained"]).mean(),
            summary["prediction_coverage"]
        ),
        "Independent coverage verification failed."
    )

    require(
        len(result["fold_metrics"]) == cv_folds,
        "Incomplete fold metrics."
    )

    require(
        len(result["pooled_per_class"]) == 10,
        "Incomplete per-class metrics."
    )

    require(
        len(result["fold_per_class"])
        == cv_folds * 10,
        "Incomplete fold-level class metrics."
    )

    expected_coefficients = (

        cv_folds

        * summary["predictor_count"]

        * 10
    )

    require(
        len(result["class_coefficients"])
        == expected_coefficients,
        "Incomplete coefficient report."
    )

    print(

        "[PASS] Experiment validated:",

        summary["experiment_id"]
    )


# ============================================================
# 5. MAIN IMPLEMENTATION
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 10.4: MULTICLASS LOGISTIC REGRESSION"
    )

    print("=" * 70)

    REPORT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    require(
        not SUMMARY_PATH.exists(),
        "Phase 10.4 already completed. "
        "Do not overwrite completed experiments."
    )

    (
        previous,
        handover,
        protected_registry,
        previous_checks

    ) = verify_previous_phase()

    # ========================================================
    # 6. LOAD TRAINING DATASET ONLY
    # ========================================================

    loader = ModelReadyDatasetLoader(

        verify_integrity=True
    )

    dataset = loader.load(

        task="asana",

        split="train"
    )

    engine = AsanaLogisticRegressionEngine(

        loader=loader,

        class_names=handover["class_names"]
    )

    engine.validate_dataset(dataset)

    cv_folds = len(

        np.unique(dataset["folds"])
    )

    require(
        cv_folds == handover["cv_folds"],
        "Frozen CV fold count changed."
    )

    expected_labels = np.asarray([

        handover["class_names"][int(value)]

        for value in dataset["y"]
    ])

    require(
        np.array_equal(
            expected_labels,
            dataset["labels"]
        ),
        "Target encoding changed."
    )

    # Preserve in-memory copies for final validation.

    original_X = dataset["X"].copy()

    original_y = dataset["y"].copy()

    original_groups = dataset["groups"].copy()

    original_folds = dataset["folds"].copy()

    print("[PASS] Training dataset loaded")

    print("Training records:", len(original_y))

    print("Frozen CV folds:", cv_folds)

    print(
        "Planned classifier fits:",
        cv_folds * len(
            LOGISTIC_REGRESSION_EXPERIMENTS
        )
    )

    # ========================================================
    # 7. RUN ALL EXPERIMENTS
    # ========================================================


    # PHASE 10.4 COMPUTATIONAL OPTIMIZATION

    import pickle
    import hashlib
    from threadpoolctl import threadpool_limits

    checkpoint_dir = (
        REPORT_DIR / "optimized_checkpoints"
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    signature_payload = {
        "engine_sha256": sha256_file(
            PROJECT_ROOT
            / "src/asana_logistic_regression_engine.py"
        ),
        "trainer_sha256": sha256_file(
            PROJECT_ROOT
            / "src/train_asana_logistic_regression.py"
        ),
        "protected_artifacts": protected_registry,
        "experiments": LOGISTIC_REGRESSION_EXPERIMENTS,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__
    }

    checkpoint_signature = hashlib.sha256(
        json.dumps(
            signature_payload,
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()

    results = []

    for experiment_id in LOGISTIC_REGRESSION_EXPERIMENTS:

        checkpoint_path = (
            checkpoint_dir
            / f"{experiment_id}.pkl"
        )

        if checkpoint_path.exists():

            # Load only checkpoints generated locally
            # by this trusted training script.

            with checkpoint_path.open("rb") as file:
                checkpoint = pickle.load(file)

            require(
                checkpoint["signature"]
                == checkpoint_signature,
                "Checkpoint configuration changed."
            )

            result = checkpoint["result"]

            require(
                result["summary"]["experiment_id"]
                == experiment_id,
                "Checkpoint experiment mismatch."
            )

            validate_experiment(
                result,
                dataset,
                cv_folds
            )

            print(
                "[RESUME] Loaded completed experiment:",
                experiment_id
            )

        else:

            print(
                "[TRAIN] Starting experiment:",
                experiment_id,
                flush=True
            )

            with threadpool_limits(limits=2):

                result = engine.run_experiment(
                    experiment_id,
                    dataset
                )

            validate_experiment(
                result,
                dataset,
                cv_folds
            )

            temporary_path = checkpoint_path.with_suffix(
                ".tmp"
            )

            with temporary_path.open("wb") as file:

                pickle.dump(
                    {
                        "signature": checkpoint_signature,
                        "result": result
                    },
                    file,
                    protocol=pickle.HIGHEST_PROTOCOL
                )

                file.flush()
                os.fsync(file.fileno())

            os.replace(
                temporary_path,
                checkpoint_path
            )

            print(
                "[CHECKPOINT SAVED]",
                experiment_id,
                flush=True
            )

        results.append(result)



    # ========================================================
    # 8. VERIFY ORIGINAL DATA IMMUTABILITY
    # ========================================================

    require(
        np.array_equal(
            original_X,
            dataset["X"],
            equal_nan=True
        ),
        "Original predictor matrix changed."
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
        "Original fold assignments changed."
    )

    print("[PASS] Original dataset preserved")

    # ========================================================
    # 9. BUILD EXPERIMENT COMPARISON
    # ========================================================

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

        "logistic_regression_rank",

        np.arange(1, len(comparison) + 1)
    )

    # ========================================================
    # 10. COMPARE AGAINST PHASE 10.3 BASELINES
    # ========================================================

    baseline_performance = previous[
        "baseline_performance"
    ]

    dummy_f1 = baseline_performance[
        "E001"
    ]["cv_macro_f1_mean"]

    mask_f1 = baseline_performance[
        "E002"
    ]["cv_macro_f1_mean"]

    geometry_f1 = baseline_performance[
        "E003"
    ]["cv_macro_f1_mean"]

    comparison["macro_f1_gain_over_dummy"] = (

        comparison["cv_macro_f1_mean"]

        - dummy_f1
    )

    comparison["macro_f1_gain_over_masks"] = (

        comparison["cv_macro_f1_mean"]

        - mask_f1
    )

    comparison["macro_f1_gain_over_geometry"] = (

        comparison["cv_macro_f1_mean"]

        - geometry_f1
    )

    baseline_rows = []

    for experiment_id, performance in (
        baseline_performance.items()
    ):

        baseline_rows.append({

            "experiment_id":
                experiment_id,

            "model_name":
                performance["model_name"],

            "representation":
                performance["representation"],

            "cv_macro_f1_mean":
                performance["cv_macro_f1_mean"],

            "cv_macro_f1_std":
                performance["cv_macro_f1_std"],

            "source_phase":
                "10.3"
        })

    for _, row in comparison.iterrows():

        baseline_rows.append({

            "experiment_id":
                row["experiment_id"],

            "model_name":
                row["model_name"],

            "representation":
                "geometry"
                if row["pipeline_id"] == "P09"
                else "combined",

            "cv_macro_f1_mean":
                float(row["cv_macro_f1_mean"]),

            "cv_macro_f1_std":
                float(row["cv_macro_f1_std"]),

            "source_phase":
                "10.4"
        })

    baseline_comparison = pd.DataFrame(
        baseline_rows
    )

    # ========================================================
    # 11. COMBINE REPORTS
    # ========================================================

    def combine(key):

        return pd.concat(

            [result[key] for result in results],

            ignore_index=True
        )

    fold_metrics = combine("fold_metrics")

    fold_per_class = combine("fold_per_class")

    pooled_per_class = combine("pooled_per_class")

    cv_aggregation = combine("cv_aggregation")

    oof_predictions = combine("oof_predictions")

    feature_coefficients = combine(
        "feature_coefficients"
    )

    class_coefficients = combine(
        "class_coefficients"
    )

    feature_summary = (

        feature_coefficients

        .groupby(
            [
                "experiment_id",
                "feature_name"
            ],
            as_index=False
        )

        .agg(

            selected_folds=(
                "fold",
                "nunique"
            ),

            mean_absolute_coefficient=(

                "mean_absolute_coefficient",

                "mean"
            )
        )
    )

    feature_summary[
        "selection_frequency"
    ] = (

        feature_summary["selected_folds"]

        / cv_folds
    )

    feature_summary = feature_summary.sort_values(

        [
            "experiment_id",
            "mean_absolute_coefficient"
        ],

        ascending=[True, False]
    )

    # ========================================================
    # 12. VERIFY EXPECTED REPORT COUNTS
    # ========================================================

    experiment_count = len(
        LOGISTIC_REGRESSION_EXPERIMENTS
    )

    expected_fits = (
        experiment_count * cv_folds
    )

    completed_fits = int(

        comparison["classifier_fits"].sum()
    )

    require(
        completed_fits == expected_fits,
        "Classifier fit count mismatch."
    )

    require(
        len(oof_predictions)
        == 4515 * experiment_count,
        "Combined OOF record count mismatch."
    )

    require(
        len(fold_metrics) == expected_fits,
        "Fold report count mismatch."
    )

    require(
        len(pooled_per_class)
        == 10 * experiment_count,
        "Pooled class report count mismatch."
    )

    require(
        len(fold_per_class)
        == 10 * expected_fits,
        "Fold class report count mismatch."
    )

    # ========================================================
    # 13. SAVE CSV REPORTS
    # ========================================================

    reports = {

        "logistic_regression_comparison.csv":
            comparison,

        "logistic_regression_fold_metrics.csv":
            fold_metrics,

        "logistic_regression_fold_per_class.csv":
            fold_per_class,

        "logistic_regression_pooled_per_class.csv":
            pooled_per_class,

        "logistic_regression_cv_aggregation.csv":
            cv_aggregation,

        "logistic_regression_oof_predictions.csv":
            oof_predictions,

        "logistic_regression_feature_coefficients.csv":
            feature_coefficients,

        "logistic_regression_class_coefficients.csv":
            class_coefficients,

        "logistic_regression_feature_summary.csv":
            feature_summary,

        "logistic_regression_baseline_comparison.csv":
            baseline_comparison
    }

    output_hashes = {}

    for filename, frame in reports.items():

        path = REPORT_DIR / filename

        frame.to_csv(path, index=False)

        output_hashes[
            relative_path(path)
        ] = sha256_file(path)

    # Save confusion matrices for every experiment.

    for result in results:

        experiment_id = result[
            "summary"
        ]["experiment_id"]

        for matrix_type in [

            "confusion_matrix",

            "normalized_confusion_matrix"
        ]:

            path = REPORT_DIR / (

                f"{experiment_id}_{matrix_type}.csv"
            )

            result[matrix_type].to_csv(

                path,

                index_label="actual_asana"
            )

            output_hashes[
                relative_path(path)
            ] = sha256_file(path)

    # ========================================================
    # 14. BEST LOGISTIC REGRESSION CANDIDATE
    # ========================================================

    best = comparison.iloc[0]

    best_candidate = {

        "experiment_id":
            str(best["experiment_id"]),

        "model_name":
            "Logistic Regression",

        "pipeline_id":
            str(best["pipeline_id"]),

        "C":
            float(best["C"]),

        "imbalance_strategy":
            str(best["imbalance_strategy"]),

        "predictor_count":
            int(best["predictor_count"]),

        "cv_macro_f1_mean":
            float(best["cv_macro_f1_mean"]),

        "cv_macro_f1_std":
            float(best["cv_macro_f1_std"]),

        "cv_balanced_accuracy_mean":
            float(
                best["cv_balanced_accuracy_mean"]
            ),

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

        "macro_f1_gain_over_geometry":
            float(best["macro_f1_gain_over_geometry"])
    }

    # ========================================================
    # 15. VERIFY PROTECTED ARTIFACTS
    # ========================================================

    protected_count = verify_hash_registry(

        protected_registry
    )

    print("[PASS] Protected artifacts unchanged")

    source_hashes = {}

    for filename in [

        "src/asana_logistic_regression_engine.py",

        "src/train_asana_logistic_regression.py"
    ]:

        source_hashes[filename] = sha256_file(

            PROJECT_ROOT / filename
        )

    # ========================================================
    # 16. PHASE 10.5 HANDOVER
    # ========================================================

    next_handover = {

        "source_phase":
            "10.4",

        "destination_phase":
            "10.5",

        "task":
            "asana",

        "class_names":
            handover["class_names"],

        "class_count":
            10,

        "training_records":
            4515,

        "cv_folds":
            cv_folds,

        "primary_metric":
            "full_macro_f1",

        "secondary_metric":
            "full_balanced_accuracy",

        "minimum_available_features":
            1,

        "baseline_performance":
            baseline_performance,

        "best_logistic_regression_candidate":
            best_candidate,

        "logistic_regression_experiment_ids":
            list(LOGISTIC_REGRESSION_EXPERIMENTS),

        "logistic_regression_experiment_registry":
            LOGISTIC_REGRESSION_EXPERIMENTS,

        "logistic_regression_comparison_path":
            relative_path(
                REPORT_DIR
                / "logistic_regression_comparison.csv"
            ),

        "logistic_regression_oof_predictions_path":
            relative_path(
                REPORT_DIR
                / "logistic_regression_oof_predictions.csv"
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

        "logistic_regression_report_sha256":
            output_hashes.copy(),

        "logistic_regression_training_completed":
            True,

        "ready_for_phase_10_5":
            True
    }

    write_json(

        HANDOVER_PATH,

        next_handover
    )

    output_hashes[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # ========================================================
    # 17. FINAL COMPLETION SUMMARY
    # ========================================================

    summary = {

        "phase":
            "10.4",

        "phase_name":
            "Multiclass Logistic Regression Training",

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

        "logistic_regression_experiments":
            experiment_count,

        "regularization_strengths": sorted(comparison["C"].unique().tolist()),

        "preprocessing_pipelines": int(comparison["pipeline_id"].nunique()),

        "imbalance_strategies": int(comparison["imbalance_strategy"].nunique()),

        "cv_folds":
            cv_folds,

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

        "feature_coefficient_rows":
            len(feature_coefficients),

        "class_coefficient_rows":
            len(class_coefficients),

        "zero_feature_training_records":
            3,

        "zero_feature_abstentions_per_experiment":
            3,

        "group_leakage":
            0,

        "convergence_warnings":
            int(
                comparison[
                    "convergence_warnings"
                ].sum()
            ),

        "best_logistic_regression_candidate":
            best_candidate,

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

            "numpy": np.__version__,

            "pandas": pd.__version__,

            "scikit_learn": sklearn.__version__
        },

        "source_code_sha256":
            source_hashes,

        "output_report_sha256":
            output_hashes,

        "logistic_regression_training_completed":
            True,

        "ready_for_phase_10_5":
            True
    }

    write_json(

        SUMMARY_PATH,

        summary
    )

    # ========================================================
    # 18. DISPLAY FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 70)

    print("LOGISTIC REGRESSION PERFORMANCE COMPARISON")

    print("=" * 70)

    print(

        comparison[[

            "logistic_regression_rank",

            "experiment_id",

            "pipeline_id",

            "C",

            "imbalance_strategy",

            "cv_macro_f1_mean",

            "cv_macro_f1_std",

            "full_accuracy",

            "full_balanced_accuracy"

        ]].to_string(index=False)
    )

    print("\nBEST LOGISTIC REGRESSION CANDIDATE")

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

    print("PHASE 10.4 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 10.5: RANDOM FOREST")

    print("=" * 70)


if __name__ == "__main__":

    main()
