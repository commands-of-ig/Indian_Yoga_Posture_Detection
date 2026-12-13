
"""
Phase 10.3 - Baseline Asana Model Training.

Training partition only.
No original validation or test evaluation.
No permanent fitted classifiers are saved.
"""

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

from asana_baseline_engine import (
    AsanaBaselineEngine,
    BASELINE_EXPERIMENTS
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

EVALUATION_DIR = (
    ASANA_REPORTS_DIR / "evaluation"
)

REPORT_DIR = (
    ASANA_REPORTS_DIR / "baselines"
)

PREVIOUS_SUMMARY_PATH = (

    EVALUATION_DIR

    / "classification_evaluation_summary.json"
)

PREVIOUS_HANDOVER_PATH = (

    EVALUATION_DIR

    / "classification_evaluation_handover.json"
)

SUMMARY_PATH = (

    REPORT_DIR

    / "asana_baseline_training_summary.json"
)

HANDOVER_PATH = (

    REPORT_DIR

    / "asana_baseline_training_handover.json"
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

            lambda: file.read(
                1024 * 1024
            ),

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
            f"Conflicting hash: {filename}"
        )

    registry[filename] = expected


def verify_hash_registry(registry):

    for filename, expected in registry.items():

        path = PROJECT_ROOT / filename

        require(
            path.is_file(),
            f"Missing protected file: {filename}"
        )

        require(
            sha256_file(path) == expected,
            f"Protected artifact changed: {filename}"
        )

    return len(registry)


# ============================================================
# 3. VERIFY PHASE 10.2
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
            previous["phase"] == "10.2",

        "previous_phase_completed":
            previous[
                "classification_evaluation_engine_completed"
            ],

        "previous_checks_complete":
            previous["previous_phase_checks_passed"]
            == previous["previous_phase_checks_total"],

        "synthetic_tests_complete":
            previous["synthetic_tests_passed"]
            == previous["synthetic_tests_total"],

        "synthetic_tests_nonempty":
            previous["synthetic_tests_total"] > 0,

        "previous_phase_ready":
            previous["ready_for_phase_10_3"],

        "handover_destination_correct":
            handover["destination_phase"] == "10.3",

        "handover_ready":
            handover["ready_for_phase_10_3"],

        "correct_task":
            handover["task"] == "asana",

        "correct_class_count":
            handover["class_count"] == 10,

        "correct_primary_metric":
            handover["primary_metric"]
            == "full_macro_f1",

        "correct_secondary_metric":
            handover["secondary_metric"]
            == "full_balanced_accuracy",

        "correct_abstention_label":
            handover["abstention_label"] == -1,

        "correct_availability_gate":
            handover["minimum_available_features"] == 1,

        "evaluation_engine_validated":
            handover["evaluation_engine_validated"],

        "full_cohort_evaluation_validated":
            previous["full_cohort_evaluation_validated"],

        "covered_evaluation_validated":
            previous["covered_record_evaluation_validated"],

        "zero_feature_abstention_validated":
            previous["zero_feature_abstention_validated"],

        "oof_collection_validated":
            previous["oof_collection_validated"],

        "cv_aggregation_validated":
            previous["cv_aggregation_validated"],

        "no_previous_models_trained":
            previous["models_trained"] == 0,

        "no_previous_test_analysis":
            previous["test_records_analyzed"] == 0,

        "test_selection_disabled":
            not handover["test_model_selection_allowed"],

        "baseline_ids_correct":
            handover["baseline_experiment_ids"]
            == list(BASELINE_EXPERIMENTS),

        "protected_artifacts_unchanged":
            previous["protected_artifacts_unchanged"]
    }

    for name, condition in checks.items():

        require(
            condition,
            f"Prerequisite failed: {name}"
        )

        print(f"[PASS] {name}")

    # ========================================================
    # 4. PROTECTED ARTIFACT REGISTRY
    # ========================================================

    registry = {}

    for source in [

        handover["protected_artifact_sha256"],

        previous["source_code_sha256"],

        previous["output_report_sha256"],

        handover["evaluation_report_sha256"]
    ]:

        for filename, expected in source.items():

            register_hash(
                registry,
                filename,
                expected
            )

    register_hash(

        registry,

        relative_path(
            PREVIOUS_SUMMARY_PATH
        ),

        sha256_file(
            PREVIOUS_SUMMARY_PATH
        )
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
# 5. TRAINING DATA VALIDATION
# ============================================================

def validate_training_dataset(
    dataset,
    loader,
    handover
):

    X = np.asarray(dataset["X"])

    y = np.asarray(dataset["y"])

    groups = np.asarray(
        dataset["groups"]
    )

    counts = np.asarray(
        dataset["available_features"]
    )

    require(
        X.shape == (4515, 250),
        f"Unexpected training shape: {X.shape}"
    )

    require(
        dataset["split"] == "train",
        "Non-training dataset loaded."
    )

    require(
        len(y) == len(groups) == 4515,
        "Training alignment mismatch."
    )

    require(
        np.array_equal(
            np.unique(y),
            np.arange(10)
        ),
        "Incorrect encoded class set."
    )

    class_names = handover[
        "class_names"
    ]

    expected_labels = np.asarray([

        class_names[int(value)]

        for value in y
    ])

    require(
        np.array_equal(
            expected_labels,
            np.asarray(dataset["labels"])
        ),
        "Target encoding mismatch."
    )

    require(
        int((counts == 0).sum()) == 3,
        "Unexpected zero-feature record count."
    )

    assignments = np.asarray(
        dataset["folds"]
    )

    fold_ids = np.unique(
        assignments
    )

    require(
        len(fold_ids) == handover["cv_folds"],
        "Frozen fold count mismatch."
    )

    assignment_counts = np.zeros(
        len(X),
        dtype=np.int64
    )

    for fold_info in loader.iter_cv_folds(
        dataset
    ):

        fit_indices = fold_info[
            "fit_indices"
        ]

        eval_indices = fold_info[
            "eval_indices"
        ]

        require(
            not set(groups[fit_indices])
            .intersection(groups[eval_indices]),
            "Group leakage detected."
        )

        assignment_counts[
            eval_indices
        ] += 1

    require(
        np.all(assignment_counts == 1),
        "Incomplete CV evaluation coverage."
    )

    print(
        "[PASS] Training dataset:",
        X.shape
    )

    print(
        "[PASS] Frozen CV folds:",
        len(fold_ids)
    )

    print(
        "[PASS] Zero-feature records:",
        int((counts == 0).sum())
    )

    return len(fold_ids)


# ============================================================
# 6. VERIFY EXPERIMENT RESULTS
# ============================================================

def validate_experiment_result(
    result,
    dataset,
    cv_folds
):

    summary = result["summary"]

    oof = result["oof_predictions"]

    require(
        len(oof) == len(dataset["y"]),
        "Incomplete OOF predictions."
    )

    require(
        oof["sha256"].is_unique,
        "Duplicate OOF image hashes."
    )

    require(
        oof["assignment_count"].eq(1).all(),
        "Incorrect OOF assignment counts."
    )

    require(
        summary["classifier_fits"] == cv_folds,
        "Incorrect classifier fit count."
    )

    require(
        summary["group_leakage"] == 0,
        "Experiment group leakage."
    )

    require(
        summary["abstained_records"] == 3,
        "Zero-feature abstention mismatch."
    )

    require(
        summary["convergence_warnings"] == 0,
        "Classifier failed to converge. "
        "Investigate before completing Phase 10.3."
    )

    require(
        oof.loc[
            oof["available_features"] == 0,
            "predicted_id"
        ].eq(-1).all(),
        "Zero-feature prediction was not abstained."
    )

    require(
        result["confusion_matrix"].shape
        == (10, 11),
        "Incorrect confusion matrix shape."
    )

    require(
        result["confusion_matrix"]
        .to_numpy().sum() == len(oof),
        "Confusion matrix record loss."
    )

    require(
        len(result["pooled_per_class"]) == 10,
        "Incomplete per-class metrics."
    )

    require(
        len(result["fold_metrics"]) == cv_folds,
        "Incomplete fold metrics."
    )

    # Independent accuracy reconstruction.

    expected_accuracy = float(
        oof["correct"].mean()
    )

    require(
        np.isclose(
            expected_accuracy,
            summary["full_accuracy"]
        ),
        "Independent accuracy verification failed."
    )

    # Independent coverage reconstruction.

    expected_coverage = float(
        (~oof["abstained"]).mean()
    )

    require(
        np.isclose(
            expected_coverage,
            summary["prediction_coverage"]
        ),
        "Independent coverage verification failed."
    )

    # Independent Macro F1 reconstruction.

    matrix = result[
        "confusion_matrix"
    ].to_numpy(dtype=float)

    tp = np.diag(
        matrix[:, :10]
    )

    fp = matrix[:, :10].sum(
        axis=0
    ) - tp

    fn = matrix.sum(
        axis=1
    ) - tp

    denominator = (
        2 * tp + fp + fn
    )

    f1 = np.divide(

        2 * tp,

        denominator,

        out=np.zeros_like(tp),

        where=denominator != 0
    )

    require(
        np.isclose(
            f1.mean(),
            summary["full_macro_f1"]
        ),
        "Independent Macro F1 verification failed."
    )

    print(
        "[PASS] Experiment validated:",
        summary["experiment_id"]
    )


# ============================================================
# 7. MAIN IMPLEMENTATION
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 10.3: BASELINE ASANA MODEL TRAINING"
    )

    print("=" * 70)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    require(
        not SUMMARY_PATH.exists(),
        "Phase 10.3 completion summary already exists. "
        "Do not overwrite completed experiments."
    )

    (
        previous,
        handover,
        protected_registry,
        previous_checks
    ) = verify_previous_phase()

    # ========================================================
    # 8. LOAD TRAINING PARTITION ONLY
    # ========================================================

    loader = ModelReadyDatasetLoader(
        verify_integrity=True
    )

    dataset = loader.load(
        task="asana",
        split="train"
    )

    cv_folds = validate_training_dataset(
        dataset,
        loader,
        handover
    )

    original_X = dataset["X"].copy()

    original_y = dataset["y"].copy()

    original_groups = dataset["groups"].copy()

    original_folds = dataset["folds"].copy()

    engine = AsanaBaselineEngine(
        loader=loader,
        class_names=handover["class_names"]
    )

    # ========================================================
    # 9. EXECUTE BASELINE EXPERIMENTS
    # ========================================================

    experiment_results = []

    for experiment_id in BASELINE_EXPERIMENTS:

        result = engine.run_experiment(
            experiment_id,
            dataset
        )

        validate_experiment_result(
            result,
            dataset,
            cv_folds
        )

        experiment_results.append(
            result
        )

    # ========================================================
    # 10. VERIFY ORIGINAL DATA IMMUTABILITY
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
        "Original similarity groups changed."
    )

    require(
        np.array_equal(
            original_folds,
            dataset["folds"]
        ),
        "Original CV assignments changed."
    )

    print(
        "[PASS] Original training dataset unchanged"
    )

    # ========================================================
    # 11. BUILD COMBINED REPORTS
    # ========================================================

    comparison = pd.DataFrame([

        result["summary"]

        for result in experiment_results
    ])

    comparison = comparison.sort_values(

        by=[

            "cv_macro_f1_mean",

            "cv_balanced_accuracy_mean",

            "experiment_id"
        ],

        ascending=[
            False,
            False,
            True
        ]

    ).reset_index(drop=True)

    comparison.insert(

        0,

        "baseline_rank",

        np.arange(
            1,
            len(comparison) + 1
        )
    )

    fold_metrics = pd.concat([

        result["fold_metrics"]

        for result in experiment_results

    ], ignore_index=True)

    fold_per_class = pd.concat([

        result["fold_per_class"]

        for result in experiment_results

    ], ignore_index=True)

    pooled_per_class = pd.concat([

        result["pooled_per_class"]

        for result in experiment_results

    ], ignore_index=True)

    cv_aggregation = pd.concat([

        result["cv_aggregation"]

        for result in experiment_results

    ], ignore_index=True)

    oof_predictions = pd.concat([

        result["oof_predictions"]

        for result in experiment_results

    ], ignore_index=True)

    # ========================================================
    # 12. SAVE PERFORMANCE REPORTS
    # ========================================================

    reports = {

        "asana_baseline_comparison.csv":
            comparison,

        "asana_baseline_fold_metrics.csv":
            fold_metrics,

        "asana_baseline_fold_per_class.csv":
            fold_per_class,

        "asana_baseline_pooled_per_class.csv":
            pooled_per_class,

        "asana_baseline_cv_aggregation.csv":
            cv_aggregation,

        "asana_baseline_oof_predictions.csv":
            oof_predictions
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

    # ========================================================
    # 13. SAVE CONFUSION MATRICES
    # ========================================================

    for result in experiment_results:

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
    # 14. FINAL INTEGRITY VERIFICATION
    # ========================================================

    protected_count = verify_hash_registry(
        protected_registry
    )

    expected_fits = (
        len(BASELINE_EXPERIMENTS)
        * cv_folds
    )

    completed_fits = int(
        comparison["classifier_fits"].sum()
    )

    require(
        completed_fits == expected_fits,
        "Incorrect completed fit count."
    )

    require(
        len(oof_predictions) == 4515 * 3,
        "Incorrect combined OOF record count."
    )

    require(
        len(fold_metrics) == expected_fits,
        "Incorrect combined fold report count."
    )

    require(
        len(pooled_per_class) == 30,
        "Incorrect pooled per-class report count."
    )

    require(
        len(fold_per_class)
        == expected_fits * 10,
        "Incorrect fold per-class report count."
    )

    print(
        "[PASS] Protected artifacts unchanged"
    )

    # ========================================================
    # 15. BASELINE PERFORMANCE EXTRACTION
    # ========================================================

    performance = {}

    for _, row in comparison.iterrows():

        performance[row["experiment_id"]] = {

            "model_name":
                row["model_name"],

            "representation":
                row["representation"],

            "cv_macro_f1_mean":
                float(row["cv_macro_f1_mean"]),

            "cv_macro_f1_std":
                float(row["cv_macro_f1_std"]),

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

            "abstained_records":
                int(row["abstained_records"]),

            "fit_time_seconds":
                float(row["fit_time_seconds"])
        }

    geometry_gain = (

        performance["E003"]["cv_macro_f1_mean"]

        - performance["E001"]["cv_macro_f1_mean"]
    )

    mask_gain = (

        performance["E002"]["cv_macro_f1_mean"]

        - performance["E001"]["cv_macro_f1_mean"]
    )

    geometry_mask_gap = (

        performance["E003"]["cv_macro_f1_mean"]

        - performance["E002"]["cv_macro_f1_mean"]
    )

    # ========================================================
    # 16. SOURCE CODE HASHES
    # ========================================================

    source_hashes = {}

    for filename in [

        "src/asana_baseline_engine.py",

        "src/train_asana_baselines.py"
    ]:

        source_hashes[filename] = sha256_file(
            PROJECT_ROOT / filename
        )

    # ========================================================
    # 17. PHASE 10.4 HANDOVER
    # ========================================================

    next_handover = {

        "source_phase":
            "10.3",

        "destination_phase":
            "10.4",

        "task":
            "asana",

        "class_names":
            handover["class_names"],

        "class_count":
            10,

        "cv_folds":
            cv_folds,

        "training_records":
            4515,

        "baseline_experiment_ids":
            list(BASELINE_EXPERIMENTS),

        "baseline_performance":
            performance,

        "baseline_engine_module":
            "src/asana_baseline_engine.py",

        "baseline_comparison_path":
            relative_path(
                REPORT_DIR
                / "asana_baseline_comparison.csv"
            ),

        "baseline_oof_predictions_path":
            relative_path(
                REPORT_DIR
                / "asana_baseline_oof_predictions.csv"
            ),

        "primary_metric":
            "full_macro_f1",

        "secondary_metric":
            "full_balanced_accuracy",

        "minimum_available_features":
            1,

        "diagnostic_only_experiments":
            ["E001", "E002"],

        "geometry_baseline_experiment":
            "E003",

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

        "baseline_report_sha256":
            output_hashes.copy(),

        "baseline_training_completed":
            True,

        "ready_for_phase_10_4":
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
    # 18. FINAL SUMMARY
    # ========================================================

    summary = {

        "phase":
            "10.3",

        "phase_name":
            "Baseline Asana Model Training",

        "created_at_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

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

        "baseline_experiments":
            3,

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

        "unique_training_records":
            4515,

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

        "baseline_performance":
            performance,

        "geometry_macro_f1_gain_over_dummy":
            float(geometry_gain),

        "mask_macro_f1_gain_over_dummy":
            float(mask_gain),

        "geometry_minus_mask_macro_f1":
            float(geometry_mask_gap),

        "mask_only_baseline_diagnostic_only":
            True,

        "independent_accuracy_verified":
            True,

        "independent_macro_f1_verified":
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

        "protected_artifacts_verified":
            protected_count,

        "protected_artifacts_unchanged":
            True,

        "csv_reports_generated":
            12,

        "source_code_sha256":
            source_hashes,

        "output_report_sha256":
            output_hashes,

        "baseline_training_completed":
            True,

        "ready_for_phase_10_4":
            True
    }

    write_json(
        SUMMARY_PATH,
        summary
    )

    # ========================================================
    # 19. DISPLAY RESULTS
    # ========================================================

    print("\n" + "=" * 70)

    print("BASELINE PERFORMANCE COMPARISON")

    print("=" * 70)

    print(

        comparison[[

            "experiment_id",

            "model_name",

            "cv_macro_f1_mean",

            "cv_macro_f1_std",

            "full_accuracy",

            "full_macro_f1",

            "full_balanced_accuracy",

            "prediction_coverage"

        ]].to_string(index=False)
    )

    print(
        "\nGeometry gain over Dummy:",
        geometry_gain
    )

    print(
        "Mask-only gain over Dummy:",
        mask_gain
    )

    print(
        "Geometry minus mask Macro F1:",
        geometry_mask_gap
    )

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("=" * 70)

    print(
        "PHASE 10.3 COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 10.4: LOGISTIC REGRESSION"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()
