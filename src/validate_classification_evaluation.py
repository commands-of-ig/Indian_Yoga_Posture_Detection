
"""
Phase 10.2 - Classification Evaluation Engine Validation.

Uses synthetic predictions only.

No real dataset records are evaluated.
No classifiers are trained.
"""

import json
import hashlib

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from asana_training_config import (
    PROJECT_ROOT,
    ASANA_CLASSES,
    N_CLASSES,
    N_CV_FOLDS,
    N_RAW_PREDICTORS,
    ASANA_REPORTS_DIR,
    CONFIGURATION_SUMMARY_PATH,
    CONFIGURATION_HANDOVER_PATH,
    EXPERIMENT_CONFIGURATION_PATH
)

from classification_evaluation_engine import (
    ClassificationEvaluationEngine,
    OutOfFoldPredictionCollector,
    ABSTENTION_LABEL
)


# ============================================================
# 1. OUTPUT PATHS
# ============================================================

REPORT_DIR = (
    ASANA_REPORTS_DIR
    / "evaluation"
)

SUMMARY_PATH = (
    REPORT_DIR
    / "classification_evaluation_summary.json"
)

HANDOVER_PATH = (
    REPORT_DIR
    / "classification_evaluation_handover.json"
)

TESTS_PATH = (
    REPORT_DIR
    / "evaluation_synthetic_tests.csv"
)

METRICS_PATH = (
    REPORT_DIR
    / "evaluation_metric_examples.csv"
)

PER_CLASS_PATH = (
    REPORT_DIR
    / "evaluation_per_class_examples.csv"
)

CONFUSION_PATH = (
    REPORT_DIR
    / "evaluation_confusion_matrix.csv"
)

CV_PATH = (
    REPORT_DIR
    / "evaluation_cv_aggregation.csv"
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


def verify_hash_registry(registry):

    for filename, expected in (
        registry.items()
    ):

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
# 3. VERIFY PHASE 10.1
# ============================================================

def verify_previous_phase():

    summary = read_json(
        CONFIGURATION_SUMMARY_PATH
    )

    handover = read_json(
        CONFIGURATION_HANDOVER_PATH
    )

    configuration = read_json(
        EXPERIMENT_CONFIGURATION_PATH
    )

    checks = {

        "correct_previous_phase":
            summary["phase"] == "10.1",

        "all_previous_checks_passed":
            summary["checks_passed"]
            == summary["checks_total"],

        "previous_phase_completed":
            summary[
                "asana_training_configuration_completed"
            ],

        "previous_phase_ready":
            summary["ready_for_phase_10_2"],

        "handover_destination_correct":
            handover["destination_phase"]
            == "10.2",

        "handover_ready":
            handover["ready_for_phase_10_2"],

        "experiment_configuration_hash_correct":
            sha256_file(
                EXPERIMENT_CONFIGURATION_PATH
            )
            == handover[
                "experiment_configuration_sha256"
            ],

        "correct_task":
            configuration["task"]
            == "asana",

        "correct_class_count":
            summary["asana_classes"]
            == N_CLASSES,

        "correct_class_order":
            configuration["asana_classes"]
            == ASANA_CLASSES,

        "correct_target_encoding":
            configuration["target_encoding"][
                "label_to_id"
            ]
            == {
                name: i
                for i, name in enumerate(
                    ASANA_CLASSES
                )
            },

        "correct_predictor_count":
            summary["raw_predictors"]
            == N_RAW_PREDICTORS,

        "correct_cv_fold_count":
            summary["cv_folds"]
            == N_CV_FOLDS,

        "group_leakage_zero":
            summary[
                "cross_validation_group_leakage"
            ] == 0,

        "macro_f1_primary_metric":
            summary["primary_metric"]
            == "macro_f1",

        "balanced_accuracy_secondary_metric":
            summary["secondary_metric"]
            == "balanced_accuracy",

        "no_test_records_analyzed":
            summary["test_records_analyzed"]
            == 0,

        "no_validation_records_analyzed":
            summary[
                "validation_records_analyzed"
            ] == 0,

        "no_models_trained":
            summary["models_trained"] == 0,

        "zero_feature_gate_enabled":
            configuration["experiment_policy"][
                "abstain_on_zero_feature_inference"
            ],

        "minimum_feature_gate_correct":
            configuration["experiment_policy"][
                "minimum_available_features"
            ] == 1,

        "protected_artifacts_unchanged":
            summary[
                "protected_artifacts_unchanged"
            ],

        "frozen_implementations_unchanged":
            summary[
                "frozen_implementations_unchanged"
            ],

        "test_selection_disabled":
            not summary[
                "test_used_for_model_selection"
            ]
    }

    for name, condition in checks.items():

        require(
            condition,
            f"Previous phase check failed: {name}"
        )

        print(f"[PASS] {name}")

    registry = {}

    for source in [

        configuration[
            "protected_artifact_sha256"
        ],

        summary[
            "source_code_sha256"
        ],

        summary[
            "output_report_sha256"
        ]
    ]:

        for filename, expected in (
            source.items()
        ):

            if filename in registry:

                require(
                    registry[filename]
                    == expected,
                    f"Conflicting hash: {filename}"
                )

            registry[filename] = expected

    registry[
        relative_path(
            CONFIGURATION_SUMMARY_PATH
        )
    ] = sha256_file(
        CONFIGURATION_SUMMARY_PATH
    )

    protected_count = (
        verify_hash_registry(registry)
    )

    print(
        "[PASS] Protected artifacts:",
        protected_count
    )

    return (
        summary,
        configuration,
        registry,
        len(checks)
    )


# ============================================================
# 4. SYNTHETIC TEST UTILITIES
# ============================================================

def run_synthetic_tests():

    rows = []

    def check(name, condition):

        passed = bool(condition)

        rows.append({

            "test": name,

            "passed": passed
        })

        require(
            passed,
            f"Synthetic test failed: {name}"
        )

        print(f"[PASS] {name}")

    def expect_error(name, operation):

        try:

            operation()

        except ValueError:

            check(name, True)

        else:

            check(name, False)

    engine = ClassificationEvaluationEngine(
        ASANA_CLASSES
    )

    y = np.arange(
        N_CLASSES,
        dtype=np.int64
    )

    available = np.full(
        N_CLASSES,
        125,
        dtype=np.int64
    )

    # ========================================================
    # 5. PERFECT CLASSIFICATION
    # ========================================================

    perfect = engine.evaluate(
        y,
        y.copy(),
        available
    )

    perfect_metrics = perfect[
        "full_cohort_metrics"
    ]

    for metric in [

        "accuracy",

        "balanced_accuracy",

        "macro_precision",

        "macro_recall",

        "macro_f1",

        "weighted_f1",

        "matthews_correlation_coefficient"
    ]:

        check(
            f"perfect_{metric}",
            np.isclose(
                perfect_metrics[metric],
                1.0
            )
        )

    check(
        "perfect_coverage",
        perfect["prediction_coverage"] == 1
    )

    check(
        "perfect_abstention_rate",
        perfect["abstention_rate"] == 0
    )

    check(
        "perfect_confusion_matrix",
        np.array_equal(

            perfect[
                "confusion_matrix"
            ].to_numpy()[:, :N_CLASSES],

            np.eye(
                N_CLASSES,
                dtype=int
            )
        )
    )

    # ========================================================
    # 6. COMPLETELY INCORRECT PREDICTIONS
    # ========================================================

    wrong_predictions = (
        y + 1
    ) % N_CLASSES

    wrong = engine.evaluate(
        y,
        wrong_predictions,
        available
    )

    check(
        "incorrect_accuracy_zero",
        wrong["full_cohort_metrics"][
            "accuracy"
        ] == 0
    )

    check(
        "incorrect_macro_f1_zero",
        wrong["full_cohort_metrics"][
            "macro_f1"
        ] == 0
    )

    check(
        "incorrect_balanced_accuracy_zero",
        wrong["full_cohort_metrics"][
            "balanced_accuracy"
        ] == 0
    )

    check(
        "incorrect_coverage_complete",
        wrong["prediction_coverage"] == 1
    )

    # ========================================================
    # 7. MAJORITY-CLASS BASELINE
    # ========================================================

    majority_predictions = np.zeros_like(
        y
    )

    majority = engine.evaluate(
        y,
        majority_predictions,
        available
    )

    check(
        "majority_accuracy_correct",
        np.isclose(
            majority[
                "full_cohort_metrics"
            ]["accuracy"],
            0.1
        )
    )

    check(
        "majority_macro_f1_correct",
        np.isclose(

            majority[
                "full_cohort_metrics"
            ]["macro_f1"],

            2 / 110
        )
    )

    # ========================================================
    # 8. PARTIAL ABSTENTION
    # ========================================================

    partial_counts = available.copy()

    partial_counts[:2] = 0

    partial = engine.evaluate(
        y,
        y.copy(),
        partial_counts
    )

    check(
        "partial_abstention_count",
        partial["abstained_records"] == 2
    )

    check(
        "partial_covered_count",
        partial["covered_records"] == 8
    )

    check(
        "partial_coverage_correct",
        np.isclose(
            partial["prediction_coverage"],
            0.8
        )
    )

    check(
        "partial_abstention_rate_correct",
        np.isclose(
            partial["abstention_rate"],
            0.2
        )
    )

    check(
        "partial_full_accuracy_correct",
        np.isclose(
            partial[
                "full_cohort_metrics"
            ]["accuracy"],
            0.8
        )
    )

    check(
        "partial_covered_accuracy_correct",
        partial[
            "covered_record_metrics"
        ]["accuracy"] == 1
    )

    check(
        "partial_full_macro_f1_correct",
        np.isclose(
            partial[
                "full_cohort_metrics"
            ]["macro_f1"],
            0.8
        )
    )

    check(
        "partial_covered_macro_f1_fixed_labels",
        np.isclose(
            partial[
                "covered_record_metrics"
            ]["macro_f1"],
            0.8
        )
    )

    check(
        "partial_confusion_abstention_column",
        partial[
            "confusion_matrix"
        ]["Abstained"].sum() == 2
    )

    check(
        "partial_confusion_record_conservation",
        partial[
            "confusion_matrix"
        ].to_numpy().sum() == len(y)
    )

    check(
        "partial_per_class_coverage_correct",
        partial[
            "per_class_metrics"
        ].iloc[0]["coverage"] == 0
    )

    check(
        "partial_normalized_matrix_valid",
        np.allclose(

            partial[
                "normalized_confusion_matrix"
            ].sum(axis=1),

            1.0
        )
    )

    # ========================================================
    # 9. COMPLETE ABSTENTION
    # ========================================================

    all_abstained = engine.evaluate(

        y,

        y.copy(),

        np.zeros_like(available)
    )

    check(
        "complete_abstention_coverage_zero",
        all_abstained[
            "prediction_coverage"
        ] == 0
    )

    check(
        "complete_abstention_rate_one",
        all_abstained[
            "abstention_rate"
        ] == 1
    )

    check(
        "complete_abstention_accuracy_zero",
        all_abstained[
            "full_cohort_metrics"
        ]["accuracy"] == 0
    )

    check(
        "complete_abstention_macro_f1_zero",
        all_abstained[
            "full_cohort_metrics"
        ]["macro_f1"] == 0
    )

    check(
        "complete_abstention_covered_metrics_undefined",
        all_abstained[
            "covered_record_metrics"
        ] is None
    )

    # ========================================================
    # 10. INPUT IMMUTABILITY
    # ========================================================

    original = y.copy()

    gated = engine.apply_abstention(
        original,
        partial_counts
    )

    check(
        "original_predictions_unchanged",
        np.array_equal(
            original,
            y
        )
    )

    check(
        "gated_predictions_correct",
        np.all(
            gated[:2]
            == ABSTENTION_LABEL
        )
    )

    # ========================================================
    # 11. INVALID INPUT PROTECTION
    # ========================================================

    expect_error(

        "reject_target_length_mismatch",

        lambda: engine.evaluate(
            y[:-1],
            y,
            available
        )
    )

    expect_error(

        "reject_invalid_prediction_class",

        lambda: engine.evaluate(
            y,
            np.full_like(y, 99),
            available
        )
    )

    expect_error(

        "reject_invalid_target_class",

        lambda: engine.evaluate(
            np.full_like(y, -1),
            y,
            available
        )
    )

    expect_error(

        "reject_negative_feature_counts",

        lambda: engine.evaluate(
            y,
            y,
            np.full_like(available, -1)
        )
    )

    expect_error(

        "reject_excessive_feature_counts",

        lambda: engine.evaluate(
            y,
            y,
            np.full_like(available, 126)
        )
    )

    expect_error(

        "reject_fractional_feature_counts",

        lambda: engine.evaluate(
            y,
            y,
            np.full(len(y), 1.5)
        )
    )

    expect_error(

        "reject_feature_count_length_mismatch",

        lambda: engine.evaluate(
            y,
            y,
            available[:-1]
        )
    )

    expect_error(

        "reject_empty_evaluation",

        lambda: engine.evaluate(
            y[:0],
            y[:0],
            available[:0]
        )
    )

    expect_error(

        "reject_negative_timing",

        lambda: engine.evaluate(
            y,
            y,
            available,
            fit_time_seconds=-1
        )
    )

    # ========================================================
    # 12. TIMED PREDICTION INTERFACE
    # ========================================================

    class SyntheticEstimator:

        def __init__(self):

            self.calls = 0

            self.records = 0

        def predict(self, X):

            self.calls += 1

            self.records += len(X)

            return np.asarray(
                X[:, 0],
                dtype=np.int64
            )

    estimator = SyntheticEstimator()

    X = y.reshape(-1, 1)

    timed = engine.predict_with_abstention(
        estimator,
        X,
        partial_counts
    )

    check(
        "timed_prediction_eligible_records_only",
        estimator.records == 8
    )

    check(
        "timed_prediction_single_call",
        estimator.calls == 1
    )

    check(
        "timed_prediction_nonnegative_time",
        timed[
            "prediction_time_seconds"
        ] >= 0
    )

    check(
        "timed_prediction_gate_correct",
        np.array_equal(
            timed["predictions"],
            gated
        )
    )

    estimator_empty = SyntheticEstimator()

    engine.predict_with_abstention(

        estimator_empty,

        X,

        np.zeros_like(available)
    )

    check(
        "all_abstained_classifier_not_called",
        estimator_empty.calls == 0
    )

    # ========================================================
    # 13. OUT-OF-FOLD PREDICTION COLLECTION
    # ========================================================

    collector = OutOfFoldPredictionCollector(
        n_records=10,
        n_classes=N_CLASSES
    )

    collector.add_fold(

        1,

        np.arange(0, 5),

        y[:5]
    )

    collector.add_fold(

        2,

        np.arange(5, 10),

        y[5:]
    )

    collected = collector.finalize()

    check(
        "oof_prediction_order_preserved",
        np.array_equal(
            collected["predictions"],
            y
        )
    )

    check(
        "oof_each_record_assigned_once",
        np.all(
            collected[
                "assignment_counts"
            ] == 1
        )
    )

    check(
        "oof_fold_ids_preserved",
        np.array_equal(

            collected["fold_ids"],

            np.array(
                [1] * 5 + [2] * 5
            )
        )
    )

    expect_error(

        "oof_reject_duplicate_assignment",

        lambda: collector.add_fold(
            3,
            np.array([0]),
            np.array([0])
        )
    )

    incomplete = (
        OutOfFoldPredictionCollector(
            n_records=10,
            n_classes=N_CLASSES
        )
    )

    expect_error(

        "oof_reject_incomplete_predictions",

        incomplete.finalize
    )

    expect_error(

        "oof_reject_duplicate_indices",

        lambda: incomplete.add_fold(
            1,
            np.array([0, 0]),
            np.array([0, 0])
        )
    )

    expect_error(

        "oof_reject_out_of_range_index",

        lambda: incomplete.add_fold(
            1,
            np.array([10]),
            np.array([0])
        )
    )

    # ========================================================
    # 14. CV AGGREGATION
    # ========================================================

    cv_frame = engine.aggregate_cv_results(
        [
            perfect,
            wrong
        ]
    )

    macro_row = cv_frame.loc[
        cv_frame["metric"]
        == "full_macro_f1"
    ].iloc[0]

    check(
        "cv_macro_f1_mean_correct",
        np.isclose(
            macro_row["mean"],
            0.5
        )
    )

    check(
        "cv_macro_f1_std_correct",
        np.isclose(
            macro_row["std"],
            np.sqrt(0.5)
        )
    )

    check(
        "cv_fold_count_correct",
        macro_row["folds_available"] == 2
    )

    # ========================================================
    # 15. BINARY CLASSIFICATION COMPATIBILITY
    # ========================================================

    binary_engine = (
        ClassificationEvaluationEngine(
            ["Wrong", "Right"]
        )
    )

    binary_y = np.array(
        [0, 0, 1, 1]
    )

    binary_pred = np.array(
        [0, 1, 1, 1]
    )

    binary = binary_engine.evaluate(

        binary_y,

        binary_pred,

        np.array(
            [125, 125, 125, 125]
        )
    )

    check(
        "binary_accuracy_correct",
        np.isclose(
            binary[
                "full_cohort_metrics"
            ]["accuracy"],
            0.75
        )
    )

    check(
        "binary_macro_f1_correct",
        np.isclose(
            binary[
                "full_cohort_metrics"
            ]["macro_f1"],
            11 / 15
        )
    )

    check(
        "binary_wrong_class_recall_correct",
        np.isclose(
            binary[
                "per_class_metrics"
            ].iloc[0]["recall"],
            0.5
        )
    )

    check(
        "binary_confusion_matrix_shape",
        binary[
            "confusion_matrix"
        ].shape == (2, 3)
    )

    # ========================================================
    # 16. GENERATE EXAMPLE REPORTS
    # ========================================================

    scenarios = {

        "perfect": perfect,

        "incorrect": wrong,

        "majority": majority,

        "partial_abstention": partial,

        "complete_abstention": all_abstained
    }

    metric_rows = []

    per_class_frames = []

    for name, result in scenarios.items():

        metric_rows.append(

            engine.flatten_result(

                result,

                metadata={
                    "scenario": name
                }
            )
        )

        frame = result[
            "per_class_metrics"
        ].copy()

        frame.insert(
            0,
            "scenario",
            name
        )

        per_class_frames.append(frame)

    return {

        "tests":
            pd.DataFrame(rows),

        "metrics":
            pd.DataFrame(metric_rows),

        "per_class":
            pd.concat(
                per_class_frames,
                ignore_index=True
            ),

        "confusion":
            partial[
                "confusion_matrix"
            ],

        "cv":
            cv_frame
    }


# ============================================================
# 17. MAIN IMPLEMENTATION
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 10.2: CLASSIFICATION EVALUATION ENGINE"
    )

    print("=" * 70)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    require(
        not SUMMARY_PATH.exists(),
        "Phase 10.2 already completed. "
        "Do not overwrite its completion summary."
    )

    (
        previous,
        configuration,
        protected_registry,
        previous_checks
    ) = verify_previous_phase()

    results = run_synthetic_tests()

    tests = results["tests"]

    require(
        tests["passed"].all(),
        "Synthetic evaluation validation failed."
    )

    results["tests"].to_csv(
        TESTS_PATH,
        index=False
    )

    results["metrics"].to_csv(
        METRICS_PATH,
        index=False
    )

    results["per_class"].to_csv(
        PER_CLASS_PATH,
        index=False
    )

    results["confusion"].to_csv(
        CONFUSION_PATH,
        index_label="actual_asana"
    )

    results["cv"].to_csv(
        CV_PATH,
        index=False
    )

    protected_count = (
        verify_hash_registry(
            protected_registry
        )
    )

    print(
        "[PASS] Protected artifacts unchanged"
    )

    engine_path = (

        PROJECT_ROOT

        / "src"

        / "classification_evaluation_engine.py"
    )

    validator_path = (

        PROJECT_ROOT

        / "src"

        / "validate_classification_evaluation.py"
    )

    source_hashes = {

        relative_path(engine_path):
            sha256_file(engine_path),

        relative_path(validator_path):
            sha256_file(validator_path)
    }

    output_hashes = {}

    for path in [

        TESTS_PATH,

        METRICS_PATH,

        PER_CLASS_PATH,

        CONFUSION_PATH,

        CV_PATH
    ]:

        output_hashes[
            relative_path(path)
        ] = sha256_file(path)

    # ========================================================
    # 18. PHASE 10.3 HANDOVER
    # ========================================================

    handover = {

        "source_phase": "10.2",

        "destination_phase": "10.3",

        "task": "asana",

        "evaluation_engine_module":
            "src/classification_evaluation_engine.py",

        "evaluation_engine_class":
            "ClassificationEvaluationEngine",

        "evaluation_engine_sha256":
            sha256_file(engine_path),

        "oof_collector_class":
            "OutOfFoldPredictionCollector",

        "timed_fit_function":
            "fit_classifier_timed",

        "experiment_configuration_path":
            relative_path(
                EXPERIMENT_CONFIGURATION_PATH
            ),

        "experiment_configuration_sha256":
            sha256_file(
                EXPERIMENT_CONFIGURATION_PATH
            ),

        "class_names":
            ASANA_CLASSES,

        "class_count":
            N_CLASSES,

        "cv_folds":
            N_CV_FOLDS,

        "primary_metric":
            "full_macro_f1",

        "secondary_metric":
            "full_balanced_accuracy",

        "abstention_label":
            ABSTENTION_LABEL,

        "minimum_available_features":
            1,

        "macro_metrics_use_fixed_class_set":
            True,

        "balanced_accuracy_uses_present_classes":
            True,

        "full_cohort_evaluation_required":
            True,

        "covered_record_evaluation_required":
            True,

        "per_class_coverage_required":
            True,

        "oof_prediction_collection_required":
            True,

        "fold_mean_and_std_required":
            True,

        "pooled_oof_metrics_required":
            True,

        "test_model_selection_allowed":
            False,

        "baseline_experiment_ids":
            ["E001", "E002", "E003"],

        "baseline_classifier_fits_planned":
            15,

        "protected_artifact_sha256":
            protected_registry,

        "source_code_sha256":
            source_hashes,

        "evaluation_report_sha256":
            output_hashes.copy(),

        "evaluation_engine_validated":
            True,

        "ready_for_phase_10_3":
            True
    }

    write_json(
        HANDOVER_PATH,
        handover
    )

    output_hashes[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(
        HANDOVER_PATH
    )

    # ========================================================
    # 19. FINAL SUMMARY
    # ========================================================

    summary = {

        "phase": "10.2",

        "phase_name":
            "Reusable Classification Evaluation Engine",

        "created_at_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "previous_phase":
            "10.1",

        "previous_phase_checks_total":
            previous_checks,

        "previous_phase_checks_passed":
            previous_checks,

        "protected_artifacts_verified":
            protected_count,

        "protected_artifacts_unchanged":
            True,

        "asana_classes":
            N_CLASSES,

        "cv_folds":
            N_CV_FOLDS,

        "synthetic_tests_total":
            int(len(tests)),

        "synthetic_tests_passed":
            int(tests["passed"].sum()),

        "synthetic_scenarios":
            len(results["metrics"]),

        "per_class_report_rows":
            len(results["per_class"]),

        "cv_aggregation_report_rows":
            len(results["cv"]),

        "primary_metric":
            "full_macro_f1",

        "secondary_metric":
            "full_balanced_accuracy",

        "full_cohort_evaluation_validated":
            True,

        "covered_record_evaluation_validated":
            True,

        "per_class_metrics_validated":
            True,

        "confusion_matrix_validated":
            True,

        "normalized_confusion_matrix_validated":
            True,

        "prediction_coverage_validated":
            True,

        "abstention_rate_validated":
            True,

        "zero_feature_abstention_validated":
            True,

        "complete_abstention_handling_validated":
            True,

        "prediction_timing_validated":
            True,

        "oof_collection_validated":
            True,

        "cv_aggregation_validated":
            True,

        "binary_classification_compatible":
            True,

        "input_validation_verified":
            True,

        "original_predictions_preserved":
            True,

        "training_records_analyzed":
            0,

        "validation_records_analyzed":
            0,

        "test_records_analyzed":
            0,

        "models_trained":
            0,

        "primary_records_removed":
            0,

        "test_used_for_model_selection":
            False,

        "csv_reports_generated":
            5,

        "evaluation_engine_sha256":
            sha256_file(engine_path),

        "source_code_sha256":
            source_hashes,

        "output_report_sha256":
            output_hashes,

        "classification_evaluation_engine_completed":
            True,

        "ready_for_phase_10_3":
            True,

        "ready_for_baseline_training":
            True
    }

    write_json(
        SUMMARY_PATH,
        summary
    )

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("=" * 70)

    print(
        "PHASE 10.2 COMPLETED SUCCESSFULLY"
    )

    print(
        "READY FOR PHASE 10.3: BASELINE MODEL TRAINING"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()
