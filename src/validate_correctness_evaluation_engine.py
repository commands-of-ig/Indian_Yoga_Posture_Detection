
"""
Phase 11.2: Validate binary correctness evaluation engine.

All metric tests use synthetic data.
No classifier fitting or real dataset evaluation is performed.
"""

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import json
import hashlib

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

from correctness_training_config import (
    PROJECT_ROOT,
    SUMMARY_PATH as PREVIOUS_SUMMARY,
    HANDOVER_PATH as PREVIOUS_HANDOVER,
    CONFIG_PATH,
    REPORT_DIR as CORRECTNESS_REPORT_DIR,
    SUPPORTED_ASANAS,
    REFERENCE_ONLY_ASANAS
)

from correctness_evaluation_engine import (
    CorrectnessEvaluationEngine,
    CorrectnessOOFCollector
)


REPORT_DIR = (

    CORRECTNESS_REPORT_DIR

    / "evaluation_engine"

)

SUMMARY_PATH = (

    REPORT_DIR

    / "correctness_evaluation_engine_summary.json"

)

HANDOVER_PATH = (

    REPORT_DIR

    / "correctness_evaluation_engine_handover.json"

)

TEST_RESULTS = []

SCENARIO_ROWS = []

MATRIX_ROWS = []


# ============================================================
# UTILITIES
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def check(name, condition, category="metric"):

    passed = bool(condition)

    TEST_RESULTS.append({

        "test_name": name,

        "category": category,

        "status": "PASS" if passed else "FAIL"

    })

    print(

        "[PASS]" if passed else "[FAIL]",

        name,

        flush=True

    )

    require(passed, name)


def expect_error(name, function):

    try:

        function()

    except ValueError:

        check(name, True, "input_validation")

    else:

        check(name, False, "input_validation")


def relative_path(path):

    return path.resolve().relative_to(

        PROJECT_ROOT.resolve()

    ).as_posix()


def sha256_file(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def read_json(path):

    require(
        path.is_file(),
        f"Required file missing: {path}"
    )

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def write_json(path, payload):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(

            payload,

            file,

            indent=4,

            allow_nan=False

        )

    temporary.replace(path)


def save_csv(path, frame):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False
    )

    temporary.replace(path)


def merge_registry(destination, source):

    for filename, expected_hash in source.items():

        filename = filename.replace("\\", "/")

        if filename in destination:

            require(

                destination[filename] == expected_hash,

                f"Conflicting artifact hash: {filename}"

            )

        destination[filename] = expected_hash


def verify_registry(registry):

    for filename, expected_hash in registry.items():

        path = PROJECT_ROOT / filename

        require(
            path.is_file(),
            f"Protected artifact missing: {filename}"
        )

        require(

            sha256_file(path) == expected_hash,

            f"Protected artifact changed: {filename}"

        )

    return len(registry)


def close(first, second):

    return np.isclose(
        first,
        second,
        rtol=1e-9,
        atol=1e-10
    )


# ============================================================
# VERIFY PHASE 11.1
# ============================================================

def verify_previous_phase():

    summary = read_json(
        PREVIOUS_SUMMARY
    )

    handover = read_json(
        PREVIOUS_HANDOVER
    )

    configuration = read_json(
        CONFIG_PATH
    )

    conditions = {

        "Phase 11.1 identity":
            summary["phase"] == "11.1",

        "Training configuration completed":
            summary["training_configuration_completed"],

        "All previous integrity checks passed":
            summary["integrity_checks_passed"]
            == summary["integrity_checks_total"],

        "Previous protected artifacts unchanged":
            summary["protected_artifacts_unchanged"],

        "Correct training records":
            summary["training_records"] == 4416,

        "Correct target encoding":
            configuration["target_encoding"]
            == {"Wrong": 0, "Right": 1},

        "Correct supervised asanas":
            set(configuration["supported_asanas"])
            == set(SUPPORTED_ASANAS),

        "Correct reference-only asanas":
            set(configuration["reference_only_asanas"])
            == set(REFERENCE_ONLY_ASANAS),

        "Three frozen CV folds":
            summary["cv_folds"] == 3,

        "No previous group leakage":
            summary["group_leakage"] == 0,

        "Frozen assignments preserved":
            summary["frozen_cv_assignments_preserved"],

        "Fifteen global experiments":
            summary["planned_global_experiments"] == 15,

        "Forty-five planned global CV fits":
            summary["planned_global_cv_fits"] == 45,

        "No previous classifier fits":
            summary["classifier_fits"] == 0,

        "No previous validation analysis":
            summary["validation_records_analyzed"] == 0,

        "No previous test analysis":
            summary["test_records_analyzed"] == 0,

        "Correct handover destination":
            handover["destination_phase"] == "11.2",

        "Ready for Phase 11.2":
            summary["ready_for_phase_11_2"]

    }

    for name, condition in conditions.items():

        check(
            name,
            condition,
            "prerequisite"
        )

    protected = {}

    for registry in [

        summary["source_code_sha256"],

        summary["output_report_sha256"],

        handover["protected_artifact_sha256"],

        handover["configuration_report_sha256"]

    ]:

        merge_registry(
            protected,
            registry
        )

    merge_registry(

        protected,

        {

            relative_path(PREVIOUS_SUMMARY):
                sha256_file(PREVIOUS_SUMMARY)

        }

    )

    count = verify_registry(
        protected
    )

    check(

        "Previous protected artifact hashes verified",

        count == len(protected) and count > 0,

        "integrity"

    )

    return (
        summary,
        handover,
        configuration,
        protected
    )


# ============================================================
# SYNTHETIC SCENARIO EVALUATION
# ============================================================

def evaluate_scenario(
    engine,
    name,
    y_true,
    y_pred,
    available=None,
    asana_names=None,
    right_scores=None
):

    y_true = np.asarray(y_true)

    y_pred = np.asarray(y_pred)

    if available is None:

        available = np.full(
            len(y_true),
            125,
            dtype=int
        )

    result = engine.evaluate(

        y_true=y_true,

        y_pred=y_pred,

        available_features=available,

        asana_names=asana_names,

        right_scores=right_scores

    )

    SCENARIO_ROWS.append(

        engine.flatten_result(

            result,

            {"scenario": name}

        )

    )

    matrix = result["confusion_matrix"]

    for actual in [0, 1]:

        for column, predicted in enumerate(
            ["Wrong", "Right", "Abstained"]
        ):

            MATRIX_ROWS.append({

                "scenario": name,

                "actual":
                    ["Wrong", "Right"][actual],

                "predicted": predicted,

                "count": int(
                    matrix[actual, column]
                )

            })

    check(

        f"{name}: confusion matrix accounting",

        matrix.sum() == len(y_true),

        "scenario"

    )

    check(

        f"{name}: coverage accounting",

        close(

            result["prediction_coverage"]
            + result["abstention_rate"],

            1.0

        ),

        "scenario"

    )

    return result


def test_metric_scenarios(engine):

    y = np.array([
        0, 0, 0, 0,
        1, 1, 1, 1
    ])

    # --------------------------------------------------------
    # SCENARIO 1: PERFECT PREDICTIONS
    # --------------------------------------------------------

    result = evaluate_scenario(

        engine,

        "Perfect",

        y,

        y.copy()

    )

    metrics = result["full_cohort_metrics"]

    check(
        "Perfect accuracy",
        close(metrics["accuracy"], 1)
    )

    check(
        "Perfect Macro F1",
        close(metrics["macro_f1"], 1)
    )

    check(
        "Perfect Wrong recall",
        close(metrics["wrong_recall"], 1)
    )

    check(
        "Perfect false acceptance",
        close(metrics["false_acceptance_rate"], 0)
    )

    # --------------------------------------------------------
    # SCENARIO 2: ALL INCORRECT
    # --------------------------------------------------------

    result = evaluate_scenario(

        engine,

        "All incorrect",

        y,

        1 - y

    )

    metrics = result["full_cohort_metrics"]

    check(
        "All incorrect accuracy",
        close(metrics["accuracy"], 0)
    )

    check(
        "All incorrect Macro F1",
        close(metrics["macro_f1"], 0)
    )

    check(
        "All incorrect false acceptance",
        close(metrics["false_acceptance_rate"], 1)
    )

    check(
        "All incorrect false rejection",
        close(metrics["false_rejection_rate"], 1)
    )

    # --------------------------------------------------------
    # SCENARIO 3: ALWAYS RIGHT
    # --------------------------------------------------------

    result = evaluate_scenario(

        engine,

        "Always Right",

        y,

        np.ones(len(y), dtype=int)

    )

    metrics = result["full_cohort_metrics"]

    check(
        "Always Right accuracy",
        close(metrics["accuracy"], 0.5)
    )

    check(
        "Always Right Wrong recall",
        close(metrics["wrong_recall"], 0)
    )

    check(
        "Always Right false acceptance",
        close(metrics["false_acceptance_rate"], 1)
    )

    # --------------------------------------------------------
    # SCENARIO 4: ALWAYS WRONG
    # --------------------------------------------------------

    result = evaluate_scenario(

        engine,

        "Always Wrong",

        y,

        np.zeros(len(y), dtype=int)

    )

    metrics = result["full_cohort_metrics"]

    check(
        "Always Wrong accuracy",
        close(metrics["accuracy"], 0.5)
    )

    check(
        "Always Wrong Wrong recall",
        close(metrics["wrong_recall"], 1)
    )

    check(
        "Always Wrong false rejection",
        close(metrics["false_rejection_rate"], 1)
    )

    # --------------------------------------------------------
    # SCENARIO 5: MIXED PREDICTIONS
    # --------------------------------------------------------

    predicted = np.array([
        0, 0, 0, 1,
        0, 1, 1, 1
    ])

    result = evaluate_scenario(

        engine,

        "Mixed predictions",

        y,

        predicted

    )

    metrics = result["full_cohort_metrics"]

    check(

        "Mixed confusion matrix",

        np.array_equal(

            result["confusion_matrix"],

            np.array([
                [3, 1, 0],
                [1, 3, 0]
            ])

        )

    )

    check(

        "Accuracy matches scikit-learn",

        close(

            metrics["accuracy"],

            accuracy_score(y, predicted)

        )

    )

    check(

        "Balanced accuracy matches scikit-learn",

        close(

            metrics["balanced_accuracy"],

            balanced_accuracy_score(y, predicted)

        )

    )

    check(

        "Macro F1 matches scikit-learn",

        close(

            metrics["macro_f1"],

            f1_score(

                y,

                predicted,

                labels=[0, 1],

                average="macro",

                zero_division=0

            )

        )

    )

    check(

        "Wrong precision matches scikit-learn",

        close(

            metrics["wrong_precision"],

            precision_score(

                y,

                predicted,

                pos_label=0,

                zero_division=0

            )

        )

    )

    check(

        "Wrong recall matches scikit-learn",

        close(

            metrics["wrong_recall"],

            recall_score(

                y,

                predicted,

                pos_label=0,

                zero_division=0

            )

        )

    )

    # --------------------------------------------------------
    # SCENARIO 6: PARTIAL ABSTENTION
    # --------------------------------------------------------

    result = evaluate_scenario(

        engine,

        "Partial abstention",

        y,

        y.copy(),

        available=[
            0, 125, 125, 125,
            0, 125, 125, 125
        ]

    )

    metrics = result["full_cohort_metrics"]

    covered = result["covered_record_metrics"]

    check(

        "Partial abstention confusion matrix",

        np.array_equal(

            result["confusion_matrix"],

            np.array([
                [3, 0, 1],
                [0, 3, 1]
            ])

        )

    )

    check(
        "Partial abstention coverage",
        close(result["prediction_coverage"], 0.75)
    )

    check(
        "Partial abstention full accuracy",
        close(metrics["accuracy"], 0.75)
    )

    check(
        "Partial abstention covered accuracy",
        close(covered["accuracy"], 1.0)
    )

    check(
        "Abstention reduces full Macro F1",
        close(metrics["macro_f1"], 6 / 7)
    )

    check(
        "Wrong recall includes abstentions",
        close(metrics["wrong_recall"], 0.75)
    )

    check(
        "Wrong abstention rate",
        close(metrics["wrong_abstention_rate"], 0.25)
    )

    check(
        "Full MCC unavailable with abstentions",
        metrics["matthews_correlation_coefficient"] is None
    )

    # --------------------------------------------------------
    # SCENARIO 7: ALL ABSTAINED
    # --------------------------------------------------------

    result = evaluate_scenario(

        engine,

        "All abstained",

        y,

        y.copy(),

        available=np.zeros(len(y), dtype=int)

    )

    check(
        "All abstained coverage",
        close(result["prediction_coverage"], 0)
    )

    check(
        "All abstained full accuracy",
        close(
            result["full_cohort_metrics"]["accuracy"],
            0
        )
    )

    check(
        "All abstained covered metrics unavailable",
        result["covered_record_metrics"] is None
    )

    check(
        "All abstained Macro F1",
        close(
            result["full_cohort_metrics"]["macro_f1"],
            0
        )
    )

    # --------------------------------------------------------
    # SCENARIO 8: FALSE ACCEPTANCE AND ABSTENTION
    # --------------------------------------------------------

    result = evaluate_scenario(

        engine,

        "False acceptance and abstention",

        y,

        [0, 1, -1, 0, 1, 0, -1, 1]

    )

    metrics = result["full_cohort_metrics"]

    check(
        "False acceptance uses all actual Wrong records",
        close(metrics["false_acceptance_rate"], 0.25)
    )

    check(
        "False rejection uses all actual Right records",
        close(metrics["false_rejection_rate"], 0.25)
    )

    check(
        "Wrong outcome accounting",
        close(

            metrics["wrong_recall"]

            + metrics["false_acceptance_rate"]

            + metrics["wrong_abstention_rate"],

            1

        )
    )

    check(
        "Right outcome accounting",
        close(

            metrics["right_recall"]

            + metrics["false_rejection_rate"]

            + metrics["right_abstention_rate"],

            1

        )
    )

    # --------------------------------------------------------
    # SCENARIO 9: SINGLE ACTUAL CLASS
    # --------------------------------------------------------

    result = evaluate_scenario(

        engine,

        "Single actual class",

        [0, 0, 0, 0],

        [0, 0, 1, -1]

    )

    metrics = result["full_cohort_metrics"]

    check(
        "Single-class support",
        metrics["classes_present"] == 1
    )

    check(
        "Single-class balanced accuracy",
        close(metrics["balanced_accuracy"], 0.5)
    )

    check(
        "Absent Right recall convention",
        close(metrics["right_recall"], 0)
    )

    # --------------------------------------------------------
    # SCENARIO 10: PERFECT PROBABILITY RANKING
    # --------------------------------------------------------

    result = evaluate_scenario(

        engine,

        "Perfect score ranking",

        y,

        y.copy(),

        right_scores=[
            0.1, 0.2, 0.3, 0.4,
            0.6, 0.7, 0.8, 0.9
        ]

    )

    check(
        "Perfect ROC AUC",
        close(
            result["score_metrics"]["roc_auc"],
            1
        )
    )

    check(
        "Perfect average precision",
        close(
            result["score_metrics"]["average_precision"],
            1
        )
    )

    # --------------------------------------------------------
    # SCENARIO 11: SCORES WITH ABSTENTION
    # --------------------------------------------------------

    result = evaluate_scenario(

        engine,

        "Scores with abstention",

        y,

        y.copy(),

        available=[
            0, 125, 125, 125,
            0, 125, 125, 125
        ],

        right_scores=[
            np.nan, 0.2, 0.3, 0.4,
            np.nan, 0.7, 0.8, 0.9
        ]

    )

    check(
        "Score coverage excludes abstentions",
        close(
            result["score_metrics"]["score_coverage"],
            0.75
        )
    )

    check(
        "Six covered score records",
        result["score_metrics"]["score_records"] == 6
    )

    check(
        "Covered ROC AUC",
        close(
            result["score_metrics"]["roc_auc"],
            1
        )
    )

    # --------------------------------------------------------
    # SCENARIO 12: PER-ASANA EVALUATION
    # --------------------------------------------------------

    names = [

        asana

        for asana in SUPPORTED_ASANAS

        for _ in range(2)

    ]

    targets = np.tile(
        [0, 1],
        len(SUPPORTED_ASANAS)
    )

    predictions = targets.copy()

    predictions[0] = 1

    result = evaluate_scenario(

        engine,

        "Per-asana evaluation",

        targets,

        predictions,

        asana_names=names

    )

    per_asana = result["per_asana_metrics"]

    check(
        "Eight per-asana evaluation rows",
        len(per_asana) == 8
    )

    check(
        "Per-asana record accounting",
        int(per_asana["full_records"].sum()) == 16
    )

    first_asana = per_asana.loc[

        per_asana["asana_name"]
        == SUPPORTED_ASANAS[0]

    ].iloc[0]

    check(
        "Per-asana false acceptance",
        close(
            first_asana["full_false_acceptance_rate"],
            1
        )
    )

    check(
        "Per-asana false acceptance isolated",
        close(
            per_asana["full_false_acceptance_rate"].sum(),
            1
        )
    )

    return per_asana


# ============================================================
# INVALID INPUT TESTS
# ============================================================

def test_invalid_inputs(engine):

    expect_error(

        "Reject empty evaluation arrays",

        lambda: engine.evaluate([], [], [])

    )

    expect_error(

        "Reject mismatched prediction length",

        lambda: engine.evaluate(
            [0, 1],
            [0],
            [125, 125]
        )

    )

    expect_error(

        "Reject invalid actual class",

        lambda: engine.evaluate(
            [0, 2],
            [0, 1],
            [125, 125]
        )

    )

    expect_error(

        "Reject invalid predicted class",

        lambda: engine.evaluate(
            [0, 1],
            [0, 2],
            [125, 125]
        )

    )

    expect_error(

        "Reject fractional target",

        lambda: engine.evaluate(
            [0, 0.5],
            [0, 1],
            [125, 125]
        )

    )

    expect_error(

        "Reject negative feature availability",

        lambda: engine.evaluate(
            [0, 1],
            [0, 1],
            [-1, 125]
        )

    )

    expect_error(

        "Reject excessive feature availability",

        lambda: engine.evaluate(
            [0, 1],
            [0, 1],
            [126, 125]
        )

    )

    expect_error(

        "Reject fractional feature availability",

        lambda: engine.evaluate(
            [0, 1],
            [0, 1],
            [1.5, 125]
        )

    )

    expect_error(

        "Reject missing feature availability",

        lambda: engine.evaluate(
            [0, 1],
            [0, 1],
            [np.nan, 125]
        )

    )

    expect_error(

        "Reject invalid probability",

        lambda: engine.evaluate(

            [0, 1],

            [0, 1],

            [125, 125],

            right_scores=[0.2, 1.5]

        )

    )

    expect_error(

        "Reject mismatched score length",

        lambda: engine.evaluate(

            [0, 1],

            [0, 1],

            [125, 125],

            right_scores=[0.2]

        )

    )

    expect_error(

        "Reject infinite score",

        lambda: engine.evaluate(

            [0, 1],

            [0, 1],

            [125, 125],

            right_scores=[0.2, np.inf]

        )

    )

    expect_error(

        "Reject unsupported asana",

        lambda: engine.evaluate(

            [0, 1],

            [0, 1],

            [125, 125],

            asana_names=[
                "Sarvangasana",
                "Tadasana"
            ]

        )

    )

    expect_error(

        "Reject missing asana names",

        lambda: engine.evaluate(

            [0, 1],

            [0, 1],

            [125, 125],

            asana_names=[
                None,
                "Tadasana"
            ]

        )

    )


# ============================================================
# MOCK INFERENCE TESTS
# ============================================================

class MockCorrectnessEstimator:

    """
    Deterministic mock estimator.
    No training or fit method is used.
    """

    classes_ = np.array([0, 1])

    def __init__(self):

        self.predict_calls = 0

        self.probability_calls = 0

        self.last_records = 0

    def predict(self, X):

        self.predict_calls += 1

        self.last_records = len(X)

        return (
            X[:, 0] >= 0.5
        ).astype(int)

    def predict_proba(self, X):

        self.probability_calls += 1

        right = np.clip(
            X[:, 0],
            0,
            1
        )

        return np.column_stack([
            1 - right,
            right
        ])


def test_mock_inference(engine):

    estimator = MockCorrectnessEstimator()

    X = np.array([

        [0.1],

        [0.9],

        [0.8],

        [0.2]

    ])

    result = engine.predict_with_abstention(

        estimator,

        X,

        available_features=[125, 125, 0, 1],

        include_scores=True

    )

    check(

        "Mock inference applies abstention",

        np.array_equal(

            result["predictions"],

            [0, 1, -1, 0]

        ),

        "mock_inference"

    )

    check(

        "Only eligible records sent to estimator",

        estimator.last_records == 3,

        "mock_inference"

    )

    check(

        "Single batched prediction call",

        estimator.predict_calls == 1,

        "mock_inference"

    )

    check(

        "Single batched score call",

        estimator.probability_calls == 1,

        "mock_inference"

    )

    check(

        "Abstained probability unavailable",

        np.isnan(result["right_scores"][2]),

        "mock_inference"

    )

    check(

        "Right probability column correctly selected",

        close(result["right_scores"][1], 0.9),

        "mock_inference"

    )

    estimator = MockCorrectnessEstimator()

    result = engine.predict_with_abstention(

        estimator,

        X,

        available_features=[0, 0, 0, 0],

        include_scores=True

    )

    check(

        "All-zero features skip classifier calls",

        estimator.predict_calls == 0,

        "mock_inference"

    )

    check(

        "All-zero features skip score calls",

        estimator.probability_calls == 0,

        "mock_inference"

    )

    check(

        "All-zero features return abstentions",

        np.all(result["predictions"] == -1),

        "mock_inference"

    )


# ============================================================
# OOF AND CV AGGREGATION TESTS
# ============================================================

def test_oof_and_cv(engine):

    frozen_folds = np.array([
        1, 1, 2, 2, 3, 3
    ])

    collector = CorrectnessOOFCollector(

        n_records=6,

        expected_folds=frozen_folds

    )

    collector.add_fold(

        1,

        [0, 1],

        [0, 1],

        [0.1, 0.9]

    )

    collector.add_fold(

        2,

        [2, 3],

        [0, -1],

        [0.2, np.nan]

    )

    collector.add_fold(

        3,

        [4, 5],

        [1, 1],

        [0.8, 0.9]

    )

    result = collector.finalize()

    check(

        "OOF complete prediction reconstruction",

        np.array_equal(

            result["predictions"],

            [0, 1, 0, -1, 1, 1]

        ),

        "oof"

    )

    check(

        "OOF exactly one assignment per record",

        np.all(result["assignment_counts"] == 1),

        "oof"

    )

    check(

        "OOF frozen fold identities preserved",

        np.array_equal(

            result["fold_ids"],

            frozen_folds

        ),

        "oof"

    )

    expect_error(

        "Reject duplicate OOF assignment",

        lambda: collector.add_fold(
            1,
            [0],
            [0]
        )

    )

    incomplete = CorrectnessOOFCollector(3)

    incomplete.add_fold(
        1,
        [0],
        [0]
    )

    expect_error(

        "Reject incomplete OOF predictions",

        incomplete.finalize

    )

    wrong_fold = CorrectnessOOFCollector(

        6,

        expected_folds=frozen_folds

    )

    expect_error(

        "Reject OOF frozen fold violation",

        lambda: wrong_fold.add_fold(
            2,
            [0, 1],
            [0, 1]
        )

    )

    expect_error(

        "Reject duplicate indices inside fold",

        lambda: wrong_fold.add_fold(
            1,
            [0, 0],
            [0, 1]
        )

    )

    expect_error(

        "Reject out-of-range OOF indices",

        lambda: wrong_fold.add_fold(
            1,
            [0, 7],
            [0, 1]
        )

    )

    fold_results = [

        {

            "full_macro_f1": 0.6,

            "full_balanced_accuracy": 0.7,

            "prediction_coverage": 1.0

        },

        {

            "full_macro_f1": 0.7,

            "full_balanced_accuracy": 0.8,

            "prediction_coverage": 1.0

        },

        {

            "full_macro_f1": 0.8,

            "full_balanced_accuracy": 0.9,

            "prediction_coverage": 0.9

        }

    ]

    aggregate = engine.aggregate_cv_results(
        fold_results
    )

    f1_row = aggregate.loc[

        aggregate["metric"] == "full_macro_f1"

    ].iloc[0]

    check(

        "CV Macro F1 mean",

        close(f1_row["mean"], 0.7),

        "cv_aggregation"

    )

    check(

        "CV sample standard deviation",

        close(f1_row["std"], 0.1),

        "cv_aggregation"

    )

    check(

        "CV three-fold accounting",

        f1_row["folds_available"] == 3,

        "cv_aggregation"

    )

    return aggregate


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print(
        "PHASE 11.2: CORRECTNESS EVALUATION ENGINE"
    )

    print("=" * 75)

    require(

        not SUMMARY_PATH.exists(),

        "Phase 11.2 already completed. "
        "Completed artifacts will not be overwritten."

    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    previous, handover, configuration, protected = (
        verify_previous_phase()
    )

    prerequisite_checks = len(TEST_RESULTS)

    engine = CorrectnessEvaluationEngine()

    print("\nSYNTHETIC METRIC SCENARIOS")

    per_asana = test_metric_scenarios(
        engine
    )

    print("\nINPUT VALIDATION TESTS")

    test_invalid_inputs(engine)

    print("\nMOCK INFERENCE TESTS")

    test_mock_inference(engine)

    print("\nOOF AND CV AGGREGATION TESTS")

    cv_aggregate = test_oof_and_cv(engine)

    source_paths = [

        PROJECT_ROOT
        / "src/correctness_evaluation_engine.py",

        PROJECT_ROOT
        / "src/validate_correctness_evaluation_engine.py"

    ]

    source_registry = {

        relative_path(path): sha256_file(path)

        for path in source_paths

    }

    merge_registry(
        protected,
        source_registry
    )

    check(

        "Protected artifacts unchanged after tests",

        verify_registry(protected) == len(protected),

        "integrity"

    )

    scenario_frame = pd.DataFrame(
        SCENARIO_ROWS
    )

    matrix_frame = pd.DataFrame(
        MATRIX_ROWS
    )

    check(

        "Twelve synthetic scenarios completed",

        len(scenario_frame) == 12,

        "integrity"

    )

    check(

        "Complete synthetic confusion matrices",

        len(matrix_frame) == 12 * 6,

        "integrity"

    )

    reports = {

        "correctness_evaluation_engine_tests.csv":

            pd.DataFrame(TEST_RESULTS),

        "correctness_synthetic_scenarios.csv":

            scenario_frame,

        "correctness_synthetic_confusion_matrices.csv":

            matrix_frame,

        "correctness_synthetic_per_asana_metrics.csv":

            per_asana,

        "correctness_synthetic_cv_aggregation.csv":

            cv_aggregate

    }

    output_registry = {}

    for filename, frame in reports.items():

        path = REPORT_DIR / filename

        save_csv(
            path,
            frame
        )

        output_registry[
            relative_path(path)
        ] = sha256_file(path)

        print("[SAVED]", filename)

    require(

        verify_registry(protected) == len(protected),

        "Protected artifact integrity failure."

    )

    handover_payload = {

        "source_phase": "11.2",

        "destination_phase": "11.3",

        "task": "supervised_correctness",

        "evaluation_engine_path":

            "src/correctness_evaluation_engine.py",

        "evaluation_engine_class":

            "CorrectnessEvaluationEngine",

        "oof_collector_class":

            "CorrectnessOOFCollector",

        "target_encoding": {
            "Wrong": 0,
            "Right": 1
        },

        "abstention_label": -1,

        "minimum_available_features": 1,

        "maximum_available_features": 125,

        "supported_asanas": SUPPORTED_ASANAS,

        "reference_only_asanas": REFERENCE_ONLY_ASANAS,

        "configuration_path":
            relative_path(CONFIG_PATH),

        "configuration_sha256":
            sha256_file(CONFIG_PATH),

        "experiment_registry":
            configuration["experiments"],

        "evaluation_policy":
            configuration["evaluation_policy"],

        "computational_policy":
            configuration["computational_policy"],

        "cv_folds": 3,

        "preserve_frozen_assignments": True,

        "training_records": 4416,

        "validation_records_reserved": 955,

        "test_records_reserved": 915,

        "baseline_experiment_ids": [
            "CB001",
            "CB002",
            "CB003"
        ],

        "planned_baseline_cv_fits": 9,

        "protected_artifact_sha256": protected,

        "source_code_sha256": source_registry,

        "evaluation_report_sha256":
            dict(output_registry),

        "classifier_fits": 0,

        "preprocessing_fits": 0,

        "test_records_analyzed": 0,

        "evaluation_engine_validated": True,

        "ready_for_phase_11_3": True

    }

    write_json(
        HANDOVER_PATH,
        handover_payload
    )

    output_registry[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(
        HANDOVER_PATH
    )

    total_checks = len(TEST_RESULTS)

    passed_checks = sum(

        row["status"] == "PASS"

        for row in TEST_RESULTS

    )

    summary = {

        "phase": "11.2",

        "phase_name":
            "Binary Correctness Evaluation Engine",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "prerequisite_checks_passed":
            prerequisite_checks,

        "integrity_checks_total":
            total_checks,

        "integrity_checks_passed":
            passed_checks,

        "synthetic_scenarios":
            len(scenario_frame),

        "synthetic_confusion_matrix_rows":
            len(matrix_frame),

        "synthetic_per_asana_rows":
            len(per_asana),

        "synthetic_cv_folds": 3,

        "synthetic_cv_metrics":
            len(cv_aggregate),

        "correctness_classes": 2,

        "supported_correctness_asanas": 8,

        "reference_only_asanas": 2,

        "abstention_label": -1,

        "minimum_available_features": 1,

        "full_cohort_metrics_supported": True,

        "covered_record_metrics_supported": True,

        "false_acceptance_rate_supported": True,

        "false_rejection_rate_supported": True,

        "per_asana_metrics_supported": True,

        "optional_score_metrics_supported": True,

        "oof_collection_validated": True,

        "cv_sample_standard_deviation_validated": True,

        "frozen_cv_assignments_preserved": True,

        "classifier_fits": 0,

        "preprocessing_fits": 0,

        "models_trained": 0,

        "real_training_records_analyzed": 0,

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "protected_artifacts_verified":
            len(protected),

        "protected_artifacts_unchanged": True,

        "csv_reports_generated": 5,

        "json_reports_generated": 2,

        "source_code_sha256": source_registry,

        "output_report_sha256": output_registry,

        "evaluation_engine_validated": True,

        "ready_for_phase_11_3": True

    }

    require(

        total_checks == passed_checks,

        "Evaluation engine verification incomplete."

    )

    # Completion marker is written last.

    write_json(
        SUMMARY_PATH,
        summary
    )

    print("\n" + "=" * 75)

    print("PHASE 11.2 COMPLETED SUCCESSFULLY")

    print("=" * 75)

    for key, value in summary.items():

        if not isinstance(value, dict):

            print(f"{key}: {value}")

    print("\nSummary:", SUMMARY_PATH)

    print("Handover:", HANDOVER_PATH)

    print("\nREADY FOR PHASE 11.3")


if __name__ == "__main__":

    main()
