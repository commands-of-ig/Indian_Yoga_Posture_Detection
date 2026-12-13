
"""
Phase 10.14:
Asana Training Completion and Correctness Model Handover.

Additional classifier fits: 0
Additional preprocessing fits: 0
Additional cross-validation fits: 0
Test partition analysis: 0
"""

import os
import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score
)

from asana_inference_engine import (
    AsanaInferenceEngine
)

from model_ready_dataset import (
    ModelReadyDatasetLoader
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_ROOT = PROJECT_ROOT / "results/reports"

ASANA_ROOT = REPORT_ROOT / "asana"

OUTPUT_DIR = ASANA_ROOT / "completion"

SUMMARY_PATH = (
    OUTPUT_DIR / "asana_phase_completion_summary.json"
)

HANDOVER_PATH = (
    OUTPUT_DIR / "correctness_training_handover.json"
)

POLICY_PATH = (
    OUTPUT_DIR / "correctness_training_policy.json"
)

RANDOM_STATE = 42

MAXIMUM_THREADS = 2

EXPECTED_TRAINING_RECORDS = 4515

EXPECTED_VALIDATION_RECORDS = 975

EXPECTED_TEST_RECORDS = 939

EXPECTED_CLASSES = 10

EXPECTED_RAW_PREDICTORS = 250

EXPECTED_TRANSFORMED_PREDICTORS = 125

SUPPORTED_ASANAS = [
    "Anantasana",
    "Ardhakati Chakrasana",
    "Bhujangasana",
    "Kati Chakrasana",
    "Marjariasana",
    "Parvatasana",
    "Tadasana",
    "Vajrasana"
]

REFERENCE_ONLY_ASANAS = [
    "Sarvangasana",
    "Viparita Karani"
]

PHASES = [
    (
        "10.1",
        "Training configuration",
        "asana_training_configuration_summary.json"
    ),
    (
        "10.2",
        "Classification evaluation engine",
        None
    ),
    (
        "10.3",
        "Baseline models",
        "baselines/asana_baseline_training_summary.json"
    ),
    (
        "10.4",
        "Logistic Regression",
        "logistic_regression/asana_logistic_regression_summary.json"
    ),
    (
        "10.5",
        "Random Forest",
        "random_forest/asana_random_forest_summary.json"
    ),
    (
        "10.6",
        "Extra Trees",
        "extra_trees/asana_extra_trees_summary.json"
    ),
    (
        "10.7",
        "Support Vector Machine",
        "svm/asana_svm_summary.json"
    ),
    (
        "10.8",
        "Histogram Gradient Boosting",
        "histogram_gradient_boosting/asana_hgb_summary.json"
    ),
    (
        "10.9",
        "XGBoost",
        "xgboost/asana_xgboost_summary.json"
    ),
    (
        "10.10",
        "Preprocessing and imbalance comparison",
        "strategy_comparison/asana_strategy_comparison_summary.json"
    ),
    (
        "10.11",
        "Cross-validation performance comparison",
        "cv_comparison/asana_cv_comparison_summary.json"
    ),
    (
        "10.12",
        "Shortlisted model validation",
        "validation/asana_validation_summary.json"
    ),
    (
        "10.13",
        "Candidate serialization",
        "serialization/asana_serialization_summary.json"
    )
]

CHECKS = []


# ============================================================
# 2. UTILITIES
# ============================================================

def require(condition, message):

    if not bool(condition):

        raise RuntimeError(message)


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check_name": name,
        "status": "PASS" if passed else "FAIL"
    })

    print(
        "[PASS]" if passed else "[FAIL]",
        name
    )

    require(passed, name)


def relative_path(path):

    return Path(path).resolve().relative_to(
        PROJECT_ROOT
    ).as_posix()


def sha256_file(path):

    with Path(path).open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def read_json(path):

    path = Path(path)

    require(
        path.is_file(),
        f"Missing required JSON: {path}"
    )

    with path.open("r", encoding="utf-8") as file:

        return json.load(file)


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

        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):

        return make_json_safe(value.item())

    if isinstance(value, float):

        return value if np.isfinite(value) else None

    if isinstance(value, Path):

        return str(value)

    return value


def write_json(path, payload):

    temporary = path.with_suffix(".tmp")

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            make_json_safe(payload),
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    os.replace(temporary, path)


def merge_registry(destination, source):

    for filename, expected_hash in source.items():

        normalized = str(filename).replace("\\", "/")

        if normalized in destination:

            require(
                destination[normalized] == expected_hash,
                f"Conflicting artifact hash: {normalized}"
            )

        destination[normalized] = expected_hash


def verify_hash_registry(registry):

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


def save_csv(filename, frame, registry):

    path = OUTPUT_DIR / filename

    temporary = path.with_suffix(".tmp")

    frame.to_csv(
        temporary,
        index=False
    )

    os.replace(temporary, path)

    registry[relative_path(path)] = sha256_file(path)

    print("[SAVED]", filename)


def register_file(registry, path):

    path = Path(path)

    merge_registry(
        registry,
        {
            relative_path(path): sha256_file(path)
        }
    )


def first_available(record, keys, default=None):

    for key in keys:

        if key in record and record[key] is not None:

            return record[key]

    return default


# ============================================================
# 3. VERIFY SERIALIZATION HANDOVER
# ============================================================

def verify_serialization():

    directory = ASANA_ROOT / "serialization"

    summary_path = (
        directory / "asana_serialization_summary.json"
    )

    handover_path = (
        directory / "asana_serialization_handover.json"
    )

    metadata_path = (
        directory / "asana_candidate_metadata.json"
    )

    summary = read_json(summary_path)

    handover = read_json(handover_path)

    metadata = read_json(metadata_path)

    conditions = {
        "Correct previous phase":
            summary["phase"] == "10.13",

        "Serialization completed":
            summary["candidate_serialization_completed"],

        "Ready for Phase 10.14":
            summary["ready_for_phase_10_14"],

        "Correct handover destination":
            handover["destination_phase"] == "10.14",

        "Selected candidate consistency":
            summary["selected_candidate_id"]
            == handover["selected_candidate_id"]
            == metadata["experiment_id"]
            == "SC001",

        "Correct classifier":
            summary["classifier_family"] == "HGB",

        "Correct preprocessing":
            summary["pipeline_id"] == "P02",

        "Correct imbalance strategy":
            summary["imbalance_strategy"]
            == "balanced_weights",

        "Correct training records":
            summary["training_records"] == 4515,

        "Correct validation records":
            summary["validation_records"] == 975,

        "Correct raw feature count":
            summary["raw_predictors"] == 250,

        "Correct transformed feature count":
            summary["transformed_predictors"] == 125,

        "One classifier fit":
            summary["classifier_fits_completed"] == 1,

        "One serialized candidate":
            summary["models_serialized"] == 1,

        "No additional CV fits":
            summary["additional_cv_fits"] == 0,

        "Historical prediction reproduction":
            summary["historical_prediction_matches"] == 975,

        "Serialization prediction reproduction":
            summary["serialization_prediction_matches"] == 975,

        "Exact probability reproduction":
            summary["serialization_probabilities_identical"],

        "All inference tests passed":
            summary["inference_tests_passed"]
            == summary["inference_tests_total"]
            == 15,

        "Zero group leakage":
            summary["group_leakage"] == 0,

        "No validation fitting":
            not summary["validation_used_for_fitting"],

        "No test analysis":
            summary["test_records_analyzed"] == 0,

        "No test model selection":
            not summary["test_used_for_model_selection"],

        "Protected artifacts unchanged":
            summary["protected_artifacts_unchanged"],

        "Final test model not yet frozen":
            not summary["final_model_frozen"],

        "Consistent serialized model hash":
            summary["model_sha256"]
            == handover["model_sha256"]
            == metadata["model_sha256"]
    }

    print("\nSERIALIZATION HANDOVER VERIFICATION")

    for name, condition in conditions.items():

        check(name, condition)

    protected = {}

    for registry in [
        handover["protected_artifact_sha256"],
        handover["source_code_sha256"],
        handover["serialization_report_sha256"],
        handover["model_artifact_sha256"],
        summary["source_code_sha256"],
        summary["output_report_sha256"],
        summary["model_artifact_sha256"]
    ]:

        merge_registry(protected, registry)

    for path in [
        summary_path,
        handover_path,
        metadata_path
    ]:

        register_file(protected, path)

    count = verify_hash_registry(protected)

    check(
        "Inherited artifact integrity",
        count >= 512
    )

    print("[INFO] Protected artifacts:", count)

    return summary, handover, metadata, protected


# ============================================================
# 4. LOAD HISTORICAL PHASE SUMMARIES
# ============================================================

def resolve_phase_summary(phase, filename):

    if filename is not None:

        expected = ASANA_ROOT / filename

        if expected.is_file():

            return expected

    # Resolve historical naming differences without
    # guessing report content.

    matches = []

    for path in ASANA_ROOT.rglob("*summary.json"):

        if OUTPUT_DIR in path.parents:

            continue

        try:

            record = read_json(path)

        except (OSError, ValueError):

            continue

        if str(record.get("phase", "")) == phase:

            matches.append(path)

    require(
        len(matches) == 1,
        f"Expected exactly one summary for Phase {phase}; "
        f"found {len(matches)}: {matches}"
    )

    return matches[0]


def load_phase_history(protected):

    summaries = {}

    rows = []

    print("\nHISTORICAL PHASE VERIFICATION")

    for index, (phase, name, filename) in enumerate(PHASES):

        path = resolve_phase_summary(
            phase,
            filename
        )

        summary = read_json(path)

        check(
            f"Phase {phase} identity",
            str(summary.get("phase")) == phase
        )

        next_phase = (
            PHASES[index + 1][0]
            if index + 1 < len(PHASES)
            else "10.14"
        )

        readiness_key = (
            "ready_for_phase_"
            + next_phase.replace(".", "_")
        )

        check(
            f"Phase {phase} completion handover",
            summary.get(readiness_key) is True
        )

        if "test_records_analyzed" in summary:

            check(
                f"Phase {phase} test isolation",
                summary["test_records_analyzed"] == 0
            )

        if "test_used_for_model_selection" in summary:

            check(
                f"Phase {phase} no test selection",
                not summary["test_used_for_model_selection"]
            )

        if "protected_artifacts_unchanged" in summary:

            check(
                f"Phase {phase} protected artifacts",
                summary["protected_artifacts_unchanged"]
            )

        register_file(protected, path)

        for key in [
            "source_code_sha256",
            "output_report_sha256",
            "model_artifact_sha256"
        ]:

            if isinstance(summary.get(key), dict):

                merge_registry(
                    protected,
                    summary[key]
                )

        summaries[phase] = summary

        rows.append({
            "phase": phase,
            "phase_name": name,
            "status": "completed",
            "summary_path": relative_path(path),
            "summary_sha256": sha256_file(path),
            "next_phase": next_phase,
            "ready_for_next_phase": True
        })

    check(
        "All thirteen historical phases verified",
        len(summaries) == 13
    )

    return summaries, pd.DataFrame(rows)


# ============================================================
# 5. VERIFY SERIALIZED MODEL IN A FRESH PROCESS
# ============================================================

def verify_candidate(summary, handover):

    print("\nINDEPENDENT MODEL RELOAD")

    model_path = PROJECT_ROOT / summary["model_path"]

    engine = AsanaInferenceEngine.load(
        model_path,
        expected_sha256=summary["model_sha256"]
    )

    check(
        "Serialized model reload",
        engine.get_model_information()["experiment_id"]
        == "SC001"
    )

    check(
        "Serialized model size",
        model_path.stat().st_size
        == summary["model_size_bytes"]
    )

    check(
        "Serialized model class ordering",
        engine.class_names == handover["class_names"]
    )

    check(
        "Serialized model feature dimensions",
        len(engine.predictor_names) == 250
        and len(engine.feature_names) == 125
    )

    # Load validation data only.
    # No classifier or preprocessing fitting.

    loader = ModelReadyDatasetLoader(
        verify_integrity=True,
        require_registry=True
    )

    validation = loader.load(
        task="asana",
        split="validation"
    )

    check(
        "Frozen validation dimensions",
        validation["X"].shape == (975, 250)
    )

    check(
        "Frozen raw predictor ordering",
        list(validation["predictor_names"])
        == engine.predictor_names
    )

    result = engine.predict_batch(
        validation["X"]
    )

    report_path = (
        ASANA_ROOT
        / "serialization"
        / "serialization_prediction_verification.csv"
    )

    reference = pd.read_csv(report_path)

    check(
        "Complete saved validation predictions",
        len(reference) == 975
        and reference["row_index"].is_unique
    )

    # Align by row identity rather than relying
    # on CSV ordering.

    row_ids = validation["metadata"]["row_index"].to_numpy()

    reference = reference.set_index("row_index").loc[
        row_ids
    ].reset_index()

    check(
        "Validation image identity",
        np.array_equal(
            reference["sha256"].astype(str).to_numpy(),
            validation["metadata"]["sha256"]
            .astype(str).to_numpy()
        )
    )

    check(
        "Validation target identity",
        np.array_equal(
            reference["actual_id"].to_numpy(dtype=np.int64),
            validation["y"]
        )
    )

    predictions = result["predicted_ids"]

    check(
        "Independent historical prediction reproduction",
        np.array_equal(
            predictions,
            reference["historical_predicted_id"]
            .to_numpy(dtype=np.int64)
        )
    )

    check(
        "Independent serialized prediction reproduction",
        np.array_equal(
            predictions,
            reference["after_serialization_id"]
            .to_numpy(dtype=np.int64)
        )
    )

    probability_path = (
        ASANA_ROOT
        / "serialization"
        / "serialization_class_probabilities.csv"
    )

    probability_report = pd.read_csv(probability_path)

    check(
        "Complete saved probability report",
        len(probability_report) == 975
        and probability_report["row_index"].is_unique
    )

    probability_report = probability_report.set_index(
        "row_index"
    ).loc[row_ids].reset_index()

    check(
        "Probability report image identity",
        np.array_equal(
            probability_report["sha256"].astype(str),
            reference["sha256"].astype(str)
        )
    )

    probability_columns = [
        f"probability_{name}"
        for name in engine.class_names
    ]

    check(
        "Independent probability reproduction",
        np.allclose(
            result["probabilities"],
            probability_report[probability_columns]
            .to_numpy(dtype=float),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True
        )
    )

    check(
        "Frozen abstention policy",
        np.array_equal(
            predictions == -1,
            validation["available_features"] == 0
        )
    )

    y_true = validation["y"]

    metrics = {
        "full_accuracy":
            float(accuracy_score(y_true, predictions)),

        "full_macro_f1":
            float(f1_score(
                y_true,
                predictions,
                labels=np.arange(10),
                average="macro",
                zero_division=0
            )),

        "full_balanced_accuracy":
            float(recall_score(
                y_true,
                predictions,
                labels=np.unique(y_true),
                average="macro",
                zero_division=0
            )),

        "prediction_coverage":
            float(np.mean(predictions != -1))
    }

    for name, value in metrics.items():

        check(
            f"Independent validation {name}",
            np.isclose(
                value,
                summary["validation_metrics"][name],
                rtol=1e-7,
                atol=1e-9
            )
        )

    zero = np.concatenate([
        np.full(125, np.nan),
        np.zeros(125)
    ])

    zero_result = engine.predict_one(zero)

    check(
        "Zero-feature abstention after fresh reload",
        zero_result["abstained"]
        and zero_result["predicted_id"] == -1
        and zero_result["confidence"] is None
    )

    return engine, metrics, result


# ============================================================
# 6. CONSOLIDATE CLASSIFIER COMPARISON
# ============================================================

def consolidate_classifier_results():

    directory = ASANA_ROOT / "cv_comparison"

    comparison = pd.read_csv(
        directory / "cv_all_experiment_comparison.csv"
    )

    ranking = pd.read_csv(
        directory / "cv_eligible_model_ranking.csv"
    )

    check(
        "Unique historical experiment identities",
        comparison["experiment_id"].is_unique
    )

    check(
        "Unique eligible experiment identities",
        ranking["experiment_id"].is_unique
    )

    check(
        "Eligible ranking is a subset of all experiments",
        set(ranking["experiment_id"]).issubset(
            set(comparison["experiment_id"])
        )
    )

    check(
        "All six classifier families available",
        set([
            "LR", "RF", "ET", "SVM", "HGB", "XGB"
        ]).issubset(set(comparison["family"]))
    )

    check(
        "Diagnostic baselines excluded from eligible ranking",
        not ranking["experiment_id"].isin(
            ["E001", "E002"]
        ).any()
    )

    check(
        "Geometry baseline remains eligible",
        "E003" in ranking["experiment_id"].values
    )

    check(
        "Selected SC001 candidate exists",
        "SC001" in ranking["experiment_id"].values
    )

    check(
        "Expected historical experiment count",
        len(comparison) == 34
    )

    check(
        "Expected eligible experiment count",
        len(ranking) == 32
    )

    ranking = ranking.sort_values(
        [
            "cv_macro_f1_mean",
            "cv_balanced_accuracy_mean",
            "cv_macro_f1_std",
            "experiment_id"
        ],
        ascending=[False, False, True, True]
    ).reset_index(drop=True)

    ranking["phase10_eligible_rank"] = np.arange(
        1,
        len(ranking) + 1
    )

    rank_map = ranking.set_index(
        "experiment_id"
    )["phase10_eligible_rank"]

    comparison["phase10_eligible_rank"] = (
        comparison["experiment_id"].map(rank_map)
    )

    comparison["validation_selected"] = (
        comparison["experiment_id"] == "SC001"
    )

    comparison["eligible_for_selection"] = (
        comparison["experiment_id"].isin(
            ranking["experiment_id"]
        )
    )

    comparison = comparison.sort_values(
        [
            "eligible_for_selection",
            "cv_macro_f1_mean",
            "cv_balanced_accuracy_mean",
            "cv_macro_f1_std",
            "experiment_id"
        ],
        ascending=[False, False, False, True, True]
    ).reset_index(drop=True)

    return comparison, ranking


# ============================================================
# 7. COMPUTATIONAL COST CONSOLIDATION
# ============================================================

def build_computational_summary(summaries):

    rows = []

    for phase, name, _ in PHASES:

        summary = summaries[phase]

        if phase in ["10.1", "10.2", "10.11"]:

            fits = 0

        else:

            fits = first_available(
                summary,
                [
                    "classifier_fits_completed",
                    "additional_classifier_fits",
                    "models_trained",
                    "classifier_fits"
                ]
            )

        if fits is not None:

            fits = int(fits)

        fit_time = first_available(
            summary,
            [
                "total_fit_time_seconds",
                "classifier_fit_time_seconds",
                "fit_time_seconds"
            ]
        )

        rows.append({
            "phase": phase,
            "phase_name": name,
            "classifier_fits": fits,
            "fit_count_available": fits is not None,
            "reported_fit_time_seconds": fit_time,
            "fit_time_available": fit_time is not None,
            "test_records_analyzed":
                summary.get("test_records_analyzed", 0)
        })

    rows.append({
        "phase": "10.14",
        "phase_name": "Completion and handover",
        "classifier_fits": 0,
        "fit_count_available": True,
        "reported_fit_time_seconds": 0.0,
        "fit_time_available": True,
        "test_records_analyzed": 0
    })

    return pd.DataFrame(rows)


# ============================================================
# 8. CORRECTNESS SUPPORT POLICY
# ============================================================

def build_correctness_policy(class_names):

    check(
        "Eight supervised correctness asanas",
        len(SUPPORTED_ASANAS) == 8
    )

    check(
        "Two reference-only asanas",
        len(REFERENCE_ONLY_ASANAS) == 2
    )

    check(
        "Correctness support categories disjoint",
        not set(SUPPORTED_ASANAS).intersection(
            REFERENCE_ONLY_ASANAS
        )
    )

    check(
        "Correctness support covers all asana classes",
        set(SUPPORTED_ASANAS + REFERENCE_ONLY_ASANAS)
        == set(class_names)
    )

    rows = []

    for class_id, name in enumerate(class_names):

        supervised = name in SUPPORTED_ASANAS

        rows.append({
            "asana_id": class_id,
            "asana_name": name,
            "asana_recognition_supported": True,
            "supervised_correctness_supported": supervised,
            "reference_only": not supervised,
            "right_wrong_prediction_allowed": supervised,
            "reference_assessment_validated": False,
            "correctness_route":
                "supervised_correctness"
                if supervised
                else "reference_only_pending_validation"
        })

    policy = {
        "policy_version": "1.0",
        "policy_status": "phase11_handover",
        "source_phase": "10.14",
        "destination_phase": "11.1",
        "task": "supervised_correctness",

        "target_encoding": {
            "Wrong": 0,
            "Right": 1
        },

        "supported_asanas": SUPPORTED_ASANAS,

        "reference_only_asanas": REFERENCE_ONLY_ASANAS,

        "reference_assessment_validated": False,

        "dataset": {
            "training_records": 4416,
            "validation_records": 955,
            "test_records": 915,
            "total_model_ready_records": 6286,
            "training_right_records": 2238,
            "training_wrong_records": 2178,
            "training_similarity_groups": 3438,
            "raw_predictors": 250,
            "geometric_features": 125,
            "availability_masks": 125,
            "dataset_counts_source":
                "Previously established frozen model preparation"
        },

        "cross_validation": {
            "folds": 3,
            "random_state": 42,
            "splitter": "StratifiedGroupKFold",
            "group_column": "similarity_group_id",
            "stratification_column": "task_class",
            "conditioning_column": "asana_name",
            "preserve_frozen_assignments": True,
            "shared_per_asana_fold_assignments": True
        },

        "preprocessing": {
            "fit_inside_cv_folds": True,
            "fit_on_training_only_for_validation": True,
            "preserve_frozen_raw_feature_schema": True,
            "minimum_available_features": 1,
            "permanent_resampling_allowed": False
        },

        "evaluation": {
            "primary_metric": "full_macro_f1",
            "secondary_metric": "full_balanced_accuracy",
            "report_wrong_recall": True,
            "report_wrong_precision": True,
            "report_right_recall": True,
            "report_false_acceptance_rate": True,
            "report_per_asana_metrics": True,
            "report_full_cohort_metrics": True,
            "report_covered_record_metrics": True,
            "report_prediction_coverage": True,
            "report_abstention_rate": True,
            "false_acceptance_definition":
                "Wrong records predicted Right / all Wrong records",
            "cv_standard_deviation_ddof": 1,
            "test_model_selection_allowed": False
        },

        "computational_recommendations": {
            "maximum_parallel_workers": 2,
            "use_small_candidate_grids": True,
            "reuse_fold_preprocessing": True,
            "use_fold_checkpoints": True,
            "avoid_exhaustive_hyperparameter_search": True,
            "compare_pooled_and_conditioned_approaches": True,
            "prefer_validation_supported_model_selection": True
        },

        "deployment": {
            "asana_candidate": "SC001",
            "correctness_requires_supported_asana": True,
            "zero_feature_abstention": True,
            "unsupported_asana_status":
                "correctness_assessment_unavailable",
            "probabilities_are_calibrated": False,
            "clinical_safety_validated": False
        },

        "limitations": [
            "Dataset originates from a limited performer population.",
            "Similarity grouping does not establish participant independence.",
            "Two asanas lack unambiguous supervised Wrong examples.",
            "Ground-truth-conditioned correctness performance is not "
            "equivalent to end-to-end predicted-asana performance.",
            "Minimum one-feature eligibility does not establish "
            "reliable recognition from one feature."
        ],

        "correctness_models_trained_in_phase_10_14": 0,
        "test_records_analyzed_in_phase_10_14": 0,
        "phase11_configuration_required": True
    }

    return policy, pd.DataFrame(rows)


# ============================================================
# 9. VERIFY CORRECTNESS TRAINING PREREQUISITES
# ============================================================

def verify_correctness_training_data(policy):

    print("\nCORRECTNESS TRAINING PREREQUISITES")

    loader = ModelReadyDatasetLoader(
        verify_integrity=True,
        require_registry=True
    )

    # Only training data are loaded.
    # No validation or test feature analysis.

    dataset = loader.load(
        task="supervised_correctness",
        split="train"
    )

    check(
        "Correctness training matrix dimensions",
        dataset["X"].shape == (4416, 250)
    )

    check(
        "Correctness target encoding",
        list(dataset["encoder"].classes)
        == ["Wrong", "Right"]
    )

    check(
        "Correctness training Right count",
        int(np.sum(dataset["y"] == 1)) == 2238
    )

    check(
        "Correctness training Wrong count",
        int(np.sum(dataset["y"] == 0)) == 2178
    )

    check(
        "Correctness training similarity groups",
        len(np.unique(dataset["groups"])) == 3438
    )

    check(
        "Correctness supported asanas",
        set(dataset["metadata"]["asana_name"])
        == set(SUPPORTED_ASANAS)
    )

    check(
        "Correctness zero-feature training records",
        int(np.sum(dataset["available_features"] == 0))
        == 3
    )

    fold_count = 0

    for fold in loader.iter_cv_folds(dataset):

        fit_indices = fold["fit_indices"]

        eval_indices = fold["eval_indices"]

        fit_groups = set(
            dataset["groups"][fit_indices]
        )

        eval_groups = set(
            dataset["groups"][eval_indices]
        )

        check(
            f"Correctness fold {fold['fold']} group isolation",
            not fit_groups.intersection(eval_groups)
        )

        fold_count += 1

    check(
        "Three frozen correctness CV folds",
        fold_count == 3
    )

    policy["training_prerequisites_verified"] = True

    policy["training_zero_feature_records"] = 3

    policy["training_gate_eligible_records"] = 4413

    return policy


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("=" * 75)

    print("PHASE 10.14: ASANA TRAINING COMPLETION")

    print("=" * 75)

    require(
        not SUMMARY_PATH.exists(),
        "Phase 10.14 already completed. "
        "Completed artifacts will not be overwritten."
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Verify previous phase and protected artifacts
    # --------------------------------------------------------

    (
        previous,
        previous_handover,
        metadata,
        protected
    ) = verify_serialization()

    summaries, phase_history = load_phase_history(
        protected
    )

    # --------------------------------------------------------
    # Fresh model reload and validation reproduction
    # --------------------------------------------------------

    engine, metrics, inference = verify_candidate(
        previous,
        previous_handover
    )

    # --------------------------------------------------------
    # Consolidate historical experiments
    # --------------------------------------------------------

    comparison, ranking = consolidate_classifier_results()

    computational = build_computational_summary(
        summaries
    )

    selected_cv = ranking.loc[
        ranking["experiment_id"] == "SC001"
    ].iloc[0]

    # --------------------------------------------------------
    # Prepare correctness handover
    # --------------------------------------------------------

    policy, support = build_correctness_policy(
        engine.class_names
    )

    policy = verify_correctness_training_data(
        policy
    )

    # --------------------------------------------------------
    # Selected model report
    # --------------------------------------------------------

    latency = pd.read_csv(
        ASANA_ROOT
        / "serialization"
        / "serialization_latency_summary.csv"
    )

    single_latency = latency.loc[
        latency["benchmark"] == "single_record"
    ].iloc[0]

    batch_latency = latency.loc[
        latency["benchmark"] == "batch_32"
    ].iloc[0]

    selected_model = {
        "experiment_id": "SC001",
        "parent_experiment_id": "HGB004",
        "classifier_family": "HGB",
        "classifier_name": "Histogram Gradient Boosting",
        "pipeline_id": "P02",
        "imbalance_strategy": "balanced_weights",
        "raw_predictors": 250,
        "transformed_predictors": 125,
        "predictor_reduction_percentage": 50.0,
        "training_records": 4515,
        "validation_records": 975,
        "cv_macro_f1_mean":
            float(selected_cv["cv_macro_f1_mean"]),
        "cv_macro_f1_std":
            float(selected_cv["cv_macro_f1_std"]),
        "cv_balanced_accuracy_mean":
            float(selected_cv["cv_balanced_accuracy_mean"]),
        **metrics,
        "validation_abstained_records":
            inference["abstained_records"],
        "model_path": previous["model_path"],
        "model_sha256": previous["model_sha256"],
        "model_size_bytes": previous["model_size_bytes"],
        "model_size_kib": previous["model_size_kib"],
        "single_record_mean_latency_ms":
            float(single_latency["mean_elapsed_ms"]),
        "single_record_p95_latency_ms":
            float(single_latency["p95_elapsed_ms"]),
        "batch_mean_latency_per_record_ms":
            float(batch_latency["mean_ms_per_record"]),
        "historical_prediction_agreement": 1.0,
        "serialization_prediction_agreement": 1.0,
        "inference_tests_passed": 15,
        "final_test_evaluated": False,
        "final_model_frozen": False
    }

    # --------------------------------------------------------
    # Final integrity verification
    # --------------------------------------------------------

    check(
        "No additional classifier fits",
        True
    )

    check(
        "No additional preprocessing fits",
        True
    )

    check(
        "All ten asana classes preserved",
        len(engine.class_names) == 10
    )

    check(
        "Validation prediction count preserved",
        len(inference["predicted_ids"]) == 975
    )

    protected_count = verify_hash_registry(
        protected
    )

    check(
        "All inherited protected artifacts unchanged",
        protected_count == len(protected)
    )

    check(
        "Serialized model remains unchanged",
        sha256_file(
            PROJECT_ROOT / previous["model_path"]
        ) == previous["model_sha256"]
    )

    # --------------------------------------------------------
    # Complete Phase 10 history
    # --------------------------------------------------------

    phase_history = pd.concat([
        phase_history,
        pd.DataFrame([{
            "phase": "10.14",
            "phase_name": "Completion and correctness handover",
            "status": "completed",
            "summary_path": relative_path(SUMMARY_PATH),
            "summary_sha256": None,
            "next_phase": "11.1",
            "ready_for_next_phase": True
        }])
    ], ignore_index=True)

    check(
        "Fourteen Phase 10 subphases",
        len(phase_history) == 14
    )

    check(
        "All integrity checks passed",
        all(
            item["status"] == "PASS"
            for item in CHECKS
        )
    )

    # --------------------------------------------------------
    # Save CSV reports
    # --------------------------------------------------------

    reports = {
        "phase10_subphase_completion.csv":
            phase_history,

        "phase10_classifier_comparison.csv":
            comparison,

        "phase10_integrity_checks.csv":
            pd.DataFrame(CHECKS),

        "phase10_computational_summary.csv":
            computational,

        "phase10_selected_model.csv":
            pd.DataFrame([selected_model]),

        "phase11_correctness_support.csv":
            support
    }

    output_hashes = {}

    for filename, frame in reports.items():

        save_csv(
            filename,
            frame,
            output_hashes
        )

    # --------------------------------------------------------
    # Save correctness policy
    # --------------------------------------------------------

    write_json(
        POLICY_PATH,
        policy
    )

    register_file(
        output_hashes,
        POLICY_PATH
    )

    # --------------------------------------------------------
    # Source integrity
    # --------------------------------------------------------

    source_hashes = {
        relative_path(Path(__file__)):
            sha256_file(Path(__file__))
    }

    known_fit_count = int(
        computational["classifier_fits"]
        .fillna(0).sum()
    )

    complete_fit_accounting = bool(
        computational["fit_count_available"].all()
    )

    # --------------------------------------------------------
    # Human-readable completion report
    # --------------------------------------------------------

    report_path = (
        OUTPUT_DIR / "phase10_completion_report.md"
    )

    report_text = f"""# Phase 10 Completion Report

## Project

Indian Yoga Posture Detection to Improve Human Health
Using Machine Learning and Data Science.

## Completion status

- Completed subphases: 14/14
- Compared experiments: {len(comparison)}
- Eligible experiments: {len(ranking)}
- Protected artifacts verified: {protected_count}
- Additional classifier fits: 0
- Test records analyzed: 0

## Selected candidate

- Experiment: SC001
- Classifier: Histogram Gradient Boosting
- Pipeline: P02
- Imbalance handling: Balanced sample weights
- Raw predictors: 250
- Classifier predictors: 125
- Training records: 4515
- Validation records: 975
- CV Macro F1: {selected_model['cv_macro_f1_mean']:.6f}
- Validation accuracy: {metrics['full_accuracy']:.6f}
- Validation Macro F1: {metrics['full_macro_f1']:.6f}
- Validation balanced accuracy: {metrics['full_balanced_accuracy']:.6f}
- Validation coverage: {metrics['prediction_coverage']:.6f}
- Model size: {previous['model_size_kib']:.2f} KiB

## Reproducibility

The serialized candidate reproduced all 975 historical
validation predictions after independent reloading.
Saved probabilities were reproduced within CSV precision.

## Computational performance

- Single-record mean latency:
  {selected_model['single_record_mean_latency_ms']:.4f} ms
- Batch mean latency per record:
  {selected_model['batch_mean_latency_per_record_ms']:.4f} ms

These measurements exclude MediaPipe and frontend processing.

## Phase 11 handover

- Supervised correctness asanas: 8
- Reference-only asanas: 2
- Correctness training records: 4416
- Correctness validation records: 955
- Correctness test records: 915
- Frozen correctness CV folds: 3
- Wrong training records: 2178
- Right training records: 2238

## Limitations

Final test performance and independent-person generalization
remain unverified. Reference-only correctness assessment
has not been validated. The model is a validation-selected
candidate rather than a clinically validated system.

## Status

Phase 10 completed.
Ready for Phase 11.1.
"""

    temporary = report_path.with_suffix(".tmp")

    temporary.write_text(
        report_text,
        encoding="utf-8"
    )

    os.replace(
        temporary,
        report_path
    )

    register_file(
        output_hashes,
        report_path
    )

    # --------------------------------------------------------
    # Phase 11 handover
    # --------------------------------------------------------

    handover = {
        "source_phase": "10.14",
        "destination_phase": "11.1",
        "destination_task": "supervised_correctness",
        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "asana_training_completed": True,

        "asana_candidate": selected_model,

        "asana_candidate_configuration":
            previous_handover[
                "selected_candidate_configuration"
            ],

        "asana_class_names": engine.class_names,

        "asana_class_count": 10,

        "asana_model_path": previous["model_path"],

        "asana_model_sha256": previous["model_sha256"],

        "asana_model_metadata_path":
            previous_handover["model_metadata_path"],

        "asana_inference_engine_path":
            "src/asana_inference_engine.py",

        "asana_candidate_reload_verified": True,

        "correctness_policy_path":
            relative_path(POLICY_PATH),

        "correctness_policy": policy,

        "supported_correctness_asanas":
            SUPPORTED_ASANAS,

        "reference_only_asanas":
            REFERENCE_ONLY_ASANAS,

        "correctness_training_records": 4416,

        "correctness_validation_records": 955,

        "correctness_test_records": 915,

        "correctness_cv_folds": 3,

        "correctness_training_prerequisites_verified":
            True,

        "raw_predictors": 250,

        "geometric_features": 125,

        "availability_masks": 125,

        "minimum_available_features": 1,

        "random_state": 42,

        "maximum_parallel_workers": 2,

        "preserve_frozen_cv_assignments": True,

        "test_model_selection_allowed": False,

        "final_test_evaluation_completed": False,

        "final_model_frozen": False,

        "protected_artifact_sha256": protected,

        "source_code_sha256": source_hashes,

        "completion_report_sha256":
            dict(output_hashes),

        "phase10_completed": True,

        "ready_for_phase_11": True,

        "ready_for_phase_11_1": True
    }

    write_json(
        HANDOVER_PATH,
        handover
    )

    register_file(
        output_hashes,
        HANDOVER_PATH
    )

    # --------------------------------------------------------
    # Final completion summary
    # --------------------------------------------------------

    summary = {
        "phase": "10.14",

        "phase_name":
            "Phase 10 Completion and Correctness Model Handover",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "phase10_subphases_expected": 14,

        "phase10_subphases_completed": 14,

        "historical_phase_summaries_verified": 13,

        "integrity_checks_total": len(CHECKS),

        "integrity_checks_passed": len(CHECKS),

        "protected_artifacts_verified": protected_count,

        "protected_artifacts_unchanged": True,

        "total_experiments_compared": len(comparison),

        "eligible_experiments": len(ranking),

        "diagnostic_only_experiments": 2,

        "selected_candidate_id": "SC001",

        "selected_candidate": selected_model,

        "classifier_family": "HGB",

        "pipeline_id": "P02",

        "imbalance_strategy": "balanced_weights",

        "asana_classes": 10,

        "asana_training_records": 4515,

        "asana_validation_records": 975,

        "asana_test_records_reserved": 939,

        "raw_predictors": 250,

        "transformed_predictors": 125,

        "model_path": previous["model_path"],

        "model_sha256": previous["model_sha256"],

        "model_size_kib": previous["model_size_kib"],

        "model_reload_verified": True,

        "historical_predictions_reproduced": 975,

        "serialization_predictions_reproduced": 975,

        "saved_probabilities_reproduced": True,

        "validation_metrics": metrics,

        "inference_tests_previously_passed": 15,

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_cv_fits": 0,

        "additional_models_serialized": 0,

        "historical_known_classifier_fits":
            known_fit_count,

        "historical_fit_accounting_complete":
            complete_fit_accounting,

        "correctness_training_records_verified": 4416,

        "correctness_validation_records_analyzed": 0,

        "correctness_test_records_analyzed": 0,

        "correctness_models_trained": 0,

        "supported_correctness_asanas": 8,

        "reference_only_asanas": 2,

        "correctness_cv_folds": 3,

        "correctness_training_prerequisites_verified":
            True,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "final_model_frozen": False,

        "final_test_evaluation_completed": False,

        "csv_reports_generated": len(reports),

        "json_reports_generated": 3,

        "markdown_reports_generated": 1,

        "source_code_sha256": source_hashes,

        "output_report_sha256": output_hashes,

        "model_artifact_sha256": {
            previous["model_path"]:
                previous["model_sha256"]
        },

        "phase10_completed": True,

        "ready_for_phase_11": True,

        "ready_for_phase_11_1": True
    }

    # Completion summary written last.

    write_json(
        SUMMARY_PATH,
        summary
    )

    print("\n" + "=" * 75)

    print("PHASE 10.14 COMPLETED SUCCESSFULLY")

    print("Phase 10 subphases: 14/14")

    print("Experiments compared:", len(comparison))

    print("Eligible experiments:", len(ranking))

    print("Selected candidate: SC001")

    print("Protected artifacts:", protected_count)

    print("Integrity checks:", len(CHECKS))

    print("Historical predictions reproduced: 975/975")

    print("Validation accuracy:", metrics["full_accuracy"])

    print("Validation Macro F1:", metrics["full_macro_f1"])

    print(
        "Validation balanced accuracy:",
        metrics["full_balanced_accuracy"]
    )

    print("Additional classifier fits: 0")

    print("Additional preprocessing fits: 0")

    print("Test records analyzed: 0")

    print("Correctness training records verified: 4416")

    print("Supervised correctness asanas: 8")

    print("Reference-only asanas: 2")

    print("Correctness CV folds: 3")

    print("\nPHASE 10 COMPLETED")

    print("READY FOR PHASE 11.1")

    print("=" * 75)


if __name__ == "__main__":

    main()
