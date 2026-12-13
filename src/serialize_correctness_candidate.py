
"""
Phase 11.7: Correctness Serialization and Integration.

Classifier fits: 0
Preprocessing fits: 0
Validation records: 955
Test records analyzed: 0
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import time
import platform

from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.metrics import f1_score

from correctness_cv_engine import (
    require,
    read_json,
    write_json,
    save_csv,
    sha256_file,
    merge_registry,
    verify_hash_registry
)

from model_ready_dataset import (
    ModelReadyDatasetLoader
)

from correctness_inference_engine import (
    CorrectnessInferenceEngine
)

from integrated_yoga_inference_engine import (
    IntegratedYogaInferenceEngine
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

PREVIOUS_DIR = PROJECT_ROOT / (
    "results/reports/correctness/validation"
)

REPORT_DIR = PROJECT_ROOT / (
    "results/reports/correctness/serialization"
)

MODEL_DIR = PROJECT_ROOT / (
    "models/correctness"
)

PREVIOUS_SUMMARY = PREVIOUS_DIR / (
    "correctness_validation_summary.json"
)

PREVIOUS_HANDOVER = PREVIOUS_DIR / (
    "correctness_validation_handover.json"
)

SUMMARY_PATH = REPORT_DIR / (
    "correctness_serialization_summary.json"
)

HANDOVER_PATH = REPORT_DIR / (
    "correctness_serialization_handover.json"
)

MANIFEST_PATH = MODEL_DIR / (
    "integrated_yoga_model_manifest.json"
)

CHECKS = []

INFERENCE_TESTS = []

RANDOM_STATE = 42

BENCHMARK_RECORDS = 30


# ============================================================
# UTILITIES
# ============================================================

def relative_path(path):

    return Path(path).relative_to(
        PROJECT_ROOT
    ).as_posix()


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check_name": name,
        "status": "PASS" if passed else "FAIL"
    })

    print(
        "[PASS]" if passed else "[FAIL]",
        name,
        flush=True
    )

    require(passed, name)


def inference_test(name, condition):

    passed = bool(condition)

    INFERENCE_TESTS.append({
        "test_name": name,
        "status": "PASS" if passed else "FAIL"
    })

    check(name, passed)


def expect_rejection(name, operation):

    try:

        operation()

    except (RuntimeError, ValueError, TypeError):

        inference_test(name, True)

    else:

        inference_test(name, False)


def atomic_joblib_dump(bundle, path):

    temporary = path.with_suffix(
        ".tmp.joblib"
    )

    joblib.dump(
        bundle,
        temporary,
        compress=3
    )

    temporary.replace(path)


# ============================================================
# VERIFY PHASE 11.6
# ============================================================

def verify_previous_phase():

    require(
        PREVIOUS_SUMMARY.is_file(),
        "Phase 11.6 summary is missing."
    )

    require(
        PREVIOUS_HANDOVER.is_file(),
        "Phase 11.6 handover is missing."
    )

    summary = read_json(PREVIOUS_SUMMARY)

    handover = read_json(PREVIOUS_HANDOVER)

    conditions = {
        "Correct previous phase":
            str(summary["phase"]) == "11.6",

        "Holdout validation completed":
            summary["holdout_validation_completed"],

        "Ready for Phase 11.7":
            summary["ready_for_phase_11_7"],

        "Correct handover destination":
            handover["destination_phase"] == "11.7",

        "Correct training cohort":
            summary["training_records"] == 4416,

        "Correct validation cohort":
            summary["validation_records"] == 955,

        "Thirty-five cumulative classifier fits":
            summary["cumulative_classifier_fits"] == 35,

        "Previous integrity checks passed":
            summary["integrity_checks_total"]
            == summary["integrity_checks_passed"],

        "Protected artifacts unchanged":
            summary["protected_artifacts_unchanged"],

        "No train-validation group leakage":
            summary["train_validation_group_overlap"]
            == 0,

        "No train-validation image leakage":
            summary["train_validation_image_overlap"]
            == 0,

        "No previous test analysis":
            summary["test_records_analyzed"] == 0,

        "Test excluded from model selection":
            not summary["test_used_for_model_selection"],

        "Reuse fitted candidate":
            handover["reuse_fitted_candidate"],

        "Zero additional fits planned":
            handover["planned_additional_classifier_fits"]
            == 0,

        "Selected candidate identity preserved":
            summary["selected_candidate_id"]
            == handover["selected_candidate_id"],

        "Deployment scenario preserved":
            handover["selected_scenario_id"] in {
                "GLOBAL_DEPLOYMENT",
                "CONDITIONED_DEPLOYMENT"
            },

        "Final model not yet frozen":
            not handover["final_model_frozen"]
    }

    for name, condition in conditions.items():

        check(name, condition)

    protected = {}

    for payload in [summary, handover]:

        for key in [
            "protected_artifact_sha256",
            "source_code_sha256",
            "output_report_sha256",
            "validation_report_sha256",
            "checkpoint_sha256"
        ]:

            merge_registry(
                protected,
                payload.get(key, {})
            )

    merge_registry(
        protected,
        {
            relative_path(PREVIOUS_SUMMARY):
                sha256_file(PREVIOUS_SUMMARY),

            relative_path(PREVIOUS_HANDOVER):
                sha256_file(PREVIOUS_HANDOVER)
        }
    )

    check(
        "Historical artifact hashes verified",
        verify_hash_registry(protected)
        == len(protected)
    )

    return summary, handover, protected


# ============================================================
# REUSE FITTED CLASSIFIER
# ============================================================

def serialize_candidate(handover):

    checkpoint = PROJECT_ROOT / (
        handover["selected_checkpoint_path"]
    )

    checkpoint_metadata = PROJECT_ROOT / (
        handover["selected_checkpoint_metadata_path"]
    )

    check(
        "Selected checkpoint exists",
        checkpoint.is_file()
    )

    check(
        "Selected checkpoint hash verified",
        sha256_file(checkpoint)
        == handover["selected_checkpoint_sha256"]
    )

    check(
        "Checkpoint metadata hash verified",
        sha256_file(checkpoint_metadata)
        == handover[
            "selected_checkpoint_metadata_sha256"
        ]
    )

    metadata = read_json(
        checkpoint_metadata
    )

    check(
        "Checkpoint metadata identifies selected model",
        metadata["experiment_id"]
        == handover["selected_candidate_id"]
    )

    check(
        "Checkpoint metadata artifact hash verified",
        metadata["artifact_sha256"]
        == sha256_file(checkpoint)
    )

    # Trusted local checkpoint only.

    bundle = joblib.load(checkpoint)

    check(
        "Checkpoint signature verified",
        bundle["signature"]
        == metadata["signature"]
    )

    check(
        "Correct fitted candidate loaded",
        bundle["experiment_id"]
        == handover["selected_candidate_id"]
    )

    check(
        "Selected configuration preserved",
        bundle["configuration"]
        == handover["selected_candidate_configuration"]
    )

    check(
        "Selected conditioning mode preserved",
        bundle["conditioning_mode"]
        == handover["selected_conditioning_mode"]
    )

    # Validate the existing fitted objects before serialization.

    CorrectnessInferenceEngine(bundle)

    # --------------------------------------------------------
    # UPDATE ARTIFACT METADATA ONLY
    # --------------------------------------------------------

    bundle.update({
        "artifact_status":
            "validation_selected_candidate",

        "serialized_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "source_checkpoint_path":
            relative_path(checkpoint),

        "source_checkpoint_sha256":
            sha256_file(checkpoint),

        "validation_reference_metrics":
            handover["selected_candidate_metrics"],

        "classifier_retrained":
            False,

        "preprocessing_refitted":
            False,

        "probabilities_are_calibrated":
            False,

        "clinical_safety_validated":
            False,

        "final_model_frozen":
            False,

        "test_records_analyzed":
            0
    })

    model_path = MODEL_DIR / (
        f"correctness_candidate_"
        f"{bundle['experiment_id']}.joblib"
    )

    start = time.perf_counter()

    atomic_joblib_dump(
        bundle,
        model_path
    )

    serialization_seconds = (
        time.perf_counter() - start
    )

    model_hash = sha256_file(
        model_path
    )

    # --------------------------------------------------------
    # VERIFY MODEL RELOAD
    # --------------------------------------------------------

    start = time.perf_counter()

    engine = CorrectnessInferenceEngine.load(
        model_path,
        expected_sha256=model_hash
    )

    reload_seconds = (
        time.perf_counter() - start
    )

    check(
        "Serialized correctness model reloaded",
        engine.experiment_id
        == handover["selected_candidate_id"]
    )

    check(
        "Fitted classifier retained",
        engine.classifier.n_features_in_
        == bundle["classifier"].n_features_in_
    )

    return (
        engine,
        model_path,
        model_hash,
        serialization_seconds,
        reload_seconds
    )


# ============================================================
# CREATE INTEGRATION MANIFEST
# ============================================================

def create_manifest(
    handover,
    model_path,
    model_hash
):

    asana_path = PROJECT_ROOT / (
        handover["asana_model_path"]
    )

    check(
        "Existing asana model hash verified",
        sha256_file(asana_path)
        == handover["asana_model_sha256"]
    )

    manifest = {
        "manifest_version": "1.0",

        "source_phase": "11.7",

        "artifact_status":
            "preliminary_integration_candidate",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "asana_candidate_id":
            "SC001",

        "asana_model_path":
            relative_path(asana_path),

        "asana_model_sha256":
            handover["asana_model_sha256"],

        "correctness_candidate_id":
            handover["selected_candidate_id"],

        "correctness_model_path":
            relative_path(model_path),

        "correctness_model_sha256":
            model_hash,

        "conditioning_mode":
            handover["selected_conditioning_mode"],

        "raw_predictors":
            250,

        "geometric_features":
            125,

        "availability_masks":
            125,

        "minimum_available_features":
            1,

        "supported_asanas":
            handover["supported_asanas"],

        "reference_only_asanas":
            handover["reference_only_asanas"],

        "target_encoding":
            {"Wrong": 0, "Right": 1},

        "abstention_label":
            -1,

        "maximum_threads":
            2,

        "probabilities_are_calibrated":
            False,

        "clinical_safety_validated":
            False,

        "final_model_frozen":
            False,

        "test_records_analyzed":
            0
    }

    write_json(
        MANIFEST_PATH,
        manifest
    )

    return manifest


# ============================================================
# LOAD VALIDATION COHORT
# ============================================================

def load_validation():

    loader = ModelReadyDatasetLoader(
        verify_integrity=True,
        require_registry=True
    )

    validation = loader.load(
        task="supervised_correctness",
        split="validation"
    )

    check(
        "Correct validation matrix dimensions",
        validation["X"].shape == (955, 250)
    )

    check(
        "Validation identities unique",
        validation["metadata"]["sha256"].is_unique
    )

    check(
        "Validation split preserved",
        validation["metadata"]["split"]
        .eq("validation").all()
    )

    check(
        "Both correctness labels present",
        set(validation["y"].tolist()) == {0, 1}
    )

    return validation


# ============================================================
# REPRODUCE HISTORICAL VALIDATION PREDICTIONS
# ============================================================

def reproduce_validation(
    engine,
    validation,
    handover
):

    result = engine.predict_batch(
        validation["X"],
        include_probabilities=True
    )

    asana = result["asana"]

    correctness = result["correctness"]

    historical = pd.read_csv(
        PREVIOUS_DIR
        / "correctness_validation_predictions.csv"
    )

    historical = historical.loc[
        historical["scenario_id"]
        == handover["selected_scenario_id"]
    ].copy()

    check(
        "Historical selected predictions complete",
        len(historical) == 955
    )

    check(
        "Historical selected predictions unique",
        historical["sha256"].is_unique
    )

    check(
        "Historical validation cohort identical",
        set(historical["sha256"])
        == set(validation["metadata"]["sha256"])
    )

    historical = historical.set_index(
        "sha256"
    ).loc[
        validation["metadata"]["sha256"]
    ].reset_index()

    y = validation["y"]

    predictions = correctness[
        "predicted_ids"
    ]

    scores = correctness[
        "probabilities"
    ][:, 1]

    historical_predictions = historical[
        "predicted_id"
    ].to_numpy()

    historical_scores = historical[
        "right_score"
    ].to_numpy(dtype=float)

    check(
        "Historical correctness targets reproduced",
        np.array_equal(
            y,
            historical["actual_id"].to_numpy()
        )
    )

    check(
        "All historical correctness predictions reproduced",
        np.array_equal(
            predictions,
            historical_predictions
        )
    )

    check(
        "All historical abstentions reproduced",
        np.array_equal(
            predictions == -1,
            historical_predictions == -1
        )
    )

    check(
        "Historical correctness scores reproduced",
        np.allclose(
            scores,
            historical_scores,
            atol=1e-7,
            rtol=1e-6,
            equal_nan=True
        )
    )

    # --------------------------------------------------------
    # VERIFY ASANA RECOGNITION REPRODUCIBILITY
    # --------------------------------------------------------

    historical_asana = pd.read_csv(
        PREVIOUS_DIR
        / "correctness_asana_validation_predictions.csv"
    )

    check(
        "Historical asana identities unique",
        historical_asana["sha256"].is_unique
    )

    check(
        "Historical asana cohort identical",
        set(historical_asana["sha256"])
        == set(validation["metadata"]["sha256"])
    )

    historical_asana = (
        historical_asana.set_index("sha256")
        .loc[validation["metadata"]["sha256"]]
        .reset_index()
    )

    check(
        "All historical asana predictions reproduced",
        np.array_equal(
            asana["predicted_ids"],
            historical_asana[
                "predicted_asana_id"
            ].to_numpy()
        )
    )

    check(
        "Historical asana confidence reproduced",
        np.allclose(
            asana["confidence"],
            historical_asana[
                "asana_confidence"
            ].to_numpy(dtype=float),
            atol=1e-7,
            rtol=1e-6,
            equal_nan=True
        )
    )

    actual_asanas = validation["metadata"][
        "asana_name"
    ].to_numpy(dtype=object)

    asana_correct = (
        asana["predicted_asanas"] == actual_asanas
    ) & (
        asana["predicted_ids"] != -1
    )

    wrong = y == 0

    right = y == 1

    metrics = {
        "validation_accuracy":
            float(np.mean(y == predictions)),

        "validation_macro_f1":
            float(
                f1_score(
                    y,
                    predictions,
                    labels=[0, 1],
                    average="macro",
                    zero_division=0
                )
            ),

        "validation_balanced_accuracy":
            float(
                (
                    np.mean(predictions[wrong] == 0)
                    + np.mean(predictions[right] == 1)
                ) / 2
            ),

        "validation_wrong_recall":
            float(
                np.mean(predictions[wrong] == 0)
            ),

        "validation_right_recall":
            float(
                np.mean(predictions[right] == 1)
            ),

        "validation_false_acceptance_rate":
            float(
                np.mean(predictions[wrong] == 1)
            ),

        "validation_prediction_coverage":
            float(
                np.mean(predictions != -1)
            ),

        "joint_asana_correctness_accuracy":
            float(
                np.mean(
                    asana_correct
                    & (predictions == y)
                )
            )
    }

    reference = handover[
        "selected_candidate_metrics"
    ]

    for key, value in metrics.items():

        check(
            f"Historical metric reproduced: {key}",
            np.isclose(
                value,
                reference[key],
                atol=1e-10
            )
        )

    frame = pd.DataFrame({
        "row_index":
            np.arange(len(y)),

        "sha256":
            validation["metadata"]["sha256"],

        "similarity_group_id":
            validation["groups"],

        "actual_asana":
            actual_asanas,

        "predicted_asana":
            asana["predicted_asanas"],

        "predicted_asana_id":
            asana["predicted_ids"],

        "asana_confidence":
            asana["confidence"],

        "actual_correctness_id":
            y,

        "historical_correctness_id":
            historical_predictions,

        "reloaded_correctness_id":
            predictions,

        "predicted_correctness":
            correctness["predicted_correctness"],

        "correctness_confidence":
            correctness["confidence"],

        "right_probability":
            scores,

        "available_features":
            correctness["available_features"],

        "status":
            correctness["statuses"],

        "abstained":
            correctness["abstained"],

        "prediction_reproduced":
            predictions == historical_predictions,

        "asana_correct":
            asana_correct,

        "correctness_correct":
            predictions == y,

        "joint_correct":
            asana_correct & (predictions == y)
    })

    return frame, metrics, result


# ============================================================
# SYNTHETIC INFERENCE TESTS
# ============================================================

def run_inference_tests(
    engine,
    validation,
    batch_result
):

    correctness = engine.correctness_engine

    eligible_indices = np.flatnonzero(
        batch_result["correctness"]["eligible"]
    )

    require(
        len(eligible_indices) > 0,
        "No eligible validation examples."
    )

    index = int(eligible_indices[0])

    sample = validation["X"][index].copy()

    asana_name = str(
        batch_result["asana"][
            "predicted_asanas"
        ][index]
    )

    # --------------------------------------------------------
    # TEST 1: VALID SINGLE RECORD
    # --------------------------------------------------------

    result = engine.predict_one(sample)

    inference_test(
        "Valid single-record prediction",
        result["correctness_id"] in [0, 1]
    )

    # --------------------------------------------------------
    # TEST 2: SINGLE AND BATCH ASANA AGREEMENT
    # --------------------------------------------------------

    inference_test(
        "Single-batch asana agreement",
        result["asana_id"]
        == batch_result["asana"][
            "predicted_ids"
        ][index]
    )

    # --------------------------------------------------------
    # TEST 3: SINGLE AND BATCH CORRECTNESS AGREEMENT
    # --------------------------------------------------------

    inference_test(
        "Single-batch correctness agreement",
        result["correctness_id"]
        == batch_result["correctness"][
            "predicted_ids"
        ][index]
    )

    # --------------------------------------------------------
    # TEST 4: FEATURE AVAILABILITY
    # --------------------------------------------------------

    inference_test(
        "Feature availability reproduced",
        result["available_features"]
        == validation["available_features"][index]
    )

    # --------------------------------------------------------
    # TEST 5: ZERO-FEATURE INPUT
    # --------------------------------------------------------

    empty = np.concatenate([
        np.full(125, np.nan),
        np.zeros(125)
    ])

    empty_result = engine.predict_one(
        empty
    )

    inference_test(
        "Zero-feature asana abstention",
        empty_result["asana_abstained"]
    )

    # --------------------------------------------------------
    # TEST 6: ZERO-FEATURE CORRECTNESS ABSTENTION
    # --------------------------------------------------------

    inference_test(
        "Zero-feature correctness abstention",
        empty_result["correctness_abstained"]
        and empty_result["status"]
        == "insufficient_features"
    )

    # --------------------------------------------------------
    # TESTS 7-8: REFERENCE-ONLY ASANAS
    # --------------------------------------------------------

    for name in [
        "Sarvangasana",
        "Viparita Karani"
    ]:

        local = correctness.predict_one(
            sample,
            name
        )

        inference_test(
            f"{name}: correctness unavailable",
            local["abstained"]
            and local["status"]
            == "correctness_assessment_unavailable"
        )

    # --------------------------------------------------------
    # TEST 9: UNKNOWN ASANA
    # --------------------------------------------------------

    local = correctness.predict_one(
        sample,
        "Unknown_Asana"
    )

    inference_test(
        "Unknown asana abstention",
        local["abstained"]
        and local["status"]
        == "asana_unavailable_or_unknown"
    )

    # --------------------------------------------------------
    # TEST 10: INVALID FEATURE WIDTH
    # --------------------------------------------------------

    expect_rejection(
        "Invalid feature width rejected",
        lambda: engine.predict_one(
            np.zeros(249)
        )
    )

    # --------------------------------------------------------
    # TEST 11: INVALID MASK
    # --------------------------------------------------------

    invalid = sample.copy()

    invalid[125] = 0.5

    expect_rejection(
        "Nonbinary availability mask rejected",
        lambda: engine.predict_one(invalid)
    )

    # --------------------------------------------------------
    # TEST 12: INFINITE FEATURE
    # --------------------------------------------------------

    invalid = sample.copy()

    invalid[0] = np.inf

    expect_rejection(
        "Infinite feature rejected",
        lambda: engine.predict_one(invalid)
    )

    # --------------------------------------------------------
    # TEST 13: GEOMETRY-MASK MISMATCH
    # --------------------------------------------------------

    invalid = sample.copy()

    invalid[0] = np.nan

    invalid[125] = 1

    expect_rejection(
        "Geometry-mask mismatch rejected",
        lambda: engine.predict_one(invalid)
    )

    # --------------------------------------------------------
    # TEST 14: INCORRECT DATAFRAME COLUMN ORDER
    # --------------------------------------------------------

    frame = pd.DataFrame(
        sample.reshape(1, -1),
        columns=engine.raw_predictor_names
    )

    frame = frame[
        frame.columns[::-1]
    ]

    expect_rejection(
        "Incorrect predictor order rejected",
        lambda: engine.predict_batch(frame)
    )

    # --------------------------------------------------------
    # TEST 15: EMPTY INPUT
    # --------------------------------------------------------

    expect_rejection(
        "Empty input rejected",
        lambda: engine.predict_batch(
            np.empty((0, 250))
        )
    )

    # --------------------------------------------------------
    # TEST 16: SINGLE-RECORD API MISUSE
    # --------------------------------------------------------

    expect_rejection(
        "Multiple records rejected by predict_one",
        lambda: engine.predict_one(
            np.vstack([sample, sample])
        )
    )

    # --------------------------------------------------------
    # TEST 17: ASANA COUNT MISMATCH
    # --------------------------------------------------------

    expect_rejection(
        "Asana count mismatch rejected",
        lambda: correctness.predict_batch(
            np.vstack([sample, sample]),
            [asana_name]
        )
    )

    # --------------------------------------------------------
    # TEST 18: ALL-ABSTAIN BATCH
    # --------------------------------------------------------

    local = correctness.predict_batch(
        np.vstack([empty, empty]),
        ["Tadasana", "Vajrasana"]
    )

    inference_test(
        "All-abstain batch skips classifier",
        local["abstained"].all()
        and local["classifier_prediction_calls"] == 0
    )

    # --------------------------------------------------------
    # TEST 19: MIXED ELIGIBILITY BATCH
    # --------------------------------------------------------

    local = correctness.predict_batch(
        np.vstack([sample, empty, sample]),
        [
            asana_name,
            asana_name,
            "Sarvangasana"
        ]
    )

    inference_test(
        "Mixed batch eligibility preserved",
        local["eligible"].tolist()
        == [True, False, False]
        and local["classifier_prediction_calls"] == 1
    )

    # --------------------------------------------------------
    # TEST 20: OPTIONAL SCORE SUPPRESSION
    # --------------------------------------------------------

    local = correctness.predict_batch(
        sample,
        [asana_name],
        include_probabilities=False
    )

    inference_test(
        "Optional score suppression",
        np.isnan(local["probabilities"]).all()
        and np.isnan(local["confidence"]).all()
        and local["predicted_ids"][0] in [0, 1]
    )

    return result


# ============================================================
# LIGHTWEIGHT LATENCY BENCHMARK
# ============================================================

def benchmark_inference(
    engine,
    validation,
    batch_result
):

    eligible = np.flatnonzero(
        batch_result["correctness"]["eligible"]
    )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    indices = rng.choice(
        eligible,
        size=min(
            BENCHMARK_RECORDS,
            len(eligible)
        ),
        replace=False
    )

    # One warm-up prediction.

    engine.predict_one(
        validation["X"][indices[0]]
    )

    rows = []

    for index in indices:

        result = engine.predict_one(
            validation["X"][index]
        )

        rows.append({
            "row_index": int(index),

            "available_features":
                result["available_features"],

            "asana_name":
                result["asana_name"],

            "correctness":
                result["correctness"],

            "inference_time_ms":
                result["inference_time_ms"]
        })

    frame = pd.DataFrame(rows)

    latency = frame[
        "inference_time_ms"
    ].to_numpy()

    batch_ms = (
        batch_result["inference_time_seconds"]
        * 1000
    )

    metrics = {
        "single_record_benchmark_records":
            len(frame),

        "single_record_mean_ms":
            float(latency.mean()),

        "single_record_median_ms":
            float(np.median(latency)),

        "single_record_p95_ms":
            float(np.percentile(latency, 95)),

        "single_record_max_ms":
            float(latency.max()),

        "validation_batch_records":
            955,

        "validation_batch_total_ms":
            batch_ms,

        "validation_batch_ms_per_record":
            batch_ms / 955,

        "estimated_model_only_predictions_per_second":
            1000 / float(latency.mean()),

        "maximum_threads":
            2,

        "includes_mediapipe":
            False,

        "includes_webcam_capture":
            False
    }

    check(
        "Inference latency measurements valid",
        np.isfinite(latency).all()
        and np.all(latency > 0)
    )

    return frame, metrics


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 75)

    print(
        "PHASE 11.7: CORRECTNESS SERIALIZATION "
        "AND INTEGRATION"
    )

    print("=" * 75)

    require(
        not SUMMARY_PATH.exists(),
        "Phase 11.7 already completed."
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    previous, handover, protected = (
        verify_previous_phase()
    )

    # --------------------------------------------------------
    # PROTECT SOURCE IMPLEMENTATIONS
    # --------------------------------------------------------

    source_files = [
        "src/correctness_inference_engine.py",
        "src/integrated_yoga_inference_engine.py",
        "src/serialize_correctness_candidate.py",
        "src/asana_inference_engine.py",
        "src/correctness_conditioning_engine.py",
        "src/correctness_cv_engine.py",
        "src/model_ready_dataset.py",
        "src/model_preprocessing_pipeline.py"
    ]

    source_registry = {
        filename: sha256_file(
            PROJECT_ROOT / filename
        )

        for filename in source_files
    }

    merge_registry(
        protected,
        source_registry
    )

    # --------------------------------------------------------
    # SERIALIZE EXISTING FITTED CANDIDATE
    # --------------------------------------------------------

    (
        correctness_engine,
        model_path,
        model_hash,
        serialization_seconds,
        reload_seconds
    ) = serialize_candidate(handover)

    manifest = create_manifest(
        handover,
        model_path,
        model_hash
    )

    engine = IntegratedYogaInferenceEngine.load(
        MANIFEST_PATH
    )

    check(
        "Integrated model loading successful",
        engine.correctness_engine.experiment_id
        == handover["selected_candidate_id"]
    )

    # --------------------------------------------------------
    # VALIDATION REPRODUCTION
    # --------------------------------------------------------

    validation = load_validation()

    predictions, metrics, batch_result = (
        reproduce_validation(
            engine,
            validation,
            handover
        )
    )

    # --------------------------------------------------------
    # INFERENCE CONTRACT TESTS
    # --------------------------------------------------------

    example = run_inference_tests(
        engine,
        validation,
        batch_result
    )

    # --------------------------------------------------------
    # LATENCY BENCHMARK
    # --------------------------------------------------------

    benchmark, latency = benchmark_inference(
        engine,
        validation,
        batch_result
    )

    # --------------------------------------------------------
    # MODEL METADATA
    # --------------------------------------------------------

    model_information = (
        engine.get_model_information()
    )

    model_metadata = {
        "phase": "11.7",

        "model_information":
            model_information,

        "model_path":
            relative_path(model_path),

        "model_sha256":
            model_hash,

        "model_size_bytes":
            model_path.stat().st_size,

        "model_size_kib":
            model_path.stat().st_size / 1024,

        "serialization_seconds":
            serialization_seconds,

        "reload_seconds":
            reload_seconds,

        "source_checkpoint_path":
            handover["selected_checkpoint_path"],

        "source_checkpoint_sha256":
            handover["selected_checkpoint_sha256"],

        "validation_metrics":
            metrics,

        "latency_metrics":
            latency,

        "software_environment": {
            "python":
                platform.python_version(),

            "numpy":
                np.__version__,

            "pandas":
                pd.__version__,

            "scikit_learn":
                sklearn.__version__,

            "joblib":
                joblib.__version__
        },

        "additional_classifier_fits":
            0,

        "additional_preprocessing_fits":
            0,

        "probabilities_are_calibrated":
            False,

        "clinical_safety_validated":
            False,

        "final_model_frozen":
            False,

        "test_records_analyzed":
            0
    }

    metadata_path = MODEL_DIR / (
        f"correctness_candidate_"
        f"{handover['selected_candidate_id']}"
        f"_metadata.json"
    )

    write_json(
        metadata_path,
        model_metadata
    )

    model_registry = {
        relative_path(model_path):
            model_hash,

        relative_path(metadata_path):
            sha256_file(metadata_path),

        relative_path(MANIFEST_PATH):
            sha256_file(MANIFEST_PATH)
    }

    # --------------------------------------------------------
    # FINAL INTEGRITY CHECKS
    # --------------------------------------------------------

    check(
        "All 955 validation predictions reproduced",
        len(predictions) == 955
        and predictions[
            "prediction_reproduced"
        ].all()
    )

    check(
        "Twenty inference contract tests passed",
        len(INFERENCE_TESTS) == 20
        and all(
            row["status"] == "PASS"
            for row in INFERENCE_TESTS
        )
    )

    check(
        "Serialized model files verified",
        verify_hash_registry(model_registry)
        == len(model_registry)
    )

    check(
        "Historical protected artifacts unchanged",
        verify_hash_registry(protected)
        == len(protected)
    )

    # --------------------------------------------------------
    # SAVE CSV REPORTS
    # --------------------------------------------------------

    reports = {
        "correctness_serialization_predictions.csv":
            predictions,

        "correctness_inference_tests.csv":
            pd.DataFrame(INFERENCE_TESTS),

        "integrated_inference_benchmark.csv":
            benchmark,

        "integrated_inference_latency_summary.csv":
            pd.DataFrame([latency]),

        "correctness_serialization_metrics.csv":
            pd.DataFrame([metrics]),

        "correctness_serialization_integrity_checks.csv":
            pd.DataFrame(CHECKS)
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

    # --------------------------------------------------------
    # SAVE REAL INFERENCE EXAMPLE
    # --------------------------------------------------------

    example_path = REPORT_DIR / (
        "integrated_prediction_example.json"
    )

    write_json(
        example_path,
        example
    )

    output_registry[
        relative_path(example_path)
    ] = sha256_file(example_path)

    # --------------------------------------------------------
    # PHASE 11.8 HANDOVER
    # --------------------------------------------------------

    next_handover = {
        "source_phase": "11.7",

        "destination_phase": "11.8",

        "destination_task":
            "phase_completion_and_preliminary_webcam",

        "roadmap_version":
            "optimized_8_subphases",

        "asana_candidate_id":
            "SC001",

        "asana_model_path":
            manifest["asana_model_path"],

        "asana_model_sha256":
            manifest["asana_model_sha256"],

        "correctness_candidate_id":
            handover["selected_candidate_id"],

        "correctness_model_path":
            relative_path(model_path),

        "correctness_model_sha256":
            model_hash,

        "correctness_model_metadata_path":
            relative_path(metadata_path),

        "correctness_model_metadata_sha256":
            sha256_file(metadata_path),

        "integration_manifest_path":
            relative_path(MANIFEST_PATH),

        "integration_manifest_sha256":
            sha256_file(MANIFEST_PATH),

        "integrated_inference_engine_path":
            "src/integrated_yoga_inference_engine.py",

        "correctness_inference_engine_path":
            "src/correctness_inference_engine.py",

        "conditioning_mode":
            handover["selected_conditioning_mode"],

        "selected_candidate_configuration":
            handover["selected_candidate_configuration"],

        "supported_asanas":
            manifest["supported_asanas"],

        "reference_only_asanas":
            manifest["reference_only_asanas"],

        "target_encoding":
            {"Wrong": 0, "Right": 1},

        "raw_predictors":
            250,

        "minimum_available_features":
            1,

        "validation_metrics":
            metrics,

        "latency_metrics":
            latency,

        "evaluation_policy":
            handover["evaluation_policy"],

        "computational_policy":
            handover["computational_policy"],

        "cumulative_classifier_fits":
            35,

        "additional_classifier_fits":
            0,

        "additional_preprocessing_fits":
            0,

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_registry,

        "serialization_report_sha256":
            dict(output_registry),

        "model_artifact_sha256":
            model_registry,

        "checkpoint_sha256":
            handover["checkpoint_sha256"],

        "validation_records_analyzed":
            955,

        "test_records_reserved":
            915,

        "test_records_analyzed":
            0,

        "test_used_for_model_selection":
            False,

        "probabilities_are_calibrated":
            False,

        "clinical_safety_validated":
            False,

        "final_model_frozen":
            False,

        "correctness_serialization_completed":
            True,

        "integrated_inference_validated":
            True,

        "preliminary_webcam_ready":
            True,

        "webcam_test_completed":
            False,

        "ready_for_phase_11_8":
            True
    }

    write_json(
        HANDOVER_PATH,
        next_handover
    )

    output_registry[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    summary = {
        "phase": "11.7",

        "phase_name":
            "Correctness Model Serialization and Integration",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "roadmap_version":
            "optimized_8_subphases",

        "asana_candidate_id":
            "SC001",

        "correctness_candidate_id":
            handover["selected_candidate_id"],

        "correctness_classifier_family":
            correctness_engine.classifier_family,

        "correctness_pipeline_id":
            correctness_engine.pipeline_id,

        "conditioning_mode":
            correctness_engine.conditioning_mode,

        "training_records":
            4416,

        "validation_records":
            955,

        "test_records_reserved":
            915,

        "raw_predictors":
            250,

        "correctness_transformed_predictors":
            len(
                correctness_engine
                .transformed_feature_names
            ),

        "asana_classes":
            10,

        "correctness_classes":
            2,

        "supported_correctness_asanas":
            8,

        "reference_only_asanas":
            2,

        "additional_classifier_fits":
            0,

        "additional_preprocessing_fits":
            0,

        "cumulative_classifier_fits":
            35,

        "fitted_checkpoint_reused":
            True,

        "classifier_retrained":
            False,

        "preprocessing_refitted":
            False,

        "asana_model_retrained":
            False,

        "correctness_model_serialized":
            True,

        "correctness_model_reloaded":
            True,

        "integrated_models_loaded":
            2,

        "validation_predictions_reproduced":
            int(
                predictions[
                    "prediction_reproduced"
                ].sum()
            ),

        "asana_predictions_reproduced":
            955,

        "validation_scores_reproduced":
            True,

        **metrics,

        **latency,

        "inference_tests_total":
            len(INFERENCE_TESTS),

        "inference_tests_passed":
            sum(
                row["status"] == "PASS"
                for row in INFERENCE_TESTS
            ),

        "integrity_checks_total":
            len(CHECKS),

        "integrity_checks_passed":
            sum(
                row["status"] == "PASS"
                for row in CHECKS
            ),

        "protected_artifacts_verified":
            len(protected),

        "protected_artifacts_unchanged":
            True,

        "correctness_model_path":
            relative_path(model_path),

        "correctness_model_sha256":
            model_hash,

        "correctness_model_size_bytes":
            model_path.stat().st_size,

        "correctness_model_size_kib":
            model_path.stat().st_size / 1024,

        "serialization_seconds":
            serialization_seconds,

        "model_reload_seconds":
            reload_seconds,

        "integration_manifest_path":
            relative_path(MANIFEST_PATH),

        "integration_manifest_sha256":
            sha256_file(MANIFEST_PATH),

        "validation_records_analyzed":
            955,

        "test_records_analyzed":
            0,

        "test_used_for_model_selection":
            False,

        "probabilities_are_calibrated":
            False,

        "clinical_safety_validated":
            False,

        "final_model_frozen":
            False,

        "csv_reports_generated":
            len(reports),

        "report_json_files_generated":
            3,

        "model_artifacts_generated":
            3,

        "source_code_sha256":
            source_registry,

        "output_report_sha256":
            output_registry,

        "model_artifact_sha256":
            model_registry,

        "wall_time_seconds_this_run":
            time.perf_counter() - start,

        "correctness_serialization_completed":
            True,

        "integrated_inference_validated":
            True,

        "preliminary_webcam_ready":
            True,

        "webcam_test_completed":
            False,

        "ready_for_phase_11_8":
            True
    }

    # Write completion marker only after successful checks.

    write_json(
        SUMMARY_PATH,
        summary
    )

    print("\nINTEGRATED PREDICTION EXAMPLE")

    for key, value in example.items():

        print(f"{key}: {value}")

    print("\n" + "=" * 75)

    print("PHASE 11.7 COMPLETED SUCCESSFULLY")

    print("=" * 75)

    for key, value in summary.items():

        if not isinstance(value, dict):

            print(f"{key}: {value}")

    print("\nREADY FOR PHASE 11.8")


if __name__ == "__main__":

    main()
