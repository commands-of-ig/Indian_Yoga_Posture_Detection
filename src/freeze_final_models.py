
"""
Phase 12.4: Final Model Integration and Freezing.

No classifier retraining.
No preprocessing refitting.
No calibration refitting.
No held-out test evaluation.
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import argparse
import json
import time

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from final_yoga_inference_engine import (
    FinalYogaInferenceEngine,
    apply_temperature,
    verify_registry,
    sha256_file,
    read_json
)

from integrated_yoga_inference_engine import (
    IntegratedYogaInferenceEngine
)

from model_ready_dataset import (
    ModelReadyDatasetLoader
)

from decision_threshold_engine import (
    classification_metrics,
    correctness_metrics,
    evaluate_constraints
)


ROOT = Path(__file__).resolve().parents[1]

PREVIOUS = (
    ROOT / "results/reports/optimization/thresholds"
)

REPORT = (
    ROOT / "results/reports/optimization/freezing"
)

MODEL = ROOT / "models/final"

MANIFEST = (
    MODEL / "final_yoga_model_manifest.json"
)

SUMMARY = (
    REPORT / "final_model_freezing_summary.json"
)

HANDOVER = (
    REPORT / "heldout_test_evaluation_handover.json"
)

CALIBRATION = (
    ROOT
    / "models/optimized"
    / "probability_calibration_parameters.json"
)

POLICY = (
    ROOT
    / "models/optimized"
    / "optimized_decision_policy.json"
)

INTEGRATION = (
    ROOT
    / "models/correctness"
    / "integrated_yoga_model_manifest.json"
)

CHECKS = []
START = time.perf_counter()


# ============================================================
# UTILITIES
# ============================================================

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

    if not passed:
        raise RuntimeError(name)


def relative(path):

    return path.relative_to(ROOT).as_posix()


def json_safe(value):

    if isinstance(value, dict):

        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(v)
            for v in value
        ]

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, float):

        return (
            value
            if np.isfinite(value)
            else None
        )

    return value


def write_json(path, payload):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            json_safe(payload),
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


def register(registry, path):

    filename = relative(path)
    digest = sha256_file(path)

    if filename in registry:

        check(
            f"Existing hash preserved: {filename}",
            registry[filename] == digest
        )

    registry[filename] = digest


def merge_registry(target, source):

    for filename, digest in source.items():

        if (
            filename in target
            and target[filename] != digest
        ):

            raise RuntimeError(
                f"Conflicting hashes: {filename}"
            )

        target[filename] = digest


# ============================================================
# PHASE 12.3 PREREQUISITES
# ============================================================

def verify_prerequisites():

    summary_path = (
        PREVIOUS
        / "threshold_optimization_summary.json"
    )

    handover_path = (
        PREVIOUS
        / "threshold_optimization_handover.json"
    )

    check(
        "Phase 12.3 summary exists",
        summary_path.is_file()
    )

    check(
        "Phase 12.3 handover exists",
        handover_path.is_file()
    )

    summary = read_json(summary_path)
    handover = read_json(handover_path)

    conditions = {

        "Correct previous phase":
            summary["phase"] == "12.3",

        "Threshold optimization completed":
            summary["threshold_optimization_completed"],

        "Ready for Phase 12.4":
            summary["ready_for_phase_12_4"],

        "Correct handover destination":
            handover["destination_phase"] == "12.4",

        "Previous integrity checks passed":
            summary["integrity_checks_total"]
            == summary["integrity_checks_passed"],

        "Previous synthetic tests passed":
            summary["synthetic_tests_total"]
            == summary["synthetic_tests_passed"],

        "SC001 preserved":
            handover["asana_candidate_id"] == "SC001",

        "CH001 preserved":
            handover["correctness_candidate_id"]
            == "CH001",

        "Test dataset untouched":
            summary["test_records_analyzed"] == 0,

        "No test-based model selection":
            not summary["test_used_for_model_selection"],

        "Models not previously frozen":
            not summary["final_models_frozen"]
    }

    for name, condition in conditions.items():
        check(name, condition)

    protected = {}

    for registry in [

        handover["protected_artifact_sha256"],

        handover["source_code_sha256"],

        handover["threshold_artifact_sha256"],

        summary["source_code_sha256"],

        summary["output_artifact_sha256"]
    ]:

        merge_registry(
            protected,
            registry
        )

    register(protected, summary_path)
    register(protected, handover_path)

    check(
        "Historical artifact integrity verified",
        verify_registry(protected) == len(protected)
    )

    return summary, handover, protected


# ============================================================
# VERIFY MODEL AND POLICY COMPATIBILITY
# ============================================================

def load_candidate_engine(handover, protected):

    calibration = read_json(CALIBRATION)
    policy = read_json(POLICY)
    integration = read_json(INTEGRATION)

    check(
        "Calibration artifact hash verified",
        sha256_file(CALIBRATION)
        == handover[
            "calibration_parameters_sha256"
        ]
    )

    check(
        "Decision policy hash verified",
        sha256_file(POLICY)
        == handover["decision_policy_sha256"]
    )

    check(
        "Policy references selected calibration",
        policy["calibration_parameters_sha256"]
        == sha256_file(CALIBRATION)
    )

    for task in ["asana", "correctness"]:

        hash_key = f"{task}_model_sha256"
        path_key = f"{task}_model_path"

        expected = integration[hash_key]

        model_path = ROOT / integration[path_key]

        check(
            f"{task}: trained model hash verified",
            sha256_file(model_path) == expected
        )

        check(
            f"{task}: handover model matches",
            handover[hash_key] == expected
        )

        check(
            f"{task}: calibration model matches",
            calibration[hash_key] == expected
        )

        check(
            f"{task}: decision policy model matches",
            policy[hash_key] == expected
        )

        register(protected, model_path)

    check(
        "Selected threshold configuration preserved",
        policy["selected_configuration"]
        == handover[
            "selected_threshold_configuration"
        ]
    )

    check(
        "Pooled correctness model preserved",
        integration["conditioning_mode"] == "pooled"
    )

    check(
        "Supported asanas match",
        set(policy["supported_asanas"])
        == set(integration["supported_asanas"])
    )

    check(
        "Reference-only asanas match",
        set(policy["reference_only_asanas"])
        == {"Sarvangasana", "Viparita Karani"}
    )

    for path in [
        CALIBRATION,
        POLICY,
        INTEGRATION
    ]:

        register(protected, path)

    integrated_engine = (
        IntegratedYogaInferenceEngine.load(
            INTEGRATION
        )
    )

    engine = FinalYogaInferenceEngine(
        integrated_engine,
        calibration,
        policy,
        frozen=False
    )

    return engine, calibration, policy, integration


# ============================================================
# SYNTHETIC TEMPERATURE TESTS
# ============================================================

def run_synthetic_tests():

    p = np.asarray([

        [0.10, 0.90],

        [0.80, 0.20],

        [0.50, 0.50],

        [0.00, 1.00],

        [np.nan, np.nan]
    ])

    identity = apply_temperature(p, 1.0)
    softened = apply_temperature(p, 2.0)
    sharpened = apply_temperature(p, 0.5)

    tests = {

        "Temperature identity preserved":
            np.allclose(
                identity,
                p,
                equal_nan=True
            ),

        "Temperature softening works":
            softened[0, 1] < p[0, 1],

        "Temperature sharpening works":
            sharpened[0, 1] > p[0, 1],

        "Argmax preserved":
            np.array_equal(
                softened[:4].argmax(axis=1),
                p[:4].argmax(axis=1)
            ),

        "Missing probabilities preserved":
            np.isnan(softened[4]).all(),

        "Probability normalization preserved":
            np.allclose(
                softened[:4].sum(axis=1),
                1.0
            ),

        "Zero probabilities preserved":
            softened[3, 0] == 0.0
    }

    for name, condition in tests.items():
        check(name, condition)

    return pd.DataFrame([

        {
            "test_name": name,
            "status": "PASS"
        }

        for name in tests
    ])


# ============================================================
# VALIDATION DATA ONLY
# ============================================================

def load_validation_data(handover):

    loader = ModelReadyDatasetLoader(
        verify_integrity=True,
        require_registry=True
    )

    asana = loader.load(
        task="asana",
        split="validation"
    )

    correctness = loader.load(
        task="supervised_correctness",
        split="validation"
    )

    check(
        "975 asana validation records",
        len(asana["X"]) == 975
    )

    check(
        "955 correctness validation records",
        len(correctness["X"]) == 955
    )

    asana_cache = pd.read_csv(

        ROOT
        / handover["asana_threshold_cache_path"],

        dtype={"sha256": str}
    )

    correctness_cache = pd.read_csv(

        ROOT
        / handover["integrated_threshold_cache_path"],

        dtype={"sha256": str}
    )

    def align(dataset, cache):

        identities = (
            dataset["metadata"]["sha256"]
            .astype(str)
            .to_numpy()
        )

        check(
            "Validation cache identities unique",
            cache["sha256"].is_unique
        )

        aligned = (
            cache.set_index("sha256")
            .loc[identities]
            .reset_index()
        )

        check(
            "Validation cache identities aligned",
            np.array_equal(
                identities,
                aligned["sha256"].to_numpy()
            )
        )

        check(
            "Validation cache split verified",
            aligned["split"].eq("validation").all()
        )

        return aligned

    ac = align(asana, asana_cache)

    cc = align(
        correctness,
        correctness_cache
    )

    check(
        "Asana validation targets aligned",
        np.array_equal(
            asana["y"],
            ac["actual_asana_id"]
        )
    )

    check(
        "Correctness validation targets aligned",
        np.array_equal(
            correctness["y"],
            cc["actual_correctness_id"]
        )
    )

    return asana, correctness, ac, cc


# ============================================================
# DEPLOYMENT VALIDATION
# ============================================================

def evaluate_deployment(
    engine,
    asana,
    correctness,
    ac,
    cc,
    policy
):

    # Exactly two primary validation batches.
    ap = engine.predict_asana_batch(
        asana["X"]
    )

    cp = engine.predict_batch(
        correctness["X"]
    )

    check(
        "Historical asana predictions reproduced",
        np.array_equal(
            ap["raw_predicted_ids"],
            ac["predicted_asana_id"]
        )
    )

    check(
        "Historical integrated asana reproduced",
        np.array_equal(
            cp["raw_asana_ids"],
            cc["predicted_asana_id"]
        )
    )

    check(
        "Historical correctness predictions reproduced",
        np.array_equal(
            cp["raw_correctness_ids"],
            cc["predicted_correctness_id"]
        )
    )

    for name, raw, final in [

        (
            "asana",
            ap["raw_predicted_ids"],
            ap["predicted_ids"]
        ),

        (
            "integrated_asana",
            cp["raw_asana_ids"],
            cp["asana_ids"]
        ),

        (
            "correctness",
            cp["raw_correctness_ids"],
            cp["correctness_ids"]
        )
    ]:

        accepted = final != -1

        check(
            f"{name}: accepted classes preserved",
            np.array_equal(
                final[accepted],
                np.asarray(raw)[accepted]
            )
        )

        check(
            f"{name}: original abstentions preserved",
            np.all(
                final[np.asarray(raw) == -1] == -1
            )
        )

    accepted = cp["correctness_ids"] != -1

    check(
        "Correctness only for supported asanas",
        np.isin(
            cp["asana_ids"][accepted],
            engine.supported_ids
        ).all()
    )

    check(
        "Minimum feature availability enforced",
        np.all(
            cp["available_features"][accepted]
            >= engine.configuration[
                "minimum_available_features"
            ]
        )
    )

    am = classification_metrics(

        asana["y"],

        ap["predicted_ids"],

        classes=list(range(10))
    )

    cm = correctness_metrics(

        correctness["y"],

        cp["correctness_ids"]
    )

    actual_asana = (
        cc["actual_asana_id"]
        .to_numpy(dtype=int)
    )

    joint_correct = (

        (cp["asana_ids"] == actual_asana)

        & (
            cp["correctness_ids"]
            == correctness["y"]
        )
    )

    metrics = {

        **{
            f"asana_{k}": v
            for k, v in am.items()
        },

        **{
            f"correctness_{k}": v
            for k, v in cm.items()
        },

        "joint_accuracy":
            float(joint_correct.mean()),

        "joint_coverage":
            float(accepted.mean()),

        "joint_covered_accuracy":
            float(joint_correct.sum() / accepted.sum())
            if accepted.any() else 0.0
    }

    metrics.update(
        evaluate_constraints(
            metrics,
            policy["optimization_constraints"]
        )
    )

    return ap, cp, metrics


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--accept-provisional-policy",

        action="store_true",

        help=(
            "Explicitly acknowledge unmet "
            "validation optimization constraints."
        )
    )

    args = parser.parse_args()

    print("=" * 70)
    print("PHASE 12.4: FINAL MODEL FREEZING")
    print("=" * 70)

    REPORT.mkdir(
        parents=True,
        exist_ok=True
    )

    MODEL.mkdir(
        parents=True,
        exist_ok=True
    )

    # Prevent accidental replacement of frozen artifacts.
    if MANIFEST.exists():

        if not SUMMARY.exists():

            raise RuntimeError(
                "Frozen manifest exists but completion "
                "summary is missing. Inspect the interrupted "
                "execution before making any changes."
            )

        existing = read_json(SUMMARY)

        verify_registry(
            existing["output_artifact_sha256"]
        )

        verify_registry(
            existing["source_code_sha256"]
        )

        frozen = read_json(MANIFEST)

        verify_registry(
            frozen["frozen_artifact_sha256"]
        )

        print("[PASS] Existing frozen artifacts verified.")
        print("No repeated inference or freezing required.")
        print("READY FOR PHASE 12.5")

        return

    previous, handover, protected = (
        verify_prerequisites()
    )

    engine, calibration, policy, integration = (
        load_candidate_engine(
            handover,
            protected
        )
    )

    synthetic = run_synthetic_tests()

    asana, correctness, ac, cc = (
        load_validation_data(handover)
    )

    ap, cp, metrics = evaluate_deployment(

        engine,

        asana,

        correctness,

        ac,

        cc,

        policy
    )

    # --------------------------------------------------------
    # CROSS-FITTED VS DEPLOYMENT PERFORMANCE
    # --------------------------------------------------------

    cross_fitted = (
        previous["optimized_metrics"]
    )

    metric_names = [

        "asana_accuracy",

        "asana_coverage",

        "asana_covered_accuracy",

        "correctness_accuracy",

        "correctness_macro_f1",

        "correctness_coverage",

        "correctness_covered_accuracy",

        "correctness_false_acceptance_rate",

        "correctness_wrong_recall",

        "correctness_right_recall",

        "joint_accuracy",

        "joint_covered_accuracy"
    ]

    comparison = pd.DataFrame([

        {
            "metric": name,

            "cross_fitted":
                cross_fitted[name],

            "deployment":
                metrics[name],

            "percentage_point_change":
                100 * (
                    metrics[name]
                    - cross_fitted[name]
                )
        }

        for name in metric_names
    ])

    comparison_path = (
        REPORT
        / "deployment_calibration_comparison.csv"
    )

    save_csv(
        comparison_path,
        comparison
    )

    print("\nDEPLOYMENT VALIDATION PERFORMANCE")

    print(
        comparison.round(6)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # EXPLICIT REVIEW OF UNMET CONSTRAINTS
    # --------------------------------------------------------

    provisional = (

        not policy["constraints_satisfied"]

        or not metrics["constraints_satisfied"]
    )

    review = {

        "phase": "12.4",

        "cross_fitted_constraints_satisfied":
            policy["constraints_satisfied"],

        "deployment_constraints_satisfied":
            metrics["constraints_satisfied"],

        "deployment_metrics":
            metrics,

        "optimization_constraints":
            policy["optimization_constraints"],

        "provisional_policy":
            provisional,

        "explicit_acknowledgement":
            args.accept_provisional_policy,

        "test_records_analyzed": 0
    }

    review_path = (
        REPORT / "deployment_policy_review.json"
    )

    write_json(
        review_path,
        review
    )

    if provisional and not args.accept_provisional_policy:

        print("\n[REVIEW REQUIRED]")

        print(
            "One or more optimization constraints "
            "remain unsatisfied."
        )

        print(
            "Inspect deployment_policy_review.json "
            "before freezing."
        )

        print(
            "No final model manifest has been created."
        )

        return

    check(
        "Decision policy explicitly accepted",
        not provisional
        or args.accept_provisional_policy
    )

    # --------------------------------------------------------
    # VALIDATION PREDICTION REPORTS
    # --------------------------------------------------------

    asana_output = pd.DataFrame({

        "sha256":
            ac["sha256"],

        "actual_asana_id":
            asana["y"],

        "raw_asana_id":
            ap["raw_predicted_ids"],

        "cross_fitted_asana_id":
            ac["optimized_asana_id"],

        "final_asana_id":
            ap["predicted_ids"],

        "asana_confidence":
            ap["confidence"],

        "available_features":
            ap["available_features"],

        "abstained":
            ap["abstained"]
    })

    correctness_output = pd.DataFrame({

        "sha256":
            cc["sha256"],

        "actual_asana_id":
            cc["actual_asana_id"],

        "actual_correctness_id":
            correctness["y"],

        "raw_asana_id":
            cp["raw_asana_ids"],

        "raw_correctness_id":
            cp["raw_correctness_ids"],

        "cross_fitted_asana_id":
            cc["optimized_asana_id"],

        "cross_fitted_correctness_id":
            cc["optimized_correctness_id"],

        "final_asana_id":
            cp["asana_ids"],

        "final_correctness_id":
            cp["correctness_ids"],

        "asana_confidence":
            cp["asana_confidence"],

        "correctness_confidence":
            cp["correctness_confidence"],

        "right_probability":
            cp["correctness_probabilities"][:, 1],

        "wrong_probability":
            cp["correctness_probabilities"][:, 0],

        "available_features":
            cp["available_features"],

        "status":
            cp["statuses"]
    })

    # --------------------------------------------------------
    # FROZEN ARTIFACT REGISTRY
    # --------------------------------------------------------

    frozen_registry = dict(protected)

    for filename in [

        "src/final_yoga_inference_engine.py",

        "src/freeze_final_models.py",

        "src/asana_inference_engine.py",

        "src/correctness_inference_engine.py",

        "src/integrated_yoga_inference_engine.py",

        "src/decision_threshold_engine.py",

        "src/probability_calibration_engine.py",

        "src/model_ready_dataset.py",

        "src/model_preprocessing_pipeline.py",

        "src/frozen_feature_schema.py",

        "src/feature_extraction_adapter.py",

        "src/landmark_normalizer.py"
    ]:

        register(
            frozen_registry,
            ROOT / filename
        )

    check(
        "All protected artifacts remain unchanged",
        verify_registry(frozen_registry)
        == len(frozen_registry)
    )

    # --------------------------------------------------------
    # FINAL FROZEN MANIFEST
    # --------------------------------------------------------

    manifest = {

        "manifest_version": "1.0",

        "source_phase": "12.4",

        "artifact_status":
            "frozen_before_heldout_test",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "asana_candidate_id": "SC001",

        "correctness_candidate_id": "CH001",

        "asana_model_path":
            integration["asana_model_path"],

        "asana_model_sha256":
            integration["asana_model_sha256"],

        "correctness_model_path":
            integration["correctness_model_path"],

        "correctness_model_sha256":
            integration["correctness_model_sha256"],

        "integration_manifest_path":
            relative(INTEGRATION),

        "integration_manifest_sha256":
            sha256_file(INTEGRATION),

        "calibration_path":
            relative(CALIBRATION),

        "calibration_sha256":
            sha256_file(CALIBRATION),

        "decision_policy_path":
            relative(POLICY),

        "decision_policy_sha256":
            sha256_file(POLICY),

        "asana_temperature":
            engine.asana_temperature,

        "correctness_temperature":
            engine.correctness_temperature,

        "selected_configuration":
            engine.configuration,

        "supported_asanas":
            policy["supported_asanas"],

        "reference_only_asanas":
            policy["reference_only_asanas"],

        "raw_predictors": 250,

        "geometric_features": 125,

        "availability_masks": 125,

        "maximum_threads": 2,

        "provisional_policy":
            provisional,

        "provisional_policy_acknowledged":
            provisional
            and args.accept_provisional_policy,

        "deployment_validation_metrics":
            metrics,

        "frozen_artifact_sha256":
            frozen_registry,

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_calibration_fits": 0,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "final_models_frozen": True,

        "final_test_evaluation_completed": False,

        "clinical_safety_validated": False
    }

    # Verify the serialized manifest using a staging path.
    staging_manifest = (
        MODEL / "final_yoga_model_manifest.pending.json"
    )

    write_json(
        staging_manifest,
        manifest
    )

    reloaded = FinalYogaInferenceEngine.load(
        staging_manifest
    )

    information = reloaded.get_model_information()

    check(
        "Frozen engine successfully reloaded",
        information["final_models_frozen"]
    )

    check(
        "Reloaded thresholds reproduced",
        information["selected_configuration"]
        == engine.configuration
    )

    check(
        "Reloaded temperatures reproduced",
        information["asana_temperature"]
        == engine.asana_temperature
        and information["correctness_temperature"]
        == engine.correctness_temperature
    )

    # No repeated full validation inference.
    # Verify a single record after deserialization.
    sample_index = int(
        np.argmax(
            cp["available_features"]
        )
    )

    sample = reloaded.predict_one(
        correctness["X"][
            sample_index:sample_index + 1
        ]
    )

    check(
        "Reloaded sample asana reproduced",
        sample["asana_id"]
        == cp["asana_ids"][sample_index]
    )

    check(
        "Reloaded sample correctness reproduced",
        sample["correctness_id"]
        == cp["correctness_ids"][sample_index]
    )

    check(
        "Reloaded feature count reproduced",
        sample["available_features"]
        == cp["available_features"][sample_index]
    )

    # --------------------------------------------------------
    # OUTPUT REPORTS
    # --------------------------------------------------------

    output_registry = {}

    reports = {

        "final_asana_validation_predictions.csv":
            asana_output,

        "final_correctness_validation_predictions.csv":
            correctness_output,

        "deployment_calibration_comparison.csv":
            comparison,

        "final_deployment_validation_metrics.csv":
            pd.DataFrame([metrics]),

        "final_model_synthetic_tests.csv":
            synthetic,

        "final_model_integrity_checks.csv":
            pd.DataFrame(CHECKS)
    }

    for filename, frame in reports.items():

        path = REPORT / filename

        save_csv(path, frame)

        register(output_registry, path)

    sample_path = (
        REPORT / "final_prediction_example.json"
    )

    write_json(sample_path, sample)

    register(output_registry, sample_path)
    register(output_registry, review_path)

    # Commit the verified manifest.
    staging_manifest.replace(MANIFEST)

    register(output_registry, MANIFEST)

    source_registry = {}

    for filename in [

        "src/final_yoga_inference_engine.py",

        "src/freeze_final_models.py"
    ]:

        register(
            source_registry,
            ROOT / filename
        )

    # --------------------------------------------------------
    # PHASE 12.5 HANDOVER
    # --------------------------------------------------------

    next_handover = dict(handover)

    next_handover.update({

        "source_phase": "12.4",

        "destination_phase": "12.5",

        "destination_task":
            "heldout_test_evaluation",

        "final_manifest_path":
            relative(MANIFEST),

        "final_manifest_sha256":
            sha256_file(MANIFEST),

        "final_inference_engine_path":
            "src/final_yoga_inference_engine.py",

        "frozen_artifact_sha256":
            frozen_registry,

        "deployment_validation_metrics":
            metrics,

        "provisional_policy":
            provisional,

        "provisional_policy_acknowledged":
            provisional
            and args.accept_provisional_policy,

        "asana_test_records_reserved": 939,

        "correctness_test_records_reserved": 915,

        "test_model_selection_allowed": False,

        "test_threshold_optimization_allowed": False,

        "test_calibration_allowed": False,

        "test_retraining_allowed": False,

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_calibration_fits": 0,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "final_models_frozen": True,

        "final_test_evaluation_completed": False,

        "clinical_safety_validated": False,

        "source_code_sha256":
            source_registry,

        "freezing_artifact_sha256":
            dict(output_registry),

        "final_model_freezing_completed": True,

        "ready_for_phase_12_5": True
    })

    write_json(
        HANDOVER,
        next_handover
    )

    register(
        output_registry,
        HANDOVER
    )

    # --------------------------------------------------------
    # COMPLETION SUMMARY
    # --------------------------------------------------------

    summary = {

        "phase": "12.4",

        "phase_name":
            "Final Model Selection and Freezing",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "asana_candidate_id": "SC001",

        "correctness_candidate_id": "CH001",

        "classifier_family": "HGB",

        "pipeline_id": "P02",

        "asana_classes": 10,

        "correctness_classes": 2,

        "supported_correctness_asanas": 8,

        "reference_only_asanas": 2,

        "asana_validation_records": 975,

        "correctness_validation_records": 955,

        "asana_temperature":
            engine.asana_temperature,

        "correctness_temperature":
            engine.correctness_temperature,

        "selected_configuration":
            engine.configuration,

        "cross_fitted_constraints_satisfied":
            policy["constraints_satisfied"],

        "deployment_constraints_satisfied":
            metrics["constraints_satisfied"],

        "provisional_policy":
            provisional,

        "provisional_policy_acknowledged":
            provisional
            and args.accept_provisional_policy,

        "deployment_asana_accuracy":
            metrics["asana_accuracy"],

        "deployment_asana_coverage":
            metrics["asana_coverage"],

        "deployment_correctness_accuracy":
            metrics["correctness_accuracy"],

        "deployment_correctness_covered_accuracy":
            metrics["correctness_covered_accuracy"],

        "deployment_correctness_coverage":
            metrics["correctness_coverage"],

        "deployment_false_acceptance_rate":
            metrics[
                "correctness_false_acceptance_rate"
            ],

        "deployment_wrong_recall":
            metrics["correctness_wrong_recall"],

        "deployment_joint_accuracy":
            metrics["joint_accuracy"],

        "deployment_validation_metrics":
            metrics,

        "asana_batch_inference_ms":
            ap["inference_time_seconds"] * 1000,

        "integrated_batch_inference_ms":
            cp["inference_time_seconds"] * 1000,

        "integrated_batch_ms_per_record":
            cp["inference_ms_per_record"],

        "primary_validation_inference_batches": 2,

        "reload_smoke_test_records": 1,

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_calibration_fits": 0,

        "maximum_threads": 2,

        "synthetic_tests_total":
            len(synthetic),

        "synthetic_tests_passed":
            len(synthetic),

        "integrity_checks_total":
            len(CHECKS),

        "integrity_checks_passed":
            sum(
                row["status"] == "PASS"
                for row in CHECKS
            ),

        "frozen_artifacts_verified":
            len(frozen_registry),

        "protected_artifacts_unchanged": True,

        "final_manifest_path":
            relative(MANIFEST),

        "final_manifest_sha256":
            sha256_file(MANIFEST),

        "asana_test_records_reserved": 939,

        "correctness_test_records_reserved": 915,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "final_models_frozen": True,

        "final_test_evaluation_completed": False,

        "clinical_safety_validated": False,

        "csv_reports_generated":
            len(reports),

        "json_files_generated": 5,

        "source_code_sha256":
            source_registry,

        "output_artifact_sha256":
            output_registry,

        "wall_time_seconds":
            time.perf_counter() - START,

        "final_model_freezing_completed": True,

        "ready_for_phase_12_5": True
    }

    write_json(
        SUMMARY,
        summary
    )

    print("\nFINAL MODEL FREEZING SUMMARY")

    for key, value in summary.items():

        if not isinstance(value, (dict, list)):

            print(f"{key}: {value}")

    print("\nPHASE 12.4 COMPLETED SUCCESSFULLY")
    print("FINAL MODELS FROZEN")
    print("READY FOR PHASE 12.5")
    print("=" * 70)


if __name__ == "__main__":
    main()
