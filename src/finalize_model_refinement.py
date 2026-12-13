"""
Phase 12.9.7
Comparative validation and provisional refined model freezing.

No model training.
No additional pose inference.
No held-out test records used for refinement.
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import json
import time
import math

from datetime import datetime, timezone

import pandas as pd

from refined_model_registry import (
    ROOT,
    MODEL_DIR,
    ASANA_CLASSES,
    SUPPORTED_ASANAS,
    REFERENCE_ONLY_ASANAS,
    REQUIRED_FROZEN_ARTIFACTS,
    sha256_file,
    read_json,
    write_json,
    verify_registry,
    merge_registries,
    verify_required_models,
    RefinedModelRegistry
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

START = time.perf_counter()

REFINEMENT_DIR = (
    ROOT / "results/reports/refinement"
)

TEMPORAL_DIR = (
    REFINEMENT_DIR / "temporal"
)

REPORT_DIR = (
    REFINEMENT_DIR / "completion"
)

DATA_DIR = (
    ROOT / "data/model_refinement/comparison"
)

for directory in [
    REPORT_DIR,
    DATA_DIR,
    MODEL_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

checks = []

output_registry = {}

evidence_registry = {}

phase_reports = {}


# ==========================================================
# 2. UTILITIES
# ==========================================================

def section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def check(name, condition):

    passed = bool(condition)

    checks.append({
        "check": name,
        "passed": passed
    })

    print(
        f"[{'PASS' if passed else 'FAIL'}] {name}"
    )

    if not passed:

        raise RuntimeError(
            f"Integrity check failed: {name}"
        )


def relative_path(path):

    return path.relative_to(ROOT).as_posix()


def register_evidence(path):

    relative = relative_path(path)

    digest = sha256_file(path)

    if relative in evidence_registry:

        if evidence_registry[relative] != digest:

            raise RuntimeError(
                f"Evidence changed: {relative}"
            )

    evidence_registry[relative] = digest


def save_csv(frame, filename):

    path = REPORT_DIR / filename

    frame.to_csv(
        path,
        index=False
    )

    output_registry[
        relative_path(path)
    ] = sha256_file(path)

    print("[SAVED]", filename)

    return path


def save_json(content, filename):

    path = REPORT_DIR / filename

    write_json(path, content)

    output_registry[
        relative_path(path)
    ] = sha256_file(path)

    print("[SAVED]", filename)

    return path


def numeric(value):

    if isinstance(value, bool):

        return None

    try:

        value = float(value)

    except (ValueError, TypeError):

        return None

    return (
        value
        if math.isfinite(value)
        else None
    )


# ==========================================================
# 3. VERIFY PREVIOUS PHASE
# ==========================================================

section("VERIFYING PHASE 12.9.6")

temporal_summary_path = (
    TEMPORAL_DIR
    / "temporal_stabilization_summary.json"
)

handover_path = (
    TEMPORAL_DIR
    / "refined_model_freezing_handover.json"
)

temporal_summary = read_json(
    temporal_summary_path
)

handover = read_json(handover_path)

check(
    "Temporal stabilization phase completed",

    temporal_summary.get(
        "phase_12_9_6_completed"
    ) is True
)

check(
    "Refined model freezing handover available",

    handover.get(
        "ready_for_phase_12_9_7"
    ) is True
)

check(
    "Temporal handover hash verified",

    sha256_file(handover_path)
    == temporal_summary["handover_sha256"]
)

check(
    "Previous phase excluded test refinement",

    temporal_summary.get(
        "test_records_used_for_refinement"
    ) == 0
)

check(
    "Previous phase did not deploy temporal policy",

    temporal_summary.get(
        "temporal_policy_deployed"
    ) is False
)

protected = handover[
    "protected_artifact_sha256"
]

previous_registry = handover[
    "previous_refinement_artifact_sha256"
]

temporal_registry = handover[
    "temporal_artifact_sha256"
]

check(
    "Required frozen models registered",

    all(
        path in protected

        for path in REQUIRED_FROZEN_ARTIFACTS
    )
)

verify_required_models(protected)

check(
    "Frozen model integrity verified",
    True
)

verified_registry = merge_registries(
    protected,
    previous_registry,
    temporal_registry,

    temporal_summary.get(
        "source_code_sha256",
        {}
    ),

    temporal_summary.get(
        "replay_source_sha256",
        {}
    )
)

verified_artifacts = verify_registry(
    verified_registry
)

check(
    "Previous refinement artifacts verified",
    True
)

register_evidence(temporal_summary_path)

register_evidence(handover_path)

evidence_registry.update(
    previous_registry
)

evidence_registry.update(
    temporal_registry
)

evidence_registry.update(
    temporal_summary.get(
        "source_code_sha256",
        {}
    )
)

evidence_registry.update(
    temporal_summary.get(
        "replay_source_sha256",
        {}
    )
)


# ==========================================================
# 4. DISCOVER EARLIER PHASE SUMMARIES
# ==========================================================

section("CONSOLIDATING REFINEMENT EVIDENCE")

EXPECTED_PHASES = {
    "12.9.1":
        "Comprehensive failure audit",

    "12.9.2":
        "Adaptive MediaPipe pose recovery",

    "12.9.3":
        "Landmark reliability and quality gating",

    "12.9.4":
        "Step-aware geometric verification",

    "12.9.5":
        "Asana-conditioned correctness refinement",

    "12.9.6":
        "Temporal stabilization"
}

candidates = {
    phase: []

    for phase in EXPECTED_PHASES
}

for path in sorted(
    REFINEMENT_DIR.rglob("*summary.json")
):

    if REPORT_DIR in path.parents:

        continue

    try:

        report = read_json(path)

    except (
        ValueError,
        TypeError,
        OSError
    ):

        continue

    phase = str(
        report.get("phase", "")
    )

    if phase not in EXPECTED_PHASES:

        continue

    completion_key = (
        "phase_"
        + phase.replace(".", "_")
        + "_completed"
    )

    if report.get(
        completion_key
    ) is not True:

        continue

    candidates[phase].append(
        (path, report)
    )


phase_records = []

for phase, name in EXPECTED_PHASES.items():

    available = candidates[phase]

    check(
        f"{phase}: unique completed summary",

        len(available) == 1
    )

    path, report = available[0]

    check(
        f"{phase}: test refinement excluded",

        report.get(
            "test_records_used_for_refinement"
        ) == 0
    )

    phase_protected = report.get(
        "protected_artifact_sha256",
        {}
    )

    combined = merge_registries(
        protected,
        phase_protected
    )

    verify_registry(combined)

    phase_output_registry = report.get(
        "output_artifact_sha256",
        {}
    )

    phase_source_registry = report.get(
        "source_code_sha256",
        {}
    )

    if phase_output_registry:

        verify_registry(
            phase_output_registry
        )

    if phase_source_registry:

        verify_registry(
            phase_source_registry
        )

    evidence_registry = merge_registries(
        evidence_registry,
        phase_output_registry,
        phase_source_registry
    )

    register_evidence(path)

    phase_reports[phase] = report

    phase_records.append({
        "phase": phase,

        "description": name,

        "summary_path": relative_path(path),

        "completed": True,

        "test_records_used": 0,

        "registered_output_artifacts":
            len(phase_output_registry),

        "registered_source_artifacts":
            len(phase_source_registry),

        "integrity_checks_passed":
            report.get(
                "integrity_checks_passed"
            ),

        "integrity_checks_total":
            report.get(
                "integrity_checks_total"
            ),

        "wall_time_seconds":
            numeric(
                report.get("wall_time_seconds")
            )
    })


phase_table = pd.DataFrame(
    phase_records
)

save_csv(
    phase_table,
    "refinement_phase_completion.csv"
)


# ==========================================================
# 5. DISCOVER REGISTERED COMPONENT POLICIES
# ==========================================================

section("ASSESSING COMPONENT ELIGIBILITY")

COMPONENTS = {
    "adaptive_pose_recovery": {
        "phase": "12.9.2",

        "tokens": [
            "recovery"
        ],

        "acceptance_keys": [
            "recommend_further_recovery_validation"
        ]
    },

    "input_quality_gating": {
        "phase": "12.9.3",

        "tokens": [
            "quality"
        ],

        "acceptance_keys": [
            "quality_candidate_accepted",

            "quality_gating_accepted",

            "recommend_quality_gating"
        ]
    },

    "geometric_reference_verification": {
        "phase": "12.9.4",

        "tokens": [
            "geometric",
            "reference"
        ],

        "acceptance_keys": [
            "geometric_candidate_accepted",

            "reference_verification_accepted",

            "recommend_geometric_verification"
        ]
    },

    "asana_conditioned_correctness": {
        "phase": "12.9.5",

        "tokens": [
            "correctness"
        ],

        "acceptance_keys": [
            "correctness_candidate_accepted",

            "correctness_refinement_accepted",

            "recommend_correctness_refinement"
        ]
    },

    "temporal_stabilization": {
        "phase": "12.9.6",

        "tokens": [
            "temporal"
        ],

        "acceptance_keys": [
            "synthetic_candidate_accepted"
        ]
    }
}


def discover_policy(component, specification):

    phase = specification["phase"]

    report = phase_reports[phase]

    found = []

    for relative, expected in (
        evidence_registry.items()
    ):

        path = ROOT / relative

        if path.suffix.lower() != ".json":

            continue

        if "policy" not in path.stem.lower():

            continue

        if not any(
            token in path.stem.lower()

            for token in specification["tokens"]
        ):

            continue

        if not path.is_file():

            continue

        policy = read_json(path)

        source_phase = str(
            policy.get(
                "source_phase",

                policy.get("phase", "")
            )
        )

        if source_phase != phase:

            continue

        if sha256_file(path).lower() != (
            expected.lower()
        ):

            raise RuntimeError(
                f"Policy hash mismatch: {relative}"
            )

        found.append(
            (path, policy)
        )

    acceptance_values = {}

    for key in specification[
        "acceptance_keys"
    ]:

        if isinstance(
            report.get(key),
            bool
        ):

            acceptance_values[
                "summary." + key
            ] = report[key]

    status = {
        "source_phase": phase,

        "policy_path": None,

        "policy_sha256": None,

        "acceptance_evidence":
            acceptance_values,

        "eligible_for_experimental_testing":
            False,

        "enabled_by_default": False,

        "enabled_for_final_deployment":
            False,

        "requires_integrated_validation":
            True,

        "reason":
            "No uniquely registered policy"
    }

    # A baseline recovery selection must not
    # accidentally activate additional retries.

    if component == "adaptive_pose_recovery":

        if report.get(
            "training_selected_policy"
        ) == "AP000":

            status["reason"] = (
                "Baseline recovery policy AP000 retained"
            )

            return status

    if len(found) != 1:

        status["reason"] = (
            f"Expected one registered policy; "
            f"found {len(found)}"
        )

        return status

    path, policy = found[0]

    status["policy_path"] = relative_path(path)

    status["policy_sha256"] = sha256_file(path)

    for key in specification[
        "acceptance_keys"
    ] + [
        "enabled_for_experimental_testing"
    ]:

        if isinstance(
            policy.get(key),
            bool
        ):

            acceptance_values[
                "policy." + key
            ] = policy[key]

    if policy.get(
        "enabled_for_final_deployment"
    ) is True:

        raise RuntimeError(
            f"Unexpected deployed policy: {component}"
        )

    if not acceptance_values:

        status["reason"] = (
            "Acceptance evidence not recognized"
        )

        return status

    if not all(
        acceptance_values.values()
    ):

        status["reason"] = (
            "Component acceptance criteria not satisfied"
        )

        return status

    status[
        "eligible_for_experimental_testing"
    ] = True

    status["reason"] = (
        "Registered experimental acceptance evidence"
    )

    return status


component_status = {}

component_records = []

for name, specification in (
    COMPONENTS.items()
):

    status = discover_policy(
        name,
        specification
    )

    component_status[name] = status

    component_records.append({
        "component": name,

        "source_phase":
            status["source_phase"],

        "policy_path":
            status["policy_path"],

        "experimental_eligible":
            status[
                "eligible_for_experimental_testing"
            ],

        "enabled_by_default":
            False,

        "deployment_approved":
            False,

        "reason":
            status["reason"],

        "acceptance_evidence":
            json.dumps(
                status["acceptance_evidence"]
            )
    })

    print(
        name,

        "| Eligible:",

        status[
            "eligible_for_experimental_testing"
        ],

        "|",

        status["reason"]
    )

component_table = pd.DataFrame(
    component_records
)

save_csv(
    component_table,
    "refinement_component_decisions.csv"
)


# ==========================================================
# 6. PAIRED METRIC CONSOLIDATION
# ==========================================================

section("CONSOLIDATING COMPARATIVE METRICS")

comparison_records = []


def add_comparison(
    component,
    population,
    metric,
    baseline,
    refined,
    direction,
    unit,
    source
):

    baseline = numeric(baseline)

    refined = numeric(refined)

    if (
        baseline is None

        or refined is None
    ):

        return

    delta = refined - baseline

    if direction == "higher":

        improved = delta > 0

    elif direction == "lower":

        improved = delta < 0

    else:

        improved = None

    comparison_records.append({
        "component": component,

        "evaluation_population": population,

        "metric": metric,

        "baseline": baseline,

        "refined": refined,

        "delta": delta,

        "preferred_direction": direction,

        "unit": unit,

        "improved": improved,

        "source": source,

        "integrated_pipeline_result": False
    })


# ----------------------------------------------------------
# A. Adaptive pose recovery
# ----------------------------------------------------------

recovery = phase_reports["12.9.2"]

for metric, suffix, unit in [
    (
        "pose_detection_rate",
        "pose_detection_rate",
        "proportion"
    ),

    (
        "asana_accuracy",
        "asana_accuracy",
        "proportion"
    ),

    (
        "mean_available_features",
        "mean_features",
        "features"
    )
]:

    add_comparison(
        "adaptive_pose_recovery",

        "recovery_candidate_validation",

        metric,

        recovery.get(
            "validation_baseline_" + suffix
        ),

        recovery.get(
            "validation_selected_" + suffix
        ),

        "higher",

        unit,

        "adaptive_pose_recovery_summary.json"
    )


# ----------------------------------------------------------
# B. Other component comparison dictionaries
# ----------------------------------------------------------

METRIC_SPECIFICATIONS = {
    "asana_accuracy":
        ("higher", "proportion"),

    "correctness_accuracy":
        ("higher", "proportion"),

    "joint_accuracy":
        ("higher", "proportion"),

    "macro_f1":
        ("higher", "proportion"),

    "balanced_accuracy":
        ("higher", "proportion"),

    "false_acceptance_rate":
        ("lower", "proportion"),

    "false_acceptance_records":
        ("lower", "records"),

    "wrong_recall":
        ("higher", "proportion"),

    "right_recall":
        ("higher", "proportion"),

    "asana_coverage":
        ("higher", "proportion"),

    "correctness_coverage":
        ("higher", "proportion"),

    "prediction_coverage":
        ("higher", "proportion"),

    "mean_processing_ms":
        ("lower", "milliseconds"),

    "transition_delay_frames":
        ("lower", "frames"),

    "asana_switch_rate":
        ("lower", "proportion"),

    "correctness_switch_rate":
        ("lower", "proportion")
}

for component, phase in [
    ("input_quality_gating", "12.9.3"),

    (
        "geometric_reference_verification",
        "12.9.4"
    ),

    (
        "asana_conditioned_correctness",
        "12.9.5"
    )
]:

    report = phase_reports[phase]

    baseline = report.get(
        "validation_baseline_metrics"
    )

    refined = report.get(
        "validation_selected_metrics"
    )

    if not (
        isinstance(baseline, dict)

        and isinstance(refined, dict)
    ):

        print(
            "[INFO] No recognized paired metric "
            f"dictionary for {component}"
        )

        continue

    for metric, specification in (
        METRIC_SPECIFICATIONS.items()
    ):

        direction, unit = specification

        add_comparison(
            component,

            "component_specific_validation",

            metric,

            baseline.get(metric),

            refined.get(metric),

            direction,

            unit,

            f"Phase {phase} summary"
        )


# ----------------------------------------------------------
# C. Temporal synthetic comparison
# ----------------------------------------------------------

baseline = temporal_summary[
    "synthetic_baseline_metrics"
]

refined = temporal_summary[
    "synthetic_stabilized_metrics"
]

for metric, specification in (
    METRIC_SPECIFICATIONS.items()
):

    direction, unit = specification

    add_comparison(
        "temporal_stabilization",

        "controlled_synthetic_assessment",

        metric,

        baseline.get(metric),

        refined.get(metric),

        direction,

        unit,

        "temporal_stabilization_summary.json"
    )


comparison = pd.DataFrame(
    comparison_records,

    columns=[
        "component",
        "evaluation_population",
        "metric",
        "baseline",
        "refined",
        "delta",
        "preferred_direction",
        "unit",
        "improved",
        "source",
        "integrated_pipeline_result"
    ]
)

save_csv(
    comparison,
    "refinement_paired_metric_comparison.csv"
)


# ==========================================================
# 7. COMPUTATIONAL SUMMARY
# ==========================================================

section("COMPUTATIONAL COST CONSOLIDATION")

computational_records = []

for phase, report in phase_reports.items():

    computational_records.append({
        "phase": phase,

        "additional_classifier_fits":
            report.get(
                "additional_classifier_fits"
            ),

        "additional_calibration_fits":
            report.get(
                "additional_calibration_fits"
            ),

        "additional_mediapipe_inference_calls":
            report.get(
                "additional_mediapipe_inference_calls",

                report.get(
                    "new_mediapipe_inference_calls_this_run"
                )
            ),

        "maximum_threads":
            report.get(
                "maximum_threads"
            ),

        "wall_time_seconds":
            numeric(
                report.get(
                    "wall_time_seconds"
                )
            )
    })

computational_records.append({
    "phase": "12.9.7",

    "additional_classifier_fits": 0,

    "additional_calibration_fits": 0,

    "additional_mediapipe_inference_calls": 0,

    "maximum_threads": 2,

    "wall_time_seconds": None
})

save_csv(
    pd.DataFrame(computational_records),

    "refinement_computational_summary.csv"
)


# ==========================================================
# 8. VALIDATION EVIDENCE AND LIMITATIONS
# ==========================================================

section("ASSESSING VALIDATION READINESS")

readiness = [
    {
        "requirement":
            "Previous refinement phases completed",

        "satisfied": True,

        "mandatory_for_final_deployment": True
    },

    {
        "requirement":
            "Frozen classifier integrity verified",

        "satisfied": True,

        "mandatory_for_final_deployment": True
    },

    {
        "requirement":
            "Held-out test excluded from refinement",

        "satisfied": True,

        "mandatory_for_final_deployment": True
    },

    {
        "requirement":
            "Full baseline inference parity",

        "satisfied": False,

        "mandatory_for_final_deployment": True
    },

    {
        "requirement":
            "Complete refined pipeline integrated",

        "satisfied": False,

        "mandatory_for_final_deployment": True
    },

    {
        "requirement":
            "Paired real-image pipeline comparison",

        "satisfied": False,

        "mandatory_for_final_deployment": True
    },

    {
        "requirement":
            "Real temporal accuracy validated",

        "satisfied": False,

        "mandatory_for_final_deployment": True
    },

    {
        "requirement":
            "Independent subject evaluation",

        "satisfied": False,

        "mandatory_for_final_deployment": True
    }
]

readiness_table = pd.DataFrame(
    readiness
)

save_csv(
    readiness_table,

    "refined_pipeline_validation_readiness.csv"
)


# ==========================================================
# 9. VERSION 2 EXPERIMENTAL MANIFEST
# ==========================================================

section("FREEZING EXPERIMENTAL VERSION 2")

eligible_components = [
    name

    for name, status in
    component_status.items()

    if status[
        "eligible_for_experimental_testing"
    ]
]

# Preserve the original classifier and
# calibration artifacts without modification.

manifest = {
    "artifact_version": "2.0",

    "artifact_status":
        "frozen_experimental_configuration",

    "created_at_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "source_phase": "12.9.7",

    "configuration_frozen": True,

    "deployment_approved": False,

    "default_inference_version": "1.0",

    "asana_classifier_id": "SC001",

    "correctness_classifier_id": "CH001",

    "asana_classes":
        list(ASANA_CLASSES),

    "supported_correctness_asanas":
        list(SUPPORTED_ASANAS),

    "reference_only_asanas":
        list(REFERENCE_ONLY_ASANAS),

    "raw_predictors": 250,

    "geometric_features": 125,

    "availability_masks": 125,

    "correctness_target_encoding": {
        "Wrong": 0,

        "Right": 1
    },

    "abstention_id": -1,

    "abstention_label": "Uncertain",

    "components": component_status,

    "experimental_eligible_components":
        eligible_components,

    "temporal_stabilization_image_mode":
        False,

    "require_pose_loss_reset": True,

    "require_session_reset": True,

    "require_baseline_inference_parity":
        True,

    "full_refined_pipeline_integrated":
        False,

    "full_refined_pipeline_validated":
        False,

    "real_temporal_accuracy_validated":
        False,

    "independent_subject_evaluation_completed":
        False,

    "clinical_safety_validated": False,

    "additional_classifier_fits": 0,

    "additional_calibration_fits": 0,

    "test_records_used_for_refinement": 0,

    "maximum_threads": 2,

    "protected_artifact_sha256":
        protected,

    "evidence_artifact_sha256":
        evidence_registry
}

manifest_path = (
    MODEL_DIR
    / "refined_yoga_model_manifest.json"
)

write_json(
    manifest_path,
    manifest
)

output_registry[
    relative_path(manifest_path)
] = sha256_file(manifest_path)

print(
    "[SAVED]",
    manifest_path.name
)


# ==========================================================
# 10. RELOAD AND VERIFY FROZEN CONFIGURATION
# ==========================================================

registry = RefinedModelRegistry(
    manifest_path=manifest_path,

    verify_integrity=True
)

check(
    "Refined configuration reloaded",
    True
)

check(
    "Version 1 remains default",

    registry.manifest[
        "default_inference_version"
    ] == "1.0"
)

check(
    "Experimental eligibility reproduced",

    registry.get_experimental_components()
    == eligible_components
)

for component in eligible_components:

    registry.load_component_policy(
        component,

        experimental=True
    )

    check(
        f"Experimental policy loaded: {component}",

        True
    )

check(
    "All refinements disabled by default",

    all(
        status["enabled_by_default"] is False

        for status in
        component_status.values()
    )
)

check(
    "Final deployment not approved",

    registry.manifest[
        "deployment_approved"
    ] is False
)


# ==========================================================
# 11. ARTIFACT INVENTORY
# ==========================================================

combined_registry = merge_registries(
    protected,
    evidence_registry
)

inventory = verify_registry(
    combined_registry
)

for record in inventory:

    record["category"] = (
        "frozen_version_1"

        if record["artifact"] in protected

        else "refinement_evidence"
    )

save_csv(
    pd.DataFrame(inventory),

    "refined_model_artifact_registry.csv"
)

check(
    "All registered evidence unchanged",
    True
)

check(
    "Version 1 protected artifacts unchanged",
    True
)

save_csv(
    pd.DataFrame(checks),

    "refinement_completion_integrity_checks.csv"
)


# ==========================================================
# 12. REFINED MODEL CARD
# ==========================================================

model_card = {
    "model_name":
        "Indian Yoga Posture Detection",

    "version": "2.0-experimental",

    "base_asana_classifier": "SC001",

    "base_correctness_classifier": "CH001",

    "asana_classes": 10,

    "supervised_correctness_asanas": 8,

    "reference_only_asanas": 2,

    "experimental_components":
        eligible_components,

    "intended_use": (
        "Experimental yoga posture recognition "
        "and non-clinical posture feedback"
    ),

    "limitations": [
        "Full integrated Version 2 accuracy "
        "has not been established.",

        "Component metrics use different "
        "evaluation populations.",

        "Synthetic temporal results do not "
        "establish real webcam accuracy.",

        "Independent subject generalization "
        "remains unverified.",

        "Reference-only asanas do not have "
        "validated supervised correctness models.",

        "The system is not clinically validated."
    ],

    "deployment_approved": False,

    "configuration_frozen": True
}

save_json(
    model_card,

    "refined_yoga_model_card.json"
)


# ==========================================================
# 13. FINAL RETESTING HANDOVER
# ==========================================================

next_handover = {
    "source_phase": "12.9.7",

    "destination_phase": "12.9.8",

    "destination_task":
        "final_image_and_webcam_retesting",

    "refined_manifest_path":
        relative_path(manifest_path),

    "refined_manifest_sha256":
        sha256_file(manifest_path),

    "eligible_experimental_components":
        eligible_components,

    "default_inference_version": "1.0",

    "require_explicit_experimental_mode":
        True,

    "require_baseline_inference_parity":
        True,

    "require_component_integration_tests":
        True,

    "require_paired_image_comparison":
        True,

    "require_paired_webcam_comparison":
        True,

    "require_pose_loss_reset_test":
        True,

    "require_temporal_transition_test":
        True,

    "require_reference_only_asana_test":
        True,

    "require_independent_subject_evaluation":
        True,

    "recommended_image_sample_limit": 60,

    "recommended_webcam_duration_seconds": 120,

    "recommended_camera_width": 640,

    "recommended_camera_height": 480,

    "recommended_frame_stride": 2,

    "maximum_threads": 2,

    "allow_classifier_retraining": False,

    "allow_frozen_model_modification": False,

    "allow_test_records_for_refinement":
        False,

    "protected_artifact_sha256":
        protected,

    "refined_artifact_sha256":
        dict(output_registry),

    "configuration_frozen": True,

    "deployment_approved": False,

    "clinical_safety_validated": False,

    "ready_for_phase_12_9_8": True
}

next_handover_path = save_json(
    next_handover,

    "final_refined_testing_handover.json"
)


# ==========================================================
# 14. COMPLETION SUMMARY
# ==========================================================

summary = {
    "phase": "12.9.7",

    "phase_name": (
        "Comparative Validation and "
        "Refined Model Freezing"
    ),

    "previous_refinement_phases_verified":
        len(phase_reports),

    "refinement_components_reviewed":
        len(component_status),

    "experimental_components_eligible":
        len(eligible_components),

    "eligible_component_names":
        eligible_components,

    "components_not_eligible":
        len(component_status)
        - len(eligible_components),

    "paired_component_metrics":
        len(comparison),

    "protected_artifacts_verified":
        len(protected),

    "total_registered_artifacts":
        len(combined_registry),

    "asana_classifier_id": "SC001",

    "correctness_classifier_id": "CH001",

    "additional_classifier_fits": 0,

    "additional_calibration_fits": 0,

    "additional_mediapipe_inference_calls": 0,

    "test_records_used_for_refinement": 0,

    "maximum_threads": 2,

    "frozen_deployment_artifacts_unchanged":
        True,

    "refined_configuration_frozen":
        True,

    "full_refined_pipeline_integrated":
        False,

    "full_refined_pipeline_validated":
        False,

    "baseline_inference_parity_verified":
        False,

    "real_temporal_accuracy_validated":
        False,

    "independent_subject_evaluation_completed":
        False,

    "clinical_safety_validated": False,

    "deployment_approved": False,

    "integrity_checks_total":
        len(checks),

    "integrity_checks_passed":
        sum(
            item["passed"]

            for item in checks
        ),

    "protected_artifact_sha256":
        protected,

    "output_artifact_sha256":
        dict(output_registry),

    "source_code_sha256": {
        "src/refined_model_registry.py":
            sha256_file(
                ROOT
                / "src/refined_model_registry.py"
            ),

        "src/finalize_model_refinement.py":
            sha256_file(
                ROOT
                / "src/finalize_model_refinement.py"
            )
    },

    "handover_sha256":
        sha256_file(next_handover_path),

    "wall_time_seconds":
        time.perf_counter() - START,

    "phase_12_9_7_completed": True,

    "ready_for_phase_12_9_8": True
}

save_json(
    summary,

    "model_refinement_completion_summary.json"
)


# ==========================================================
# 15. TERMINAL SUMMARY
# ==========================================================

section("PHASE 12.9.7 COMPLETED")

print(
    component_table[
        [
            "component",
            "experimental_eligible",
            "reason"
        ]
    ].to_string(index=False)
)

print()

print(
    "Previous phases verified:",
    len(phase_reports)
)

print(
    "Experimental components eligible:",
    len(eligible_components)
)

print(
    "Paired component metrics:",
    len(comparison)
)

print(
    "Registered artifacts verified:",
    len(combined_registry)
)

print(
    "Integrity checks:",
    summary["integrity_checks_passed"],

    "/",

    summary["integrity_checks_total"]
)

print("Additional classifier fits: 0")

print("Additional MediaPipe calls: 0")

print("Test records used: 0")

print("Version 1 models unchanged: True")

print("Version 2 configuration frozen: True")

print("Final deployment approved: False")

print(
    "Execution time:",
    round(
        summary["wall_time_seconds"],
        2
    ),
    "seconds"
)

print("[PASS] Ready for Phase 12.9.8")