"""
Phase 12.9.3
Computationally lightweight quality gate evaluation.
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
import hashlib
import time

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from input_quality_gate import (
    generate_quality_configurations,
    run_quality_tests
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

RECOVERY_DIR = (
    ROOT / "results/reports/refinement/recovery"
)

QUALITY_DIR = (
    ROOT / "results/reports/refinement/quality"
)

MODEL_DIR = ROOT / "models/refined"

DATA_DIR = ROOT / "data/model_refinement/quality"

CACHE_DIR = (
    ROOT / "data/model_optimization/thresholds"
)

for directory in [
    QUALITY_DIR,
    MODEL_DIR,
    DATA_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

START_TIME = time.perf_counter()

MIN_RELATIVE_ASANA_COVERAGE = 0.80

MIN_RELATIVE_CORRECTNESS_COVERAGE = 0.75

MIN_RELATIVE_CORRECT_ASANA_RETENTION = 0.95

MIN_RELATIVE_CORRECTNESS_RETENTION = 0.90

checks = []


# ==========================================================
# 2. UTILITY FUNCTIONS
# ==========================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def read_json(path):

    if not path.is_file():

        raise FileNotFoundError(path)

    with open(
        path,
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


def write_json(path, content):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            content,
            file,
            indent=4,
            allow_nan=False
        )

    print("[SAVED]", path.name)


def save_csv(frame, filename):

    path = QUALITY_DIR / filename

    frame.to_csv(
        path,
        index=False
    )

    print("[SAVED]", filename)

    return path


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


def ratio(numerator, denominator):

    if denominator == 0:

        return 0.0

    return float(
        numerator / denominator
    )


def boolean_series(series):

    return (
        series.astype(str)
        .str.lower()
        .isin(["true", "1", "1.0"])
    )


def find_column(frame, names):

    for name in names:

        if name in frame.columns:

            return name

    raise RuntimeError(
        f"Required column missing: {names}"
    )


# ==========================================================
# 3. VERIFY PREVIOUS PHASE
# ==========================================================

print("=" * 70)

print("PHASE 12.9.3 - QUALITY GATING")

print("=" * 70)

previous = read_json(
    RECOVERY_DIR
    / "adaptive_pose_recovery_summary.json"
)

handover_path = (
    RECOVERY_DIR
    / "input_quality_gating_handover.json"
)

handover = read_json(
    handover_path
)

check(
    "Previous recovery phase completed",
    previous.get(
        "phase_12_9_2_completed"
    ) is True
)

check(
    "Quality gating handover available",
    handover.get(
        "ready_for_phase_12_9_3"
    ) is True
)

check(
    "Handover integrity verified",
    sha256_file(handover_path)
    == previous["handover_sha256"]
)

check(
    "Previous phase excluded test refinement",
    previous.get(
        "test_records_used_for_refinement"
    ) == 0
)

protected = handover[
    "protected_artifact_sha256"
]

check(
    "Frozen artifact registry available",
    len(protected) >= 4
)

for relative, expected in protected.items():

    check(
        f"Frozen artifact verified: {relative}",
        sha256_file(ROOT / relative)
        == expected
    )

unit_tests = run_quality_tests()

check(
    "Quality engine synthetic tests passed",
    unit_tests == 10
)


# ==========================================================
# 4. VERIFY DEVELOPMENT SPLIT ASSIGNMENT
# ==========================================================

master = pd.read_csv(
    ROOT
    / "data/splits/master_split_assignment.csv",
    usecols=[
        "sha256",
        "similarity_group_id",
        "split"
    ]
)

check(
    "Master identifiers unique",
    not master["sha256"].duplicated().any()
)

check(
    "Master groups isolated across splits",
    master.groupby(
        "similarity_group_id"
    )["split"].nunique().max() == 1
)

development = master[
    master["split"].isin(
        ["train", "validation"]
    )
].copy()

validation_hashes = set(
    development.loc[
        development["split"].eq("validation"),
        "sha256"
    ]
)


# ==========================================================
# 5. LOAD CACHED RECOVERY PREDICTIONS
# ==========================================================

recovery_path = (
    RECOVERY_DIR
    / "conditional_recovery_policy_records.csv"
)

relative = recovery_path.relative_to(
    ROOT
).as_posix()

registry = handover[
    "recovery_artifact_sha256"
]

check(
    "Recovery predictions registered",
    relative in registry
)

check(
    "Recovery prediction integrity verified",
    sha256_file(recovery_path)
    == registry[relative]
)

recovery = pd.read_csv(
    recovery_path,
    keep_default_na=False
)

recommended = handover.get(
    "recommend_further_recovery_validation",
    False
)

selected_recovery_policy = (
    handover["training_selected_policy"]
    if recommended
    else "AP000"
)

recovery = recovery[
    recovery["policy_id"].eq(
        selected_recovery_policy
    )
].copy()

check(
    "Recovery policy records available",
    not recovery.empty
)

check(
    "Recovery image identifiers unique",
    not recovery["sha256"].duplicated().any()
)

check(
    "Recovery sample contains development only",
    recovery["split"].isin(
        ["train", "validation"]
    ).all()
)

alignment = recovery.merge(
    development,
    on=[
        "sha256",
        "similarity_group_id",
        "split"
    ],
    how="inner",
    validate="one_to_one"
)

check(
    "Recovery records match master assignment",
    len(alignment) == len(recovery)
)

check(
    "Recovery sample is group-aware",
    not recovery[
        "similarity_group_id"
    ].duplicated().any()
)

recovery["pose_detected"] = boolean_series(
    recovery["pose_detected"]
)

recovery["available_features"] = pd.to_numeric(
    recovery["available_features"],
    errors="raise"
)

recovery["reliable_image_landmarks"] = pd.to_numeric(
    recovery["reliable_image_landmarks"],
    errors="raise"
)

recovery["optimized_asana_confidence"] = pd.to_numeric(
    recovery["optimized_asana_confidence"],
    errors="raise"
)

check(
    "Recovery feature counts valid",
    recovery["available_features"]
    .between(0, 125).all()
)

check(
    "Recovery landmark counts valid",
    recovery["reliable_image_landmarks"]
    .between(0, 33).all()
)

check(
    "Recovery confidence values valid",
    recovery["optimized_asana_confidence"]
    .between(0, 1).all()
)

train = recovery[
    recovery["split"].eq("train")
].copy()

validation = recovery[
    recovery["split"].eq("validation")
].copy()

check(
    "Both development samples available",
    len(train) > 0
    and len(validation) > 0
)

print("Recovery policy:", selected_recovery_policy)

print("Training records:", len(train))

print("Validation records:", len(validation))


# ==========================================================
# 6. VECTORIZED QUALITY GATING
# ==========================================================

def apply_configuration(
    frame,
    config,
    use_landmarks=True
):

    output = frame.copy()

    pose_pass = output[
        "pose_detected"
    ].astype(bool)

    feature_pass = (
        output["available_features"]
        >= config.minimum_available_features
    )

    confidence_pass = (
        output["optimized_asana_confidence"]
        >= config.minimum_asana_confidence
    )

    if use_landmarks:

        landmark_pass = (
            output["reliable_image_landmarks"]
            >= config.minimum_reliable_landmarks
        )

    else:

        landmark_pass = pd.Series(
            True,
            index=output.index
        )

    accepted = (
        pose_pass
        & feature_pass
        & confidence_pass
        & landmark_pass
    )

    output["quality_passed"] = accepted

    output["quality_rejection_reason"] = np.select(
        [
            ~pose_pass,
            ~feature_pass,
            ~landmark_pass,
            ~confidence_pass
        ],
        [
            "no_pose_detected",
            "insufficient_geometric_features",
            "insufficient_reliable_landmarks",
            "low_asana_confidence"
        ],
        default="accepted"
    )

    output["gated_asana"] = np.where(
        accepted,
        output["optimized_asana"],
        "Uncertain"
    )

    output["gated_correctness"] = np.where(
        accepted,
        output["optimized_correctness"],
        "Unavailable"
    )

    output["configuration_id"] = (
        config.configuration_id
    )

    return output


# ==========================================================
# 7. PERFORMANCE METRICS
# ==========================================================

def evaluate(frame):

    asana_covered = ~frame[
        "gated_asana"
    ].isin([
        "Uncertain",
        "Unavailable",
        ""
    ])

    asana_correct = (
        asana_covered
        & frame["gated_asana"].eq(
            frame["actual_asana"]
        )
    )

    labeled = frame[
        "actual_correctness"
    ].isin(["Right", "Wrong"])

    correctness_covered = (
        labeled
        & frame["gated_correctness"].isin(
            ["Right", "Wrong"]
        )
    )

    correctness_correct = (
        correctness_covered
        & frame["gated_correctness"].eq(
            frame["actual_correctness"]
        )
    )

    wrong = frame[
        "actual_correctness"
    ].eq("Wrong")

    false_acceptance = (
        wrong
        & frame["gated_correctness"].eq(
            "Right"
        )
    )

    joint_correct = (
        asana_correct
        & correctness_correct
    )

    return {
        "records": int(len(frame)),

        "quality_passed_records": int(
            frame["quality_passed"].sum()
        ),

        "asana_covered": int(
            asana_covered.sum()
        ),

        "asana_correct": int(
            asana_correct.sum()
        ),

        "asana_coverage": ratio(
            asana_covered.sum(),
            len(frame)
        ),

        "asana_accuracy": ratio(
            asana_correct.sum(),
            len(frame)
        ),

        "asana_covered_accuracy": ratio(
            asana_correct.sum(),
            asana_covered.sum()
        ),

        "correctness_labeled": int(
            labeled.sum()
        ),

        "correctness_covered": int(
            correctness_covered.sum()
        ),

        "correctness_correct": int(
            correctness_correct.sum()
        ),

        "correctness_coverage": ratio(
            correctness_covered.sum(),
            labeled.sum()
        ),

        "correctness_accuracy": ratio(
            correctness_correct.sum(),
            labeled.sum()
        ),

        "correctness_covered_accuracy": ratio(
            correctness_correct.sum(),
            correctness_covered.sum()
        ),

        "actual_wrong": int(
            wrong.sum()
        ),

        "false_acceptances": int(
            false_acceptance.sum()
        ),

        "false_acceptance_rate": ratio(
            false_acceptance.sum(),
            wrong.sum()
        ),

        "joint_correct": int(
            joint_correct.sum()
        ),

        "joint_accuracy": ratio(
            joint_correct.sum(),
            labeled.sum()
        )
    }


# ==========================================================
# 8. BASELINE PERFORMANCE
# ==========================================================

def baseline_frame(frame):

    output = frame.copy()

    output["quality_passed"] = True

    output["gated_asana"] = output[
        "optimized_asana"
    ]

    output["gated_correctness"] = output[
        "optimized_correctness"
    ]

    return output


train_baseline = evaluate(
    baseline_frame(train)
)

validation_baseline = evaluate(
    baseline_frame(validation)
)


# ==========================================================
# 9. CONSERVATIVE SELECTION CONSTRAINTS
# ==========================================================

def constraints_satisfied(
    metrics,
    baseline
):

    return bool(

        metrics["asana_covered"]
        >= MIN_RELATIVE_ASANA_COVERAGE
        * baseline["asana_covered"]

        and metrics["correctness_covered"]
        >= MIN_RELATIVE_CORRECTNESS_COVERAGE
        * baseline["correctness_covered"]

        and metrics["asana_correct"]
        >= MIN_RELATIVE_CORRECT_ASANA_RETENTION
        * baseline["asana_correct"]

        and metrics["correctness_correct"]
        >= MIN_RELATIVE_CORRECTNESS_RETENTION
        * baseline["correctness_correct"]

        and metrics["false_acceptances"]
        <= baseline["false_acceptances"]
    )


# ==========================================================
# 10. TRAINING-ONLY GRID EVALUATION
# ==========================================================

configurations = (
    generate_quality_configurations()
)

check(
    "Exactly 36 quality configurations",
    len(configurations) == 36
)

grid_records = []

for config in configurations:

    gated = apply_configuration(
        train,
        config
    )

    metrics = evaluate(gated)

    record = config.to_dict()

    record.update(metrics)

    record["constraints_satisfied"] = (
        constraints_satisfied(
            metrics,
            train_baseline
        )
    )

    grid_records.append(record)

grid = pd.DataFrame(
    grid_records
)

save_csv(
    grid,
    "training_quality_configuration_grid.csv"
)

eligible = grid[
    grid["constraints_satisfied"]
].copy()

# Favor lower false acceptance while retaining
# useful predictions and coverage.

eligible = eligible.sort_values(
    [
        "false_acceptances",
        "joint_correct",
        "asana_correct",
        "asana_covered",
        "correctness_covered",
        "minimum_available_features",
        "minimum_reliable_landmarks",
        "minimum_asana_confidence",
        "configuration_id"
    ],
    ascending=[
        True,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
        True
    ]
)

if eligible.empty:

    selected = configurations[0]

    selection_status = (
        "fallback_minimum_configuration"
    )

else:

    selected_id = eligible.iloc[0][
        "configuration_id"
    ]

    selected = next(
        config
        for config in configurations
        if config.configuration_id == selected_id
    )

    selection_status = (
        "training_selected"
    )

print(
    "Selected configuration:",
    selected.to_dict()
)


# ==========================================================
# 11. RECOVERY VALIDATION EVALUATION
# ==========================================================

validation_gated = apply_configuration(
    validation,
    selected
)

validation_metrics = evaluate(
    validation_gated
)

validation_passed = constraints_satisfied(
    validation_metrics,
    validation_baseline
)

save_csv(
    validation_gated,
    "quality_gated_recovery_validation.csv"
)

comparison = pd.DataFrame([
    {
        "policy": "baseline",
        **validation_baseline
    },
    {
        "policy": "quality_gated",
        **validation_metrics
    }
])

save_csv(
    comparison,
    "recovery_validation_quality_comparison.csv"
)


# ==========================================================
# 12. LARGER VALIDATION CACHE
# ==========================================================


def resolve_cached_asana(frame):

    print("[INFO] Available asana-related columns:")

    print([
        column for column in frame.columns
        if "asana" in column.lower()
    ])

    classes = [
        "Anantasana",
        "Ardhakati Chakrasana",
        "Bhujangasana",
        "Kati Chakrasana",
        "Marjariasana",
        "Parvatasana",
        "Sarvangasana",
        "Tadasana",
        "Vajrasana",
        "Viparita Karani"
    ]

    mapping = {
        str(index): name
        for index, name in enumerate(classes)
    }

    mapping.update({
        str(float(index)): name
        for index, name in enumerate(classes)
    })

    mapping.update({
        "-1": "Uncertain",
        "-1.0": "Uncertain"
    })

    mapping.update({
        name.lower(): name
        for name in classes
    })

    mapping.update({
        "uncertain": "Uncertain",
        "unavailable": "Uncertain"
    })

    candidates = [
        "optimized_asana",
        "optimized_asana_name",
        "final_asana",
        "final_asana_name",
        "gated_asana",
        "selected_asana",
        "optimized_asana_id",
        "final_asana_id",
        "gated_asana_id"
    ]

    column = next(
        (
            name for name in candidates
            if name in frame.columns
        ),
        None
    )

    if column is not None:

        labels = (
            frame[column]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(mapping)
        )

        if labels.isna().any():
            raise RuntimeError(
                f"Unrecognized labels in {column}: "
                f"{frame.loc[labels.isna(), column].unique()}"
            )

        print("[PASS] Asana prediction column:", column)

        return labels

    # The frozen TH0009 policy preserves the original
    # argmax and uses a minimum feature count of one.
    # Reconstruct only after verifying that policy.

    policy = read_json(
        ROOT / "models/optimized/optimized_decision_policy.json"
    )

    config = policy["selected_configuration"]

    if not (
        config["minimum_available_features"] == 1
        and config["asana_confidence_threshold"] == 0.0
        and policy.get("preserve_original_argmax") is True
    ):
        raise RuntimeError(
            "Cannot safely reconstruct optimized asana labels."
        )

    column = next(
        (
            name for name in [
                "predicted_asana",
                "predicted_asana_name",
                "predicted_asana_id",
                "base_asana",
                "base_asana_id"
            ]
            if name in frame.columns
        ),
        None
    )

    if column is None:
        raise RuntimeError(
            "No compatible asana prediction column found."
        )

    labels = (
        frame[column]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    labels = labels.mask(
        frame["available_features"].eq(0),
        "Uncertain"
    )

    if labels.isna().any():
        raise RuntimeError(
            f"Unrecognized prediction labels in {column}."
        )

    print(
        "[PASS] Optimized asana reconstructed from:",
        column
    )

    return labels


def load_validation_cache(task):

    filename = (
        "asana_threshold_validation_cache.csv"
        if task == "asana"
        else "integrated_threshold_validation_cache.csv"
    )

    path = CACHE_DIR / filename

    frame = pd.read_csv(
        path,
        low_memory=False
    )

    check(
        f"{task}: unique validation hashes",
        not frame["sha256"].duplicated().any()
    )

    check(
        f"{task}: validation records only",
        set(frame["sha256"]).issubset(
            validation_hashes
        )
    )

    confidence_column = find_column(
        frame,
        [
            "selected_asana_confidence",
            "optimized_asana_confidence",
            "asana_confidence"
        ]
    )

    output = pd.DataFrame({
        "sha256": frame["sha256"],
        "actual_asana": frame["actual_asana"],
        "optimized_asana": resolve_cached_asana(frame),
        "available_features": frame["available_features"],
        "optimized_asana_confidence": frame[
            confidence_column
        ],
        "pose_detected": True
    })

    if task == "correctness":

        if "actual_correctness" in frame.columns:

            actual = frame[
                "actual_correctness"
            ]

        else:

            actual = frame[
                "actual_correctness_id"
            ]

        output["actual_correctness"] = (
            actual.astype(str)
            .str.lower()
            .map({
                "right": "Right",
                "wrong": "Wrong",
                "1": "Right",
                "0": "Wrong",
                "1.0": "Right",
                "0.0": "Wrong"
            })
        )

        check(
            "Correctness cache labels valid",
            output[
                "actual_correctness"
            ].notna().all()
        )

        output["optimized_correctness"] = (
            frame["optimized_correctness"]
        )

    else:

        output["actual_correctness"] = ""

        output["optimized_correctness"] = (
            "Unavailable"
        )

    check(
        f"{task}: valid feature counts",
        output["available_features"]
        .between(0, 125).all()
    )

    confidence = pd.to_numeric(
        output["optimized_asana_confidence"],
        errors="coerce"
    )

    abstained = (
        output["optimized_asana"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["uncertain", "unavailable", "", "nan"])
    )

    invalid = (
        ~np.isfinite(confidence)
        | (confidence < 0)
        | (confidence > 1)
    )

    print(f"[INFO] {task}: invalid confidence records:",
          int(invalid.sum()))

    if invalid.any():
        print(
            output.loc[
                invalid,
                [
                    "sha256",
                    "optimized_asana",
                    "optimized_asana_confidence",
                    "available_features"
                ]
            ].head(10).to_string(index=False)
        )

    missing_abstained = (
        output["optimized_asana_confidence"].isna()
        & abstained
    )

    confidence.loc[missing_abstained] = 0.0

    tolerance = 1e-8

    near_valid = (
        np.isfinite(confidence)
        & confidence.between(
            -tolerance,
            1.0 + tolerance
        )
    )

    confidence.loc[near_valid] = (
        confidence.loc[near_valid].clip(0, 1)
    )

    output["optimized_asana_confidence"] = confidence

    check(
        f"{task}: valid confidence values",
        np.isfinite(confidence).all()
        and confidence.between(0, 1).all()
    )

    return output


cache_reports = []

cache_validation_passed = True

for task in ["asana", "correctness"]:

    frame = load_validation_cache(task)

    baseline_metrics = evaluate(
        baseline_frame(frame)
    )

    gated = apply_configuration(
        frame,
        selected,
        use_landmarks=False
    )

    gated_metrics = evaluate(
        gated
    )

    passed = constraints_satisfied(
        gated_metrics,
        baseline_metrics
    )

    cache_validation_passed = (
        cache_validation_passed and passed
    )

    for policy, metrics in [
        ("baseline", baseline_metrics),
        ("partial_quality_gate", gated_metrics)
    ]:

        cache_reports.append({
            "task": task,
            "policy": policy,
            "landmark_gate_evaluated": False,
            **metrics
        })

    gated.to_csv(
        DATA_DIR
        / f"{task}_partial_quality_validation.csv",
        index=False
    )

cache_comparison = pd.DataFrame(
    cache_reports
)

save_csv(
    cache_comparison,
    "large_validation_quality_comparison.csv"
)


# ==========================================================
# 13. PER-ASANA QUALITY ANALYSIS
# ==========================================================

asana_records = []

for asana, group in validation_gated.groupby(
    "actual_asana"
):

    for policy, frame in [
        ("baseline", baseline_frame(group)),
        ("quality_gated", group)
    ]:

        asana_records.append({
            "asana": asana,
            "policy": policy,
            **evaluate(frame)
        })

per_asana = pd.DataFrame(
    asana_records
)

save_csv(
    per_asana,
    "per_asana_quality_performance.csv"
)

rejection_report = (
    validation_gated.groupby(
        [
            "actual_asana",
            "quality_rejection_reason"
        ]
    )
    .size()
    .reset_index(name="records")
)

save_csv(
    rejection_report,
    "quality_rejection_reasons.csv"
)


# ==========================================================
# 14. PROVISIONAL POLICY DECISION
# ==========================================================

false_acceptance_reduction = (
    validation_baseline["false_acceptances"]
    - validation_metrics["false_acceptances"]
)

covered_accuracy_gain = (
    validation_metrics["asana_covered_accuracy"]
    - validation_baseline["asana_covered_accuracy"]
)

benefit_observed = bool(
    false_acceptance_reduction > 0
    or covered_accuracy_gain > 0
)

sufficient_label_support = bool(
    train_baseline["actual_wrong"] > 0
    and validation_baseline["actual_wrong"] > 0
    and validation_baseline["correctness_labeled"] > 0
)

recommend_further_validation = bool(
    selection_status == "training_selected"
    and validation_passed
    and cache_validation_passed
    and benefit_observed
    and sufficient_label_support
)

policy = {
    "artifact_version": "2.0-provisional",
    "source_phase": "12.9.3",
    "configuration": selected.to_dict(),
    "selection_status": selection_status,
    "selection_split": "train",
    "evaluation_split": "validation",
    "recovery_policy": selected_recovery_policy,
    "validation_constraints_satisfied": bool(
        validation_passed
    ),
    "partial_cache_constraints_satisfied": bool(
        cache_validation_passed
    ),
    "recommend_further_validation": (
        recommend_further_validation
    ),
    "torso_gate_validated": False,
    "body_coverage_gate_validated": False,
    "normal_quality_control_validated": False,
    "baseline_inference_parity_verified": False,
    "deployment_approved": False,
    "frozen_version_1_policy_modified": False,
    "clinical_safety_validated": False
}

policy_path = (
    MODEL_DIR
    / "provisional_input_quality_policy.json"
)

write_json(
    policy_path,
    policy
)


# ==========================================================
# 15. FINAL ARTIFACT INTEGRITY
# ==========================================================

for relative, expected in protected.items():

    check(
        f"Frozen artifact unchanged: {relative}",
        sha256_file(ROOT / relative)
        == expected
    )

integrity = pd.DataFrame(checks)

save_csv(
    integrity,
    "quality_gating_integrity_checks.csv"
)

output_registry = {}

for directory in [
    QUALITY_DIR,
    DATA_DIR
]:

    for path in sorted(
        directory.glob("*.csv")
    ):

        output_registry[
            path.relative_to(ROOT).as_posix()
        ] = sha256_file(path)

output_registry[
    policy_path.relative_to(ROOT).as_posix()
] = sha256_file(policy_path)


# ==========================================================
# 16. PHASE 12.9.4 HANDOVER
# ==========================================================

next_handover = {
    "source_phase": "12.9.3",
    "destination_phase": "12.9.4",
    "destination_task": (
        "step_aware_geometric_reference_verification"
    ),
    "quality_policy_path": (
        policy_path.relative_to(ROOT).as_posix()
    ),
    "quality_configuration": selected.to_dict(),
    "quality_policy_deployed": False,
    "recommend_further_quality_validation": (
        recommend_further_validation
    ),
    "reference_construction_split": "train",
    "reference_evaluation_split": "validation",
    "reference_labels": ["Right"],
    "require_step_label_verification": True,
    "allow_assuming_last_step_is_final_pose": False,
    "require_similarity_group_support": True,
    "require_feature_availability_masks": True,
    "allow_test_records": False,
    "allow_classifier_retraining": False,
    "maximum_threads": 2,
    "protected_artifact_sha256": protected,
    "quality_artifact_sha256": output_registry,
    "clinical_safety_validated": False,
    "ready_for_phase_12_9_4": True
}

next_handover_path = (
    QUALITY_DIR
    / "step_reference_verification_handover.json"
)

write_json(
    next_handover_path,
    next_handover
)


# ==========================================================
# 17. FINAL SUMMARY
# ==========================================================

summary = {
    "phase": "12.9.3",

    "phase_name": (
        "Landmark Reliability and Input Quality Gating"
    ),

    "created_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "recovery_policy": selected_recovery_policy,

    "quality_configurations_evaluated": int(
        len(grid)
    ),

    "eligible_configurations": int(
        len(eligible)
    ),

    "selected_configuration": selected.to_dict(),

    "selection_status": selection_status,

    "training_recovery_records": int(
        len(train)
    ),

    "validation_recovery_records": int(
        len(validation)
    ),

    "validation_baseline_metrics": (
        validation_baseline
    ),

    "validation_gated_metrics": (
        validation_metrics
    ),

    "false_acceptance_count_reduction": int(
        false_acceptance_reduction
    ),

    "asana_covered_accuracy_gain": float(
        covered_accuracy_gain
    ),

    "validation_constraints_satisfied": bool(
        validation_passed
    ),

    "partial_cache_constraints_satisfied": bool(
        cache_validation_passed
    ),

    "sufficient_label_support": (
        sufficient_label_support
    ),

    "benefit_observed": benefit_observed,

    "recommend_further_quality_validation": (
        recommend_further_validation
    ),

    "selection_constraints": {
        "minimum_relative_asana_coverage":
            MIN_RELATIVE_ASANA_COVERAGE,

        "minimum_relative_correctness_coverage":
            MIN_RELATIVE_CORRECTNESS_COVERAGE,

        "minimum_relative_correct_asana_retention":
            MIN_RELATIVE_CORRECT_ASANA_RETENTION,

        "minimum_relative_correctness_retention":
            MIN_RELATIVE_CORRECTNESS_RETENTION
    },

    "synthetic_tests_passed": unit_tests,

    "additional_classifier_fits": 0,

    "additional_preprocessing_fits": 0,

    "additional_calibration_fits": 0,

    "additional_mediapipe_inference_calls": 0,

    "additional_classifier_inference_calls": 0,

    "test_records_used_for_refinement": 0,

    "maximum_threads": 2,

    "frozen_deployment_artifacts_unchanged": True,

    "torso_gate_validated": False,

    "body_coverage_gate_validated": False,

    "baseline_inference_parity_verified": False,

    "normal_quality_control_validated": False,

    "quality_policy_deployed": False,

    "independent_subject_evaluation_completed": False,

    "clinical_safety_validated": False,

    "integrity_checks_total": int(
        len(integrity)
    ),

    "integrity_checks_passed": int(
        integrity["passed"].sum()
    ),

    "protected_artifact_sha256": protected,

    "output_artifact_sha256": output_registry,

    "handover_sha256": sha256_file(
        next_handover_path
    ),

    "source_code_sha256": {
        "src/input_quality_gate.py":
            sha256_file(
                ROOT / "src/input_quality_gate.py"
            ),

        "src/evaluate_input_quality.py":
            sha256_file(Path(__file__))
    },

    "wall_time_seconds": float(
        time.perf_counter() - START_TIME
    ),

    "phase_12_9_3_completed": True,

    "ready_for_phase_12_9_4": True
}

write_json(
    QUALITY_DIR
    / "input_quality_gating_summary.json",
    summary
)


# ==========================================================
# 18. TERMINAL SUMMARY
# ==========================================================

print()

print("=" * 70)

print("PHASE 12.9.3 COMPLETED")

print("=" * 70)

print(
    "Selected configuration:",
    selected.configuration_id
)

print(
    "Minimum available features:",
    selected.minimum_available_features
)

print(
    "Minimum reliable landmarks:",
    selected.minimum_reliable_landmarks
)

print(
    "Minimum asana confidence:",
    selected.minimum_asana_confidence
)

print(
    "Baseline covered accuracy:",
    f"{validation_baseline['asana_covered_accuracy']:.2%}"
)

print(
    "Gated covered accuracy:",
    f"{validation_metrics['asana_covered_accuracy']:.2%}"
)

print(
    "Baseline coverage:",
    f"{validation_baseline['asana_coverage']:.2%}"
)

print(
    "Gated coverage:",
    f"{validation_metrics['asana_coverage']:.2%}"
)

print(
    "False acceptance reduction:",
    false_acceptance_reduction
)

print(
    "Recommend further validation:",
    recommend_further_validation
)

print("Additional MediaPipe calls: 0")

print("Additional classifier fits: 0")

print("Test records used: 0")

print("Quality policy deployed: False")

print(
    "Execution time:",
    round(
        summary["wall_time_seconds"],
        2
    ),
    "seconds"
)

print("[PASS] Ready for Phase 12.9.4")