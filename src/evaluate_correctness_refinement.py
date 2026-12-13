"""
Phase 12.9.5
Asana-conditioned correctness refinement evaluation.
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

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit

from frozen_feature_schema import FrozenFeatureSchema

from step_reference_engine import (
    compile_profiles,
    nearest_step_reference
)

from asana_conditioned_refinement import (
    SUPPORTED_ASANAS,
    REFERENCE_ONLY_ASANAS,
    apply_refinement,
    calculate_metrics,
    select_asana_threshold,
    run_refinement_tests
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

REFERENCE_DIR = (
    ROOT / "results/reports/refinement/references"
)

REPORT_DIR = (
    ROOT / "results/reports/refinement/correctness"
)

DATA_DIR = (
    ROOT / "data/model_refinement/correctness"
)

MODEL_DIR = ROOT / "models/refined"

for directory in [
    REPORT_DIR,
    DATA_DIR,
    MODEL_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

START = time.perf_counter()

RANDOM_STATE = 42

checks = []


# ==========================================================
# 2. UTILITIES
# ==========================================================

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


def save_csv(frame, path):

    frame.to_csv(
        path,
        index=False
    )

    print("[SAVED]", path.name)

    return path


def section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def find_column(frame, candidates, required=True):

    column = next(
        (
            name for name in candidates
            if name in frame.columns
        ),
        None
    )

    if column is None and required:

        raise RuntimeError(
            f"Missing compatible column: {candidates}\n"
            f"Available columns: {frame.columns.tolist()}"
        )

    return column


def normalize_hashes(series):

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
    )


# ==========================================================
# 3. VERIFY PREVIOUS PHASE
# ==========================================================

section("VERIFYING PHASE 12.9.4")

previous = read_json(
    REFERENCE_DIR
    / "step_reference_verification_summary.json"
)

handover_path = (
    REFERENCE_DIR
    / "correctness_refinement_handover.json"
)

handover = read_json(handover_path)

check(
    "Previous reference phase completed",
    previous.get(
        "phase_12_9_4_completed"
    ) is True
)

check(
    "Correctness refinement handover available",
    handover.get(
        "ready_for_phase_12_9_5"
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
        sha256_file(ROOT / relative).lower()
        == expected.lower()
    )

for relative, expected in handover[
    "reference_artifact_sha256"
].items():

    check(
        f"Reference artifact verified: {relative}",
        sha256_file(ROOT / relative).lower()
        == expected.lower()
    )

synthetic_tests = run_refinement_tests()

check(
    "Synthetic refinement tests passed",
    synthetic_tests == 7
)


# ==========================================================
# 4. LOAD FROZEN POLICY
# ==========================================================

section("LOADING FROZEN DECISION POLICY")

policy = read_json(
    ROOT
    / "models/optimized/optimized_decision_policy.json"
)

configuration = policy[
    "selected_configuration"
]

check(
    "Original argmax preservation verified",
    policy.get(
        "preserve_original_argmax"
    ) is True
)

ASANA_CLASSES = [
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

registered_classes = policy.get(
    "asana_class_names",
    ASANA_CLASSES
)

check(
    "Asana class encoding compatible",
    list(registered_classes) == ASANA_CLASSES
)

print(
    "Frozen configuration:",
    configuration
)


# ==========================================================
# 5. LOAD VALIDATION CACHE
# ==========================================================

section("LOADING EXISTING VALIDATION PREDICTIONS")

cache_path = (
    ROOT
    / "data/model_optimization/thresholds"
    / "integrated_threshold_validation_cache.csv"
)

cache = pd.read_csv(
    cache_path,
    low_memory=False
)

print(
    "Available cache columns:",
    cache.columns.tolist()
)

cache["sha256"] = normalize_hashes(
    cache["sha256"]
)

check(
    "Cache identifiers unique",
    not cache["sha256"].duplicated().any()
)

master = pd.read_csv(
    ROOT
    / "data/splits/master_split_assignment.csv",
    usecols=[
        "sha256",
        "similarity_group_id",
        "split"
    ]
)

master["sha256"] = normalize_hashes(
    master["sha256"]
)

check(
    "Master identifiers unique",
    not master["sha256"].duplicated().any()
)

check(
    "Master groups isolated",
    master.groupby(
        "similarity_group_id"
    )["split"].nunique().max() == 1
)

validation_master = master[
    master["split"].eq("validation")
]

check(
    "Cache contains validation records only",
    set(cache["sha256"]).issubset(
        set(validation_master["sha256"])
    )
)


# ==========================================================
# 6. LABEL NORMALIZATION
# ==========================================================

def decode_asana(series):

    mapping = {
        name.lower(): name
        for name in ASANA_CLASSES
    }

    for index, name in enumerate(
        ASANA_CLASSES
    ):

        mapping[str(index)] = name

        mapping[str(float(index))] = name

    mapping.update({
        "-1": "Uncertain",
        "-1.0": "Uncertain",
        "uncertain": "Uncertain",
        "unavailable": "Uncertain"
    })

    result = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    if result.isna().any():

        raise RuntimeError(
            "Unknown asana labels: "
            + str(
                series[result.isna()]
                .unique()
            )
        )

    return result


def decode_correctness(series):

    mapping = {
        "right": "Right",
        "wrong": "Wrong",
        "1": "Right",
        "1.0": "Right",
        "0": "Wrong",
        "0.0": "Wrong",
        "-1": "Uncertain",
        "-1.0": "Uncertain",
        "uncertain": "Uncertain",
        "unavailable": "Uncertain"
    }

    result = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    if result.isna().any():

        raise RuntimeError(
            "Unknown correctness labels: "
            + str(
                series[result.isna()]
                .unique()
            )
        )

    return result


actual_asana_column = find_column(
    cache,
    [
        "actual_asana",
        "actual_asana_name",
        "asana_name",
        "actual_asana_id"
    ]
)

actual_correctness_column = find_column(
    cache,
    [
        "actual_correctness",
        "actual_correctness_id",
        "correctness_label"
    ]
)

available = pd.to_numeric(
    cache["available_features"],
    errors="raise"
)

check(
    "Feature counts valid",
    (
        available.between(0, 125)
        & available.mod(1).eq(0)
    ).all()
)


# ==========================================================
# 7. RESOLVE OPTIMIZED ASANA PREDICTIONS
# ==========================================================

optimized_asana_column = find_column(
    cache,
    [
        "optimized_asana",
        "optimized_asana_name",
        "final_asana",
        "gated_asana",
        "optimized_asana_id",
        "final_asana_id"
    ],
    required=False
)

if optimized_asana_column is not None:

    predicted_asana = decode_asana(
        cache[optimized_asana_column]
    )

else:

    check(
        "Frozen policy permits label reconstruction",
        configuration[
            "minimum_available_features"
        ] == 1

        and configuration[
            "asana_confidence_threshold"
        ] == 0.0
    )

    base_column = find_column(
        cache,
        [
            "predicted_asana",
            "predicted_asana_name",
            "predicted_asana_id",
            "base_asana",
            "base_asana_id"
        ]
    )

    predicted_asana = decode_asana(
        cache[base_column].where(
            available.gt(0),
            "Uncertain"
        )
    )

    print(
        "[INFO] Reconstructed asana from:",
        base_column
    )


# ==========================================================
# 8. RESOLVE OPTIMIZED CORRECTNESS
# ==========================================================

correctness_column = find_column(
    cache,
    [
        "optimized_correctness",
        "final_correctness",
        "gated_correctness",
        "optimized_correctness_id",
        "final_correctness_id"
    ],
    required=False
)

if correctness_column is not None:

    base_correctness = decode_correctness(
        cache[correctness_column]
    )

else:

    right_column = find_column(
        cache,
        ["selected_right_probability"]
    )

    wrong_column = find_column(
        cache,
        ["selected_wrong_probability"]
    )

    right_probability = pd.to_numeric(
        cache[right_column],
        errors="raise"
    )

    wrong_probability = pd.to_numeric(
        cache[wrong_column],
        errors="raise"
    )

    eligible = (
        predicted_asana.isin(
            SUPPORTED_ASANAS
        )
        & available.ge(
            configuration[
                "minimum_available_features"
            ]
        )
    )

    check(
        "Eligible probabilities valid",
        (
            right_probability[eligible]
            .between(0, 1).all()

            and wrong_probability[eligible]
            .between(0, 1).all()

            and np.allclose(
                right_probability[eligible]
                + wrong_probability[eligible],
                1.0,
                atol=1e-6
            )
        )
    )

    base_correctness = pd.Series(
        "Uncertain",
        index=cache.index
    )

    right = (
        eligible
        & right_probability.gt(
            wrong_probability
        )
        & right_probability.ge(
            configuration[
                "right_probability_threshold"
            ]
        )
    )

    wrong = (
        eligible
        & wrong_probability.ge(
            right_probability
        )
        & wrong_probability.ge(
            configuration[
                "wrong_probability_threshold"
            ]
        )
    )

    base_correctness.loc[right] = "Right"

    base_correctness.loc[wrong] = "Wrong"

    print(
        "[INFO] Correctness reconstructed "
        "from calibrated probabilities."
    )

base = pd.DataFrame({
    "sha256": cache["sha256"],

    "actual_asana": decode_asana(
        cache[actual_asana_column]
    ),

    "actual_correctness": decode_correctness(
        cache[actual_correctness_column]
    ),

    "predicted_asana": predicted_asana,

    "base_correctness": base_correctness,

    "available_features": available.astype(int)
})

check(
    "Actual correctness labels valid",
    base["actual_correctness"].isin(
        ["Right", "Wrong"]
    ).all()
)

check(
    "Unsupported predicted asanas abstained",
    base.loc[
        ~base["predicted_asana"].isin(
            SUPPORTED_ASANAS
        ),
        "base_correctness"
    ].eq("Uncertain").all()
)

base = base.merge(
    validation_master,
    on="sha256",
    how="inner",
    validate="one_to_one"
)

check(
    "All cache records retained",
    len(base) == len(cache)
)


# ==========================================================
# 9. LOAD EXISTING REFERENCE PROFILES
# ==========================================================

section("LOADING GEOMETRIC REFERENCES")

schema = FrozenFeatureSchema(
    verify_implementations=True
)

feature_names = list(
    schema.feature_names
)

mask_names = list(
    schema.mask_names
)

profile_path = (
    ROOT
    / handover["reference_profile_path"]
)

profiles = pd.read_csv(
    profile_path,
    dtype={"step": str}
)

compiled = compile_profiles(
    profiles,
    feature_names
)

check(
    "Reference profiles available",
    len(compiled) > 0
)

feature_path = (
    ROOT
    / "data/features/complete"
    / "complete_geometric_features.csv"
)

allowed = set(base["sha256"])

feature_frames = []

for chunk in pd.read_csv(
    feature_path,
    usecols=(
        ["sha256"]
        + feature_names
        + mask_names
    ),
    chunksize=1000,
    low_memory=False
):

    chunk["sha256"] = normalize_hashes(
        chunk["sha256"]
    )

    chunk = chunk[
        chunk["sha256"].isin(allowed)
    ]

    if not chunk.empty:
        feature_frames.append(chunk)

check(
    "Cached features available",
    len(feature_frames) > 0
)

features = pd.concat(
    feature_frames,
    ignore_index=True
)

check(
    "Feature identifiers unique",
    not features["sha256"].duplicated().any()
)

dataset = base.merge(
    features,
    on="sha256",
    how="left",
    validate="one_to_one",
    indicator=True
)

check(
    "All prediction records preserved",
    len(dataset) == len(base)
)


# ==========================================================
# 10. PREDICTED-ASANA REFERENCE SCORING
# ==========================================================

section("SCORING PREDICTED-ASANA REFERENCES")

values = dataset[
    feature_names
].to_numpy(dtype=float)

masks = dataset[
    mask_names
].to_numpy(dtype=float)

feature_present = dataset[
    "_merge"
].eq("both").to_numpy()

check(
    "Available feature masks valid",
    np.isin(
        masks[feature_present],
        [0, 1]
    ).all()
)

check(
    "Cached feature counts agree",
    np.array_equal(
        masks[feature_present].sum(axis=1),
        dataset.loc[
            feature_present,
            "available_features"
        ].to_numpy()
    )
)

records = []

metadata = dataset[
    [
        "sha256",
        "similarity_group_id",
        "actual_asana",
        "actual_correctness",
        "predicted_asana",
        "base_correctness",
        "available_features"
    ]
].to_dict(orient="records")

for index, row in enumerate(metadata):

    result = None

    if (
        feature_present[index]

        and row["predicted_asana"]
        in SUPPORTED_ASANAS
    ):

        result = nearest_step_reference(
            values[index],
            masks[index],
            row["predicted_asana"],
            compiled
        )

    records.append({
        **row,

        "score_available": (
            result is not None
        ),

        "median_deviation": (
            result["median_deviation"]
            if result is not None
            else np.nan
        ),

        "comparable_features": (
            result["comparable_features"]
            if result is not None
            else 0
        ),

        "matched_step": (
            result["step"]
            if result is not None
            else ""
        ),

        "reference_id": (
            result["reference_id"]
            if result is not None
            else ""
        )
    })

scores = pd.DataFrame(records)

check(
    "All validation predictions scored or retained",
    len(scores) == len(base)
)

check(
    "Available deviation scores finite",
    np.isfinite(
        scores.loc[
            scores["score_available"],
            "median_deviation"
        ]
    ).all()
)

score_path = save_csv(
    scores,
    DATA_DIR
    / "predicted_asana_reference_scores.csv"
)


# ==========================================================
# 11. GROUP-AWARE DEVELOPMENT PARTITION
# ==========================================================

section("CREATING GROUP-AWARE REFINEMENT PARTITION")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.40,
    random_state=RANDOM_STATE
)

selection_indices, assessment_indices = next(
    splitter.split(
        scores,
        groups=scores["similarity_group_id"]
    )
)

selection = scores.iloc[
    selection_indices
].copy()

assessment = scores.iloc[
    assessment_indices
].copy()

check(
    "Selection and assessment groups disjoint",
    set(
        selection["similarity_group_id"]
    ).isdisjoint(
        assessment["similarity_group_id"]
    )
)

check(
    "Both partitions contain Right and Wrong",
    selection["actual_correctness"].nunique() == 2
    and assessment["actual_correctness"].nunique() == 2
)

selection["refinement_partition"] = "selection"

assessment["refinement_partition"] = "assessment"

partition_path = save_csv(
    pd.concat(
        [selection, assessment],
        ignore_index=True
    )[
        [
            "sha256",
            "similarity_group_id",
            "refinement_partition"
        ]
    ],
    DATA_DIR
    / "correctness_refinement_partition.csv"
)

print(
    "Selection records:",
    len(selection)
)

print(
    "Assessment records:",
    len(assessment)
)


# ==========================================================
# 12. ASANA-CONDITIONED THRESHOLD SELECTION
# ==========================================================

section("SELECTING GEOMETRIC THRESHOLDS")

thresholds = {}

grid_records = []

for asana in SUPPORTED_ASANAS:

    threshold, evaluated = (
        select_asana_threshold(
            selection,
            asana
        )
    )

    thresholds[asana] = threshold

    grid_records.extend(evaluated)

    print(
        asana,
        "=>",
        threshold
        if threshold is not None
        else "Baseline retained"
    )

grid = pd.DataFrame(
    grid_records,
    columns=[
        "asana",
        "configuration_id",
        "threshold",
        "baseline_policy",
        "feasible",
        "records",
        "groups",
        "accuracy",
        "macro_f1",
        "coverage",
        "covered_accuracy",
        "false_acceptance_rate",
        "false_rejection_rate",
        "right_recall",
        "wrong_recall",
        "false_acceptance_records",
        "false_rejection_records",
        "abstained_records"
    ]
)

grid_path = save_csv(
    grid,
    REPORT_DIR
    / "asana_conditioned_threshold_grid.csv"
)

threshold_table = pd.DataFrame([
    {
        "asana": asana,
        "selected_threshold": threshold,
        "geometric_refinement_enabled": (
            threshold is not None
        )
    }
    for asana, threshold in thresholds.items()
])

threshold_path = save_csv(
    threshold_table,
    REPORT_DIR
    / "selected_asana_thresholds.csv"
)


# ==========================================================
# 13. COMPARATIVE ASSESSMENT
# ==========================================================

section("EVALUATING REFINED CORRECTNESS")

evaluated = apply_refinement(
    assessment,
    thresholds
)

baseline_metrics = calculate_metrics(
    evaluated,
    "base_correctness"
)

refined_metrics = calculate_metrics(
    evaluated,
    "refined_correctness"
)

comparison = pd.DataFrame([
    {
        "method": "baseline",
        **baseline_metrics
    },
    {
        "method": "refined",
        **refined_metrics
    }
])

comparison_path = save_csv(
    comparison,
    REPORT_DIR
    / "correctness_refinement_comparison.csv"
)

print(
    comparison.to_string(index=False)
)

assessment_path = save_csv(
    evaluated,
    DATA_DIR
    / "refined_correctness_assessment.csv"
)


# ==========================================================
# 14. PER-ASANA COMPARISON
# ==========================================================

per_asana_records = []

for asana, frame in evaluated.groupby(
    "actual_asana"
):

    for method, column in [
        ("baseline", "base_correctness"),
        ("refined", "refined_correctness")
    ]:

        per_asana_records.append({
            "asana": asana,
            "method": method,
            **calculate_metrics(
                frame,
                column
            )
        })

per_asana = pd.DataFrame(
    per_asana_records
)

per_asana_path = save_csv(
    per_asana,
    REPORT_DIR
    / "per_asana_correctness_refinement.csv"
)


# ==========================================================
# 15. JOINT ASANA-CORRECTNESS PERFORMANCE
# ==========================================================

joint_records = []

group_sizes = evaluated.groupby(
    "similarity_group_id"
)["sha256"].transform("size")

weights = 1.0 / group_sizes.to_numpy()

asana_correct = evaluated[
    "actual_asana"
].eq(
    evaluated["predicted_asana"]
)

for method, column in [
    ("baseline", "base_correctness"),
    ("refined", "refined_correctness")
]:

    correctness_correct = evaluated[
        "actual_correctness"
    ].eq(
        evaluated[column]
    )

    joint_correct = (
        asana_correct
        & correctness_correct
    )

    joint_records.append({
        "method": method,

        "asana_accuracy": float(
            np.average(
                asana_correct,
                weights=weights
            )
        ),

        "joint_accuracy": float(
            np.average(
                joint_correct,
                weights=weights
            )
        )
    })

joint = pd.DataFrame(
    joint_records
)

joint_path = save_csv(
    joint,
    REPORT_DIR
    / "joint_refinement_performance.csv"
)


# ==========================================================
# 16. REJECTION ANALYSIS
# ==========================================================

rejected = evaluated[
    evaluated["geometric_rejection"]
].copy()

prevented_false_acceptances = int(
    rejected["actual_correctness"]
    .eq("Wrong").sum()
)

additional_right_abstentions = int(
    rejected["actual_correctness"]
    .eq("Right").sum()
)

rejection_path = save_csv(
    rejected,
    REPORT_DIR
    / "geometric_rejection_records.csv"
)

coverage = (
    evaluated.groupby(
        "predicted_asana"
    )
    .agg(
        records=("sha256", "size"),
        scoreable_records=(
            "score_available",
            "sum"
        ),
        geometric_rejections=(
            "geometric_rejection",
            "sum"
        )
    )
    .reset_index()
)

coverage["reference_score_coverage"] = (
    coverage["scoreable_records"]
    / coverage["records"]
)

coverage_path = save_csv(
    coverage,
    REPORT_DIR
    / "predicted_asana_reference_coverage.csv"
)


# ==========================================================
# 17. PROVISIONAL ACCEPTANCE CRITERIA
# ==========================================================

far_improvement = (
    baseline_metrics["false_acceptance_rate"]
    - refined_metrics["false_acceptance_rate"]
)

coverage_loss = (
    baseline_metrics["coverage"]
    - refined_metrics["coverage"]
)

right_recall_loss = (
    baseline_metrics["right_recall"]
    - refined_metrics["right_recall"]
)

f1_loss = (
    baseline_metrics["macro_f1"]
    - refined_metrics["macro_f1"]
)

criteria = {
    "false_acceptance_improved": bool(
        far_improvement > 0
    ),

    "coverage_loss_within_5_percentage_points": bool(
        coverage_loss <= 0.05
    ),

    "right_recall_loss_within_5_percentage_points": bool(
        right_recall_loss <= 0.05
    ),

    "macro_f1_loss_within_2_percentage_points": bool(
        f1_loss <= 0.02
    )
}

candidate_accepted = all(
    criteria.values()
)

recommended_thresholds = (
    thresholds
    if candidate_accepted
    else {
        asana: None
        for asana in SUPPORTED_ASANAS
    }
)

criteria_path = save_csv(
    pd.DataFrame([
        {
            "criterion": name,
            "passed": passed
        }
        for name, passed in criteria.items()
    ]),
    REPORT_DIR
    / "refinement_acceptance_criteria.csv"
)


# ==========================================================
# 18. VERIFY INTEGRITY
# ==========================================================

section("VERIFYING FINAL INTEGRITY")

check(
    "Refinement never changes Right to Wrong",
    not (
        evaluated["base_correctness"].eq("Right")
        & evaluated["refined_correctness"].eq("Wrong")
    ).any()
)

check(
    "Refinement never creates new Right decisions",
    not (
        ~evaluated["base_correctness"].eq("Right")
        & evaluated["refined_correctness"].eq("Right")
    ).any()
)

check(
    "Unsupported asanas remain uncertain",
    evaluated.loc[
        ~evaluated["predicted_asana"].isin(
            SUPPORTED_ASANAS
        ),
        "refined_correctness"
    ].eq("Uncertain").all()
)

for relative, expected in protected.items():

    check(
        f"Frozen artifact unchanged: {relative}",
        sha256_file(ROOT / relative).lower()
        == expected.lower()
    )

for relative, expected in handover[
    "reference_artifact_sha256"
].items():

    check(
        f"Reference artifact unchanged: {relative}",
        sha256_file(ROOT / relative).lower()
        == expected.lower()
    )

integrity = pd.DataFrame(checks)

integrity_path = save_csv(
    integrity,
    REPORT_DIR
    / "correctness_refinement_integrity.csv"
)


# ==========================================================
# 19. SAVE PROVISIONAL REFINEMENT POLICY
# ==========================================================

refinement_policy = {
    "artifact_version": "2.0-provisional",

    "source_phase": "12.9.5",

    "asana_candidate_id": "SC001",

    "correctness_candidate_id": "CH001",

    "reference_method": "nearest_step_reference",

    "reference_asana_source": "predicted_asana",

    "experimental_thresholds": thresholds,

    "recommended_thresholds": recommended_thresholds,

    "candidate_accepted": candidate_accepted,

    "acceptance_criteria": criteria,

    "supported_asanas": SUPPORTED_ASANAS,

    "reference_only_asanas": REFERENCE_ONLY_ASANAS,

    "missing_reference_action": "retain_baseline",

    "geometric_disagreement_action": "Uncertain",

    "unsupported_asana_action": "Uncertain",

    "reference_profile_path": (
        profile_path.relative_to(ROOT).as_posix()
    ),

    "reference_profile_sha256": sha256_file(
        profile_path
    ),

    "frozen_decision_policy_sha256": sha256_file(
        ROOT
        / "models/optimized/optimized_decision_policy.json"
    ),

    "deployment_approved": False,

    "clinical_safety_validated": False
}

refinement_policy_path = (
    MODEL_DIR
    / "provisional_correctness_refinement_policy.json"
)

write_json(
    refinement_policy_path,
    refinement_policy
)


# ==========================================================
# 20. ARTIFACT REGISTRY
# ==========================================================

output_paths = [
    score_path,
    partition_path,
    grid_path,
    threshold_path,
    comparison_path,
    assessment_path,
    per_asana_path,
    joint_path,
    rejection_path,
    coverage_path,
    criteria_path,
    integrity_path,
    refinement_policy_path
]

registry = {
    path.relative_to(ROOT).as_posix():
        sha256_file(path)

    for path in output_paths
}


# ==========================================================
# 21. PHASE 12.9.6 HANDOVER
# ==========================================================

next_handover = {
    "source_phase": "12.9.5",

    "destination_phase": "12.9.6",

    "destination_task": (
        "lightweight_temporal_prediction_stabilization"
    ),

    "correctness_refinement_policy_path": (
        refinement_policy_path
        .relative_to(ROOT)
        .as_posix()
    ),

    "correctness_refinement_policy_sha256": (
        sha256_file(refinement_policy_path)
    ),

    "geometric_refinement_candidate_accepted": (
        candidate_accepted
    ),

    "recommended_thresholds": (
        recommended_thresholds
    ),

    "recommended_temporal_window_sizes": [
        3,
        5,
        7
    ],

    "maximum_threads": 2,

    "allow_test_records": False,

    "allow_classifier_retraining": False,

    "allow_frozen_model_modification": False,

    "require_abstention_preservation": True,

    "require_pose_loss_reset": True,

    "require_temporal_latency_evaluation": True,

    "protected_artifact_sha256": protected,

    "refinement_artifact_sha256": registry,

    "clinical_safety_validated": False,

    "ready_for_phase_12_9_6": True
}

next_handover_path = (
    REPORT_DIR
    / "temporal_stabilization_handover.json"
)

write_json(
    next_handover_path,
    next_handover
)


# ==========================================================
# 22. FINAL SUMMARY
# ==========================================================

summary = {
    "phase": "12.9.5",

    "phase_name": (
        "Asana-Conditioned Correctness Refinement"
    ),

    "validation_cache_records": int(
        len(scores)
    ),

    "reference_scoreable_records": int(
        scores["score_available"].sum()
    ),

    "reference_score_coverage": float(
        scores["score_available"].mean()
    ),

    "selection_records": int(
        len(selection)
    ),

    "selection_groups": int(
        selection["similarity_group_id"].nunique()
    ),

    "assessment_records": int(
        len(assessment)
    ),

    "assessment_groups": int(
        assessment["similarity_group_id"].nunique()
    ),

    "threshold_configurations_evaluated": int(
        len(grid)
    ),

    "experimental_thresholds": thresholds,

    "recommended_thresholds": recommended_thresholds,

    "baseline_metrics": baseline_metrics,

    "refined_metrics": refined_metrics,

    "false_acceptance_rate_reduction": float(
        far_improvement
    ),

    "coverage_loss": float(
        coverage_loss
    ),

    "right_recall_loss": float(
        right_recall_loss
    ),

    "macro_f1_loss": float(
        f1_loss
    ),

    "prevented_false_acceptance_records": (
        prevented_false_acceptances
    ),

    "additional_right_abstention_records": (
        additional_right_abstentions
    ),

    "geometric_refinement_candidate_accepted": (
        candidate_accepted
    ),

    "acceptance_criteria": criteria,

    "predicted_asana_used_for_reference": True,

    "selection_assessment_groups_disjoint": True,

    "assessment_is_independent_external_test": False,

    "additional_classifier_fits": 0,

    "additional_calibration_fits": 0,

    "additional_classifier_inference_calls": 0,

    "additional_mediapipe_inference_calls": 0,

    "test_records_used_for_refinement": 0,

    "maximum_threads": 2,

    "frozen_deployment_artifacts_unchanged": True,

    "reference_policy_deployed": False,

    "independent_subject_evaluation_completed": False,

    "clinical_safety_validated": False,

    "synthetic_tests_passed": synthetic_tests,

    "integrity_checks_total": int(
        len(integrity)
    ),

    "integrity_checks_passed": int(
        integrity["passed"].sum()
    ),

    "protected_artifact_sha256": protected,

    "output_artifact_sha256": registry,

    "handover_sha256": sha256_file(
        next_handover_path
    ),

    "source_code_sha256": {
        "src/asana_conditioned_refinement.py":
            sha256_file(
                ROOT
                / "src/asana_conditioned_refinement.py"
            ),

        "src/evaluate_correctness_refinement.py":
            sha256_file(Path(__file__))
    },

    "wall_time_seconds": float(
        time.perf_counter() - START
    ),

    "phase_12_9_5_completed": True,

    "ready_for_phase_12_9_6": True
}

write_json(
    REPORT_DIR
    / "correctness_refinement_summary.json",
    summary
)

section("PHASE 12.9.5 COMPLETED")

print(
    "Baseline FAR:",
    baseline_metrics["false_acceptance_rate"]
)

print(
    "Refined FAR:",
    refined_metrics["false_acceptance_rate"]
)

print(
    "FAR reduction:",
    far_improvement
)

print(
    "Prevented false acceptances:",
    prevented_false_acceptances
)

print(
    "Additional Right abstentions:",
    additional_right_abstentions
)

print(
    "Candidate accepted:",
    candidate_accepted
)

print("Additional classifier fits: 0")

print("Additional MediaPipe calls: 0")

print("Test records used: 0")

print(
    "Execution time:",
    round(summary["wall_time_seconds"], 2),
    "seconds"
)

print("[PASS] Ready for Phase 12.9.6")