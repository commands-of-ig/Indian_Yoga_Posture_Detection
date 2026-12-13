"""
Phase 12.9.4
Step-aware geometric reference verification.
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

from sklearn.metrics import roc_auc_score

from frozen_feature_schema import FrozenFeatureSchema

from step_reference_engine import (
    build_reference_profile,
    compile_profiles,
    score_reference,
    nearest_step_reference,
    run_reference_tests
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

QUALITY_DIR = (
    ROOT / "results/reports/refinement/quality"
)

REPORT_DIR = (
    ROOT / "results/reports/refinement/references"
)

DATA_DIR = (
    ROOT / "data/model_refinement/references"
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

MINIMUM_GROUPS = 5

MINIMUM_COMPARABLE_FEATURES = 10

START_TIME = time.perf_counter()

checks = []


# ==========================================================
# 2. UTILITIES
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

    path = REPORT_DIR / filename

    frame.to_csv(
        path,
        index=False
    )

    print(
        "[SAVED]",
        filename,
        len(frame),
        "records"
    )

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


def section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def normalize_hashes(series):

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
    )


def find_column(frame, candidates):

    return next(
        (
            name for name in candidates
            if name in frame.columns
        ),
        None
    )


# ==========================================================
# 3. VERIFY PREVIOUS PHASE
# ==========================================================

section("VERIFYING PHASE 12.9.3")

previous = read_json(
    QUALITY_DIR
    / "input_quality_gating_summary.json"
)

handover_path = (
    QUALITY_DIR
    / "step_reference_verification_handover.json"
)

handover = read_json(
    handover_path
)

check(
    "Previous quality phase completed",
    previous.get(
        "phase_12_9_3_completed"
    ) is True
)

check(
    "Reference verification handover available",
    handover.get(
        "ready_for_phase_12_9_4"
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

unit_tests = run_reference_tests()

check(
    "Reference engine synthetic tests passed",
    unit_tests == 8
)


# ==========================================================
# 4. LOAD FROZEN FEATURE SCHEMA
# ==========================================================

section("LOADING FEATURE SCHEMA")

schema = FrozenFeatureSchema(
    verify_implementations=True
)

feature_names = list(
    schema.feature_names
)

mask_names = list(
    schema.mask_names
)

check(
    "125 geometric features available",
    len(feature_names) == 125
)

check(
    "125 availability masks available",
    len(mask_names) == 125
)


# ==========================================================
# 5. VERIFY MASTER SPLIT
# ==========================================================

section("VERIFYING DEVELOPMENT SPLITS")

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

master["split"] = (
    master["split"]
    .astype(str)
    .str.strip()
    .str.lower()
)

check(
    "Master identifiers unique",
    not master["sha256"].duplicated().any()
)

check(
    "Similarity groups isolated",
    master.groupby(
        "similarity_group_id"
    )["split"].nunique().max() == 1
)

development = master[
    master["split"].isin(
        ["train", "validation"]
    )
].copy()


# ==========================================================
# 6. LOAD AND NORMALIZE TASK MANIFESTS
# ==========================================================

def load_manifest(task, split):

    path = (
        ROOT
        / "data/splits"
        / task
        / f"{split}.csv"
    )

    frame = pd.read_csv(
        path,
        low_memory=False
    )

    path_column = find_column(
        frame,
        [
            "image_path",
            "relative_path",
            "file_path",
            "filepath"
        ]
    )

    if path_column is None:

        paths = pd.Series(
            "",
            index=frame.index
        )

    else:

        paths = (
            frame[path_column]
            .fillna("")
            .astype(str)
            .str.replace(
                "\\",
                "/",
                regex=False
            )
        )

    asana_column = find_column(
        frame,
        [
            "asana_name",
            "asana",
            "actual_asana",
            "asana_label",
            "pose_name"
        ]
    )

    path_asana = paths.str.extract(
        r"(?i)(?:^|/)Images/([^/]+)/",
        expand=False
    )

    if asana_column is not None:

        asana = (
            frame[asana_column]
            .astype("string")
            .str.strip()
        )

        asana = asana.fillna(path_asana)

    else:

        asana = path_asana

    correctness_column = find_column(
        frame,
        [
            "correctness",
            "correctness_label",
            "actual_correctness",
            "posture_correctness"
        ]
    )

    path_correctness = (
        paths.str.extract(
            r"(?i)\b(Right|Wrong)\s+Steps?\b",
            expand=False
        )
        .str.title()
    )

    if correctness_column is not None:

        correctness = (
            frame[correctness_column]
            .astype(str)
            .str.strip()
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

        correctness = correctness.fillna(
            path_correctness
        )

    else:

        correctness = path_correctness

    step_column = find_column(
        frame,
        [
            "step",
            "step_id",
            "step_number",
            "step_label",
            "step_name"
        ]
    )

    path_step = paths.str.extract(
        r"(?i)\bStep\s*[_-]?\s*(\d+)",
        expand=False
    )

    if step_column is not None:

        step = (
            frame[step_column]
            .astype(str)
            .str.extract(
                r"(\d+)",
                expand=False
            )
        )

        step = step.fillna(path_step)

    else:

        step = path_step

    # Prefer explicit path step number when available.
    # No assumption that the largest step is final.

    step = path_step.fillna(step)

    output = pd.DataFrame({
        "sha256": normalize_hashes(
            frame["sha256"]
        ),
        "asana": asana,
        "correctness": correctness,
        "step": step,
        "split": split,
        "image_path": paths
    })

    check(
        f"{task}/{split}: unique identifiers",
        not output["sha256"].duplicated().any()
    )

    check(
        f"{task}/{split}: valid asana labels",
        output["asana"].notna().all()
    )

    check(
        f"{task}/{split}: split membership verified",
        set(output["sha256"]).issubset(
            set(
                development.loc[
                    development["split"].eq(split),
                    "sha256"
                ]
            )
        )
    )

    return output


# ==========================================================
# 7. VERIFIED CORRECTNESS AND STEP LABELS
# ==========================================================

section("LOADING VERIFIED TASK LABELS")

label_frames = []

step_frames = []

for split in ["train", "validation"]:

    for task in [
        "supervised_correctness",
        "reference"
    ]:

        frame = load_manifest(
            task,
            split
        )

        check(
            f"{task}/{split}: valid correctness labels",
            frame["correctness"].isin(
                ["Right", "Wrong"]
            ).all()
        )

        if task == "reference":

            check(
                f"{split}: reference labels are Right",
                frame["correctness"].eq(
                    "Right"
                ).all()
            )

        frame["source_task"] = task

        label_frames.append(frame)

    step_frames.append(
        load_manifest(
            "step",
            split
        )
    )

labels = pd.concat(
    label_frames,
    ignore_index=True
)

check(
    "Verified correctness identifiers unique",
    not labels["sha256"].duplicated().any()
)

steps = pd.concat(
    step_frames,
    ignore_index=True
)

check(
    "Verified step identifiers unique",
    not steps["sha256"].duplicated().any()
)

steps = steps.rename(columns={
    "asana": "step_asana",
    "correctness": "step_correctness",
    "step": "verified_step"
})

labels = labels.merge(
    steps[
        [
            "sha256",
            "split",
            "step_asana",
            "step_correctness",
            "verified_step"
        ]
    ],
    on=["sha256", "split"],
    how="left",
    validate="one_to_one"
)

step_consistent = (
    labels["step_asana"].eq(
        labels["asana"]
    )
    & labels["step_correctness"].eq(
        labels["correctness"]
    )
)

labels["step"] = labels[
    "verified_step"
].where(step_consistent)

labels["step_verified"] = (
    labels["step"].notna()
)

labels = labels.merge(
    development,
    on=["sha256", "split"],
    how="inner",
    validate="one_to_one"
)

check(
    "Development labels available",
    not labels.empty
)

print(
    "Development label records:",
    len(labels)
)

print(
    "Verified step records:",
    int(labels["step_verified"].sum())
)


# ==========================================================
# 8. REUSE EXISTING GEOMETRIC FEATURES
# ==========================================================

section("LOADING EXISTING GEOMETRIC FEATURES")

feature_path = (
    ROOT
    / "data/features/complete"
    / "complete_geometric_features.csv"
)

columns = (
    ["sha256"]
    + feature_names
    + mask_names
)

allowed_hashes = set(
    labels["sha256"]
)

feature_frames = []

for chunk in pd.read_csv(
    feature_path,
    usecols=columns,
    chunksize=1000,
    low_memory=False
):

    chunk["sha256"] = normalize_hashes(
        chunk["sha256"]
    )

    chunk = chunk[
        chunk["sha256"].isin(
            allowed_hashes
        )
    ]

    if not chunk.empty:
        feature_frames.append(chunk)

if not feature_frames:

    raise RuntimeError(
        "No development features available."
    )

features = pd.concat(
    feature_frames,
    ignore_index=True
)

check(
    "Feature identifiers unique",
    not features["sha256"].duplicated().any()
)

dataset = labels.merge(
    features,
    on="sha256",
    how="inner",
    validate="one_to_one"
)

check(
    "Only development features retained",
    dataset["split"].isin(
        ["train", "validation"]
    ).all()
)

masks = dataset[
    mask_names
].to_numpy(dtype=float)

values = dataset[
    feature_names
].to_numpy(dtype=float)

check(
    "Feature masks are binary",
    np.isin(masks, [0, 1]).all()
)

check(
    "Available feature values are finite",
    np.isfinite(
        values[masks == 1]
    ).all()
)

dataset["available_features"] = (
    masks.sum(axis=1).astype(int)
)

coverage = labels[
    [
        "sha256",
        "asana",
        "correctness",
        "split",
        "step_verified"
    ]
].copy()

coverage["feature_record_available"] = (
    coverage["sha256"].isin(
        dataset["sha256"]
    )
)

coverage_summary = (
    coverage.groupby(
        ["split", "asana", "correctness"]
    )
    .agg(
        total_records=("sha256", "size"),
        feature_records=(
            "feature_record_available",
            "sum"
        ),
        verified_step_records=(
            "step_verified",
            "sum"
        )
    )
    .reset_index()
)

coverage_summary["feature_record_coverage"] = (
    coverage_summary["feature_records"]
    / coverage_summary["total_records"]
)

save_csv(
    coverage_summary,
    "reference_dataset_coverage.csv"
)


# ==========================================================
# 9. REFERENCE TRAINING DATA
# ==========================================================

reference_train = dataset[
    dataset["split"].eq("train")
    & dataset["correctness"].eq("Right")
].copy()

validation = dataset[
    dataset["split"].eq("validation")
].copy()

check(
    "Right training references available",
    not reference_train.empty
)

check(
    "Validation records available",
    not validation.empty
)

check(
    "Reference and validation groups disjoint",
    set(
        reference_train["similarity_group_id"]
    ).isdisjoint(
        validation["similarity_group_id"]
    )
)

print(
    "Reference training images:",
    len(reference_train)
)

print(
    "Reference training groups:",
    reference_train[
        "similarity_group_id"
    ].nunique()
)

print(
    "Validation images:",
    len(validation)
)


# ==========================================================
# 10. BUILD REFERENCE PROFILES
# ==========================================================

section("BUILDING ROBUST REFERENCE PROFILES")

profile_frames = []

profile_support = []


def register_profile(
    frame,
    asana,
    step,
    reference_type
):

    reference_id = (
        f"{asana}|{reference_type}|{step}"
    )

    profile = build_reference_profile(
        frame,
        feature_names,
        mask_names,
        minimum_groups=MINIMUM_GROUPS
    )

    feature_count = len(profile)

    usable = (
        feature_count
        >= MINIMUM_COMPARABLE_FEATURES
    )

    profile_support.append({
        "reference_id": reference_id,
        "asana": asana,
        "step": step,
        "reference_type": reference_type,
        "training_records": int(len(frame)),
        "training_groups": int(
            frame[
                "similarity_group_id"
            ].nunique()
        ),
        "supported_features": int(
            feature_count
        ),
        "usable_reference": bool(usable)
    })

    if not usable:
        return

    profile["reference_id"] = reference_id

    profile["asana"] = asana

    profile["step"] = step

    profile["reference_type"] = reference_type

    profile_frames.append(profile)


# Asana-level references

for asana, frame in reference_train.groupby(
    "asana"
):

    register_profile(
        frame,
        asana,
        "ALL",
        "asana"
    )


# Step-level references

verified_train = reference_train[
    reference_train["step_verified"]
].copy()

for (asana, step), frame in verified_train.groupby(
    ["asana", "step"]
):

    register_profile(
        frame,
        asana,
        str(step),
        "step"
    )

check(
    "At least one usable reference profile",
    len(profile_frames) > 0
)

profiles = pd.concat(
    profile_frames,
    ignore_index=True
)

support = pd.DataFrame(
    profile_support
)

check(
    "Reference feature support respected",
    profiles["supporting_groups"].ge(
        MINIMUM_GROUPS
    ).all()
)

check(
    "Reference scales positive and finite",
    (
        np.isfinite(
            profiles["robust_scale"]
        )
        & profiles["robust_scale"].gt(0)
    ).all()
)

check(
    "Reference feature identities unique",
    not profiles.duplicated(
        ["reference_id", "feature"]
    ).any()
)

profile_path = (
    MODEL_DIR
    / "step_geometric_reference_profiles.csv"
)

profiles.to_csv(
    profile_path,
    index=False
)

save_csv(
    support,
    "geometric_reference_support.csv"
)

compiled = compile_profiles(
    profiles,
    feature_names
)

print(
    "Usable reference profiles:",
    len(compiled)
)


# ==========================================================
# 11. VALIDATION GEOMETRIC SCORING
# ==========================================================

section("EVALUATING VALIDATION GEOMETRY")

validation_values = validation[
    feature_names
].to_numpy(dtype=float)

validation_masks = validation[
    mask_names
].to_numpy(dtype=float)

metadata = validation[
    [
        "sha256",
        "similarity_group_id",
        "asana",
        "correctness",
        "step",
        "step_verified",
        "source_task",
        "available_features"
    ]
].to_dict(orient="records")

records = []

for index, row in enumerate(metadata):

    values = validation_values[index]

    masks = validation_masks[index]

    asana = row["asana"]

    step = row["step"]

    asana_id = (
        f"{asana}|asana|ALL"
    )

    step_id = (
        f"{asana}|step|{step}"
    )

    for method, reference_id in [
        ("asana_reference", asana_id),
        ("known_step_reference", step_id)
    ]:

        result = {
            "score_available": False,
            "comparable_features": 0,
            "reference_features": 0,
            "median_deviation": np.nan,
            "mean_deviation": np.nan,
            "outside_reference_fraction": np.nan
        }

        if reference_id in compiled:

            result = score_reference(
                values,
                masks,
                compiled[reference_id]
            )

        records.append({
            **row,
            "method": method,
            "reference_id": reference_id,
            "matched_step": (
                step
                if method == "known_step_reference"
                else "ALL"
            ),
            **result
        })

    nearest = nearest_step_reference(
        values,
        masks,
        asana,
        compiled
    )

    if nearest is None:

        nearest = {
            "reference_id": "",
            "step": "",
            "score_available": False,
            "comparable_features": 0,
            "reference_features": 0,
            "median_deviation": np.nan,
            "mean_deviation": np.nan,
            "outside_reference_fraction": np.nan
        }

    matched_step = nearest.pop("step")

    records.append({
        **row,
        "method": "nearest_step_reference",
        "matched_step": matched_step,
        **nearest
    })

scores = pd.DataFrame(records)

check(
    "Exactly three scoring approaches per image",
    scores.groupby(
        "sha256"
    )["method"].nunique().eq(3).all()
)

check(
    "No duplicate scoring records",
    not scores.duplicated(
        ["sha256", "method"]
    ).any()
)

check(
    "Scoring contains validation records only",
    set(scores["sha256"]).issubset(
        set(
            development.loc[
                development["split"].eq(
                    "validation"
                ),
                "sha256"
            ]
        )
    )
)

score_path = (
    DATA_DIR
    / "validation_geometric_reference_scores.csv"
)

scores.to_csv(
    score_path,
    index=False
)


# ==========================================================
# 12. REFERENCE SCORE COVERAGE
# ==========================================================

score_coverage = (
    scores.groupby(
        ["method", "asana", "correctness"]
    )
    .agg(
        records=("sha256", "size"),
        scored_records=(
            "score_available",
            "sum"
        ),
        mean_comparable_features=(
            "comparable_features",
            "mean"
        )
    )
    .reset_index()
)

score_coverage["score_coverage"] = (
    score_coverage["scored_records"]
    / score_coverage["records"]
)

save_csv(
    score_coverage,
    "geometric_score_coverage.csv"
)


# ==========================================================
# 13. RIGHT VERSUS WRONG SCORE DISTRIBUTION
# ==========================================================

scored = scores[
    scores["score_available"]
].copy()

distribution = (
    scored.groupby(
        ["method", "asana", "correctness"]
    )
    .agg(
        records=("sha256", "size"),
        unique_groups=(
            "similarity_group_id",
            "nunique"
        ),
        median_deviation=(
            "median_deviation",
            "median"
        ),
        mean_deviation=(
            "median_deviation",
            "mean"
        ),
        q25_deviation=(
            "median_deviation",
            lambda x: x.quantile(0.25)
        ),
        q75_deviation=(
            "median_deviation",
            lambda x: x.quantile(0.75)
        ),
        median_outside_fraction=(
            "outside_reference_fraction",
            "median"
        )
    )
    .reset_index()
)

save_csv(
    distribution,
    "right_wrong_deviation_distribution.csv"
)


# ==========================================================
# 14. GROUP-BALANCED DISCRIMINATION
# ==========================================================

def discrimination_metrics(frame):

    valid = frame[
        frame["score_available"]
    ].copy()

    group_scores = (
        valid.groupby(
            [
                "similarity_group_id",
                "correctness"
            ]
        )["median_deviation"]
        .median()
        .reset_index()
    )

    # Exclude mixed-label groups from this
    # group-level discrimination analysis.

    mixed_groups = (
        group_scores.groupby(
            "similarity_group_id"
        )["correctness"]
        .nunique()
    )

    mixed_ids = mixed_groups[
        mixed_groups.gt(1)
    ].index

    group_scores = group_scores[
        ~group_scores[
            "similarity_group_id"
        ].isin(mixed_ids)
    ]

    right = group_scores[
        group_scores["correctness"].eq("Right")
    ]

    wrong = group_scores[
        group_scores["correctness"].eq("Wrong")
    ]

    auc = np.nan

    if len(right) >= 5 and len(wrong) >= 5:

        targets = group_scores[
            "correctness"
        ].eq("Wrong").astype(int)

        auc = float(
            roc_auc_score(
                targets,
                group_scores["median_deviation"]
            )
        )

    return {
        "records": int(len(frame)),
        "scored_records": int(len(valid)),
        "right_groups": int(len(right)),
        "wrong_groups": int(len(wrong)),
        "excluded_mixed_groups": int(
            len(mixed_ids)
        ),
        "right_median_deviation": (
            float(
                right["median_deviation"].median()
            )
            if len(right)
            else np.nan
        ),
        "wrong_median_deviation": (
            float(
                wrong["median_deviation"].median()
            )
            if len(wrong)
            else np.nan
        ),
        "group_balanced_roc_auc": auc
    }


discrimination_records = []

for (method, asana), frame in scores.groupby(
    ["method", "asana"]
):

    discrimination_records.append({
        "method": method,
        "asana": asana,
        **discrimination_metrics(frame)
    })

discrimination = pd.DataFrame(
    discrimination_records
)

save_csv(
    discrimination,
    "reference_discrimination_by_asana.csv"
)


# ==========================================================
# 15. PAIRED REFERENCE COMPARISON
# ==========================================================

# Compare all methods on the same scoreable
# validation images to reduce coverage bias.

scoreable = scores[
    scores["score_available"]
]

common_hashes = (
    scoreable.groupby(
        "sha256"
    )["method"]
    .nunique()
)

common_hashes = set(
    common_hashes[
        common_hashes.eq(3)
    ].index
)

paired = scores[
    scores["sha256"].isin(
        common_hashes
    )
].copy()

paired_records = []

for (method, asana), frame in paired.groupby(
    ["method", "asana"]
):

    paired_records.append({
        "method": method,
        "asana": asana,
        **discrimination_metrics(frame)
    })

paired_summary = pd.DataFrame(
    paired_records,
    columns=[
        "method",
        "asana",
        "records",
        "scored_records",
        "right_groups",
        "wrong_groups",
        "excluded_mixed_groups",
        "right_median_deviation",
        "wrong_median_deviation",
        "group_balanced_roc_auc"
    ]
)

save_csv(
    paired_summary,
    "paired_reference_discrimination.csv"
)

method_summary = (
    discrimination.groupby("method")
    .agg(
        evaluated_asanas=("asana", "nunique"),
        auc_supported_asanas=(
            "group_balanced_roc_auc",
            "count"
        ),
        macro_asana_auc=(
            "group_balanced_roc_auc",
            "mean"
        ),
        scored_records=("scored_records", "sum")
    )
    .reset_index()
)

save_csv(
    method_summary,
    "reference_method_comparison.csv"
)


# ==========================================================
# 16. NEAREST-STEP AGREEMENT
# ==========================================================

nearest = scores[
    scores["method"].eq(
        "nearest_step_reference"
    )
    & scores["score_available"]
    & scores["step_verified"]
].copy()

nearest["step_agreement"] = (
    nearest["step"].astype(str)
    == nearest["matched_step"].astype(str)
)

step_agreement = (
    nearest.groupby(
        ["asana", "correctness"]
    )
    .agg(
        records=("sha256", "size"),
        matching_steps=(
            "step_agreement",
            "sum"
        ),
        step_agreement_rate=(
            "step_agreement",
            "mean"
        )
    )
    .reset_index()
)

save_csv(
    step_agreement,
    "nearest_step_agreement.csv"
)


# ==========================================================
# 17. REFERENCE-ONLY ASANA ANALYSIS
# ==========================================================

reference_only = score_coverage[
    score_coverage["asana"].isin([
        "Sarvangasana",
        "Viparita Karani"
    ])
].copy()

save_csv(
    reference_only,
    "reference_only_asana_coverage.csv"
)


# ==========================================================
# 18. FINAL INTEGRITY VERIFICATION
# ==========================================================

section("VERIFYING ARTIFACT INTEGRITY")

for relative, expected in protected.items():

    check(
        f"Frozen artifact unchanged: {relative}",
        sha256_file(ROOT / relative).lower()
        == expected.lower()
    )

check(
    "Reference construction used Right labels only",
    reference_train["correctness"].eq(
        "Right"
    ).all()
)

check(
    "Reference construction used training only",
    reference_train["split"].eq(
        "train"
    ).all()
)

integrity = pd.DataFrame(checks)

save_csv(
    integrity,
    "reference_verification_integrity.csv"
)

registry = {}

for path in REPORT_DIR.glob("*.csv"):

    registry[
        path.relative_to(ROOT).as_posix()
    ] = sha256_file(path)

for path in [
    profile_path,
    score_path
]:

    registry[
        path.relative_to(ROOT).as_posix()
    ] = sha256_file(path)


# ==========================================================
# 19. REFERENCE POLICY
# ==========================================================

policy = {
    "artifact_version": "2.0-provisional",
    "source_phase": "12.9.4",
    "profile_path": (
        profile_path.relative_to(ROOT).as_posix()
    ),
    "profile_sha256": sha256_file(
        profile_path
    ),
    "reference_construction_split": "train",
    "reference_correctness_label": "Right",
    "minimum_similarity_groups_per_feature": (
        MINIMUM_GROUPS
    ),
    "minimum_comparable_features": (
        MINIMUM_COMPARABLE_FEATURES
    ),
    "group_balanced_statistics": True,
    "deviation_aggregation": "median",
    "supported_reference_types": [
        "asana",
        "step"
    ],
    "correctness_threshold_selected": False,
    "final_pose_step_verified": False,
    "camera_view_compatibility_validated": False,
    "predicted_asana_reference_validated": False,
    "reference_only_wrong_examples_validated": False,
    "deployment_approved": False,
    "clinical_safety_validated": False
}

policy_path = (
    MODEL_DIR
    / "provisional_step_reference_policy.json"
)

write_json(
    policy_path,
    policy
)

registry[
    policy_path.relative_to(ROOT).as_posix()
] = sha256_file(policy_path)


# ==========================================================
# 20. PHASE 12.9.5 HANDOVER
# ==========================================================

next_handover = {
    "source_phase": "12.9.4",
    "destination_phase": "12.9.5",
    "destination_task": (
        "asana_conditioned_correctness_refinement"
    ),
    "reference_policy_path": (
        policy_path.relative_to(ROOT).as_posix()
    ),
    "reference_profile_path": (
        profile_path.relative_to(ROOT).as_posix()
    ),
    "validation_reference_score_path": (
        score_path.relative_to(ROOT).as_posix()
    ),
    "minimum_comparable_features": (
        MINIMUM_COMPARABLE_FEATURES
    ),
    "require_predicted_asana_evaluation": True,
    "require_group_aware_threshold_selection": True,
    "require_reference_score_coverage": True,
    "require_false_acceptance_analysis": True,
    "require_reference_only_asana_abstention": True,
    "allow_test_records": False,
    "allow_frozen_model_modification": False,
    "reference_policy_deployed": False,
    "maximum_threads": 2,
    "protected_artifact_sha256": protected,
    "reference_artifact_sha256": registry,
    "clinical_safety_validated": False,
    "ready_for_phase_12_9_5": True
}

next_handover_path = (
    REPORT_DIR
    / "correctness_refinement_handover.json"
)

write_json(
    next_handover_path,
    next_handover
)


# ==========================================================
# 21. FINAL SUMMARY
# ==========================================================

def nullable_float(value):

    return (
        float(value)
        if pd.notna(value)
        else None
    )


method_metrics = {}

for row in method_summary.to_dict(
    orient="records"
):

    method_metrics[row["method"]] = {
        "evaluated_asanas": int(
            row["evaluated_asanas"]
        ),
        "auc_supported_asanas": int(
            row["auc_supported_asanas"]
        ),
        "macro_asana_auc": nullable_float(
            row["macro_asana_auc"]
        ),
        "scored_records": int(
            row["scored_records"]
        )
    }

summary = {
    "phase": "12.9.4",

    "phase_name": (
        "Step-Aware Geometric Reference Verification"
    ),

    "created_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "development_label_records": int(
        len(labels)
    ),

    "development_feature_records": int(
        len(dataset)
    ),

    "reference_training_records": int(
        len(reference_train)
    ),

    "reference_training_groups": int(
        reference_train[
            "similarity_group_id"
        ].nunique()
    ),

    "reference_training_verified_step_records": int(
        len(verified_train)
    ),

    "validation_feature_records": int(
        len(validation)
    ),

    "reference_profiles_total": int(
        len(compiled)
    ),

    "asana_reference_profiles": int(
        profiles.loc[
            profiles["reference_type"].eq(
                "asana"
            ),
            "reference_id"
        ].nunique()
    ),

    "step_reference_profiles": int(
        profiles.loc[
            profiles["reference_type"].eq(
                "step"
            ),
            "reference_id"
        ].nunique()
    ),

    "reference_feature_statistics": int(
        len(profiles)
    ),

    "minimum_groups_per_feature": (
        MINIMUM_GROUPS
    ),

    "minimum_comparable_features": (
        MINIMUM_COMPARABLE_FEATURES
    ),

    "validation_scoring_records": int(
        len(scores)
    ),

    "paired_scoreable_validation_images": int(
        len(common_hashes)
    ),

    "reference_method_metrics": (
        method_metrics
    ),

    "nearest_step_agreement_records": int(
        len(nearest)
    ),

    "nearest_step_agreement_rate": (
        nullable_float(
            nearest["step_agreement"].mean()
        )
    ),

    "reference_only_asanas": [
        "Sarvangasana",
        "Viparita Karani"
    ],

    "synthetic_tests_passed": unit_tests,

    "additional_classifier_fits": 0,

    "additional_calibration_fits": 0,

    "additional_classifier_inference_calls": 0,

    "additional_mediapipe_inference_calls": 0,

    "test_records_used_for_refinement": 0,

    "maximum_threads": 2,

    "frozen_deployment_artifacts_unchanged": True,

    "true_asana_used_for_reference_evaluation": True,

    "correctness_threshold_selected": False,

    "reference_policy_deployed": False,

    "independent_subject_evaluation_completed": False,

    "clinical_safety_validated": False,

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
        "src/step_reference_engine.py":
            sha256_file(
                ROOT / "src/step_reference_engine.py"
            ),

        "src/evaluate_step_references.py":
            sha256_file(Path(__file__))
    },

    "wall_time_seconds": float(
        time.perf_counter() - START_TIME
    ),

    "phase_12_9_4_completed": True,

    "ready_for_phase_12_9_5": True
}

write_json(
    REPORT_DIR
    / "step_reference_verification_summary.json",
    summary
)


# ==========================================================
# 22. TERMINAL SUMMARY
# ==========================================================

section("PHASE 12.9.4 COMPLETED")

print(
    "Reference training records:",
    summary["reference_training_records"]
)

print(
    "Reference training groups:",
    summary["reference_training_groups"]
)

print(
    "Asana reference profiles:",
    summary["asana_reference_profiles"]
)

print(
    "Step reference profiles:",
    summary["step_reference_profiles"]
)

print(
    "Validation records:",
    summary["validation_feature_records"]
)

print(
    "Paired scoreable validation images:",
    summary["paired_scoreable_validation_images"]
)

print()

print(
    method_summary.to_string(index=False)
)

print()

print("Additional classifier fits: 0")

print("Additional MediaPipe calls: 0")

print("Test records used: 0")

print("Reference policy deployed: False")

print(
    "Execution time:",
    round(summary["wall_time_seconds"], 2),
    "seconds"
)

print("[PASS] Ready for Phase 12.9.5")