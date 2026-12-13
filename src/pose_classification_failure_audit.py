"""
Phase 12.9.1
Comprehensive Pose Detection and Classification Failure Audit

Objectives:
    1. Audit pose extraction failures.
    2. Analyze asana-specific feature availability.
    3. Analyze Right/Wrong detection differences.
    4. Investigate step-wise failures.
    5. Analyze cached validation classification errors.
    6. Identify high-confidence incorrect predictions.
    7. Prioritize adaptive pose recovery experiments.

Computational policy:
    - Maximum threads: 2
    - No classifier training
    - No MediaPipe inference
    - No calibration fitting
    - No held-out test evaluation
    - No modification of frozen model artifacts
"""

# ==========================================================
# 1. COMPUTATIONAL CONFIGURATION
# ==========================================================

import os

for variable in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS"
]:
    os.environ[variable] = "2"

import json
import hashlib
import time

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ==========================================================
# 2. PROJECT CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/model_refinement/audit"

REPORT_DIR = (
    ROOT / "results/reports/refinement/audit"
)

FIGURE_DIR = (
    ROOT / "results/figures/refinement/audit"
)

for directory in [
    DATA_DIR,
    REPORT_DIR,
    FIGURE_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

RANDOM_STATE = 42

MAXIMUM_THREADS = 2

TOTAL_FEATURES = 125

HIGH_CONFIDENCE_THRESHOLD = 0.90

ASANAS = [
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

REFERENCE_ONLY_ASANAS = [
    "Sarvangasana",
    "Viparita Karani"
]

SUPPORTED_CORRECTNESS_ASANAS = [
    name for name in ASANAS
    if name not in REFERENCE_ONLY_ASANAS
]

DEVELOPMENT_SPLITS = [
    "train",
    "validation"
]

FEATURE_BINS = [
    -1,
    0,
    25,
    50,
    75,
    100,
    125
]

FEATURE_LABELS = [
    "0",
    "1-25",
    "26-50",
    "51-75",
    "76-100",
    "101-125"
]

START_TIME = time.perf_counter()


# ==========================================================
# 3. INPUT ARTIFACTS
# ==========================================================

FEATURE_FILE = (
    ROOT
    / "data/features/complete"
    / "complete_geometric_features.csv"
)

MASTER_SPLIT_FILE = (
    ROOT
    / "data/splits"
    / "master_split_assignment.csv"
)

ASANA_VALIDATION_CACHE = (
    ROOT
    / "data/model_optimization/thresholds"
    / "asana_threshold_validation_cache.csv"
)

CORRECTNESS_VALIDATION_CACHE = (
    ROOT
    / "data/model_optimization/thresholds"
    / "integrated_threshold_validation_cache.csv"
)

PHASE12_SUMMARY = (
    ROOT
    / "results/reports/optimization/completion"
    / "model_optimization_completion_summary.json"
)

FEATURE_SCHEMA_FILE = (
    ROOT
    / "results/reports"
    / "final_feature_schema.csv"
)

PROTECTED_MODEL_FILES = [
    ROOT
    / "models/asana"
    / "asana_candidate_SC001.joblib",

    ROOT
    / "models/correctness"
    / "correctness_candidate_CH001.joblib",

    ROOT
    / "models/optimized"
    / "probability_calibration_parameters.json",

    ROOT
    / "models/optimized"
    / "optimized_decision_policy.json"
]


# ==========================================================
# 4. UTILITY FUNCTIONS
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


def require_file(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"Required artifact missing: {path}"
        )

    return path


def read_json(path):

    require_file(path)

    with open(
        path,
        "r",
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


def read_csv(path, **kwargs):

    require_file(path)

    return pd.read_csv(
        path,
        low_memory=False,
        **kwargs
    )


def save_csv(frame, filename):

    path = REPORT_DIR / filename

    frame.to_csv(
        path,
        index=False
    )

    print(
        f"[SAVED] {filename}: "
        f"{len(frame):,} rows"
    )

    return path


def save_json(content, filename):

    path = REPORT_DIR / filename

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            content,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print(f"[SAVED] {filename}")

    return path


def safe_rate(numerator, denominator):

    if denominator == 0:
        return 0.0

    return float(
        numerator / denominator
    )


def find_column(
    frame,
    candidates,
    required=True
):

    lookup = {
        str(column).strip().lower(): column
        for column in frame.columns
    }

    for candidate in candidates:

        key = candidate.lower()

        if key in lookup:

            return lookup[key]

    if required:

        raise RuntimeError(
            f"Required column not found.\n"
            f"Candidates: {candidates}\n"
            f"Available: {frame.columns.tolist()}"
        )

    return None


def normalize_hash(series):

    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    valid = values.str.fullmatch(
        r"[0-9a-f]{64}"
    )

    if not valid.all():

        raise RuntimeError(
            "Invalid SHA256 identifiers detected."
        )

    return values


def normalize_asana(series):

    lookup = {
        name.lower(): name
        for name in ASANAS
    }

    normalized = (
        series.astype(str)
        .str.strip()
        .str.replace(
            "_",
            " ",
            regex=False
        )
        .str.lower()
    )

    normalized = normalized.replace({
        "ardhakti chakrasana":
            "ardhakati chakrasana",

        "ardhakati chakrasan":
            "ardhakati chakrasana"
    })

    return normalized.map(lookup)


def normalize_correctness(series):

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "right": "Right",
            "wrong": "Wrong",
            "correct": "Right",
            "incorrect": "Wrong",
            "1": "Right",
            "0": "Wrong",
            "1.0": "Right",
            "0.0": "Wrong"
        })
    )


def feature_bins(series):

    return pd.cut(
        series,
        bins=FEATURE_BINS,
        labels=FEATURE_LABELS,
        include_lowest=True
    )


def ensure_unique(frame, column, name):

    if frame[column].duplicated().any():

        raise RuntimeError(
            f"Duplicate {column} in {name}."
        )


def print_section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ==========================================================
# 5. INTEGRITY CHECK REGISTRY
# ==========================================================

integrity_checks = []


def check(name, condition, details=""):

    passed = bool(condition)

    integrity_checks.append({
        "check": name,
        "passed": passed,
        "details": str(details)
    })

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

    if not passed:

        raise RuntimeError(
            f"Integrity check failed: "
            f"{name}: {details}"
        )


# ==========================================================
# 6. VERIFY PREVIOUS PHASE
# ==========================================================

print_section(
    "PHASE 12.9.1 - INITIAL VERIFICATION"
)

previous_summary = read_json(
    PHASE12_SUMMARY
)

check(
    "Phase 12 completion recorded",
    previous_summary.get(
        "phase12_completed"
    ) is True
)

check(
    "Previous models frozen",
    previous_summary.get(
        "final_models_frozen"
    ) is True
)

check(
    "Previous held-out evaluation completed",
    previous_summary.get(
        "final_test_evaluation_completed"
    ) is True
)

protected_hashes_before = {}

for path in PROTECTED_MODEL_FILES:

    require_file(path)

    relative = str(
        path.relative_to(ROOT)
    ).replace("\\", "/")

    protected_hashes_before[relative] = (
        sha256_file(path)
    )

check(
    "Four deployment artifacts available",
    len(protected_hashes_before) == 4
)

registered_hashes = {}

for registry_name in [
    "protected_artifact_sha256",
    "output_artifact_sha256"
]:

    registry = previous_summary.get(
        registry_name,
        {}
    )

    if isinstance(registry, dict):

        for key, value in registry.items():

            if isinstance(value, str):

                registered_hashes[
                    key.replace("\\", "/")
                ] = value.lower()

verified_registered_models = 0

for relative, digest in (
    protected_hashes_before.items()
):

    expected = registered_hashes.get(
        relative
    )

    if expected is not None:

        check(
            f"Registered artifact verified: "
            f"{relative}",
            digest.lower() == expected
        )

        verified_registered_models += 1

print(
    "Deployment artifacts matched to "
    "historical registry:",
    verified_registered_models
)


# ==========================================================
# 7. LOAD MASTER DEVELOPMENT SPLITS
# ==========================================================

print_section(
    "LOADING DEVELOPMENT SPLITS"
)

master = read_csv(
    MASTER_SPLIT_FILE
)

master_hash_column = find_column(
    master,
    ["sha256", "image_sha256"]
)

master_group_column = find_column(
    master,
    [
        "similarity_group_id",
        "group_id"
    ]
)

master_split_column = find_column(
    master,
    ["split", "dataset_split"]
)

master = master.rename(columns={
    master_hash_column: "sha256",
    master_group_column:
        "similarity_group_id",
    master_split_column: "split"
})

master["sha256"] = normalize_hash(
    master["sha256"]
)

master["split"] = (
    master["split"]
    .astype(str)
    .str.strip()
    .str.lower()
)

master = master[
    [
        "sha256",
        "similarity_group_id",
        "split"
    ]
].copy()

ensure_unique(
    master,
    "sha256",
    "master split assignment"
)

check(
    "Master group identifiers available",
    master[
        "similarity_group_id"
    ].notna().all()
)

group_split_counts = (
    master.groupby(
        "similarity_group_id"
    )["split"]
    .nunique()
)

check(
    "Similarity groups isolated across splits",
    group_split_counts.max() == 1
)

development_master = master[
    master["split"].isin(
        DEVELOPMENT_SPLITS
    )
].copy()

development_hashes = set(
    development_master["sha256"]
)

print(
    "Development images:",
    len(development_master)
)


# ==========================================================
# 8. LOAD TASK MANIFESTS
# ==========================================================

def load_task_manifest(task):

    frames = []

    for split in DEVELOPMENT_SPLITS:

        path = (
            ROOT
            / "data/splits"
            / task
            / f"{split}.csv"
        )

        frame = read_csv(path)

        hash_column = find_column(
            frame,
            [
                "sha256",
                "image_sha256"
            ]
        )

        asana_column = find_column(
            frame,
            [
                "asana_name",
                "asana",
                "actual_asana",
                "asana_label",
                "pose_name"
            ],
            required=False
        )

        correctness_column = find_column(
            frame,
            [
                "correctness",
                "correctness_label",
                "actual_correctness",
                "posture_correctness",
                "label"
            ],
            required=False
        )

        step_column = find_column(
            frame,
            [
                "step",
                "step_id",
                "step_number",
                "step_label",
                "step_name"
            ],
            required=False
        )

        image_column = find_column(
            frame,
            [
                "image_path",
                "relative_path",
                "file_path",
                "filepath"
            ],
            required=False
        )

        result = pd.DataFrame({
            "sha256": normalize_hash(
                frame[hash_column]
            ),
            "split": split
        })

        if asana_column is not None:

            result["asana"] = (
                normalize_asana(
                    frame[asana_column]
                )
            )

        elif image_column is not None:

            paths = (
                frame[image_column]
                .astype(str)
                .str.replace(
                    "\\",
                    "/",
                    regex=False
                )
            )

            extracted = paths.str.extract(
                r"(?i)(?:^|/)Images/([^/]+)/",
                expand=False
            )

            result["asana"] = (
                normalize_asana(extracted)
            )

        else:

            result["asana"] = pd.NA

        if correctness_column is not None:

            result["correctness"] = (
                normalize_correctness(
                    frame[correctness_column]
                )
            )

        else:

            result["correctness"] = pd.NA

        if image_column is not None:

            result["image_path"] = (
                frame[image_column]
                .astype(str)
            )

            paths = result[
                "image_path"
            ].str.replace(
                "\\",
                "/",
                regex=False
            )

            path_correctness = (
                paths.str.extract(
                    r"(?i)\b(Right|Wrong)"
                    r"\s+Steps?\b",
                    expand=False
                )
            )

            result["correctness"] = (
                result["correctness"]
                .fillna(
                    normalize_correctness(
                        path_correctness
                    )
                )
            )

        else:

            result["image_path"] = ""

        if step_column is not None:

            result["step"] = (
                frame[step_column]
                .astype("string")
            )

        else:

            result["step"] = (
                result["image_path"]
                .str.extract(
                    r"(?i)\bStep\s*[_-]?\s*(\d+)",
                    expand=False
                )
            )

        frames.append(result)

    combined = pd.concat(
        frames,
        ignore_index=True
    )

    ensure_unique(
        combined,
        "sha256",
        task
    )

    check(
        f"{task}: development hashes only",
        set(combined["sha256"]).issubset(
            development_hashes
        )
    )

    combined = combined.merge(
        development_master,
        on=["sha256", "split"],
        how="left",
        validate="one_to_one"
    )

    check(
        f"{task}: split alignment verified",
        combined[
            "similarity_group_id"
        ].notna().all()
    )

    return combined


asana_manifest = load_task_manifest(
    "asana"
)

correctness_manifest = load_task_manifest(
    "supervised_correctness"
)

reference_manifest = load_task_manifest(
    "reference"
)

step_manifest = load_task_manifest(
    "step"
)

check(
    "Asana labels available",
    asana_manifest["asana"].notna().all()
)

check(
    "Supervised correctness labels available",
    correctness_manifest[
        "correctness"
    ].notna().all()
)

check(
    "Supervised correctness asana labels available",
    correctness_manifest[
        "asana"
    ].notna().all()
)

check(
    "Reference asana labels available",
    reference_manifest[
        "asana"
    ].notna().all()
)

print(
    "Asana development records:",
    len(asana_manifest)
)

print(
    "Supervised correctness records:",
    len(correctness_manifest)
)

print(
    "Reference-only records:",
    len(reference_manifest)
)

print(
    "Step development records:",
    len(step_manifest)
)


# ==========================================================
# 9. LOAD EXISTING FEATURE AVAILABILITY
# ==========================================================

print_section(
    "LOADING CACHED FEATURE AVAILABILITY"
)

feature_header = pd.read_csv(
    require_file(FEATURE_FILE),
    nrows=0
)

feature_hash_column = find_column(
    feature_header,
    [
        "sha256",
        "image_sha256"
    ]
)

# Reuse the existing frozen feature schema.

import sys

sys.path.insert(
    0,
    str(ROOT / "src")
)

from frozen_feature_schema import (
    FrozenFeatureSchema
)

schema = FrozenFeatureSchema(
    verify_implementations=True
)

mask_names = list(
    schema.mask_names
)

check(
    "Frozen schema contains 125 masks",
    len(mask_names) == TOTAL_FEATURES
)

check(
    "All availability masks present",
    set(mask_names).issubset(
        feature_header.columns
    )
)

# Stream only identifiers and availability masks.
# Retain development records exclusively.

feature_parts = []

for chunk in pd.read_csv(
    FEATURE_FILE,
    usecols=[
        feature_hash_column,
        *mask_names
    ],
    chunksize=1000,
    low_memory=False
):

    chunk = chunk.rename(columns={
        feature_hash_column: "sha256"
    })

    chunk["sha256"] = normalize_hash(
        chunk["sha256"]
    )

    chunk = chunk[
        chunk["sha256"].isin(
            development_hashes
        )
    ].copy()

    if chunk.empty:
        continue

    masks = chunk[
        mask_names
    ].to_numpy(dtype=float)

    check(
        "Development feature masks binary",
        np.isin(
            masks,
            [0.0, 1.0]
        ).all()
    )

    available = masks.sum(
        axis=1
    ).astype(int)

    part = pd.DataFrame({
        "sha256": chunk["sha256"],
        "feature_record_available": True,
        "available_features": available
    })

    feature_parts.append(part)

if not feature_parts:

    raise RuntimeError(
        "No development feature records found."
    )

feature_availability = pd.concat(
    feature_parts,
    ignore_index=True
)

ensure_unique(
    feature_availability,
    "sha256",
    "complete feature dataset"
)

check(
    "Feature availability within valid range",
    feature_availability[
        "available_features"
    ].between(
        0,
        TOTAL_FEATURES
    ).all()
)

print(
    "Cached development feature records:",
    len(feature_availability)
)


# ==========================================================
# 10. ATTACH FEATURE AVAILABILITY
# ==========================================================

def attach_features(frame):

    result = frame.merge(
        feature_availability,
        on="sha256",
        how="left",
        validate="one_to_one"
    )

    result[
        "feature_record_available"
    ] = result[
        "feature_record_available"
    ].eq(True)

    result["available_features"] = (
        result["available_features"]
        .fillna(0)
        .astype(int)
    )

    result["feature_availability_pct"] = (
        result["available_features"]
        / TOTAL_FEATURES
        * 100
    )

    result["feature_bin"] = (
        feature_bins(
            result["available_features"]
        )
    )

    result["usable_features"] = (
        result["available_features"] > 0
    )

    result["failure_stage"] = np.select(
        [
            ~result[
                "feature_record_available"
            ],

            result[
                "available_features"
            ].eq(0),

            result[
                "available_features"
            ].le(25),

            result[
                "available_features"
            ].le(50)
        ],
        [
            "missing_cached_feature_record",
            "zero_available_features",
            "very_low_feature_availability",
            "low_feature_availability"
        ],
        default="higher_feature_availability"
    )

    return result


asana_audit = attach_features(
    asana_manifest
)

correctness_audit = attach_features(
    correctness_manifest
)

reference_audit = attach_features(
    reference_manifest
)

step_audit = attach_features(
    step_manifest
)

check(
    "All audit records restricted to development",
    all(
        set(frame["sha256"]).issubset(
            development_hashes
        )
        for frame in [
            asana_audit,
            correctness_audit,
            reference_audit,
            step_audit
        ]
    )
)


# ==========================================================
# 11. POSE EXTRACTION COVERAGE ANALYSIS
# ==========================================================

print_section(
    "PER-ASANA EXTRACTION COVERAGE"
)


def summarize_coverage(frame, group_columns):

    summary = (
        frame.groupby(
            group_columns,
            observed=True,
            dropna=False
        )
        .agg(
            total_records=(
                "sha256",
                "size"
            ),

            feature_records=(
                "feature_record_available",
                "sum"
            ),

            usable_records=(
                "usable_features",
                "sum"
            ),

            unique_groups=(
                "similarity_group_id",
                "nunique"
            ),

            mean_available_features=(
                "available_features",
                "mean"
            ),

            median_available_features=(
                "available_features",
                "median"
            )
        )
        .reset_index()
    )

    summary["missing_feature_records"] = (
        summary["total_records"]
        - summary["feature_records"]
    )

    summary["zero_feature_records"] = (
        summary["feature_records"]
        - summary["usable_records"]
    )

    summary["feature_record_coverage"] = (
        summary["feature_records"]
        / summary["total_records"]
    )

    summary["usable_feature_coverage"] = (
        summary["usable_records"]
        / summary["total_records"]
    )

    summary["missing_feature_rate"] = (
        1
        - summary["feature_record_coverage"]
    )

    summary["mean_feature_availability_pct"] = (
        summary["mean_available_features"]
        / TOTAL_FEATURES
        * 100
    )

    return summary


asana_coverage = summarize_coverage(
    asana_audit,
    ["asana"]
)

asana_split_coverage = summarize_coverage(
    asana_audit,
    ["asana", "split"]
)

correctness_coverage = summarize_coverage(
    correctness_audit,
    ["correctness"]
)

conditioned_coverage = summarize_coverage(
    correctness_audit,
    ["asana", "correctness"]
)

reference_coverage = summarize_coverage(
    reference_audit,
    ["asana"]
)

step_known = step_audit[
    step_audit["step"].notna()
    & step_audit["asana"].notna()
].copy()

step_coverage = summarize_coverage(
    step_known,
    [
        "asana",
        "correctness",
        "step"
    ]
)

save_csv(
    asana_coverage,
    "asana_pose_extraction_coverage.csv"
)

save_csv(
    asana_split_coverage,
    "asana_split_extraction_coverage.csv"
)

save_csv(
    correctness_coverage,
    "correctness_extraction_coverage.csv"
)

save_csv(
    conditioned_coverage,
    "asana_conditioned_extraction_coverage.csv"
)

save_csv(
    reference_coverage,
    "reference_asana_extraction_coverage.csv"
)

save_csv(
    step_coverage,
    "step_extraction_coverage.csv"
)

print(
    asana_coverage[
        [
            "asana",
            "total_records",
            "feature_records",
            "missing_feature_records",
            "feature_record_coverage"
        ]
    ].to_string(index=False)
)


# ==========================================================
# 12. FEATURE AVAILABILITY DISTRIBUTION
# ==========================================================

print_section(
    "FEATURE AVAILABILITY ANALYSIS"
)

feature_distribution = (
    asana_audit.groupby(
        [
            "asana",
            "feature_bin"
        ],
        observed=True
    )
    .size()
    .reset_index(name="records")
)

feature_distribution["asana_total"] = (
    feature_distribution.groupby(
        "asana"
    )["records"]
    .transform("sum")
)

feature_distribution["percentage"] = (
    feature_distribution["records"]
    / feature_distribution["asana_total"]
    * 100
)

save_csv(
    feature_distribution,
    "asana_feature_availability_distribution.csv"
)

failure_distribution = (
    asana_audit.groupby(
        [
            "asana",
            "failure_stage"
        ],
        observed=True
    )
    .size()
    .reset_index(name="records")
)

save_csv(
    failure_distribution,
    "asana_failure_stage_distribution.csv"
)


# ==========================================================
# 13. LOAD CACHED VALIDATION PREDICTIONS
# ==========================================================

print_section(
    "CACHED VALIDATION ERROR ANALYSIS"
)


def load_validation_cache(path):

    frame = read_csv(path)

    hash_column = find_column(
        frame,
        [
            "sha256",
            "image_sha256"
        ]
    )

    frame = frame.rename(columns={
        hash_column: "sha256"
    })

    frame["sha256"] = normalize_hash(
        frame["sha256"]
    )

    ensure_unique(
        frame,
        "sha256",
        path.name
    )

    validation_hashes = set(
        development_master.loc[
            development_master["split"]
            .eq("validation"),
            "sha256"
        ]
    )

    check(
        f"{path.name}: validation records only",
        set(frame["sha256"]).issubset(
            validation_hashes
        )
    )

    if "split" in frame.columns:

        check(
            f"{path.name}: validation split labels",
            frame["split"]
            .astype(str)
            .str.lower()
            .eq("validation")
            .all()
        )

    return frame


asana_predictions = load_validation_cache(
    ASANA_VALIDATION_CACHE
)

correctness_predictions = (
    load_validation_cache(
        CORRECTNESS_VALIDATION_CACHE
    )
)


# ==========================================================
# 14. STANDARDIZE ASANA PREDICTIONS
# ==========================================================

actual_asana_column = find_column(
    asana_predictions,
    [
        "actual_asana",
        "asana_name",
        "actual_asana_name"
    ]
)

predicted_asana_column = find_column(
    asana_predictions,
    [
        "optimized_asana",
        "final_asana",
        "predicted_asana"
    ]
)

asana_confidence_column = find_column(
    asana_predictions,
    [
        "selected_asana_confidence",
        "optimized_asana_confidence",
        "asana_confidence"
    ]
)

available_column = find_column(
    asana_predictions,
    [
        "available_features",
        "available_geometric_features"
    ]
)

asana_errors = pd.DataFrame({

    "sha256":
        asana_predictions["sha256"],

    "actual_asana":
        normalize_asana(
            asana_predictions[
                actual_asana_column
            ]
        ),

    "predicted_asana":
        asana_predictions[
            predicted_asana_column
        ].astype(str).str.strip(),

    "confidence":
        pd.to_numeric(
            asana_predictions[
                asana_confidence_column
            ],
            errors="raise"
        ),

    "available_features":
        pd.to_numeric(
            asana_predictions[
                available_column
            ],
            errors="raise"
        )
})

check(
    "Cached actual asana labels valid",
    asana_errors[
        "actual_asana"
    ].notna().all()
)

normalized_predictions = normalize_asana(
    asana_errors["predicted_asana"]
)

asana_errors["covered"] = (
    normalized_predictions.notna()
)

asana_errors["predicted_asana"] = (
    normalized_predictions.fillna(
        "Uncertain"
    )
)

asana_errors["correct"] = (
    asana_errors["covered"]
    & asana_errors["actual_asana"].eq(
        asana_errors["predicted_asana"]
    )
)

asana_errors["high_confidence_error"] = (
    asana_errors["covered"]
    & ~asana_errors["correct"]
    & asana_errors["confidence"].ge(
        HIGH_CONFIDENCE_THRESHOLD
    )
)

asana_errors["feature_bin"] = feature_bins(
    asana_errors["available_features"]
)

asana_errors["error_category"] = np.select(
    [
        ~asana_errors["covered"],
        asana_errors["correct"],
        asana_errors["high_confidence_error"]
    ],
    [
        "abstained",
        "correct",
        "high_confidence_misclassification"
    ],
    default="misclassification"
)


# ==========================================================
# 15. PER-ASANA VALIDATION PERFORMANCE
# ==========================================================

asana_performance = (
    asana_errors.groupby(
        "actual_asana",
        observed=True
    )
    .agg(
        records=("sha256", "size"),
        covered=("covered", "sum"),
        correct=("correct", "sum"),
        high_confidence_errors=(
            "high_confidence_error",
            "sum"
        ),
        mean_available_features=(
            "available_features",
            "mean"
        ),
        mean_confidence=(
            "confidence",
            "mean"
        )
    )
    .reset_index()
    .rename(columns={
        "actual_asana": "asana"
    })
)

asana_performance["accuracy"] = (
    asana_performance["correct"]
    / asana_performance["records"]
)

asana_performance["coverage"] = (
    asana_performance["covered"]
    / asana_performance["records"]
)

asana_performance["covered_accuracy"] = (
    asana_performance["correct"]
    / asana_performance["covered"]
    .replace(0, np.nan)
)

asana_performance["error_rate"] = (
    1 - asana_performance["accuracy"]
)

save_csv(
    asana_performance,
    "asana_validation_error_profile.csv"
)


# ==========================================================
# 16. CONFUSION PAIR ANALYSIS
# ==========================================================

confusion_pairs = (
    asana_errors.loc[
        asana_errors["covered"]
        & ~asana_errors["correct"]
    ]
    .groupby(
        [
            "actual_asana",
            "predicted_asana"
        ],
        observed=True
    )
    .agg(
        errors=("sha256", "size"),
        mean_confidence=(
            "confidence",
            "mean"
        ),
        mean_available_features=(
            "available_features",
            "mean"
        )
    )
    .reset_index()
    .sort_values(
        "errors",
        ascending=False
    )
)

save_csv(
    confusion_pairs,
    "asana_validation_confusion_pairs.csv"
)

save_csv(
    asana_errors[
        asana_errors[
            "high_confidence_error"
        ]
    ],
    "high_confidence_asana_errors.csv"
)


# ==========================================================
# 17. CORRECTNESS VALIDATION ANALYSIS
# ==========================================================

actual_correctness_column = find_column(
    correctness_predictions,
    [
        "actual_correctness",
        "actual_correctness_id",
        "correctness_label"
    ]
)

predicted_correctness_column = find_column(
    correctness_predictions,
    [
        "optimized_correctness",
        "final_correctness",
        "predicted_correctness"
    ]
)

correctness_asana_column = find_column(
    correctness_predictions,
    [
        "actual_asana",
        "asana_name",
        "actual_asana_name"
    ]
)

correctness_confidence_column = find_column(
    correctness_predictions,
    [
        "selected_correctness_confidence",
        "optimized_correctness_confidence",
        "correctness_confidence"
    ]
)

correctness_available_column = find_column(
    correctness_predictions,
    ["available_features"]
)

correctness_errors = pd.DataFrame({

    "sha256":
        correctness_predictions["sha256"],

    "asana":
        normalize_asana(
            correctness_predictions[
                correctness_asana_column
            ]
        ),

    "actual_correctness":
        normalize_correctness(
            correctness_predictions[
                actual_correctness_column
            ]
        ),

    "predicted_correctness":
        normalize_correctness(
            correctness_predictions[
                predicted_correctness_column
            ]
        ).fillna("Uncertain"),

    "confidence":
        pd.to_numeric(
            correctness_predictions[
                correctness_confidence_column
            ],
            errors="raise"
        ),

    "available_features":
        pd.to_numeric(
            correctness_predictions[
                correctness_available_column
            ],
            errors="raise"
        )
})

check(
    "Cached correctness labels valid",
    correctness_errors[
        "actual_correctness"
    ].notna().all()
)

check(
    "Cached correctness asanas valid",
    correctness_errors[
        "asana"
    ].isin(
        SUPPORTED_CORRECTNESS_ASANAS
    ).all()
)

correctness_errors["covered"] = (
    correctness_errors[
        "predicted_correctness"
    ].isin(
        ["Right", "Wrong"]
    )
)

correctness_errors["correct"] = (
    correctness_errors[
        "covered"
    ]
    & correctness_errors[
        "actual_correctness"
    ].eq(
        correctness_errors[
            "predicted_correctness"
        ]
    )
)

correctness_errors["actual_wrong"] = (
    correctness_errors[
        "actual_correctness"
    ].eq("Wrong")
)

correctness_errors["actual_right"] = (
    correctness_errors[
        "actual_correctness"
    ].eq("Right")
)

correctness_errors["false_acceptance"] = (
    correctness_errors["actual_wrong"]
    & correctness_errors[
        "predicted_correctness"
    ].eq("Right")
)

correctness_errors["false_rejection"] = (
    correctness_errors["actual_right"]
    & correctness_errors[
        "predicted_correctness"
    ].eq("Wrong")
)

correctness_errors["high_confidence_error"] = (
    correctness_errors["covered"]
    & ~correctness_errors["correct"]
    & correctness_errors["confidence"].ge(
        HIGH_CONFIDENCE_THRESHOLD
    )
)

correctness_errors["feature_bin"] = (
    feature_bins(
        correctness_errors[
            "available_features"
        ]
    )
)

correctness_performance = (
    correctness_errors.groupby(
        "asana",
        observed=True
    )
    .agg(
        records=("sha256", "size"),
        covered=("covered", "sum"),
        correct=("correct", "sum"),
        actual_wrong=("actual_wrong", "sum"),
        actual_right=("actual_right", "sum"),
        false_acceptances=(
            "false_acceptance",
            "sum"
        ),
        false_rejections=(
            "false_rejection",
            "sum"
        ),
        high_confidence_errors=(
            "high_confidence_error",
            "sum"
        )
    )
    .reset_index()
)

correctness_performance["accuracy"] = (
    correctness_performance["correct"]
    / correctness_performance["records"]
)

correctness_performance["coverage"] = (
    correctness_performance["covered"]
    / correctness_performance["records"]
)

correctness_performance["false_acceptance_rate"] = (
    correctness_performance[
        "false_acceptances"
    ]
    / correctness_performance[
        "actual_wrong"
    ].replace(0, np.nan)
)

correctness_performance["false_rejection_rate"] = (
    correctness_performance[
        "false_rejections"
    ]
    / correctness_performance[
        "actual_right"
    ].replace(0, np.nan)
)

save_csv(
    correctness_performance,
    "correctness_validation_error_profile.csv"
)

save_csv(
    correctness_errors[
        correctness_errors[
            "high_confidence_error"
        ]
    ],
    "high_confidence_correctness_errors.csv"
)


# ==========================================================
# 18. PERFORMANCE BY FEATURE AVAILABILITY
# ==========================================================

def feature_performance(frame, task):

    summary = (
        frame.groupby(
            "feature_bin",
            observed=True
        )
        .agg(
            records=("sha256", "size"),
            covered=("covered", "sum"),
            correct=("correct", "sum"),
            high_confidence_errors=(
                "high_confidence_error",
                "sum"
            )
        )
        .reset_index()
    )

    summary["task"] = task

    summary["accuracy"] = (
        summary["correct"]
        / summary["records"]
    )

    summary["coverage"] = (
        summary["covered"]
        / summary["records"]
    )

    summary["covered_accuracy"] = (
        summary["correct"]
        / summary["covered"]
        .replace(0, np.nan)
    )

    return summary


feature_performance_report = pd.concat(
    [
        feature_performance(
            asana_errors,
            "asana"
        ),

        feature_performance(
            correctness_errors,
            "correctness"
        )
    ],
    ignore_index=True
)

save_csv(
    feature_performance_report,
    "validation_performance_by_feature_bin.csv"
)


# ==========================================================
# 19. STEP-WISE VALIDATION PERFORMANCE
# ==========================================================

step_lookup = step_known[
    [
        "sha256",
        "step"
    ]
].copy()

asana_step_errors = asana_errors.merge(
    step_lookup,
    on="sha256",
    how="inner",
    validate="one_to_one"
)

correctness_step_errors = (
    correctness_errors.merge(
        step_lookup,
        on="sha256",
        how="inner",
        validate="one_to_one"
    )
)

step_asana_performance = (
    asana_step_errors.groupby(
        [
            "actual_asana",
            "step"
        ],
        observed=True
    )
    .agg(
        records=("sha256", "size"),
        correct=("correct", "sum"),
        covered=("covered", "sum")
    )
    .reset_index()
    .rename(columns={
        "actual_asana": "asana"
    })
)

step_asana_performance["accuracy"] = (
    step_asana_performance["correct"]
    / step_asana_performance["records"]
)

step_asana_performance["coverage"] = (
    step_asana_performance["covered"]
    / step_asana_performance["records"]
)

step_correctness_performance = (
    correctness_step_errors.groupby(
        [
            "asana",
            "step"
        ],
        observed=True
    )
    .agg(
        records=("sha256", "size"),
        correct=("correct", "sum"),
        covered=("covered", "sum")
    )
    .reset_index()
)

step_correctness_performance["accuracy"] = (
    step_correctness_performance["correct"]
    / step_correctness_performance["records"]
)

step_correctness_performance["coverage"] = (
    step_correctness_performance["covered"]
    / step_correctness_performance["records"]
)

save_csv(
    step_asana_performance,
    "step_asana_validation_performance.csv"
)

save_csv(
    step_correctness_performance,
    "step_correctness_validation_performance.csv"
)


# ==========================================================
# 20. END-TO-END VALIDATION COVERAGE
# ==========================================================

print_section(
    "END-TO-END VALIDATION COVERAGE"
)

validation_manifest = asana_audit[
    asana_audit["split"].eq(
        "validation"
    )
].copy()

check(
    "Cached asana predictions align with manifest",
    set(asana_errors["sha256"]).issubset(
        set(validation_manifest["sha256"])
    )
)

end_to_end = validation_manifest.merge(
    asana_errors[
        [
            "sha256",
            "actual_asana",
            "predicted_asana",
            "covered",
            "correct"
        ]
    ],
    on="sha256",
    how="left",
    validate="one_to_one"
)

matched = end_to_end[
    "actual_asana"
].notna()

check(
    "Cached labels match manifest labels",
    end_to_end.loc[
        matched,
        "asana"
    ].eq(
        end_to_end.loc[
            matched,
            "actual_asana"
        ]
    ).all()
)

end_to_end["prediction_cached"] = (
    matched
)

end_to_end["covered"] = (
    end_to_end["covered"].eq(True)
)

end_to_end["correct"] = (
    end_to_end["correct"].eq(True)
)

end_to_end_summary = (
    end_to_end.groupby(
        "asana",
        observed=True
    )
    .agg(
        total_validation_images=(
            "sha256",
            "size"
        ),

        feature_records=(
            "feature_record_available",
            "sum"
        ),

        cached_predictions=(
            "prediction_cached",
            "sum"
        ),

        covered_predictions=(
            "covered",
            "sum"
        ),

        correct_predictions=(
            "correct",
            "sum"
        )
    )
    .reset_index()
)

end_to_end_summary[
    "observed_end_to_end_success"
] = (
    end_to_end_summary[
        "correct_predictions"
    ]
    / end_to_end_summary[
        "total_validation_images"
    ]
)

end_to_end_summary[
    "observed_end_to_end_coverage"
] = (
    end_to_end_summary[
        "covered_predictions"
    ]
    / end_to_end_summary[
        "total_validation_images"
    ]
)

save_csv(
    end_to_end_summary,
    "observed_end_to_end_validation.csv"
)


# ==========================================================
# 21. TARGETED RECOVERY PRIORITIZATION
# ==========================================================

print_section(
    "ADAPTIVE RECOVERY PRIORITIZATION"
)

priority = asana_coverage.merge(
    asana_performance[
        [
            "asana",
            "accuracy",
            "coverage",
            "high_confidence_errors"
        ]
    ],
    on="asana",
    how="left"
)

priority["feature_deficit"] = (
    1
    - priority[
        "mean_available_features"
    ] / TOTAL_FEATURES
)

priority["validation_error_rate"] = (
    1 - priority["accuracy"]
)

# Exploratory priority score.
# This is not a model confidence threshold.

priority["recovery_priority_score"] = (
    0.50
    * priority["missing_feature_rate"]

    + 0.30
    * priority["feature_deficit"]

    + 0.20
    * priority[
        "validation_error_rate"
    ]
)

priority["priority"] = np.select(
    [
        priority[
            "recovery_priority_score"
        ].ge(0.50),

        priority[
            "recovery_priority_score"
        ].ge(0.30)
    ],
    [
        "High",
        "Medium"
    ],
    default="Low"
)

priority.loc[
    priority[
        "recovery_priority_score"
    ].isna(),
    "priority"
] = "Insufficient evidence"

priority["reference_only"] = (
    priority["asana"].isin(
        REFERENCE_ONLY_ASANAS
    )
)

priority = priority.sort_values(
    "recovery_priority_score",
    ascending=False,
    na_position="last"
).reset_index(drop=True)

priority["rank"] = np.arange(
    1,
    len(priority) + 1
)

save_csv(
    priority,
    "asana_recovery_priorities.csv"
)

print(
    priority[
        [
            "rank",
            "asana",
            "recovery_priority_score",
            "priority"
        ]
    ].to_string(index=False)
)


# ==========================================================
# 22. RECOVERY EXPERIMENT CANDIDATES
# ==========================================================

# Keep all missing feature records in the audit.
# Phase 12.9.2 will select a bounded sample.

recovery_candidates = asana_audit[
    (
        ~asana_audit[
            "feature_record_available"
        ]
    )
    |
    (
        asana_audit[
            "available_features"
        ].le(25)
    )
].copy()

recovery_candidates = (
    recovery_candidates.merge(
        priority[
            [
                "asana",
                "recovery_priority_score",
                "priority"
            ]
        ],
        on="asana",
        how="left"
    )
)

recovery_candidates[
    "recommended_experiment"
] = np.where(
    ~recovery_candidates[
        "feature_record_available"
    ],
    "verify_baseline_then_pose_recovery",
    "landmark_availability_recovery"
)

recovery_candidates = (
    recovery_candidates.sort_values(
        [
            "recovery_priority_score",
            "available_features"
        ],
        ascending=[
            False,
            True
        ]
    )
)

candidate_path = (
    DATA_DIR
    / "pose_recovery_candidates.csv"
)

recovery_candidates.to_csv(
    candidate_path,
    index=False
)

print(
    "[SAVED] Recovery candidates:",
    len(recovery_candidates)
)

check(
    "Recovery candidates exclude test records",
    recovery_candidates["split"].isin(
        DEVELOPMENT_SPLITS
    ).all()
)


# ==========================================================
# 23. SAVE DETAILED AUDIT RECORDS
# ==========================================================

asana_audit.to_csv(
    DATA_DIR
    / "asana_development_failure_audit.csv",
    index=False
)

correctness_audit.to_csv(
    DATA_DIR
    / "correctness_development_failure_audit.csv",
    index=False
)

step_audit.to_csv(
    DATA_DIR
    / "step_development_failure_audit.csv",
    index=False
)

asana_errors.to_csv(
    DATA_DIR
    / "asana_validation_error_records.csv",
    index=False
)

correctness_errors.to_csv(
    DATA_DIR
    / "correctness_validation_error_records.csv",
    index=False
)


# ==========================================================
# 24. VERIFY FROZEN ARTIFACTS UNCHANGED
# ==========================================================

print_section(
    "FINAL ARTIFACT INTEGRITY"
)

protected_hashes_after = {}

for path in PROTECTED_MODEL_FILES:

    relative = str(
        path.relative_to(ROOT)
    ).replace("\\", "/")

    protected_hashes_after[relative] = (
        sha256_file(path)
    )

check(
    "Deployment artifacts unchanged",
    protected_hashes_before
    == protected_hashes_after
)

integrity_frame = pd.DataFrame(
    integrity_checks
)

save_csv(
    integrity_frame,
    "failure_audit_integrity_checks.csv"
)


# ==========================================================
# 25. OUTPUT ARTIFACT REGISTRY
# ==========================================================

output_hashes = {}

for directory in [
    DATA_DIR,
    REPORT_DIR
]:

    for path in sorted(
        directory.glob("*.csv")
    ):

        relative = str(
            path.relative_to(ROOT)
        ).replace("\\", "/")

        output_hashes[relative] = (
            sha256_file(path)
        )


# ==========================================================
# 26. PHASE 12.9.2 HANDOVER
# ==========================================================

handover = {

    "source_phase": "12.9.1",

    "destination_phase": "12.9.2",

    "destination_task":
        "adaptive_mediapipe_pose_recovery",

    "candidate_manifest": str(
        candidate_path.relative_to(ROOT)
    ).replace("\\", "/"),

    "candidate_records":
        int(len(recovery_candidates)),

    "missing_feature_candidates":
        int(
            (
                ~recovery_candidates[
                    "feature_record_available"
                ]
            ).sum()
        ),

    "maximum_threads": MAXIMUM_THREADS,

    "recommended_initial_sample_limit": 120,

    "recommended_maximum_retries": 2,

    "recommended_recovery_methods": [
        "baseline_reproduction",
        "aspect_preserving_upscaling",
        "contrast_enhancement"
    ],

    "recovery_method_selection_split":
        "train",

    "recovery_method_validation_split":
        "validation",

    "allow_test_records": False,

    "allow_frozen_model_modification": False,

    "require_landmark_coordinate_consistency":
        True,

    "require_original_image_preservation":
        True,

    "require_group_aware_sampling":
        True,

    "require_recovered_prediction_validation":
        True,

    "protected_artifact_sha256":
        protected_hashes_after,

    "audit_artifact_sha256":
        output_hashes,

    "clinical_safety_validated": False,

    "ready_for_phase_12_9_2": True
}

handover_path = save_json(
    handover,
    "adaptive_pose_recovery_handover.json"
)


# ==========================================================
# 27. FINAL AUDIT SUMMARY
# ==========================================================

summary = {

    "phase": "12.9.1",

    "phase_name":
        "Comprehensive Pose Detection and "
        "Classification Failure Audit",

    "created_at_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "development_master_records":
        int(len(development_master)),

    "asana_development_records":
        int(len(asana_audit)),

    "asana_cached_feature_records":
        int(
            asana_audit[
                "feature_record_available"
            ].sum()
        ),

    "asana_missing_feature_records":
        int(
            (
                ~asana_audit[
                    "feature_record_available"
                ]
            ).sum()
        ),

    "asana_feature_record_coverage":
        safe_rate(
            asana_audit[
                "feature_record_available"
            ].sum(),
            len(asana_audit)
        ),

    "asana_usable_feature_records":
        int(
            asana_audit[
                "usable_features"
            ].sum()
        ),

    "mean_available_features":
        float(
            asana_audit[
                "available_features"
            ].mean()
        ),

    "mean_feature_availability_pct":
        float(
            asana_audit[
                "feature_availability_pct"
            ].mean()
        ),

    "correctness_development_records":
        int(len(correctness_audit)),

    "reference_development_records":
        int(len(reference_audit)),

    "step_development_records":
        int(len(step_audit)),

    "step_records_with_known_labels":
        int(len(step_known)),

    "asana_validation_predictions":
        int(len(asana_errors)),

    "correctness_validation_predictions":
        int(len(correctness_errors)),

    "asana_cached_validation_accuracy":
        float(
            asana_errors["correct"].mean()
        ),

    "correctness_cached_validation_accuracy":
        float(
            correctness_errors[
                "correct"
            ].mean()
        ),

    "high_confidence_asana_errors":
        int(
            asana_errors[
                "high_confidence_error"
            ].sum()
        ),

    "high_confidence_correctness_errors":
        int(
            correctness_errors[
                "high_confidence_error"
            ].sum()
        ),

    "correctness_false_acceptances":
        int(
            correctness_errors[
                "false_acceptance"
            ].sum()
        ),

    "correctness_false_rejections":
        int(
            correctness_errors[
                "false_rejection"
            ].sum()
        ),

    "observed_end_to_end_asana_success":
        safe_rate(
            end_to_end["correct"].sum(),
            len(end_to_end)
        ),

    "observed_end_to_end_asana_coverage":
        safe_rate(
            end_to_end["covered"].sum(),
            len(end_to_end)
        ),

    "recovery_candidates":
        int(len(recovery_candidates)),

    "high_priority_asanas":
        priority.loc[
            priority["priority"].eq("High"),
            "asana"
        ].tolist(),

    "top_recovery_priority_asanas":
        priority.head(3)[
            "asana"
        ].tolist(),

    "historically_registered_models_verified":
        verified_registered_models,

    "additional_classifier_fits": 0,

    "additional_preprocessing_fits": 0,

    "additional_calibration_fits": 0,

    "additional_mediapipe_inference_calls": 0,

    "test_prediction_records_analyzed": 0,

    "test_records_used_for_refinement": 0,

    "maximum_threads": MAXIMUM_THREADS,

    "thresholds_modified": False,

    "raw_images_modified": False,

    "frozen_deployment_artifacts_unchanged":
        True,

    "feature_record_absence_is_proxy":
        True,

    "pose_failure_reasons_directly_verified":
        False,

    "independent_subject_evaluation_completed":
        False,

    "clinical_safety_validated":
        False,

    "integrity_checks_total":
        int(len(integrity_frame)),

    "integrity_checks_passed":
        int(
            integrity_frame["passed"].sum()
        ),

    "protected_artifact_sha256":
        protected_hashes_after,

    "output_artifact_sha256":
        output_hashes,

    "handover_sha256":
        sha256_file(handover_path),

    "source_code_sha256": {
        "src/pose_classification_failure_audit.py":
            sha256_file(Path(__file__))
    },

    "wall_time_seconds":
        float(
            time.perf_counter()
            - START_TIME
        ),

    "phase_12_9_1_completed": True,

    "ready_for_phase_12_9_2": True
}

save_json(
    summary,
    "pose_classification_failure_audit_summary.json"
)


# ==========================================================
# 28. FINAL TERMINAL OUTPUT
# ==========================================================

print_section(
    "PHASE 12.9.1 COMPLETED"
)

print(
    "Development records:",
    summary["asana_development_records"]
)

print(
    "Cached feature records:",
    summary["asana_cached_feature_records"]
)

print(
    "Missing feature records:",
    summary["asana_missing_feature_records"]
)

print(
    "Feature record coverage:",
    f"{summary['asana_feature_record_coverage']:.2%}"
)

print(
    "Mean available features:",
    f"{summary['mean_available_features']:.2f}/125"
)

print(
    "Cached validation accuracy:",
    f"{summary['asana_cached_validation_accuracy']:.2%}"
)

print(
    "Observed end-to-end success:",
    f"{summary['observed_end_to_end_asana_success']:.2%}"
)

print(
    "Recovery candidates:",
    summary["recovery_candidates"]
)

print(
    "Top recovery priorities:",
    summary["top_recovery_priority_asanas"]
)

print(
    "Additional classifier fits: 0"
)

print(
    "Additional MediaPipe inference: 0"
)

print(
    "Test records used for refinement: 0"
)

print(
    "Frozen deployment artifacts unchanged: True"
)

print(
    "Execution time:",
    f"{summary['wall_time_seconds']:.2f} seconds"
)

print()
print(
    "[PASS] Ready for Phase 12.9.2"
)

print("=" * 70)
