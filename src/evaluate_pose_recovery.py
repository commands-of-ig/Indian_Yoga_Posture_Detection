"""
Phase 12.9.2 - Adaptive Pose Recovery Evaluation.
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

import cv2
import numpy as np
import pandas as pd

from adaptive_pose_recovery import (
    AdaptivePoseRecovery,
    METHODS
)

from integrated_yoga_inference_engine import (
    IntegratedYogaInferenceEngine
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

AUDIT_DIR = (
    ROOT / "results/reports/refinement/audit"
)

DATA_DIR = (
    ROOT / "data/model_refinement/recovery"
)

REPORT_DIR = (
    ROOT / "results/reports/refinement/recovery"
)

for directory in [DATA_DIR, REPORT_DIR]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

RANDOM_STATE = 42

TRAIN_LIMIT = 80

VALIDATION_LIMIT = 40

MAXIMUM_THREADS = 2

TOTAL_FEATURES = 125

LOW_FEATURE_THRESHOLD = 25

ASANA_NAMES = [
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

SUPPORTED_ASANAS = [
    name for name in ASANA_NAMES
    if name not in [
        "Sarvangasana",
        "Viparita Karani"
    ]
]

START_TIME = time.perf_counter()

integrity_checks = []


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


def check(name, condition):

    passed = bool(condition)

    integrity_checks.append({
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


def read_json(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    with open(
        path,
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


def save_json(data, filename):

    path = REPORT_DIR / filename

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )

    print("[SAVED]", filename)

    return path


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
        "rows"
    )

    return path


def section(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ==========================================================
# 3. VERIFY PHASE 12.9.1
# ==========================================================

section("VERIFYING PREVIOUS AUDIT")

audit_summary = read_json(
    AUDIT_DIR
    / "pose_classification_failure_audit_summary.json"
)

handover = read_json(
    AUDIT_DIR
    / "adaptive_pose_recovery_handover.json"
)

check(
    "Previous audit completed",
    audit_summary.get(
        "phase_12_9_1_completed"
    ) is True
)

check(
    "Recovery handover available",
    handover.get(
        "ready_for_phase_12_9_2"
    ) is True
)

check(
    "Previous audit excluded test refinement",
    audit_summary.get(
        "test_records_used_for_refinement"
    ) == 0
)

check(
    "Previous audit performed no classifier fits",
    audit_summary.get(
        "additional_classifier_fits"
    ) == 0
)

protected_hashes = handover[
    "protected_artifact_sha256"
]

check(
    "Protected artifact registry available",
    len(protected_hashes) >= 4
)

for relative, expected in protected_hashes.items():

    path = ROOT / relative

    check(
        f"Frozen artifact verified: {relative}",
        path.is_file()
        and sha256_file(path).lower()
        == expected.lower()
    )

candidate_path = ROOT / handover[
    "candidate_manifest"
]

candidate_key = candidate_path.relative_to(
    ROOT
).as_posix()

audit_registry = handover[
    "audit_artifact_sha256"
]

check(
    "Recovery candidate manifest registered",
    candidate_key in audit_registry
)

check(
    "Recovery candidate manifest unchanged",
    sha256_file(candidate_path)
    == audit_registry[candidate_key]
)


# ==========================================================
# 4. LOAD DEVELOPMENT CANDIDATES
# ==========================================================

section("LOADING RECOVERY CANDIDATES")

candidates = pd.read_csv(
    candidate_path,
    low_memory=False
)

required = {
    "sha256",
    "similarity_group_id",
    "split",
    "asana",
    "image_path",
    "available_features",
    "feature_record_available"
}

check(
    "Required candidate columns available",
    required.issubset(
        candidates.columns
    )
)

candidates["sha256"] = (
    candidates["sha256"]
    .astype(str)
    .str.strip()
    .str.lower()
)

candidates["split"] = (
    candidates["split"]
    .astype(str)
    .str.lower()
)

check(
    "Only development splits available",
    candidates["split"].isin(
        ["train", "validation"]
    ).all()
)

check(
    "Candidate SHA256 identifiers unique",
    not candidates["sha256"].duplicated().any()
)

check(
    "Candidate group identifiers available",
    candidates[
        "similarity_group_id"
    ].notna().all()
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

master["sha256"] = (
    master["sha256"]
    .astype(str)
    .str.lower()
)

master["split"] = (
    master["split"]
    .astype(str)
    .str.lower()
)

check(
    "Master split identifiers unique",
    not master["sha256"].duplicated().any()
)

check(
    "Master similarity groups isolated",
    master.groupby(
        "similarity_group_id"
    )["split"].nunique().max() == 1
)

master_development = master[
    master["split"].isin(
        ["train", "validation"]
    )
].copy()

alignment = candidates.merge(
    master_development,
    on=[
        "sha256",
        "similarity_group_id",
        "split"
    ],
    how="inner",
    validate="one_to_one"
)

check(
    "All candidates match development assignment",
    len(alignment) == len(candidates)
)

candidates["feature_record_available"] = (
    candidates["feature_record_available"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "1.0"])
)

candidates["candidate_type"] = np.where(
    candidates["feature_record_available"],
    "low_features",
    "missing_cached_features"
)

if "correctness" not in candidates.columns:

    candidates["correctness"] = ""

candidates["correctness"] = (
    candidates["correctness"]
    .fillna("")
    .astype(str)
)


# ==========================================================
# 5. VERIFIED CORRECTNESS LABELS
# ==========================================================

# Do not trust ambiguous correctness labels from the
# asana-only manifest. Reuse the supervised manifest.

label_frames = []

for split in ["train", "validation"]:

    path = (
        ROOT
        / "data/splits/supervised_correctness"
        / f"{split}.csv"
    )

    frame = pd.read_csv(
        path,
        low_memory=False
    )

    label_column = next(
        (
            column
            for column in [
                "correctness",
                "correctness_label",
                "actual_correctness",
                "posture_correctness",
                "label"
            ]
            if column in frame.columns
        ),
        None
    )

    if label_column is not None:

        labels = (
            frame[label_column]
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

    elif "image_path" in frame.columns:

        labels = (
            frame["image_path"]
            .astype(str)
            .str.extract(
                r"(?i)\b(Right|Wrong)\s+Steps?\b",
                expand=False
            )
            .str.title()
        )

    else:

        raise RuntimeError(
            "Supervised correctness labels unavailable."
        )

    label_frames.append(
        pd.DataFrame({
            "sha256": (
                frame["sha256"]
                .astype(str)
                .str.lower()
            ),
            "split": split,
            "verified_correctness": labels
        })
    )

label_registry = pd.concat(
    label_frames,
    ignore_index=True
)

check(
    "Supervised correctness labels unique",
    not label_registry["sha256"].duplicated().any()
)

candidates = candidates.merge(
    label_registry,
    on=["sha256", "split"],
    how="left",
    validate="one_to_one"
)

candidates["verified_correctness"] = (
    candidates["verified_correctness"]
    .fillna("")
)


# ==========================================================
# 6. GROUP-AWARE BALANCED SAMPLING
# ==========================================================

section("GROUP-AWARE SAMPLING")


def select_sample(frame, limit, seed):

    shuffled = frame.sample(
        frac=1,
        random_state=seed
    ).reset_index(drop=True)

    pools = {}

    for key, group in shuffled.groupby(
        ["asana", "candidate_type"],
        sort=True
    ):

        pools[key] = group.to_dict(
            orient="records"
        )

    selected = []

    used_groups = set()

    while len(selected) < limit:

        progress = False

        for key in pools:

            pool = pools[key]

            while pool:

                row = pool.pop()

                group_id = row[
                    "similarity_group_id"
                ]

                if group_id in used_groups:

                    continue

                selected.append(row)

                used_groups.add(group_id)

                progress = True

                break

            if len(selected) >= limit:

                break

        if not progress:

            break

    return pd.DataFrame(
        selected,
        columns=frame.columns
    )


train_sample = select_sample(
    candidates[
        candidates["split"].eq("train")
    ],
    TRAIN_LIMIT,
    RANDOM_STATE
)

validation_sample = select_sample(
    candidates[
        candidates["split"].eq("validation")
    ],
    VALIDATION_LIMIT,
    RANDOM_STATE + 1
)

sample = pd.concat(
    [train_sample, validation_sample],
    ignore_index=True
)

check(
    "Training sample available",
    len(train_sample) > 0
)

check(
    "Validation sample available",
    len(validation_sample) > 0
)

check(
    "Sample size within computational budget",
    len(sample) <= 120
)

check(
    "One image per similarity group",
    not sample[
        "similarity_group_id"
    ].duplicated().any()
)

sample_path = (
    DATA_DIR
    / "pose_recovery_experiment_sample.csv"
)

sample.to_csv(
    sample_path,
    index=False
)

print("Training images:", len(train_sample))

print("Validation images:", len(validation_sample))

print("Total images:", len(sample))

print(
    "Maximum MediaPipe calls:",
    len(sample) * 3
)


# ==========================================================
# 7. LOAD EXISTING FROZEN CLASSIFIERS
# ==========================================================

section("LOADING EXISTING CLASSIFIERS")

engine = IntegratedYogaInferenceEngine.load()

calibration = read_json(
    ROOT
    / "models/optimized"
    / "probability_calibration_parameters.json"
)

decision_policy = read_json(
    ROOT
    / "models/optimized"
    / "optimized_decision_policy.json"
)

configuration = decision_policy[
    "selected_configuration"
]

asana_temperature = float(
    calibration["asana"]["temperature"]
)

correctness_temperature = float(
    calibration["correctness"]["temperature"]
)

check(
    "Calibration temperatures positive",
    asana_temperature > 0
    and correctness_temperature > 0
)

print(
    "Frozen configuration:",
    configuration
)


# ==========================================================
# 8. FROZEN CALIBRATION AND DECISION POLICY
# ==========================================================

def temperature_scale(probabilities, temperature):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    ).reshape(-1)

    if not np.isfinite(probabilities).all():

        raise RuntimeError(
            "Non-finite model probabilities."
        )

    if (
        (probabilities < 0).any()
        or probabilities.sum() <= 0
    ):

        raise RuntimeError(
            "Invalid probability vector."
        )

    positive = probabilities > 0

    logits = np.full(
        probabilities.shape,
        -np.inf
    )

    logits[positive] = (
        np.log(probabilities[positive])
        / temperature
    )

    logits -= np.max(logits)

    scaled = np.exp(logits)

    return scaled / scaled.sum()


def classify_features(feature_vector, available):

    output = {
        "base_asana": "Uncertain",
        "base_asana_confidence": 0.0,
        "base_correctness": "Unavailable",
        "base_correctness_confidence": 0.0,
        "optimized_asana": "Uncertain",
        "optimized_asana_confidence": 0.0,
        "optimized_correctness": "Unavailable",
        "optimized_correctness_confidence": 0.0,
        "model_inference_ms": 0.0
    }

    if feature_vector is None or available == 0:

        return output

    start = time.perf_counter()

    matrix = np.asarray(
        feature_vector,
        dtype=float
    ).reshape(1, -1)

    if matrix.shape[1] != 250:

        raise RuntimeError(
            f"Expected 250 predictors: {matrix.shape}"
        )

    prediction = engine.predict_batch(
        matrix,
        include_probabilities=True
    )

    asana = prediction["asana"]

    correctness = prediction["correctness"]

    asana_id = int(
        asana["predicted_ids"][0]
    )

    if asana_id < 0:

        output["model_inference_ms"] = (
            time.perf_counter() - start
        ) * 1000

        return output

    asana_name = ASANA_NAMES[asana_id]

    asana_probabilities = np.asarray(
        asana["probabilities"][0],
        dtype=float
    )

    calibrated_asana = temperature_scale(
        asana_probabilities,
        asana_temperature
    )

    output["base_asana"] = asana_name

    output["base_asana_confidence"] = float(
        asana_probabilities[asana_id]
    )

    output["optimized_asana_confidence"] = float(
        calibrated_asana[asana_id]
    )

    asana_accepted = (
        available >= configuration[
            "minimum_available_features"
        ]
        and calibrated_asana[asana_id]
        >= configuration[
            "asana_confidence_threshold"
        ]
    )

    if asana_accepted:

        output["optimized_asana"] = asana_name

    correctness_id = int(
        correctness["predicted_ids"][0]
    )

    if correctness_id in [0, 1]:

        correctness_names = ["Wrong", "Right"]

        correctness_probabilities = np.asarray(
            correctness["probabilities"][0],
            dtype=float
        )

        calibrated_correctness = temperature_scale(
            correctness_probabilities,
            correctness_temperature
        )

        output["base_correctness"] = (
            correctness_names[correctness_id]
        )

        output["base_correctness_confidence"] = float(
            correctness_probabilities[correctness_id]
        )

        output[
            "optimized_correctness_confidence"
        ] = float(
            calibrated_correctness[correctness_id]
        )

        if (
            asana_accepted
            and asana_name in SUPPORTED_ASANAS
        ):

            threshold = (
                configuration[
                    "right_probability_threshold"
                ]
                if correctness_id == 1
                else configuration[
                    "wrong_probability_threshold"
                ]
            )

            if (
                calibrated_correctness[correctness_id]
                >= threshold
            ):

                output["optimized_correctness"] = (
                    correctness_names[correctness_id]
                )

            else:

                output[
                    "optimized_correctness"
                ] = "Uncertain"

    output["model_inference_ms"] = (
        time.perf_counter() - start
    ) * 1000

    return output


# ==========================================================
# 9. CHECKPOINT CONFIGURATION
# ==========================================================

section("PREPARING CHECKPOINT")

checkpoint_path = (
    DATA_DIR
    / "pose_recovery_checkpoint.csv"
)

checkpoint_metadata_path = (
    DATA_DIR
    / "pose_recovery_checkpoint_metadata.json"
)

fingerprint = {
    "sample_sha256": sha256_file(sample_path),
    "candidate_sha256": sha256_file(candidate_path),
    "protected_artifacts": protected_hashes,
    "recovery_engine_sha256": sha256_file(
        ROOT / "src/adaptive_pose_recovery.py"
    ),
    "evaluation_script_sha256": sha256_file(
        Path(__file__)
    ),
    "pose_model_sha256": sha256_file(
        ROOT
        / "models/mediapipe/pose_landmarker_full.task"
    )
}

records = []

completed_hashes = set()

if (
    checkpoint_path.exists()
    and checkpoint_metadata_path.exists()
):

    previous_fingerprint = read_json(
        checkpoint_metadata_path
    )

    if previous_fingerprint != fingerprint:

        raise RuntimeError(
            "Checkpoint configuration changed. "
            "Archive the old checkpoint files "
            "before starting a new experiment."
        )

    previous = pd.read_csv(
        checkpoint_path,
        keep_default_na=False
    )

    for image_hash, group in previous.groupby(
        "sha256"
    ):

        if (
            len(group) == 3
            and set(group["method_id"]) == set(METHODS)
        ):

            records.extend(
                group.to_dict(
                    orient="records"
                )
            )

            completed_hashes.add(image_hash)

    print(
        "Resuming completed images:",
        len(completed_hashes)
    )

else:

    with open(
        checkpoint_metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            fingerprint,
            file,
            indent=4
        )


def save_checkpoint():

    temporary = checkpoint_path.with_suffix(
        ".tmp"
    )

    pd.DataFrame(records).to_csv(
        temporary,
        index=False
    )

    temporary.replace(
        checkpoint_path
    )


# ==========================================================
# 10. IMAGE LOADING
# ==========================================================

def load_image(row):

    source = Path(
        str(row["image_path"])
    )

    if not source.is_absolute():

        source = ROOT / source

    if not source.is_file():

        raise FileNotFoundError(source)

    if sha256_file(source) != row["sha256"]:

        raise RuntimeError(
            f"Original image hash mismatch: {source}"
        )

    image = cv2.imdecode(
        np.fromfile(
            str(source),
            dtype=np.uint8
        ),
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise RuntimeError(
            f"Unable to decode image: {source}"
        )

    return image


# ==========================================================
# 11. EXECUTE CONTROLLED RECOVERY EXPERIMENT
# ==========================================================

section("EXECUTING ADAPTIVE POSE RECOVERY")

unreadable_records = []

new_mediapipe_calls = 0

with AdaptivePoseRecovery() as recovery:

    for index, row in enumerate(
        sample.to_dict(orient="records"),
        start=1
    ):

        image_hash = row["sha256"]

        if image_hash in completed_hashes:

            continue

        try:

            image = load_image(row)

        except Exception as error:

            unreadable_records.append({
                "sha256": image_hash,
                "asana": row["asana"],
                "split": row["split"],
                "error": str(error)
            })

            print(
                "[SKIP]",
                row["asana"],
                str(error)
            )

            continue

        image_records = []

        for result in recovery.evaluate_methods(
            image
        ):

            prediction = classify_features(
                result["feature_vector"],
                result["available_features"]
            )

            actual_correctness = row[
                "verified_correctness"
            ]

            record = {
                "sha256": image_hash,
                "similarity_group_id": row[
                    "similarity_group_id"
                ],
                "split": row["split"],
                "actual_asana": row["asana"],
                "actual_correctness": actual_correctness,
                "candidate_type": row[
                    "candidate_type"
                ],
                "cached_available_features": int(
                    row["available_features"]
                ),
                "method_id": result["method_id"],
                "method_name": result["method_name"],
                "pose_detected": result[
                    "pose_detected"
                ],
                "reliable_image_landmarks": result[
                    "reliable_image_landmarks"
                ],
                "reliable_world_landmarks": result[
                    "reliable_world_landmarks"
                ],
                "available_features": result[
                    "available_features"
                ],
                "feature_availability_pct": result[
                    "feature_availability_pct"
                ],
                "transform_ms": result[
                    "transform_ms"
                ],
                "mediapipe_ms": result[
                    "mediapipe_ms"
                ],
                "feature_extraction_ms": result[
                    "feature_extraction_ms"
                ],
                "pose_processing_ms": result[
                    "total_processing_ms"
                ],
                "status": result["status"]
            }

            record.update(prediction)

            record["total_processing_ms"] = (
                record["pose_processing_ms"]
                + record["model_inference_ms"]
            )

            record["asana_correct"] = (
                record["optimized_asana"]
                == row["asana"]
            )

            record["asana_covered"] = (
                record["optimized_asana"]
                != "Uncertain"
            )

            record["correctness_label_available"] = (
                actual_correctness in [
                    "Right",
                    "Wrong"
                ]
            )

            record["correctness_correct"] = (
                record["correctness_label_available"]
                and record["optimized_correctness"]
                == actual_correctness
            )

            record["joint_correct"] = (
                record["asana_correct"]
                and record["correctness_correct"]
            )

            record["false_acceptance"] = (
                actual_correctness == "Wrong"
                and record["optimized_correctness"]
                == "Right"
            )

            image_records.append(record)

        records.extend(image_records)

        completed_hashes.add(image_hash)

        save_checkpoint()

        print(
            f"[{index}/{len(sample)}]",
            row["split"],
            row["asana"],
            "| Features:",
            [
                item["available_features"]
                for item in image_records
            ]
        )

    new_mediapipe_calls = (
        recovery.inference_calls
    )

if not records:

    raise RuntimeError(
        "No recovery experiment records generated."
    )

results = pd.DataFrame(records)

boolean_columns = [
    "pose_detected",
    "asana_correct",
    "asana_covered",
    "correctness_label_available",
    "correctness_correct",
    "joint_correct",
    "false_acceptance"
]

for column in boolean_columns:

    results[column] = (
        results[column]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "1.0"])
    )

check(
    "All evaluated images have three methods",
    results.groupby(
        "sha256"
    )["method_id"].nunique().eq(3).all()
)

check(
    "Experiment contains no test records",
    results["split"].isin(
        ["train", "validation"]
    ).all()
)

check(
    "Experiment contains no duplicate method records",
    not results.duplicated(
        ["sha256", "method_id"]
    ).any()
)

save_csv(
    results,
    "pose_recovery_experiment_records.csv"
)

save_csv(
    pd.DataFrame(
        unreadable_records,
        columns=[
            "sha256",
            "asana",
            "split",
            "error"
        ]
    ),
    "unreadable_recovery_images.csv"
)


# ==========================================================
# 12. BASELINE COMPARISON
# ==========================================================

section("COMPARING RECOVERY METHODS")

baseline = results[
    results["method_id"].eq("PR001")
][
    [
        "sha256",
        "pose_detected",
        "available_features",
        "asana_correct",
        "joint_correct"
    ]
].rename(columns={
    "pose_detected": "baseline_pose_detected",
    "available_features": "baseline_features",
    "asana_correct": "baseline_asana_correct",
    "joint_correct": "baseline_joint_correct"
})

comparison = results.merge(
    baseline,
    on="sha256",
    how="left",
    validate="many_to_one"
)

comparison["pose_recovered"] = (
    ~comparison["baseline_pose_detected"]
    & comparison["pose_detected"]
)

comparison["pose_lost"] = (
    comparison["baseline_pose_detected"]
    & ~comparison["pose_detected"]
)

comparison["feature_gain"] = (
    comparison["available_features"]
    - comparison["baseline_features"]
)

comparison["asana_error_recovered"] = (
    ~comparison["baseline_asana_correct"]
    & comparison["asana_correct"]
)

comparison["asana_regression"] = (
    comparison["baseline_asana_correct"]
    & ~comparison["asana_correct"]
)

comparison["baseline_failure"] = (
    ~comparison["baseline_pose_detected"]
)

comparison["actual_wrong"] = (
    comparison["actual_correctness"].eq(
        "Wrong"
    )
)

comparison["baseline_low_quality"] = (
    ~comparison["baseline_pose_detected"]
    | comparison["baseline_features"].le(
        LOW_FEATURE_THRESHOLD
    )
)

save_csv(
    comparison,
    "paired_pose_recovery_comparison.csv"
)


# ==========================================================
# 13. METHOD PERFORMANCE SUMMARY
# ==========================================================

def summarize(frame, group_columns):

    summary = (
        frame.groupby(
            group_columns,
            observed=True
        )
        .agg(
            records=("sha256", "size"),
            poses_detected=("pose_detected", "sum"),
            poses_recovered=("pose_recovered", "sum"),
            poses_lost=("pose_lost", "sum"),
            baseline_failures=("baseline_failure", "sum"),
            mean_available_features=(
                "available_features", "mean"
            ),
            mean_feature_gain=("feature_gain", "mean"),
            asana_correct=("asana_correct", "sum"),
            asana_covered=("asana_covered", "sum"),
            asana_errors_recovered=(
                "asana_error_recovered", "sum"
            ),
            asana_regressions=(
                "asana_regression", "sum"
            ),
            correctness_labeled=(
                "correctness_label_available", "sum"
            ),
            correctness_correct=(
                "correctness_correct", "sum"
            ),
            joint_correct=("joint_correct", "sum"),
            actual_wrong=("actual_wrong", "sum"),
            false_acceptances=(
                "false_acceptance", "sum"
            ),
            mean_processing_ms=(
                "total_processing_ms", "mean"
            ),
            p95_processing_ms=(
                "total_processing_ms",
                lambda values: values.quantile(0.95)
            )
        )
        .reset_index()
    )

    summary["pose_detection_rate"] = (
        summary["poses_detected"]
        / summary["records"]
    )

    summary["pose_recovery_rate"] = (
        summary["poses_recovered"]
        / summary["baseline_failures"].replace(
            0, np.nan
        )
    )

    summary["asana_accuracy"] = (
        summary["asana_correct"]
        / summary["records"]
    )

    summary["asana_coverage"] = (
        summary["asana_covered"]
        / summary["records"]
    )

    summary["correctness_accuracy"] = (
        summary["correctness_correct"]
        / summary["correctness_labeled"].replace(
            0, np.nan
        )
    )

    summary["joint_accuracy"] = (
        summary["joint_correct"]
        / summary["correctness_labeled"].replace(
            0, np.nan
        )
    )

    summary["false_acceptance_rate"] = (
        summary["false_acceptances"]
        / summary["actual_wrong"].replace(
            0, np.nan
        )
    )

    return summary


method_summary = summarize(
    comparison,
    ["split", "method_id"]
)

asana_summary = summarize(
    comparison,
    [
        "split",
        "actual_asana",
        "method_id"
    ]
)

candidate_summary = summarize(
    comparison,
    [
        "split",
        "candidate_type",
        "method_id"
    ]
)

save_csv(
    method_summary,
    "pose_recovery_method_summary.csv"
)

save_csv(
    asana_summary,
    "asana_pose_recovery_summary.csv"
)

save_csv(
    candidate_summary,
    "candidate_type_recovery_summary.csv"
)


# ==========================================================
# 14. SIMULATE CONDITIONAL RECOVERY POLICIES
# ==========================================================

section("EVALUATING CONDITIONAL RECOVERY")

# Selection is based on observable feature availability.
# Actual labels are never used to choose a prediction
# for an individual image.

policies = []

for image_hash, group in comparison.groupby(
    "sha256",
    sort=False
):

    method_rows = {
        row["method_id"]: row
        for row in group.to_dict(
            orient="records"
        )
    }

    original = method_rows["PR001"]

    for policy_id, retry_method in [
        ("AP000", None),
        ("AP001", "PR002"),
        ("AP002", "PR003")
    ]:

        chosen = original.copy()

        attempted_retry = False

        latency = float(
            original["total_processing_ms"]
        )

        if (
            retry_method is not None
            and original["baseline_low_quality"]
        ):

            retry = method_rows[retry_method]

            attempted_retry = True

            latency += float(
                retry["total_processing_ms"]
            )

            # Keep the original on equal feature count.
            if (
                retry["available_features"]
                > original["available_features"]
            ):

                chosen = retry.copy()

        chosen["policy_id"] = policy_id

        chosen["selected_method"] = (
            chosen["method_id"]
        )

        chosen["retry_attempted"] = (
            attempted_retry
        )

        chosen["total_processing_ms"] = latency

        policies.append(chosen)

policy_records = pd.DataFrame(policies)

policy_summary = summarize(
    policy_records,
    ["split", "policy_id"]
)

save_csv(
    policy_records,
    "conditional_recovery_policy_records.csv"
)

save_csv(
    policy_summary,
    "conditional_recovery_policy_summary.csv"
)


# ==========================================================
# 15. TRAINING-ONLY POLICY SELECTION
# ==========================================================

section("SELECTING PROVISIONAL RECOVERY POLICY")

training_policies = policy_summary[
    policy_summary["split"].eq("train")
].copy()

check(
    "All policies evaluated on training sample",
    set(training_policies["policy_id"])
    == {"AP000", "AP001", "AP002"}
)

baseline_policy = training_policies[
    training_policies["policy_id"].eq("AP000")
].iloc[0]

# Conservative constraints:
# Do not increase observed false acceptances.
# Do not reduce observed joint-correct predictions.
# Do not reduce observed asana-correct predictions.

training_policies["eligible"] = (
    training_policies["false_acceptances"].le(
        baseline_policy["false_acceptances"]
    )
    & training_policies["joint_correct"].ge(
        baseline_policy["joint_correct"]
    )
    & training_policies["asana_correct"].ge(
        baseline_policy["asana_correct"]
    )
)

eligible = training_policies[
    training_policies["eligible"]
].copy()

eligible = eligible.sort_values(
    [
        "asana_accuracy",
        "joint_correct",
        "pose_detection_rate",
        "mean_processing_ms",
        "policy_id"
    ],
    ascending=[
        False,
        False,
        False,
        True,
        True
    ]
)

selected_policy = str(
    eligible.iloc[0]["policy_id"]
)

save_csv(
    training_policies,
    "training_recovery_policy_selection.csv"
)

print(
    "Training-selected policy:",
    selected_policy
)


# ==========================================================
# 16. VALIDATION EVALUATION
# ==========================================================

validation_policies = policy_summary[
    policy_summary["split"].eq("validation")
].copy()

check(
    "Validation policy results available",
    set(validation_policies["policy_id"])
    == {"AP000", "AP001", "AP002"}
)

validation_baseline = validation_policies[
    validation_policies["policy_id"].eq(
        "AP000"
    )
].iloc[0]

validation_selected = validation_policies[
    validation_policies["policy_id"].eq(
        selected_policy
    )
].iloc[0]

validation_improvement = {
    "pose_detection_rate_change": float(
        validation_selected["pose_detection_rate"]
        - validation_baseline["pose_detection_rate"]
    ),
    "mean_feature_gain": float(
        validation_selected["mean_available_features"]
        - validation_baseline["mean_available_features"]
    ),
    "asana_accuracy_change": float(
        validation_selected["asana_accuracy"]
        - validation_baseline["asana_accuracy"]
    ),
    "joint_correct_change": int(
        validation_selected["joint_correct"]
        - validation_baseline["joint_correct"]
    ),
    "false_acceptance_count_change": int(
        validation_selected["false_acceptances"]
        - validation_baseline["false_acceptances"]
    ),
    "mean_latency_change_ms": float(
        validation_selected["mean_processing_ms"]
        - validation_baseline["mean_processing_ms"]
    )
}

validation_constraints_satisfied = (
    validation_selected["asana_correct"]
    >= validation_baseline["asana_correct"]
    and validation_selected["joint_correct"]
    >= validation_baseline["joint_correct"]
    and validation_selected["false_acceptances"]
    <= validation_baseline["false_acceptances"]
)

recovery_benefit_observed = (
    validation_improvement[
        "pose_detection_rate_change"
    ] > 0
    or validation_improvement[
        "asana_accuracy_change"
    ] > 0
    or validation_improvement[
        "joint_correct_change"
    ] > 0
)

recommend_recovery = bool(
    selected_policy != "AP000"
    and validation_constraints_satisfied
    and recovery_benefit_observed
)

print(
    "Validation constraints satisfied:",
    validation_constraints_satisfied
)

print(
    "Recovery benefit observed:",
    recovery_benefit_observed
)

print(
    "Recommend further recovery validation:",
    recommend_recovery
)


# ==========================================================
# 17. INTEGRITY VERIFICATION
# ==========================================================

section("FINAL INTEGRITY VERIFICATION")

for relative, expected in protected_hashes.items():

    check(
        f"Frozen artifact unchanged: {relative}",
        sha256_file(ROOT / relative).lower()
        == expected.lower()
    )

check(
    "Pose model unchanged",
    sha256_file(
        ROOT
        / "models/mediapipe/pose_landmarker_full.task"
    ) == fingerprint["pose_model_sha256"]
)

check(
    "Experimental image limit respected",
    results["sha256"].nunique() <= 120
)

check(
    "MediaPipe inference budget respected",
    len(results) <= 360
)

integrity_frame = pd.DataFrame(
    integrity_checks
)

save_csv(
    integrity_frame,
    "pose_recovery_integrity_checks.csv"
)


# ==========================================================
# 18. ARTIFACT REGISTRY
# ==========================================================

output_hashes = {}

for path in sorted(
    REPORT_DIR.glob("*.csv")
):

    output_hashes[
        path.relative_to(ROOT).as_posix()
    ] = sha256_file(path)

output_hashes[
    sample_path.relative_to(ROOT).as_posix()
] = sha256_file(sample_path)


# ==========================================================
# 19. RECOVERY HANDOVER
# ==========================================================

next_handover = {
    "source_phase": "12.9.2",
    "destination_phase": "12.9.3",
    "destination_task": (
        "landmark_reliability_and_input_quality_gating"
    ),
    "training_selected_policy": selected_policy,
    "validation_constraints_satisfied": bool(
        validation_constraints_satisfied
    ),
    "recovery_benefit_observed": bool(
        recovery_benefit_observed
    ),
    "recommend_further_recovery_validation": (
        recommend_recovery
    ),
    "provisional_fallback_feature_threshold": (
        LOW_FEATURE_THRESHOLD
    ),
    "validation_improvement": (
        validation_improvement
    ),
    "maximum_threads": MAXIMUM_THREADS,
    "allow_test_records": False,
    "allow_frozen_model_modification": False,
    "recovery_policy_deployed": False,
    "require_reliability_gating": True,
    "require_baseline_inference_parity_check": True,
    "require_normal_quality_control_images": True,
    "protected_artifact_sha256": protected_hashes,
    "recovery_artifact_sha256": output_hashes,
    "clinical_safety_validated": False,
    "ready_for_phase_12_9_3": True
}

handover_path = save_json(
    next_handover,
    "input_quality_gating_handover.json"
)


# ==========================================================
# 20. FINAL SUMMARY
# ==========================================================

summary = {
    "phase": "12.9.2",
    "phase_name": (
        "Adaptive MediaPipe Pose Recovery Experiments"
    ),
    "created_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "candidate_records": int(len(candidates)),
    "sampled_images": int(len(sample)),
    "evaluated_images": int(
        results["sha256"].nunique()
    ),
    "evaluated_training_images": int(
        results.loc[
            results["split"].eq("train"),
            "sha256"
        ].nunique()
    ),
    "evaluated_validation_images": int(
        results.loc[
            results["split"].eq("validation"),
            "sha256"
        ].nunique()
    ),
    "unreadable_images_this_run": int(
        len(unreadable_records)
    ),
    "recovery_methods": METHODS,
    "experimental_method_records": int(
        len(results)
    ),
    "new_mediapipe_inference_calls_this_run": int(
        new_mediapipe_calls
    ),
    "maximum_experimental_images": 120,
    "maximum_retries_per_image": 2,
    "maximum_threads": MAXIMUM_THREADS,
    "training_selected_policy": selected_policy,
    "validation_baseline_pose_detection_rate": float(
        validation_baseline["pose_detection_rate"]
    ),
    "validation_selected_pose_detection_rate": float(
        validation_selected["pose_detection_rate"]
    ),
    "validation_baseline_asana_accuracy": float(
        validation_baseline["asana_accuracy"]
    ),
    "validation_selected_asana_accuracy": float(
        validation_selected["asana_accuracy"]
    ),
    "validation_baseline_mean_features": float(
        validation_baseline["mean_available_features"]
    ),
    "validation_selected_mean_features": float(
        validation_selected["mean_available_features"]
    ),
    "validation_improvement": (
        validation_improvement
    ),
    "validation_constraints_satisfied": bool(
        validation_constraints_satisfied
    ),
    "recovery_benefit_observed": bool(
        recovery_benefit_observed
    ),
    "recommend_further_recovery_validation": (
        recommend_recovery
    ),
    "additional_classifier_fits": 0,
    "additional_preprocessing_fits": 0,
    "additional_calibration_fits": 0,
    "test_records_used_for_refinement": 0,
    "raw_images_modified": False,
    "thresholds_modified": False,
    "frozen_deployment_artifacts_unchanged": True,
    "recovery_policy_deployed": False,
    "baseline_inference_parity_verified": False,
    "normal_quality_control_evaluated": False,
    "independent_subject_evaluation_completed": False,
    "clinical_safety_validated": False,
    "integrity_checks_total": int(
        len(integrity_frame)
    ),
    "integrity_checks_passed": int(
        integrity_frame["passed"].sum()
    ),
    "protected_artifact_sha256": protected_hashes,
    "output_artifact_sha256": output_hashes,
    "handover_sha256": sha256_file(
        handover_path
    ),
    "source_code_sha256": {
        "src/adaptive_pose_recovery.py": (
            fingerprint["recovery_engine_sha256"]
        ),
        "src/evaluate_pose_recovery.py": (
            fingerprint["evaluation_script_sha256"]
        )
    },
    "wall_time_seconds": float(
        time.perf_counter() - START_TIME
    ),
    "phase_12_9_2_completed": True,
    "ready_for_phase_12_9_3": True
}

save_json(
    summary,
    "adaptive_pose_recovery_summary.json"
)


# ==========================================================
# 21. TERMINAL REPORT
# ==========================================================

section("PHASE 12.9.2 COMPLETED")

print(
    "Evaluated images:",
    summary["evaluated_images"]
)

print(
    "Method evaluations:",
    summary["experimental_method_records"]
)

print(
    "Selected policy:",
    selected_policy
)

print(
    "Baseline validation detection:",
    f"{validation_baseline['pose_detection_rate']:.2%}"
)

print(
    "Selected validation detection:",
    f"{validation_selected['pose_detection_rate']:.2%}"
)

print(
    "Baseline validation asana accuracy:",
    f"{validation_baseline['asana_accuracy']:.2%}"
)

print(
    "Selected validation asana accuracy:",
    f"{validation_selected['asana_accuracy']:.2%}"
)

print(
    "Mean feature gain:",
    round(
        validation_improvement["mean_feature_gain"],
        2
    )
)

print(
    "Additional classifier fits: 0"
)

print(
    "Test records used: 0"
)

print(
    "Recovery deployed: False"
)

print(
    "Execution time:",
    round(
        summary["wall_time_seconds"],
        2
    ),
    "seconds"
)

print()
print("[PASS] Ready for Phase 12.9.3")