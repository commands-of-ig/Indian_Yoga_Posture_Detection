
# ============================================================
# PHASE 6: COMPLETE POSE LANDMARK EXTRACTION
# ============================================================

import os
import json
import hashlib
import argparse

import numpy as np
import pandas as pd
import mediapipe as mp

from tqdm import tqdm

from pose_estimator import PoseEstimator

from config import (
    PROJECT_ROOT,
    SIMILARITY_GROUPS_PATH,
    MASTER_SPLIT_PATH,
    SPLIT_MANIFESTS,
    POSE_MODEL_PATH,
    POSE_LANDMARKS_PATH,
    POSE_WORLD_LANDMARKS_PATH,
    POSE_FAILURES_PATH,
    POSE_CHECKPOINT_PATH,
    POSE_CHECKPOINT_METADATA_PATH,
    POSE_EXTRACTION_SUMMARY_PATH,
    POSE_DETECTION_BY_CLASS_PATH,
    LANDMARK_VISIBILITY_REPORT_PATH,
    POSE_LANDMARK_NAMES,
    LANDMARK_ATTRIBUTES,
    NUM_POSES,
    NUM_POSE_LANDMARKS,
    MIN_POSE_DETECTION_CONFIDENCE,
    MIN_POSE_PRESENCE_CONFIDENCE,
    LANDMARK_VISIBILITY_THRESHOLD,
    LANDMARK_PRESENCE_THRESHOLD,
    CHECKPOINT_INTERVAL
)


# ============================================================
# 1. FILE HASHING
# ============================================================

def file_hash(path):

    sha = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            sha.update(chunk)

    return sha.hexdigest()


# ============================================================
# 2. LOAD MASTER DATASET
# ============================================================

def load_master_dataset():

    groups = pd.read_csv(
        SIMILARITY_GROUPS_PATH,
        dtype={"sha256": "string"}
    )

    splits = pd.read_csv(
        MASTER_SPLIT_PATH,
        dtype={"sha256": "string"}
    )

    assert groups["sha256"].is_unique
    assert splits["sha256"].is_unique

    assert set(groups["sha256"]) == set(
        splits["sha256"]
    )

    master = groups[
        [
            "sha256",
            "image_path",
            "similarity_group_id"
        ]
    ].merge(

        splits[
            [
                "sha256",
                "similarity_group_id",
                "split"
            ]
        ],

        on=[
            "sha256",
            "similarity_group_id"
        ],

        how="inner",

        validate="one_to_one"
    )

    assert len(master) == len(groups)

    assert master["split"].isin(
        ["train", "validation", "test"]
    ).all()

    return master.sort_values(
        "sha256"
    ).reset_index(drop=True)


# ============================================================
# 3. CHECKPOINT METADATA
# ============================================================

def prepare_checkpoint():

    metadata = {

        "schema_version": 1,

        "mediapipe_version": mp.__version__,

        "model_sha256": file_hash(
            POSE_MODEL_PATH
        ),

        "master_split_sha256": file_hash(
            MASTER_SPLIT_PATH
        ),

        "similarity_groups_sha256": file_hash(
            SIMILARITY_GROUPS_PATH
        ),

        "num_poses": NUM_POSES,

        "num_landmarks": NUM_POSE_LANDMARKS,

        "landmark_attributes": LANDMARK_ATTRIBUTES,

        "detection_confidence":
            MIN_POSE_DETECTION_CONFIDENCE,

        "presence_confidence":
            MIN_POSE_PRESENCE_CONFIDENCE,

        "visibility_threshold":
            LANDMARK_VISIBILITY_THRESHOLD,

        "landmark_presence_threshold":
            LANDMARK_PRESENCE_THRESHOLD
    }

    if POSE_CHECKPOINT_METADATA_PATH.exists():

        with open(
            POSE_CHECKPOINT_METADATA_PATH,
            encoding="utf-8"
        ) as file:

            existing = json.load(file)

        if existing != metadata:

            raise RuntimeError(
                "Checkpoint settings have changed. "
                "Do not reuse this checkpoint with "
                "a different extraction configuration."
            )

    else:

        if POSE_CHECKPOINT_PATH.exists():

            raise RuntimeError(
                "Checkpoint exists without metadata."
            )

        with open(
            POSE_CHECKPOINT_METADATA_PATH,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )


# ============================================================
# 4. LOAD EXISTING CHECKPOINT
# ============================================================

def load_checkpoint():

    records = {}

    if not POSE_CHECKPOINT_PATH.exists():

        return records

    # Binary mode allows recovery of an incomplete
    # final line after an unexpected interruption.

    with open(
        POSE_CHECKPOINT_PATH,
        "rb+"
    ) as file:

        while True:

            position = file.tell()

            line = file.readline()

            if not line:
                break

            if not line.endswith(b"\n"):

                print(
                    "Recovering incomplete checkpoint line."
                )

                file.seek(position)
                file.truncate()
                break

            try:

                record = json.loads(
                    line.decode("utf-8")
                )

            except json.JSONDecodeError as error:

                raise RuntimeError(
                    "Corrupted checkpoint record."
                ) from error

            records[record["sha256"]] = record

    return records


# ============================================================
# 5. EXTRACT ONE IMAGE
# ============================================================

def process_image(estimator, row):

    record = {

        "sha256": str(row.sha256),

        "image_path": str(row.image_path),

        "similarity_group_id": str(
            row.similarity_group_id
        ),

        "split": str(row.split)
    }

    image_path = PROJECT_ROOT / row.image_path

    try:

        if not image_path.exists():

            raise FileNotFoundError(
                image_path
            )

        result = estimator.detect_image(
            image_path
        )

        record.update(result)

        if record["success"]:

            record["normalized"] = (
                record["normalized"].tolist()
            )

            record["world"] = (
                record["world"].tolist()
            )

    except Exception as error:

        record.update({

            "success": False,

            "reason": type(error).__name__,

            "error": str(error)
        })

    return record


# ============================================================
# 6. RESUMABLE DATASET EXTRACTION
# ============================================================

def extract_dataset(
    master,
    records,
    limit=None,
    retry_failures=False
):

    pending = master[
        ~master["sha256"].isin(records)
    ]

    if retry_failures:

        failed_hashes = {

            key

            for key, record in records.items()

            if not record["success"]
        }

        pending = master[

            ~master["sha256"].isin(records)

            | master["sha256"].isin(
                failed_hashes
            )
        ]

    if limit is not None:

        pending = pending.head(limit)

    print("Total master images:", len(master))

    print(
        "Previously processed:",
        len(records)
    )

    print(
        "Images to process:",
        len(pending)
    )

    if pending.empty:

        return records

    with PoseEstimator() as estimator:

        with open(
            POSE_CHECKPOINT_PATH,
            "a",
            encoding="utf-8"
        ) as checkpoint:

            try:

                iterator = tqdm(

                    pending.itertuples(
                        index=False
                    ),

                    total=len(pending),

                    desc="Extracting pose landmarks"
                )

                for count, row in enumerate(
                    iterator,
                    start=1
                ):

                    record = process_image(
                        estimator,
                        row
                    )

                    checkpoint.write(

                        json.dumps(
                            record,
                            allow_nan=False
                        )

                        + "\n"
                    )

                    records[record["sha256"]] = record

                    if count % CHECKPOINT_INTERVAL == 0:

                        checkpoint.flush()

                        os.fsync(
                            checkpoint.fileno()
                        )

            finally:

                checkpoint.flush()

                os.fsync(
                    checkpoint.fileno()
                )

    return records


# ============================================================
# 7. FLATTEN LANDMARK ATTRIBUTES
# ============================================================

def flatten_landmarks(values, prefix):

    result = {}

    for index, name in enumerate(
        POSE_LANDMARK_NAMES
    ):

        for attr_index, attribute in enumerate(
            LANDMARK_ATTRIBUTES
        ):

            column = (
                f"{prefix}_{name}_{attribute}"
            )

            result[column] = float(
                values[index][attr_index]
            )

    return result


# ============================================================
# 8. GENERATE LANDMARK CSV FILES
# ============================================================

def generate_landmark_files(records):

    normalized_rows = []

    world_rows = []

    failure_rows = []

    metadata_columns = [

        "sha256",

        "image_path",

        "similarity_group_id",

        "split"
    ]

    quality_columns = [

        "width",

        "height",

        "mean_visibility",

        "mean_presence",

        "minimum_visibility",

        "reliable_landmark_count",

        "reliable_landmark_percentage"
    ]

    for key in sorted(records):

        record = records[key]

        metadata = {

            column: record[column]

            for column in metadata_columns
        }

        if not record["success"]:

            failure_rows.append({

                **metadata,

                "reason": record.get(
                    "reason",
                    "unknown"
                ),

                "error": record.get(
                    "error",
                    ""
                )
            })

            continue

        quality = {

            column: record[column]

            for column in quality_columns
        }

        normalized_rows.append({

            **metadata,

            **quality,

            **flatten_landmarks(
                record["normalized"],
                "lm"
            )
        })

        world_rows.append({

            **metadata,

            **flatten_landmarks(
                record["world"],
                "world"
            )
        })

    normalized_columns = [

        f"lm_{name}_{attribute}"

        for name in POSE_LANDMARK_NAMES

        for attribute in LANDMARK_ATTRIBUTES
    ]

    world_columns = [

        f"world_{name}_{attribute}"

        for name in POSE_LANDMARK_NAMES

        for attribute in LANDMARK_ATTRIBUTES
    ]

    normalized_df = pd.DataFrame(

        normalized_rows,

        columns=(
            metadata_columns
            + quality_columns
            + normalized_columns
        )
    )

    world_df = pd.DataFrame(

        world_rows,

        columns=(
            metadata_columns
            + world_columns
        )
    )

    failures_df = pd.DataFrame(

        failure_rows,

        columns=(
            metadata_columns
            + ["reason", "error"]
        )
    )

    normalized_df.to_csv(
        POSE_LANDMARKS_PATH,
        index=False
    )

    world_df.to_csv(
        POSE_WORLD_LANDMARKS_PATH,
        index=False
    )

    failures_df.to_csv(
        POSE_FAILURES_PATH,
        index=False
    )

    return (
        normalized_df,
        world_df,
        failures_df
    )


# ============================================================
# 9. CLASS-WISE DETECTION ANALYSIS
# ============================================================

def generate_class_report(records):

    rows = []

    for dataset_name, path in SPLIT_MANIFESTS.items():

        df = pd.read_csv(
            path,
            dtype={"sha256": "string"}
        )

        if dataset_name in [
            "asana",
            "reference"
        ]:

            labels = df["asana_name"]

        elif dataset_name == "correctness":

            labels = df["correctness"]

        elif dataset_name == "step":

            labels = (

                df["asana_name"].astype(str)

                + "_"

                + df["correctness"].astype(str)

                + "_Step_"

                + df["step_number"].astype(str)
            )

        else:

            labels = (

                df["asana_name"].astype(str)

                + "_"

                + df["correctness"].astype(str)
            )

        df["class_label"] = labels

        for label, subset in df.groupby(
            "class_label"
        ):

            hashes = subset["sha256"].tolist()

            processed = sum(
                key in records
                for key in hashes
            )

            successful = sum(

                key in records

                and records[key]["success"]

                for key in hashes
            )

            rows.append({

                "dataset": dataset_name,

                "class_label": label,

                "total_images": len(subset),

                "processed_images": processed,

                "successful_detections": successful,

                "failed_detections":
                    processed - successful,

                "unprocessed_images":
                    len(subset) - processed,

                "detection_rate": round(

                    successful / processed * 100,

                    3

                ) if processed else None
            })

    report = pd.DataFrame(rows)

    report.to_csv(
        POSE_DETECTION_BY_CLASS_PATH,
        index=False
    )

    return report


# ============================================================
# 10. LANDMARK VISIBILITY REPORT
# ============================================================

def generate_visibility_report(df):

    rows = []

    for index, name in enumerate(
        POSE_LANDMARK_NAMES
    ):

        visibility = df[
            f"lm_{name}_visibility"
        ]

        presence = df[
            f"lm_{name}_presence"
        ]

        reliable = (

            (visibility >= LANDMARK_VISIBILITY_THRESHOLD)

            &

            (presence >= LANDMARK_PRESENCE_THRESHOLD)
        )

        rows.append({

            "landmark_index": index,

            "landmark_name": name,

            "mean_visibility": visibility.mean(),

            "median_visibility": visibility.median(),

            "minimum_visibility": visibility.min(),

            "mean_presence": presence.mean(),

            "reliable_percentage":
                reliable.mean() * 100
        })

    report = pd.DataFrame(rows)

    report.to_csv(
        LANDMARK_VISIBILITY_REPORT_PATH,
        index=False
    )


# ============================================================
# 11. EXTRACTION SUMMARY
# ============================================================

def save_summary(
    master,
    normalized,
    world,
    failures,
    records
):

    successful = len(normalized)

    processed = len(records)

    summary = {

        "mediapipe_version": mp.__version__,

        "model": POSE_MODEL_PATH.name,

        "total_master_images": len(master),

        "processed_images": processed,

        "successful_detections": successful,

        "failed_detections": len(failures),

        "unprocessed_images":
            len(master) - processed,

        "detection_rate_percentage": round(

            successful / processed * 100,

            3

        ) if processed else None,

        "normalized_landmark_rows": len(normalized),

        "world_landmark_rows": len(world),

        "landmarks_per_image": NUM_POSE_LANDMARKS,

        "normalized_attributes_per_image": 165,

        "world_attributes_per_image": 165,

        "mean_visibility": (

            float(
                normalized["mean_visibility"].mean()
            )

            if successful else None
        ),

        "mean_presence": (

            float(
                normalized["mean_presence"].mean()
            )

            if successful else None
        ),

        "mean_reliable_landmarks": (

            float(
                normalized[
                    "reliable_landmark_count"
                ].mean()
            )

            if successful else None
        ),

        "failure_reasons": (

            failures["reason"]
            .value_counts()
            .to_dict()
        ),

        "successful_detections_by_split": (

            normalized["split"]
            .value_counts()
            .to_dict()
        ),

        "extraction_complete": (
            processed == len(master)
        ),

        "raw_images_modified": 0,

        "raw_images_copied": 0,

        "raw_images_deleted": 0
    }

    with open(
        POSE_EXTRACTION_SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    return summary


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--retry-failures",
        action="store_true"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:

        parser.error(
            "--limit must be greater than zero."
        )

    print("=" * 65)

    print("PHASE 6: POSE LANDMARK EXTRACTION")

    print("=" * 65)

    master = load_master_dataset()

    prepare_checkpoint()

    records = load_checkpoint()

    assert set(records).issubset(
        set(master["sha256"])
    )

    records = extract_dataset(

        master,

        records,

        limit=args.limit,

        retry_failures=args.retry_failures
    )

    normalized, world, failures = (
        generate_landmark_files(records)
    )

    generate_class_report(records)

    generate_visibility_report(normalized)

    summary = save_summary(

        master,

        normalized,

        world,

        failures,

        records
    )

    print("\nEXTRACTION SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nNormalized landmarks:")

    print(POSE_LANDMARKS_PATH)

    print("\nWorld landmarks:")

    print(POSE_WORLD_LANDMARKS_PATH)

    print("\nCheckpoint:")

    print(POSE_CHECKPOINT_PATH)

    if summary["extraction_complete"]:

        print("\nFULL EXTRACTION COMPLETED")

    else:

        print(
            "\nPARTIAL EXTRACTION COMPLETED. "
            "Run again without --limit to resume."
        )


if __name__ == "__main__":

    main()
