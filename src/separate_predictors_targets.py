
"""
Phase 9.2 - Predictor and Target Variable Separation

Indian Yoga Posture Detection

Separates:
    X        : geometric features and availability masks
    y        : task-specific target labels
    groups   : similarity-group identifiers
    metadata : identity and conditioning information

No model training, feature selection, imputation,
scaling, resampling or primary record removal.
"""

import json
import hashlib

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import PROJECT_ROOT, DATA_DIR, REPORTS_DIR

from frozen_feature_schema import FrozenFeatureSchema


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_ROOT = DATA_DIR / "features" / "tasks"

OUTPUT_ROOT = (
    DATA_DIR / "model_preparation" / "separated"
)

PREVIOUS_SUMMARY_PATH = (
    REPORTS_DIR / "model_preparation_input_summary.json"
)

PREVIOUS_INVENTORY_PATH = (
    REPORTS_DIR / "model_preparation_input_inventory.csv"
)

SUMMARY_PATH = (
    REPORTS_DIR / "predictor_target_separation_summary.json"
)

DATASET_SCHEMA_PATH = (
    REPORTS_DIR / "predictor_target_dataset_schema.csv"
)

FILE_INVENTORY_PATH = (
    REPORTS_DIR / "predictor_target_file_inventory.csv"
)

PREDICTOR_SCHEMA_PATH = (
    REPORTS_DIR / "model_predictor_schema.csv"
)

SPLITS = ["train", "validation", "test"]

TASK_TARGETS = {
    "asana": "asana_name",
    "correctness": "correctness",
    "conditioned_correctness": "task_class",
    "supervised_correctness": "correctness",
    "reference": "asana_name",
    "step": "task_class"
}

PRIMARY_TASKS = [
    "asana",
    "supervised_correctness"
]

REFERENCE_ONLY_ASANAS = {
    "Sarvangasana",
    "Viparita Karani"
}

EXPECTED_COUNTS = {
    "asana": [4515, 975, 939],
    "correctness": [4785, 1044, 1003],
    "conditioned_correctness": [4515, 975, 939],
    "supervised_correctness": [4416, 955, 915],
    "reference": [99, 20, 24],
    "step": [4005, 858, 826]
}

EXPECTED_TARGET_CLASSES = {
    "asana": 10,
    "correctness": 2,
    "conditioned_correctness": 18,
    "supervised_correctness": 2,
    "reference": 2,
    "step": 49
}


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    require(
        path.is_file(),
        f"Missing JSON: {path}"
    )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, content):

    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            content,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def sha256_file(path):

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def read_csv(path):

    require(
        path.is_file(),
        f"Missing CSV: {path}"
    )

    return pd.read_csv(path)


# ============================================================
# 3. VERIFY PHASE 9.1 HANDOVER
# ============================================================

def verify_previous_phase():

    summary = read_json(
        PREVIOUS_SUMMARY_PATH
    )

    checks = {
        "correct_source_phase":
            summary["phase"] == "9.1",

        "phase_9_1_passed":
            summary[
                "model_preparation_input_verification_passed"
            ],

        "ready_for_separation":
            summary[
                "ready_for_predictor_target_separation"
            ],

        "all_handover_checks_passed":
            summary["handover_checks_passed"]
            == summary["handover_checks_total"]
            == 20,

        "primary_records_preserved":
            summary["primary_records_verified"] == 6920,

        "correct_predictor_count":
            summary["candidate_predictors"] == 250,

        "all_task_datasets_verified":
            summary["task_datasets_verified"] == 18,

        "all_historical_artifacts_verified":
            summary["historical_artifacts_verified"] == 106,

        "zero_hash_leakage":
            summary["cross_partition_hash_leakage"] == 0,

        "zero_group_leakage":
            summary["similarity_group_leakage"] == 0,

        "protected_files_unchanged":
            summary["protected_files_unchanged"],

        "frozen_implementations_unchanged":
            summary["frozen_implementations_unchanged"],

        "no_preprocessing_fitted":
            not summary["preprocessing_parameters_fitted"],

        "no_models_trained":
            summary["models_trained"] == 0,

        "no_records_removed":
            summary["primary_records_removed"] == 0
    }

    for name, passed in checks.items():

        require(
            bool(passed),
            f"Previous phase check failed: {name}"
        )

        print(f"[PASS] {name}")

    return summary, checks


# ============================================================
# 4. VERIFY PROTECTED INPUT ARTIFACTS
# ============================================================

def verify_protected_inputs(previous_summary):

    # First verify the Phase 9.1 reports using
    # their previously recorded hashes.

    protected = dict(
        previous_summary["output_file_sha256"]
    )

    for name, expected in protected.items():

        require(
            sha256_file(PROJECT_ROOT / name)
            == expected,
            f"Phase 9.1 report changed: {name}"
        )

    inventory = read_csv(
        PREVIOUS_INVENTORY_PATH
    )

    require(
        len(inventory) == 106,
        "Historical inventory count mismatch."
    )

    require(
        inventory["artifact_path"].is_unique,
        "Duplicate historical artifact paths."
    )

    for row in inventory.itertuples(index=False):

        require(
            row.expected_sha256 == row.actual_sha256,
            f"Historical hash mismatch: {row.artifact_path}"
        )

        name = row.artifact_path
        expected = row.expected_sha256

        if name in protected:

            require(
                protected[name] == expected,
                f"Conflicting artifact hash: {name}"
            )

        protected[name] = expected

    completion_path = (
        REPORTS_DIR
        / "feature_engineering_completion_summary.json"
    )

    protected[relative_path(completion_path)] = (
        previous_summary[
            "completion_summary_current_sha256"
        ]
    )

    # Current execution baseline for Phase 9.1 summary.

    protected[relative_path(PREVIOUS_SUMMARY_PATH)] = (
        sha256_file(PREVIOUS_SUMMARY_PATH)
    )

    for name, expected in protected.items():

        require(
            sha256_file(PROJECT_ROOT / name)
            == expected,
            f"Protected input changed: {name}"
        )

    print(
        "Protected input artifacts verified:",
        len(protected)
    )

    return protected


# ============================================================
# 5. LOAD FROZEN PREDICTOR SCHEMA
# ============================================================

def load_predictor_schema():

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    require(
        schema.feature_count == 125,
        "Unexpected geometric feature count."
    )

    require(
        len(schema.mask_names) == 125,
        "Unexpected availability mask count."
    )

    require(
        schema.predictor_count == 250,
        "Unexpected predictor count."
    )

    predictors = list(schema.predictor_names)

    require(
        len(set(predictors)) == 250,
        "Duplicate predictor names."
    )

    forbidden = {
        "sha256",
        "image_path",
        "similarity_group_id",
        "split",
        "asana_name",
        "correctness",
        "task_class",
        "combined_class",
        "combined_label",
        "step_number",
        "stratification_label"
    }

    require(
        not forbidden.intersection(predictors),
        "Identity or target leakage detected."
    )

    feature_set = set(schema.feature_names)

    mask_set = set(schema.mask_names)

    require(
        not feature_set.intersection(mask_set),
        "Feature and mask names overlap."
    )

    require(
        set(predictors) == feature_set.union(mask_set),
        "Predictor schema mismatch."
    )

    predictor_report = pd.DataFrame([
        {
            "predictor_index": index,
            "predictor_name": name,
            "predictor_type": (
                "geometric_feature"
                if name in feature_set
                else "availability_mask"
            ),
            "dtype": "float64",
            "missing_values_allowed": (
                name in feature_set
            )
        }

        for index, name in enumerate(predictors)
    ])

    print("Frozen predictor schema: PASSED")

    return schema, predictor_report


# ============================================================
# 6. VALIDATE TARGET VARIABLES
# ============================================================

def validate_targets(frame, task, target_column):

    require(
        target_column in frame.columns,
        f"Missing target column: {task}/{target_column}"
    )

    require(
        frame[target_column].notna().all(),
        f"Missing target labels: {task}"
    )

    require(
        frame["task_class"].notna().all(),
        f"Missing task classes: {task}"
    )

    require(
        frame[target_column].nunique()
        == EXPECTED_TARGET_CLASSES[task],
        f"Incorrect target class count: {task}"
    )

    if task == "asana":

        require(
            frame["task_class"].astype(str).eq(
                frame["asana_name"].astype(str)
            ).all(),
            "Asana target mismatch."
        )

    elif task in {
        "correctness",
        "supervised_correctness"
    }:

        require(
            set(frame["correctness"])
            == {"Right", "Wrong"},
            f"Incorrect binary labels: {task}"
        )

    if task == "supervised_correctness":

        require(
            frame["asana_name"].notna().all(),
            "Missing asana conditioning labels."
        )

        require(
            frame["asana_name"].nunique() == 8,
            "Incorrect supported asana count."
        )

        require(
            not set(frame["asana_name"]).intersection(
                REFERENCE_ONLY_ASANAS
            ),
            "Reference-only asana in supervised dataset."
        )

        require(
            frame.groupby(
                "asana_name"
            )["correctness"].nunique().eq(2).all(),
            "An asana lacks a binary correctness class."
        )

        require(
            frame["task_class"].nunique() == 16,
            "Incorrect conditioned class count."
        )

    if task == "reference":

        require(
            set(frame["asana_name"])
            == REFERENCE_ONLY_ASANAS,
            "Incorrect reference asanas."
        )

        require(
            frame["correctness"].eq("Right").all(),
            "Incorrect reference correctness labels."
        )


# ============================================================
# 7. VERIFY SERIALIZED OUTPUTS
# ============================================================

def verify_serialized_outputs(
    paths,
    X,
    y,
    groups,
    metadata
):

    loaded_X = np.load(
        paths["X"],
        allow_pickle=False
    )

    require(
        loaded_X.shape == X.shape,
        "Serialized X shape mismatch."
    )

    require(
        loaded_X.dtype == np.float64,
        "Serialized X dtype mismatch."
    )

    require(
        np.array_equal(
            loaded_X,
            X,
            equal_nan=True
        ),
        "Serialized predictor values changed."
    )

    expected_frames = {
        "y": y,
        "groups": groups,
        "metadata": metadata
    }

    for name, expected in expected_frames.items():

        loaded = pd.read_csv(
            paths[name],
            dtype=str,
            keep_default_na=False
        )

        expected_strings = (
            expected.fillna("")
            .astype(str)
            .reset_index(drop=True)
        )

        require(
            list(loaded.columns)
            == list(expected.columns),
            f"Serialized column mismatch: {name}"
        )

        require(
            loaded.shape == expected.shape,
            f"Serialized shape mismatch: {name}"
        )

        require(
            np.array_equal(
                loaded.to_numpy(),
                expected_strings.to_numpy()
            ),
            f"Serialized values changed: {name}"
        )

        require(
            np.array_equal(
                loaded["row_index"].astype(int).to_numpy(),
                np.arange(len(X))
            ),
            f"Serialized row alignment failed: {name}"
        )

    return True


# ============================================================
# 8. SEPARATE A SINGLE TASK PARTITION
# ============================================================

def separate_partition(
    task,
    split,
    schema,
    protected
):

    source_path = (
        INPUT_ROOT / task / f"{split}.csv"
    )

    source_name = relative_path(source_path)

    require(
        source_name in protected,
        f"Source dataset not protected: {source_name}"
    )

    require(
        sha256_file(source_path)
        == protected[source_name],
        f"Source dataset changed: {source_name}"
    )

    frame = read_csv(source_path)

    expected_records = EXPECTED_COUNTS[task][
        SPLITS.index(split)
    ]

    require(
        len(frame) == expected_records,
        f"Incorrect record count: {task}/{split}"
    )

    require(
        frame["sha256"].is_unique,
        f"Duplicate hashes: {task}/{split}"
    )

    require(
        frame["split"].eq(split).all(),
        f"Incorrect partition: {task}/{split}"
    )

    schema.validate_dataset(
        frame[list(schema.dataset_columns)]
    )

    target_column = TASK_TARGETS[task]

    validate_targets(
        frame,
        task,
        target_column
    )

    # --------------------------------------------------------
    # Predictor matrix
    # --------------------------------------------------------

    X = frame[
        list(schema.predictor_names)
    ].to_numpy(
        dtype=np.float64,
        copy=True
    )

    require(
        X.shape == (expected_records, 250),
        f"Incorrect X shape: {task}/{split}"
    )

    values = frame[
        list(schema.feature_names)
    ].to_numpy(dtype=np.float64)

    masks = frame[
        list(schema.mask_names)
    ].to_numpy(dtype=np.float64)

    require(
        np.isin(masks, [0, 1]).all(),
        f"Nonbinary masks: {task}/{split}"
    )

    require(
        np.array_equal(
            np.isfinite(values),
            masks.astype(bool)
        ),
        f"Feature-mask inconsistency: {task}/{split}"
    )

    require(
        not np.isinf(X).any(),
        f"Infinite predictor values: {task}/{split}"
    )

    # --------------------------------------------------------
    # Target vector
    # --------------------------------------------------------

    row_indices = np.arange(
        expected_records,
        dtype=np.int64
    )

    y = pd.DataFrame({
        "row_index": row_indices,
        "target": frame[target_column].astype(str),
        "task_class": frame["task_class"].astype(str)
    })

    # --------------------------------------------------------
    # Group vector
    # --------------------------------------------------------

    groups = pd.DataFrame({
        "row_index": row_indices,
        "similarity_group_id":
            frame["similarity_group_id"].astype(str)
    })

    # --------------------------------------------------------
    # Identity and conditioning metadata
    # --------------------------------------------------------

    metadata_columns = [
        "sha256",
        "image_path",
        "similarity_group_id",
        "split"
    ]

    optional_columns = [
        "asana_name",
        "correctness",
        "step_number",
        "task_class"
    ]

    for name in optional_columns:

        if name in frame.columns:
            metadata_columns.append(name)

    metadata = frame[
        metadata_columns
    ].copy()

    metadata.insert(
        0,
        "row_index",
        row_indices
    )

    require(
        metadata["sha256"].is_unique,
        "Duplicate metadata hashes."
    )

    require(
        len(X) == len(y) == len(groups) == len(metadata),
        "Predictor-target alignment failed."
    )

    # --------------------------------------------------------
    # Save separated outputs
    # --------------------------------------------------------

    destination = (
        OUTPUT_ROOT / task / split
    )

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    paths = {
        "X": destination / "X.npy",
        "y": destination / "y.csv",
        "groups": destination / "groups.csv",
        "metadata": destination / "metadata.csv"
    }

    np.save(
        paths["X"],
        X,
        allow_pickle=False
    )

    y.to_csv(
        paths["y"],
        index=False
    )

    groups.to_csv(
        paths["groups"],
        index=False
    )

    metadata.to_csv(
        paths["metadata"],
        index=False
    )

    verify_serialized_outputs(
        paths,
        X,
        y,
        groups,
        metadata
    )

    inventory_rows = []

    for file_type, path in paths.items():

        inventory_rows.append({
            "task": task,
            "split": split,
            "file_type": file_type,
            "file_path": relative_path(path),
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
            "serialization_verified": True
        })

    dataset_record = {
        "task": task,
        "split": split,
        "records": expected_records,
        "X_rows": X.shape[0],
        "X_columns": X.shape[1],
        "X_dtype": str(X.dtype),
        "target_column": target_column,
        "target_classes": y["target"].nunique(),
        "task_classes": y["task_class"].nunique(),
        "group_count":
            groups["similarity_group_id"].nunique(),
        "metadata_columns": metadata.shape[1],
        "geometric_features": 125,
        "availability_masks": 125,
        "row_alignment_verified": True,
        "serialization_verified": True
    }

    # Exploratory missingness statistics are
    # restricted to training data.

    if split == "train":

        available_counts = masks.sum(axis=1)

        training_statistics = {
            "records": expected_records,

            "available_measurements":
                int(masks.sum()),

            "missing_measurements":
                int(masks.size - masks.sum()),

            "zero_feature_records":
                int((available_counts == 0).sum()),

            "complete_feature_records":
                int((available_counts == 125).sum()),

            "feature_availability_percentage":
                float(100 * masks.sum() / masks.size)
        }

    else:

        training_statistics = None

    print(
        f"[PASS] {task}/{split}: "
        f"X={X.shape}, y={len(y)}, "
        f"groups={len(groups)}"
    )

    return {
        "dataset_record": dataset_record,
        "inventory_rows": inventory_rows,
        "hashes": set(metadata["sha256"]),
        "groups": set(groups["similarity_group_id"]),
        "targets": set(y["target"]),
        "task_classes": set(y["task_class"]),
        "training_statistics": training_statistics
    }


# ============================================================
# 9. VALIDATE CROSS-PARTITION SEPARATION
# ============================================================

def validate_task_partitions(task, partitions):

    for index, first in enumerate(SPLITS):

        for second in SPLITS[index + 1:]:

            require(
                not partitions[first]["hashes"].intersection(
                    partitions[second]["hashes"]
                ),
                f"Cross-partition hash leakage: {task}"
            )

            require(
                not partitions[first]["groups"].intersection(
                    partitions[second]["groups"]
                ),
                f"Similarity group leakage: {task}"
            )

            require(
                partitions[first]["targets"]
                == partitions[second]["targets"],
                f"Target class coverage mismatch: {task}"
            )

            require(
                partitions[first]["task_classes"]
                == partitions[second]["task_classes"],
                f"Task class coverage mismatch: {task}"
            )

    print(
        f"[PASS] {task}: cross-partition integrity"
    )


# ============================================================
# 10. VERIFY PROTECTED INPUTS AGAIN
# ============================================================

def verify_inputs_unchanged(protected, schema):

    for name, expected in protected.items():

        require(
            sha256_file(PROJECT_ROOT / name)
            == expected,
            f"Protected artifact modified: {name}"
        )

    schema.verify_implementation_files()

    print("Final protected input verification: PASSED")


# ============================================================
# 11. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print("PHASE 9.2: PREDICTOR AND TARGET SEPARATION")

    print("=" * 70)

    previous_summary, checks = (
        verify_previous_phase()
    )

    protected = verify_protected_inputs(
        previous_summary
    )

    schema, predictor_report = (
        load_predictor_schema()
    )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset_rows = []

    inventory_rows = []

    task_summary = {}

    for task in TASK_TARGETS:

        partitions = {}

        for split in SPLITS:

            result = separate_partition(
                task,
                split,
                schema,
                protected
            )

            partitions[split] = result

            dataset_rows.append(
                result["dataset_record"]
            )

            inventory_rows.extend(
                result["inventory_rows"]
            )

        validate_task_partitions(
            task,
            partitions
        )

        task_summary[task] = {
            "target_column": TASK_TARGETS[task],

            "target_classes":
                EXPECTED_TARGET_CLASSES[task],

            "split_distribution": {
                split: partitions[split][
                    "dataset_record"
                ]["records"]

                for split in SPLITS
            },

            "total_records": sum(
                partitions[split][
                    "dataset_record"
                ]["records"]

                for split in SPLITS
            ),

            "training_statistics":
                partitions["train"][
                    "training_statistics"
                ],

            "hash_leakage": 0,

            "similarity_group_leakage": 0,

            "all_partitions_verified": True
        }

    dataset_report = pd.DataFrame(
        dataset_rows
    )

    inventory_report = pd.DataFrame(
        inventory_rows
    )

    require(
        len(dataset_report) == 18,
        "Incorrect separated partition count."
    )

    require(
        len(inventory_report) == 72,
        "Incorrect generated dataset file count."
    )

    require(
        inventory_report["file_path"].is_unique,
        "Duplicate output file paths."
    )

    require(
        len(predictor_report) == 250,
        "Incorrect predictor schema size."
    )

    dataset_report.to_csv(
        DATASET_SCHEMA_PATH,
        index=False
    )

    inventory_report.to_csv(
        FILE_INVENTORY_PATH,
        index=False
    )

    predictor_report.to_csv(
        PREDICTOR_SCHEMA_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Verify generated reports and output hashes
    # --------------------------------------------------------

    report_paths = {
        DATASET_SCHEMA_PATH: 18,
        FILE_INVENTORY_PATH: 72,
        PREDICTOR_SCHEMA_PATH: 250
    }

    for path, expected_rows in report_paths.items():

        require(
            len(pd.read_csv(path)) == expected_rows,
            f"Generated report row mismatch: {path.name}"
        )

    for row in inventory_report.itertuples(index=False):

        require(
            sha256_file(
                PROJECT_ROOT / row.file_path
            ) == row.sha256,
            f"Output hash mismatch: {row.file_path}"
        )

    output_report_hashes = {
        relative_path(path): sha256_file(path)

        for path in report_paths
    }

    verify_inputs_unchanged(
        protected,
        schema
    )

    summary = {
        "phase": "9.2",

        "phase_name":
            "Predictor and Target Variable Separation",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "source_phase": "9.1",

        "previous_phase_checks_passed":
            sum(bool(value) for value in checks.values()),

        "previous_phase_checks_total":
            len(checks),

        "primary_records_preserved": 6920,

        "geometric_features": 125,

        "availability_masks": 125,

        "candidate_predictors": 250,

        "predictor_dtype": "float64",

        "tasks_separated": len(task_summary),

        "task_partitions_separated":
            len(dataset_report),

        "predictor_matrices_generated": 18,

        "target_files_generated": 18,

        "group_files_generated": 18,

        "metadata_files_generated": 18,

        "dataset_files_generated":
            len(inventory_report),

        "serialized_dataset_files_verified":
            len(inventory_report),

        "dataset_schema_report_rows":
            len(dataset_report),

        "file_inventory_report_rows":
            len(inventory_report),

        "predictor_schema_report_rows":
            len(predictor_report),

        "total_task_records":
            int(dataset_report["records"].sum()),

        "task_datasets_overlap": True,

        "primary_tasks": PRIMARY_TASKS,

        "task_target_columns": TASK_TARGETS,

        "reference_only_asanas":
            sorted(REFERENCE_ONLY_ASANAS),

        "reference_dataset_for_binary_training":
            False,

        "correctness_conditioning_column":
            "asana_name",

        "conditioning_encoded_into_X": False,

        "target_labels_encoded": False,

        "task_summary": task_summary,

        "protected_files_verified":
            len(protected),

        "protected_files_unchanged": True,

        "frozen_implementations_unchanged": True,

        "frozen_predictor_order_preserved": True,

        "predictor_target_alignment_verified": True,

        "predictor_group_alignment_verified": True,

        "predictor_metadata_alignment_verified": True,

        "identity_columns_excluded_from_X": True,

        "target_columns_excluded_from_X": True,

        "similarity_groups_excluded_from_X": True,

        "cross_partition_hash_leakage": 0,

        "similarity_group_leakage": 0,

        "original_split_assignments_preserved": True,

        "original_similarity_groups_preserved": True,

        "all_target_classes_retained": True,

        "missing_values_preserved_as_nan": True,

        "availability_masks_binary": True,

        "feature_values_preserved": True,

        "exploratory_analysis_partition": "train",

        "validation_used_for_feature_selection": False,

        "test_used_for_feature_selection": False,

        "test_used_for_model_selection": False,

        "imputation_applied": False,

        "feature_scaling_applied": False,

        "feature_selection_applied": False,

        "resampling_applied": False,

        "preprocessing_parameters_fitted": False,

        "primary_records_removed": 0,

        "models_trained": 0,

        "output_report_sha256":
            output_report_hashes,

        "predictor_target_separation_completed": True,

        "ready_for_missing_value_analysis": True,

        "ready_for_direct_model_fitting": False
    }

    write_json(
        SUMMARY_PATH,
        summary
    )

    require(
        read_json(SUMMARY_PATH) == summary,
        "Serialized summary mismatch."
    )

    print("\n" + "=" * 70)

    print("PHASE 9.2 FINAL SUMMARY")

    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nPHASE 9.2 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 9.3")

    print("MISSING VALUE AND ZERO-FEATURE RECORD ANALYSIS")


if __name__ == "__main__":

    main()
