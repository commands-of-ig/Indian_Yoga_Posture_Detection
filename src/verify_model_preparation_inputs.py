
"""
Phase 9.1 - Model Preparation Handover
and Input Verification

Indian Yoga Posture Detection

Objectives:
1. Verify Phase 8 completion.
2. Verify protected artifact hashes.
3. Validate frozen predictor schema.
4. Verify task-specific dataset structures.
5. Validate target variables.
6. Inspect training class distributions.
7. Generate Phase 9.1 verification reports.

No model training, imputation, scaling,
feature selection or dataset modification.
"""

import json
import hashlib
import importlib.metadata

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    REPORTS_DIR
)

from frozen_feature_schema import FrozenFeatureSchema


# ============================================================
# 1. CONFIGURATION
# ============================================================

HANDOVER_PATH = (
    REPORTS_DIR
    / "model_preparation_handover.json"
)

COMPLETION_PATH = (
    REPORTS_DIR
    / "feature_engineering_completion_summary.json"
)

INVENTORY_PATH = (
    REPORTS_DIR
    / "feature_engineering_artifact_inventory.csv"
)

SUMMARY_PATH = (
    REPORTS_DIR
    / "model_preparation_input_summary.json"
)

OUTPUT_INVENTORY_PATH = (
    REPORTS_DIR
    / "model_preparation_input_inventory.csv"
)

TASK_SCHEMA_PATH = (
    REPORTS_DIR
    / "model_preparation_task_schema.csv"
)

TRAINING_CLASSES_PATH = (
    REPORTS_DIR
    / "model_preparation_training_classes.csv"
)

SPLITS = [
    "train",
    "validation",
    "test"
]

PRIMARY_TASKS = [
    "asana",
    "supervised_correctness"
]

REFERENCE_ONLY_ASANAS = {
    "Sarvangasana",
    "Viparita Karani"
}

EXPECTED_TASKS = {
    "asana": {
        "train": 4515,
        "validation": 975,
        "test": 939,
        "classes": 10
    },

    "correctness": {
        "train": 4785,
        "validation": 1044,
        "test": 1003,
        "classes": 2
    },

    "conditioned_correctness": {
        "train": 4515,
        "validation": 975,
        "test": 939,
        "classes": 18
    },

    "supervised_correctness": {
        "train": 4416,
        "validation": 955,
        "test": 915,
        "classes": 16
    },

    "reference": {
        "train": 99,
        "validation": 20,
        "test": 24,
        "classes": 2
    },

    "step": {
        "train": 4005,
        "validation": 858,
        "test": 826,
        "classes": 49
    }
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
        f"Required JSON missing: {path}"
    )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def calculate_sha256(path):

    require(
        path.is_file(),
        f"Required artifact missing: {path}"
    )

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def write_json(path, content):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            content,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


# ============================================================
# 3. VERIFY PHASE 8 COMPLETION
# ============================================================

def verify_phase_8():

    completion = read_json(COMPLETION_PATH)

    handover = read_json(HANDOVER_PATH)

    checks = {
        "phase_8_completed":
            completion["phase_8_completed"],

        "feature_engineering_completed":
            completion["feature_engineering_completed"],

        "ready_for_phase_9":
            completion["ready_for_phase_9"],

        "all_completion_checks_passed":
            completion["phase_completion_checks_passed"]
            == completion["phase_completion_checks_total"]
            == 19,

        "primary_records_preserved":
            completion["primary_records"] == 6920,

        "all_features_validated":
            completion["independent_features_passed"] == 125,

        "zero_numerical_mismatches":
            completion["independent_numerical_mismatches"] == 0,

        "zero_mask_mismatches":
            completion["independent_mask_mismatches"] == 0,

        "zero_hash_leakage":
            completion["cross_partition_hash_leakage"] == 0,

        "zero_similarity_group_leakage":
            completion["similarity_group_leakage"] == 0,

        "protected_files_unchanged":
            completion["protected_files_unchanged"],

        "frozen_implementations_unchanged":
            completion["frozen_implementations_unchanged"],

        "handover_ready":
            handover["ready_for_phase_9"],

        "correct_destination_phase":
            str(handover["destination_phase"]) == "9",

        "no_models_trained":
            completion["models_trained"] == 0,

        "no_preprocessing_fitted":
            not completion["preprocessing_parameters_fitted"],

        "no_feature_selection":
            not completion["feature_selection_applied"],

        "no_imputation":
            not completion["imputation_applied"],

        "no_scaling":
            not completion["feature_scaling_applied"],

        "direct_model_fitting_not_yet_approved":
            not handover["ready_for_direct_model_fitting"]
    }

    for name, passed in checks.items():

        require(
            bool(passed),
            f"Phase 8 verification failed: {name}"
        )

        print("[PASS]", name)

    return (
        completion,
        handover,
        {
            name: bool(value)
            for name, value in checks.items()
        }
    )


# ============================================================
# 4. VERIFY PROTECTED ARTIFACTS
# ============================================================

def verify_protected_artifacts(
    completion,
    handover
):

    inventory = pd.read_csv(INVENTORY_PATH)

    require(
        len(inventory)
        == completion["artifacts_in_inventory"]
        == 103,
        "Phase 8 artifact count mismatch."
    )

    require(
        inventory["artifact_path"].is_unique,
        "Duplicate artifact inventory paths."
    )

    inventory_hashes = dict(
        zip(
            inventory["artifact_path"],
            inventory["sha256"]
        )
    )

    protected = handover[
        "protected_artifact_sha256"
    ]

    require(
        inventory_hashes == protected,
        "Inventory and handover hashes disagree."
    )

    all_hashes = dict(protected)

    for name, expected in completion[
        "output_file_sha256"
    ].items():

        if name in all_hashes:

            require(
                all_hashes[name] == expected,
                f"Conflicting historical hash: {name}"
            )

        all_hashes[name] = expected

    records = []

    for name, expected in all_hashes.items():

        path = PROJECT_ROOT / name

        actual = calculate_sha256(path)

        require(
            actual == expected,
            f"Protected artifact changed: {name}"
        )

        records.append({
            "artifact_path": name,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "size_bytes": path.stat().st_size,
            "verification_passed": True
        })

    # Protect the completion summary against changes
    # during this execution. Its hash is a current
    # baseline, not a historical verification.

    completion_hash = calculate_sha256(
        COMPLETION_PATH
    )

    print(
        "Historical artifacts verified:",
        len(records)
    )

    return (
        pd.DataFrame(records),
        all_hashes,
        completion_hash
    )


# ============================================================
# 5. VERIFY FROZEN PREDICTOR SCHEMA
# ============================================================

def verify_predictor_schema(handover):

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    frozen = handover["feature_schema"]

    require(
        schema.feature_count == 125,
        "Incorrect geometric feature count."
    )

    require(
        len(schema.mask_names) == 125,
        "Incorrect mask count."
    )

    require(
        schema.predictor_count == 250,
        "Incorrect predictor count."
    )

    require(
        list(schema.feature_names)
        == frozen["feature_names"],
        "Geometric feature order changed."
    )

    require(
        list(schema.mask_names)
        == frozen["availability_mask_names"],
        "Availability mask order changed."
    )

    require(
        list(schema.predictor_names)
        == frozen["candidate_predictor_names"],
        "Candidate predictor order changed."
    )

    require(
        list(schema.identity_columns)
        == frozen["identity_columns"],
        "Identity schema changed."
    )

    require(
        len(set(schema.predictor_names)) == 250,
        "Duplicate predictor names."
    )

    forbidden_columns = {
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
        not forbidden_columns.intersection(
            schema.predictor_names
        ),
        "Identity or target leakage into predictors."
    )

    schema.verify_implementation_files()

    print("Frozen predictor schema: PASSED")

    return schema


# ============================================================
# 6. VERIFY MASTER FEATURE DATASET
# ============================================================

def verify_master_dataset(
    handover,
    schema
):

    path = PROJECT_ROOT / handover[
        "master_feature_dataset"
    ]

    frame = pd.read_csv(
        path,
        float_precision="round_trip"
    )

    require(
        frame.shape == (6920, 254),
        "Unexpected master dataset shape."
    )

    schema.validate_dataset(frame)

    require(
        frame["sha256"].is_unique,
        "Duplicate master dataset hashes."
    )

    require(
        frame.groupby(
            "similarity_group_id"
        )["split"].nunique().max() == 1,
        "Master similarity group leakage."
    )

    counts = {
        str(name): int(value)
        for name, value in
        frame["split"].value_counts().items()
    }

    require(
        counts == {
            "train": 4846,
            "validation": 1058,
            "test": 1016
        },
        "Master split count mismatch."
    )

    print("Master feature dataset: PASSED")

    return frame.set_index("sha256")


# ============================================================
# 7. VERIFY TASK TARGET DEFINITIONS
# ============================================================

def verify_target_definition(
    frame,
    task,
    split
):

    require(
        "task_class" in frame.columns,
        f"Missing task_class: {task}/{split}"
    )

    require(
        frame["task_class"].notna().all(),
        f"Missing task labels: {task}/{split}"
    )

    if task == "asana":

        require(
            frame["asana_name"].notna().all(),
            f"Missing asana labels: {split}"
        )

        require(
            frame["asana_name"].nunique() == 10,
            f"Asana class coverage failure: {split}"
        )

        require(
            frame["task_class"].astype(str).eq(
                frame["asana_name"].astype(str)
            ).all(),
            f"Asana target mismatch: {split}"
        )

    elif task == "correctness":

        require(
            set(frame["correctness"])
            == {"Right", "Wrong"},
            f"Invalid correctness labels: {split}"
        )

    elif task == "supervised_correctness":

        require(
            frame["asana_name"].notna().all(),
            f"Missing conditioning labels: {split}"
        )

        require(
            set(frame["correctness"])
            == {"Right", "Wrong"},
            f"Invalid supervised correctness labels: {split}"
        )

        require(
            frame["asana_name"].nunique() == 8,
            f"Incorrect supported asana count: {split}"
        )

        require(
            not set(
                frame["asana_name"]
            ).intersection(
                REFERENCE_ONLY_ASANAS
            ),
            "Reference-only asana in supervised data."
        )

        require(
            frame.groupby(
                "asana_name"
            )["correctness"].nunique().eq(2).all(),
            f"Missing binary correctness class: {split}"
        )

        require(
            frame[
                ["asana_name", "correctness"]
            ].drop_duplicates().shape[0] == 16,
            f"Incorrect conditioned class count: {split}"
        )

        # Confirm a one-to-one relationship between
        # task_class and the asana/correctness pair.

        pairs = frame[
            [
                "asana_name",
                "correctness",
                "task_class"
            ]
        ].drop_duplicates()

        require(
            len(pairs) == 16
            and pairs["task_class"].nunique() == 16,
            f"Conditioned target mismatch: {split}"
        )

    elif task == "reference":

        require(
            set(frame["asana_name"])
            == REFERENCE_ONLY_ASANAS,
            f"Unexpected reference asanas: {split}"
        )

        require(
            frame["correctness"].eq("Right").all(),
            f"Invalid reference labels: {split}"
        )


# ============================================================
# 8. VERIFY ALL TASK DATASETS
# ============================================================

def verify_task_datasets(
    handover,
    schema,
    master
):

    schema_rows = []

    training_class_rows = []

    task_results = {}

    verified = 0

    for task, expected in EXPECTED_TASKS.items():

        hash_sets = {}

        group_sets = {}

        class_sets = {}

        counts = {}

        training_statistics = {}

        for split in SPLITS:

            path = PROJECT_ROOT / handover[
                "task_dataset_paths"
            ][task][split]

            frame = pd.read_csv(
                path,
                float_precision="round_trip"
            )

            require(
                len(frame) == expected[split],
                f"Record count mismatch: {task}/{split}"
            )

            require(
                frame.columns.is_unique,
                f"Duplicate columns: {task}/{split}"
            )

            require(
                frame["sha256"].is_unique,
                f"Duplicate hashes: {task}/{split}"
            )

            require(
                frame["split"].eq(split).all(),
                f"Incorrect split: {task}/{split}"
            )

            require(
                frame["task_class"].nunique()
                == expected["classes"],
                f"Class count mismatch: {task}/{split}"
            )

            require(
                set(schema.predictor_names).issubset(
                    frame.columns
                ),
                f"Missing predictors: {task}/{split}"
            )

            schema.validate_dataset(
                frame[list(schema.dataset_columns)]
            )

            verify_target_definition(
                frame,
                task,
                split
            )

            require(
                frame["sha256"].isin(
                    master.index
                ).all(),
                f"Unknown primary hashes: {task}/{split}"
            )

            aligned = master.loc[
                frame["sha256"]
            ]

            for column in [
                "image_path",
                "similarity_group_id",
                "split"
            ]:

                require(
                    np.array_equal(
                        frame[column].astype(str).to_numpy(),
                        aligned[column].astype(str).to_numpy()
                    ),
                    f"Identity mismatch: {task}/{split}"
                )

            values = frame[
                schema.feature_names
            ].to_numpy(dtype=float)

            masks = frame[
                schema.mask_names
            ].to_numpy()

            require(
                np.isin(masks, [0, 1]).all(),
                f"Invalid masks: {task}/{split}"
            )

            require(
                np.array_equal(
                    np.isfinite(values),
                    masks.astype(bool)
                ),
                f"Feature-mask mismatch: {task}/{split}"
            )

            require(
                not np.isinf(values).any(),
                f"Infinite features: {task}/{split}"
            )

            require(
                np.array_equal(
                    masks,
                    aligned[
                        schema.mask_names
                    ].to_numpy()
                ),
                f"Master mask mismatch: {task}/{split}"
            )

            require(
                np.allclose(
                    values,
                    aligned[
                        schema.feature_names
                    ].to_numpy(dtype=float),
                    atol=1e-10,
                    rtol=0,
                    equal_nan=True
                ),
                f"Master feature mismatch: {task}/{split}"
            )

            # Verify task membership against the original
            # resolved task manifest.

            original_path = (
                DATA_DIR
                / "splits"
                / task
                / f"{split}.csv"
            )

            original = pd.read_csv(original_path)

            require(
                original["sha256"].is_unique,
                f"Duplicate original hashes: {task}/{split}"
            )

            expected_hashes = set(
                original["sha256"]
            ).intersection(master.index)

            require(
                set(frame["sha256"]) == expected_hashes,
                f"Task membership mismatch: {task}/{split}"
            )

            original_aligned = (
                original.set_index("sha256")
                .loc[frame["sha256"]]
            )

            for label in [
                "asana_name",
                "correctness",
                "step_number",
                "stratification_label"
            ]:

                if (
                    label in frame.columns
                    and label in original_aligned.columns
                ):

                    actual_label = (
                        frame[label]
                        .fillna("__MISSING__")
                        .astype(str)
                        .to_numpy()
                    )

                    original_label = (
                        original_aligned[label]
                        .fillna("__MISSING__")
                        .astype(str)
                        .to_numpy()
                    )

                    require(
                        np.array_equal(
                            actual_label,
                            original_label
                        ),
                        f"Original label mismatch: "
                        f"{task}/{split}/{label}"
                    )

            hash_sets[split] = set(
                frame["sha256"]
            )

            group_sets[split] = set(
                frame["similarity_group_id"]
            )

            class_sets[split] = set(
                frame["task_class"]
            )

            counts[split] = len(frame)

            schema_rows.append({
                "task": task,
                "split": split,
                "dataset_path": relative_path(path),
                "records": len(frame),
                "total_columns": len(frame.columns),
                "geometric_features": 125,
                "availability_masks": 125,
                "candidate_predictors": 250,
                "task_classes": expected["classes"],
                "similarity_groups": len(group_sets[split]),
                "schema_validation_passed": True
            })

            # Exploratory statistics are restricted
            # to the training partition.

            if split == "train":

                available_counts = masks.sum(axis=1)

                training_statistics = {
                    "training_records": len(frame),

                    "zero_feature_records":
                        int((available_counts == 0).sum()),

                    "complete_feature_records":
                        int((available_counts == 125).sum()),

                    "available_measurements":
                        int(masks.sum()),

                    "missing_measurements":
                        int(masks.size - masks.sum()),

                    "feature_availability_percentage":
                        float(100 * masks.sum() / masks.size)
                }

                class_counts = frame[
                    "task_class"
                ].value_counts()

                largest = int(class_counts.max())

                smallest = int(class_counts.min())

                training_statistics[
                    "class_imbalance_ratio"
                ] = float(largest / smallest)

                for label, group in frame.groupby(
                    "task_class"
                ):

                    training_class_rows.append({
                        "task": task,
                        "task_class": str(label),
                        "training_records": len(group),

                        "training_percentage":
                            float(100 * len(group) / len(frame)),

                        "unique_similarity_groups":
                            int(
                                group[
                                    "similarity_group_id"
                                ].nunique()
                            )
                    })

            verified += 1

            print(
                f"Task {task}/{split}: PASSED"
            )

        for index, first in enumerate(SPLITS):

            for second in SPLITS[index + 1:]:

                require(
                    not hash_sets[first].intersection(
                        hash_sets[second]
                    ),
                    f"Task hash leakage: {task}"
                )

                require(
                    not group_sets[first].intersection(
                        group_sets[second]
                    ),
                    f"Task group leakage: {task}"
                )

                require(
                    class_sets[first] == class_sets[second],
                    f"Task class coverage mismatch: {task}"
                )

        task_results[task] = {
            "split_distribution": counts,
            "total_records": sum(counts.values()),
            "task_classes": expected["classes"],
            "hash_leakage": 0,
            "similarity_group_leakage": 0,
            "training_statistics": training_statistics,
            "verification_passed": True
        }

    require(
        verified == 18,
        "Not all task datasets verified."
    )

    return (
        pd.DataFrame(schema_rows),
        pd.DataFrame(training_class_rows),
        task_results,
        verified
    )


# ============================================================
# 9. CHECK SOFTWARE ENVIRONMENT
# ============================================================

def inspect_software_environment():

    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "joblib",
        "imbalanced-learn",
        "xgboost",
        "lightgbm",
        "catboost"
    ]

    versions = {}

    for package in packages:

        try:

            versions[package] = (
                importlib.metadata.version(package)
            )

        except importlib.metadata.PackageNotFoundError:

            versions[package] = "not_installed"

    print("\nSoftware environment:")

    for package, version in versions.items():

        print(f"{package}: {version}")

    return versions


# ============================================================
# 10. VERIFY MODEL PREPARATION REQUIREMENTS
# ============================================================

def verify_preparation_requirements(handover):

    requirements = handover[
        "model_preparation_requirements"
    ]

    mandatory_true = [
        "preserve_original_feature_datasets",
        "preserve_original_split_assignments",
        "preserve_similarity_groups",
        "fit_preprocessing_on_training_only",
        "fit_feature_selection_on_training_only",
        "exclude_identity_columns_from_predictors",
        "exclude_target_labels_from_predictors",
        "preserve_missingness_information",
        "define_zero_feature_record_policy",
        "define_inference_abstention_policy",
        "use_group_aware_cross_validation"
    ]

    mandatory_false = [
        "use_test_for_model_selection",
        "use_test_for_threshold_tuning",
        "preprocessing_policy_frozen",
        "feature_selection_policy_frozen",
        "model_architecture_selected"
    ]

    for name in mandatory_true:

        require(
            requirements[name] is True,
            f"Invalid preparation requirement: {name}"
        )

    for name in mandatory_false:

        require(
            requirements[name] is False,
            f"Unexpected preparation state: {name}"
        )

    require(
        set(handover["reference_only_asanas"])
        == REFERENCE_ONLY_ASANAS,
        "Reference-only asana policy changed."
    )

    targets = handover["primary_model_targets"]

    require(
        targets["asana"]["target_column"]
        == "asana_name",
        "Incorrect asana target."
    )

    require(
        targets["supervised_correctness"]["target_column"]
        == "correctness",
        "Incorrect correctness target."
    )

    require(
        targets["supervised_correctness"]["conditioning_column"]
        == "asana_name",
        "Incorrect correctness conditioning variable."
    )

    print("Model preparation requirements: PASSED")

    return len(mandatory_true) + len(mandatory_false)


# ============================================================
# 11. FINAL PROTECTED INPUT VERIFICATION
# ============================================================

def verify_inputs_unchanged(
    protected_hashes,
    completion_hash,
    schema
):

    for name, expected in protected_hashes.items():

        require(
            calculate_sha256(PROJECT_ROOT / name)
            == expected,
            f"Protected artifact changed: {name}"
        )

    require(
        calculate_sha256(COMPLETION_PATH)
        == completion_hash,
        "Phase 8 completion summary changed."
    )

    schema.verify_implementation_files()

    print("Final protected input verification: PASSED")


# ============================================================
# 12. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print("PHASE 9.1: MODEL PREPARATION INPUT VERIFICATION")

    print("=" * 70)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    completion, handover, checks = (
        verify_phase_8()
    )

    inventory, protected_hashes, completion_hash = (
        verify_protected_artifacts(
            completion,
            handover
        )
    )

    schema = verify_predictor_schema(handover)

    master = verify_master_dataset(
        handover,
        schema
    )

    task_schema, training_classes, task_results, verified = (
        verify_task_datasets(
            handover,
            schema,
            master
        )
    )

    requirements_verified = (
        verify_preparation_requirements(handover)
    )

    software_versions = (
        inspect_software_environment()
    )

    verify_inputs_unchanged(
        protected_hashes,
        completion_hash,
        schema
    )

    inventory.to_csv(
        OUTPUT_INVENTORY_PATH,
        index=False
    )

    task_schema.to_csv(
        TASK_SCHEMA_PATH,
        index=False
    )

    training_classes.to_csv(
        TRAINING_CLASSES_PATH,
        index=False
    )

    # Verify newly serialized CSV reports.

    expected_reports = {
        OUTPUT_INVENTORY_PATH: len(inventory),
        TASK_SCHEMA_PATH: 18,
        TRAINING_CLASSES_PATH: 97
    }

    for path, expected_rows in expected_reports.items():

        loaded = pd.read_csv(path)

        require(
            len(loaded) == expected_rows,
            f"Serialized report mismatch: {path.name}"
        )

    output_hashes = {
        relative_path(path):
            calculate_sha256(path)

        for path in expected_reports
    }

    verify_inputs_unchanged(
        protected_hashes,
        completion_hash,
        schema
    )

    summary = {
        "phase": "9.1",

        "phase_name":
            "Model Preparation Handover and Input Verification",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "source_phase": "8.16",

        "phase_8_verified": True,

        "phase_8_completion_checks_passed": 19,

        "handover_checks": checks,

        "handover_checks_passed":
            sum(checks.values()),

        "handover_checks_total":
            len(checks),

        "primary_records_verified": len(master),

        "geometric_features": schema.feature_count,

        "availability_masks": len(schema.mask_names),

        "candidate_predictors": schema.predictor_count,

        "primary_tasks": PRIMARY_TASKS,

        "tasks_verified": len(task_results),

        "task_datasets_verified": verified,

        "phase_8_inventory_artifacts_verified":
            completion["artifacts_in_inventory"],

        "historical_artifacts_verified":
            len(protected_hashes),

        "completion_summary_current_sha256":
            completion_hash,

        "task_schema_report_rows": len(task_schema),

        "training_class_report_rows": len(training_classes),

        "preparation_requirements_verified":
            requirements_verified,

        "task_summary": task_results,

        "software_environment": software_versions,

        "reference_only_asanas":
            sorted(REFERENCE_ONLY_ASANAS),

        "identity_columns_excluded_from_predictors": True,

        "target_columns_excluded_from_predictors": True,

        "original_task_membership_verified": True,

        "original_available_target_fields_verified": True,

        "frozen_feature_order_preserved": True,

        "frozen_implementations_unchanged": True,

        "protected_files_unchanged": True,

        "original_split_assignments_preserved": True,

        "original_similarity_groups_preserved": True,

        "cross_partition_hash_leakage": 0,

        "similarity_group_leakage": 0,

        "availability_masks_binary": True,

        "missing_values_preserved_as_nan": True,

        "exploratory_analysis_partition": "train",

        "validation_used_for_feature_selection": False,

        "test_used_for_feature_selection": False,

        "test_used_for_model_selection": False,

        "feature_selection_applied": False,

        "imputation_applied": False,

        "feature_scaling_applied": False,

        "resampling_applied": False,

        "preprocessing_parameters_fitted": False,

        "primary_records_removed": 0,

        "models_trained": 0,

        "anatomical_accuracy_established": False,

        "output_file_sha256": output_hashes,

        "model_preparation_input_verification_passed": True,

        "ready_for_predictor_target_separation": True,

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

    print("PHASE 9.1 FINAL SUMMARY")

    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nPHASE 9.1 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 9.2")

    print("PREDICTOR AND TARGET VARIABLE SEPARATION")


if __name__ == "__main__":

    main()
