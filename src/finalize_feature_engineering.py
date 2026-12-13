
"""
Phase 8.16 - Feature Engineering Completion
Indian Yoga Posture Detection

Final integrity audit, documentation and
Phase 9 model preparation handover.

No feature regeneration, feature selection,
imputation, scaling or model training.
"""

import json
import hashlib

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

COMPLETE_DIR = DATA_DIR / "features" / "complete"

TASK_DIR = DATA_DIR / "features" / "tasks"

MASTER_PATH = (
    COMPLETE_DIR / "complete_geometric_features.csv"
)

FIGURES_DIR = (
    PROJECT_ROOT / "results" / "figures" / "features"
)

SUMMARY_PATH = (
    REPORTS_DIR
    / "feature_engineering_completion_summary.json"
)

REPORT_PATH = (
    REPORTS_DIR
    / "feature_engineering_completion_report.md"
)

INVENTORY_PATH = (
    REPORTS_DIR
    / "feature_engineering_artifact_inventory.csv"
)

HANDOVER_PATH = (
    REPORTS_DIR
    / "model_preparation_handover.json"
)

SPLITS = ["train", "validation", "test"]

EXPECTED_TASKS = {
    "asana": (4515, 975, 939, 10),

    "correctness": (4785, 1044, 1003, 2),

    "conditioned_correctness": (4515, 975, 939, 18),

    "supervised_correctness": (4416, 955, 915, 16),

    "reference": (99, 20, 24, 2),

    "step": (4005, 858, 826, 49)
}

SOURCE_REPORTS = {
    "configuration":
        "final_feature_configuration.json",

    "freeze":
        "feature_configuration_freeze_summary.json",

    "generation_handover":
        "feature_generation_handover.json",

    "generation":
        "complete_feature_generation_summary.json",

    "validation":
        "independent_feature_validation_summary.json",

    "visualization":
        "feature_visualization_summary.json",

    "coverage":
        "task_feature_coverage_summary.json"
}


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    require(
        path.exists(),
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


def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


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


# ============================================================
# 3. ARTIFACT INTEGRITY REGISTRY
# ============================================================

class ArtifactRegistry:

    def __init__(self):

        self.artifacts = {}

    def register(
        self,
        path,
        category,
        expected_hash=None
    ):

        path = path.resolve()

        require(
            path.is_file(),
            f"Artifact missing: {path}"
        )

        require(
            path.stat().st_size > 0,
            f"Empty artifact: {path}"
        )

        actual_hash = calculate_sha256(path)

        if expected_hash is not None:

            require(
                actual_hash == expected_hash,
                f"Artifact integrity failure: {path}"
            )

        key = relative_path(path)

        if key in self.artifacts:

            previous = self.artifacts[key]

            require(
                previous["sha256"] == actual_hash,
                f"Conflicting artifact hash: {key}"
            )

            previous["historical_hash_verified"] = (
                previous["historical_hash_verified"]
                or expected_hash is not None
            )

        else:

            self.artifacts[key] = {
                "artifact_path": key,

                "category": category,

                "size_bytes":
                    path.stat().st_size,

                "sha256": actual_hash,

                "historical_hash_verified":
                    expected_hash is not None,

                "integrity_verified": True
            }

        return actual_hash

    def verify_all(self):

        for name, record in self.artifacts.items():

            path = PROJECT_ROOT / name

            require(
                calculate_sha256(path)
                == record["sha256"],
                f"Protected artifact changed: {name}"
            )

        return True

    def to_dataframe(self):

        return (
            pd.DataFrame(
                list(self.artifacts.values())
            )
            .sort_values(
                ["category", "artifact_path"]
            )
            .reset_index(drop=True)
        )

    def hash_mapping(self):

        return {
            name: record["sha256"]
            for name, record in self.artifacts.items()
        }


# ============================================================
# 4. LOAD PREVIOUS PHASE REPORTS
# ============================================================

def load_source_reports(registry):

    reports = {}

    for name, filename in SOURCE_REPORTS.items():

        path = REPORTS_DIR / filename

        registry.register(
            path,
            "phase_summary"
        )

        reports[name] = read_json(path)

    print("Previous phase reports loaded: PASSED")

    return reports


# ============================================================
# 5. VERIFY PHASE COMPLETION
# ============================================================

def verify_phase_completion(reports):

    generation = reports["generation"]

    validation = reports["validation"]

    visualization = reports["visualization"]

    coverage = reports["coverage"]

    checks = {
        "phase_8_12_generation_completed":
            generation[
                "complete_feature_generation_completed"
            ],

        "phase_8_12_primary_records_preserved":
            generation["primary_images_retained"] == 6920,

        "phase_8_13_independent_validation_passed":
            validation[
                "independent_numerical_validation_passed"
            ],

        "phase_8_13_all_features_passed":
            validation["features_passed"] == 125,

        "phase_8_13_zero_mask_mismatches":
            validation["availability_mask_mismatches"] == 0,

        "phase_8_13_zero_numerical_mismatches":
            validation["numerical_feature_mismatches"] == 0,

        "phase_8_13_all_features_comparable":
            validation[
                "features_without_comparable_measurements"
            ] == 0,

        "phase_8_13_synthetic_tests_passed":
            validation["synthetic_tests_passed"]
            == validation["synthetic_tests_total"]
            == 26,

        "phase_8_14_visualization_completed":
            visualization["feature_visualization_completed"],

        "phase_8_14_training_only_analysis":
            visualization["analysis_partition"] == "train"
            and visualization["validation_records_analyzed"] == 0
            and visualization["test_records_analyzed"] == 0,

        "phase_8_14_training_measurements_verified":
            visualization["available_training_measurements"]
            == 332643,

        "phase_8_15_coverage_validation_passed":
            coverage[
                "task_feature_coverage_validation_passed"
            ],

        "phase_8_15_all_tasks_validated":
            coverage["tasks_validated"] == 6,

        "phase_8_15_all_datasets_verified":
            coverage["serialized_task_datasets_verified"]
            == 18,

        "phase_8_15_zero_hash_leakage":
            coverage["cross_partition_hash_leakage"] == 0,

        "phase_8_15_zero_similarity_group_leakage":
            coverage["similarity_group_leakage"] == 0,

        "phase_8_15_all_classes_retained":
            coverage["all_original_task_classes_retained"],

        "phase_8_15_original_splits_preserved":
            coverage["original_split_assignments_preserved"],

        "phase_8_15_ready_for_completion":
            coverage[
                "ready_for_feature_engineering_completion"
            ]
    }

    for phase in [
        generation,
        validation,
        visualization,
        coverage
    ]:

        require(
            phase["protected_files_unchanged"]
            if "protected_files_unchanged" in phase
            else phase["protected_input_files_unchanged"],
            "Previous phase input protection failed."
        )

        require(
            not phase["feature_selection_applied"],
            "Unexpected feature selection."
        )

        require(
            not phase["imputation_applied"],
            "Unexpected imputation."
        )

        require(
            not phase["feature_scaling_applied"],
            "Unexpected scaling."
        )

        require(
            phase["models_trained"] == 0,
            "Unexpected trained models."
        )

        require(
            phase["primary_records_removed"] == 0,
            "Unexpected primary record removal."
        )

        require(
            not phase["validation_used_for_feature_selection"]
            if "validation_used_for_feature_selection" in phase
            else phase["validation_records_analyzed"] == 0,
            "Validation-based feature selection detected."
        )

        require(
            not phase["test_used_for_feature_selection"]
            if "test_used_for_feature_selection" in phase
            else phase["test_records_analyzed"] == 0,
            "Test-based feature selection detected."
        )

    for name, passed in checks.items():

        require(
            bool(passed),
            f"Phase completion check failed: {name}"
        )

        print("[PASS]", name)

    return {
        name: bool(passed)
        for name, passed in checks.items()
    }


# ============================================================
# 6. VERIFY HISTORICAL ARTIFACT HASHES
# ============================================================

def verify_historical_artifacts(
    reports,
    registry
):

    generation = reports["generation"]

    visualization = reports["visualization"]

    coverage = reports["coverage"]

    # Phase 8.12 complete feature datasets.

    for name, expected in generation[
        "output_file_sha256"
    ].items():

        if name == "complete_dataset":

            path = MASTER_PATH

        else:

            require(
                name in SPLITS,
                f"Unknown generation artifact: {name}"
            )

            path = (
                COMPLETE_DIR
                / "splits"
                / f"{name}.csv"
            )

        registry.register(
            path,
            "complete_feature_dataset",
            expected
        )

    # Phase 8.14 and 8.15 protected inputs.

    for phase in [visualization, coverage]:

        for name, expected in phase[
            "protected_input_sha256"
        ].items():

            normalized_name = name.replace(
                "\\", "/"
            )

            registry.register(
                PROJECT_ROOT / normalized_name,
                "protected_input",
                expected
            )

    # Phase 8.14 generated reports.

    for name, expected in visualization[
        "output_report_sha256"
    ].items():

        registry.register(
            REPORTS_DIR / name,
            "feature_eda_report",
            expected
        )

    # Phase 8.14 generated figures.

    for name, expected in visualization[
        "output_figure_sha256"
    ].items():

        registry.register(
            FIGURES_DIR / "eda" / name,
            "feature_eda_figure",
            expected
        )

    # Phase 8.15 task datasets.

    for name, expected in coverage[
        "output_dataset_sha256"
    ].items():

        registry.register(
            PROJECT_ROOT / name,
            "task_feature_dataset",
            expected
        )

    # Phase 8.15 reports.

    for name, expected in coverage[
        "output_report_sha256"
    ].items():

        registry.register(
            REPORTS_DIR / name,
            "task_coverage_report",
            expected
        )

    # Phase 8.15 figures.

    for name, expected in coverage[
        "output_figure_sha256"
    ].items():

        registry.register(
            FIGURES_DIR / "task_coverage" / name,
            "task_coverage_figure",
            expected
        )

    # Phase 8.12 feature extraction adapter.

    registry.register(
        PROJECT_ROOT
        / "src"
        / "feature_extraction_adapter.py",

        "feature_implementation",

        generation["feature_adapter_sha256"]
    )

    # Phase 8.12 protected source datasets.

    from config import (
        BASELINE_IMAGE_LANDMARK_PATH,
        BASELINE_WORLD_LANDMARK_PATH,
        NORMALIZATION_METADATA_PATH,
        UNIFIED_TRAIN_FEATURE_PATH
    )

    protected_generation_paths = {
        "baseline_image_landmarks":
            BASELINE_IMAGE_LANDMARK_PATH,

        "baseline_world_landmarks":
            BASELINE_WORLD_LANDMARK_PATH,

        "normalization_metadata":
            NORMALIZATION_METADATA_PATH,

        "unified_training_features":
            UNIFIED_TRAIN_FEATURE_PATH
    }

    for name, expected in generation[
        "protected_input_sha256"
    ].items():

        require(
            name in protected_generation_paths,
            f"Unknown protected generation input: {name}"
        )

        registry.register(
            protected_generation_paths[name],
            "feature_generation_input",
            expected
        )

    print("Historical artifact hashes: PASSED")


# ============================================================
# 7. VERIFY FROZEN FEATURE CONFIGURATION
# ============================================================

def verify_frozen_schema(registry):

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    require(
        schema.feature_count == 125,
        "Unexpected frozen feature count."
    )

    require(
        len(schema.mask_names) == 125,
        "Unexpected frozen mask count."
    )

    require(
        schema.predictor_count == 250,
        "Unexpected predictor count."
    )

    require(
        len(schema.dataset_columns) == 254,
        "Unexpected master column count."
    )

    require(
        len(set(schema.predictor_names)) == 250,
        "Duplicate predictor names."
    )

    require(
        not set(schema.feature_names)
        & set(schema.mask_names),
        "Feature and mask name collision."
    )

    require(
        not set(schema.identity_columns)
        & set(schema.predictor_names),
        "Identity fields included as predictors."
    )

    registry.register(
        REPORTS_DIR / "final_feature_schema.csv",
        "frozen_schema"
    )

    registry.register(
        REPORTS_DIR / "final_feature_configuration.json",
        "frozen_configuration"
    )

    registry.register(
        PROJECT_ROOT / "src" / "config.py",
        "frozen_configuration"
    )

    schema.verify_implementation_files()

    print("Frozen feature configuration: PASSED")

    return schema


# ============================================================
# 8. VERIFY MASTER FEATURE DATASET
# ============================================================

def verify_master_dataset(schema):

    master = pd.read_csv(
        MASTER_PATH,
        float_precision="round_trip"
    )

    require(
        master.shape == (6920, 254),
        "Master dataset shape mismatch."
    )

    schema.validate_dataset(master)

    require(
        master["sha256"].is_unique,
        "Duplicate primary hashes."
    )

    require(
        master.groupby(
            "similarity_group_id"
        )["split"].nunique().max() == 1,
        "Master similarity group leakage."
    )

    values = master[
        schema.feature_names
    ].to_numpy(dtype=float)

    masks = master[
        schema.mask_names
    ].to_numpy()

    require(
        np.isin(masks, [0, 1]).all(),
        "Non-binary availability masks."
    )

    require(
        np.array_equal(
            np.isfinite(values),
            masks.astype(bool)
        ),
        "Master feature-mask inconsistency."
    )

    require(
        not np.isinf(values).any(),
        "Infinite geometric measurements."
    )

    available = int(masks.sum())

    require(
        available == 474331,
        "Master available measurement mismatch."
    )

    require(
        int(masks.size - available) == 390669,
        "Master missing measurement mismatch."
    )

    split_counts = {
        str(name): int(count)
        for name, count in
        master["split"].value_counts().items()
    }

    require(
        split_counts == {
            "train": 4846,
            "validation": 1058,
            "test": 1016
        },
        "Master split distribution mismatch."
    )

    train = master[
        master["split"] == "train"
    ]

    train_masks = train[
        schema.mask_names
    ].to_numpy(dtype=np.int32)

    require(
        int(train_masks.sum()) == 332643,
        "Training measurement mismatch."
    )

    require(
        int(
            (train_masks.sum(axis=1) == 0).sum()
        ) == 3,
        "Zero-feature training record mismatch."
    )

    require(
        int(
            (train_masks.sum(axis=1) == 125).sum()
        ) == 453,
        "Complete-feature training record mismatch."
    )

    statistics = {
        "master_dataset_shape":
            list(master.shape),

        "primary_records": len(master),

        "split_distribution": split_counts,

        "geometric_features":
            schema.feature_count,

        "availability_masks":
            len(schema.mask_names),

        "candidate_predictors":
            schema.predictor_count,

        "candidate_measurements":
            int(masks.size),

        "available_measurements": available,

        "missing_measurements":
            int(masks.size - available),

        "feature_availability_percentage":
            100 * available / masks.size,

        "training_candidate_measurements":
            int(train_masks.size),

        "training_available_measurements":
            int(train_masks.sum()),

        "training_missing_measurements":
            int(train_masks.size - train_masks.sum()),

        "training_feature_availability_percentage":
            100 * train_masks.sum() / train_masks.size,

        "training_images_with_zero_features":
            int(
                (train_masks.sum(axis=1) == 0).sum()
            ),

        "training_images_with_all_features":
            int(
                (train_masks.sum(axis=1) == 125).sum()
            ),

        "training_features_with_zero_availability":
            int(
                (train_masks.sum(axis=0) == 0).sum()
            )
    }

    statistics[
        "training_feature_availability_percentage"
    ] = float(
        statistics[
            "training_feature_availability_percentage"
        ]
    )

    print("Master feature dataset: PASSED")

    return master, statistics


# ============================================================
# 9. VERIFY COMPLETE FEATURE PARTITIONS
# ============================================================

def verify_complete_partitions(
    master,
    schema
):

    verified = 0

    for split in SPLITS:

        path = (
            COMPLETE_DIR / "splits" / f"{split}.csv"
        )

        frame = pd.read_csv(
            path,
            float_precision="round_trip"
        )

        schema.validate_dataset(frame)

        expected = (
            master[master["split"] == split]
            .set_index("sha256")
            .sort_index()
        )

        actual = (
            frame
            .set_index("sha256")
            .sort_index()
        )

        require(
            actual.index.equals(expected.index),
            f"Partition hash mismatch: {split}"
        )

        for column in [
            "image_path",
            "similarity_group_id",
            "split"
        ]:

            require(
                np.array_equal(
                    actual[column].astype(str).to_numpy(),
                    expected[column].astype(str).to_numpy()
                ),
                f"Partition identity mismatch: {split}"
            )

        require(
            np.array_equal(
                actual[schema.mask_names].to_numpy(),
                expected[schema.mask_names].to_numpy()
            ),
            f"Partition mask mismatch: {split}"
        )

        require(
            np.allclose(
                actual[schema.feature_names].to_numpy(),
                expected[schema.feature_names].to_numpy(),
                atol=1e-10,
                rtol=0,
                equal_nan=True
            ),
            f"Partition feature mismatch: {split}"
        )

        verified += 1

        print(
            f"Complete partition {split}: PASSED"
        )

    return verified


# ============================================================
# 10. VERIFY ALL TASK DATASETS
# ============================================================

def verify_task_datasets(
    master,
    schema,
    coverage
):

    master_index = master.set_index("sha256")

    verified = 0

    task_details = {}

    for task, expected in EXPECTED_TASKS.items():

        hash_sets = {}

        group_sets = {}

        class_sets = {}

        counts = {}

        for index, split in enumerate(SPLITS):

            path = (
                TASK_DIR / task / f"{split}.csv"
            )

            frame = pd.read_csv(
                path,
                float_precision="round_trip"
            )

            require(
                len(frame) == expected[index],
                f"Task record count mismatch: {task}/{split}"
            )

            require(
                frame["sha256"].is_unique,
                f"Duplicate task hashes: {task}/{split}"
            )

            require(
                frame["split"].eq(split).all(),
                f"Task split mismatch: {task}/{split}"
            )

            require(
                not frame["task_class"].isna().any(),
                f"Missing task labels: {task}/{split}"
            )

            require(
                frame["task_class"].nunique()
                == expected[3],
                f"Task class mismatch: {task}/{split}"
            )

            schema.validate_dataset(
                frame[list(schema.dataset_columns)]
            )

            require(
                frame["sha256"].isin(
                    master_index.index
                ).all(),
                f"Unknown task hashes: {task}/{split}"
            )

            aligned = master_index.loc[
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
                    f"Task identity mismatch: {task}/{split}"
                )

            require(
                np.array_equal(
                    frame[schema.mask_names].to_numpy(),
                    aligned[schema.mask_names].to_numpy()
                ),
                f"Task mask mismatch: {task}/{split}"
            )

            require(
                np.allclose(
                    frame[schema.feature_names].to_numpy(),
                    aligned[schema.feature_names].to_numpy(),
                    atol=1e-10,
                    rtol=0,
                    equal_nan=True
                ),
                f"Task feature mismatch: {task}/{split}"
            )

            if task == "supervised_correctness":

                require(
                    not frame["asana_name"].isin([
                        "Sarvangasana",
                        "Viparita Karani"
                    ]).any(),
                    "Reference-only asana in supervised data."
                )

            if task == "reference":

                require(
                    frame["correctness"].eq("Right").all(),
                    "Invalid reference correctness label."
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

            verified += 1

            print(
                f"Task {task}/{split}: PASSED"
            )

        for index, first in enumerate(SPLITS):

            for second in SPLITS[index + 1:]:

                require(
                    not hash_sets[first]
                    & hash_sets[second],
                    f"Task hash leakage: {task}"
                )

                require(
                    not group_sets[first]
                    & group_sets[second],
                    f"Task group leakage: {task}"
                )

                require(
                    class_sets[first]
                    == class_sets[second],
                    f"Task class coverage mismatch: {task}"
                )

        previous = coverage["task_summary"][task]

        require(
            counts == previous["split_distribution"],
            f"Historical task count mismatch: {task}"
        )

        task_details[task] = {
            "original_records":
                previous["original_records"],

            "records_with_features":
                sum(counts.values()),

            "record_coverage_percentage":
                previous["record_coverage_percentage"],

            "classes":
                expected[3],

            "split_distribution":
                counts,

            "hash_leakage": 0,

            "similarity_group_leakage": 0,

            "integrity_verified": True
        }

    require(
        verified == 18,
        "Not all task datasets were verified."
    )

    return verified, task_details


# ============================================================
# 11. VERIFY VALIDATION AND COVERAGE REPORTS
# ============================================================

def verify_supporting_reports(registry):

    expected_rows = {
        "independent_feature_validation.csv": 125,

        "independent_feature_split_validation.csv": 3,

        "independent_feature_validation_failures.csv": 0,

        "independent_feature_synthetic_tests.csv": 26,

        "training_geometric_feature_statistics.csv": 125,

        "training_image_feature_missingness.csv": 4846,

        "task_feature_coverage.csv": 18,

        "task_class_feature_coverage.csv": 291,

        "task_feature_availability.csv": 2250,

        "task_feature_class_availability.csv": 36375
    }

    for name, expected in expected_rows.items():

        path = REPORTS_DIR / name

        registry.register(
            path,
            "supporting_validation_report"
        )

        frame = pd.read_csv(path)

        require(
            len(frame) == expected,
            f"Supporting report row mismatch: {name}"
        )

        print(
            f"Report {name}: PASSED"
        )

    validation = pd.read_csv(
        REPORTS_DIR
        / "independent_feature_validation.csv"
    )

    require(
        validation["mask_mismatches"].sum() == 0,
        "Independent report mask mismatches."
    )

    require(
        validation["numerical_mismatches"].sum() == 0,
        "Independent report numerical mismatches."
    )

    require(
        validation["comparable_measurements"].sum()
        == 474331,
        "Independent comparison count mismatch."
    )

    require(
        validation["validation_passed"]
        .astype(str)
        .str.lower()
        .eq("true")
        .all(),
        "Feature validation report contains failures."
    )

    synthetic = pd.read_csv(
        REPORTS_DIR
        / "independent_feature_synthetic_tests.csv"
    )

    require(
        synthetic["passed"]
        .astype(str)
        .str.lower()
        .eq("true")
        .all(),
        "Synthetic validation report contains failures."
    )

    return len(expected_rows)


# ============================================================
# 12. MODEL PREPARATION REQUIREMENTS
# ============================================================

def build_model_preparation_requirements():

    return {
        "primary_tasks": [
            "asana",
            "supervised_correctness"
        ],

        "auxiliary_tasks": [
            "correctness",
            "conditioned_correctness",
            "reference",
            "step"
        ],

        "preserve_original_feature_datasets": True,

        "preserve_original_split_assignments": True,

        "preserve_similarity_groups": True,

        "fit_preprocessing_on_training_only": True,

        "fit_feature_selection_on_training_only": True,

        "apply_fitted_preprocessing_to_validation": True,

        "apply_fitted_preprocessing_to_test": True,

        "use_validation_for_model_selection": True,

        "use_test_for_model_selection": False,

        "use_test_for_threshold_tuning": False,

        "exclude_identity_columns_from_predictors": True,

        "exclude_target_labels_from_predictors": True,

        "preserve_missingness_information": True,

        "evaluate_native_missing_value_models": True,

        "evaluate_training_fitted_imputation": True,

        "evaluate_feature_scaling_when_required": True,

        "evaluate_class_imbalance_strategies": True,

        "define_zero_feature_record_policy": True,

        "define_inference_abstention_policy": True,

        "evaluate_mask_only_baseline": True,

        "evaluate_geometry_only_baseline": True,

        "evaluate_geometry_plus_masks": True,

        "use_group_aware_cross_validation": True,

        "independent_participant_validation_required": True,

        "clinical_validation_required_for_health_claims": True,

        "preprocessing_policy_frozen": False,

        "feature_selection_policy_frozen": False,

        "model_architecture_selected": False
    }


# ============================================================
# 13. DOCUMENT PROJECT LIMITATIONS
# ============================================================

def build_limitations():

    return [
        "The primary dataset contains only baseline "
        "MediaPipe Full landmark detections.",

        "Recovered landmarks are excluded from the "
        "primary feature dataset.",

        "Pose detection coverage is not anatomical accuracy.",

        "Numerical feature validation confirms mathematical "
        "consistency, not anatomical correctness.",

        "Approximately 45 percent of candidate geometric "
        "measurements are unavailable.",

        "Missing values may be related to posture, "
        "occlusion, camera viewpoint or detector behavior.",

        "Three primary training records have no available "
        "geometric features.",

        "The dataset has substantial asana class imbalance.",

        "Similarity-group separation does not establish "
        "independent participants or recording sessions.",

        "The original dataset is documented as involving "
        "a single performer.",

        "Independent participant evaluation is required "
        "before generalization claims.",

        "Camera-relative orientation is not calibrated "
        "physical orientation relative to gravity.",

        "Sarvangasana and Viparita Karani are excluded "
        "from supervised binary correctness training.",

        "Reference-only data cannot establish reliable "
        "Right/Wrong classification thresholds.",

        "Availability masks may encode detector-specific "
        "or dataset-specific shortcuts.",

        "No machine learning performance has been "
        "established during feature engineering.",

        "The system is not clinically validated and "
        "must not be presented as a medical diagnostic tool."
    ]


# ============================================================
# 14. GENERATE PHASE 9 HANDOVER
# ============================================================

def build_handover(
    schema,
    statistics,
    task_details,
    registry,
    requirements,
    limitations
):

    task_paths = {}

    for task in EXPECTED_TASKS:

        task_paths[task] = {
            split: relative_path(
                TASK_DIR / task / f"{split}.csv"
            )
            for split in SPLITS
        }

    return {
        "handover_version": "1.0",

        "source_phase": "8.16",

        "destination_phase": "9",

        "handover_status":
            "ready_for_model_preparation",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "primary_landmark_source":
            "baseline_mediapipe_full",

        "primary_dataset":
            statistics,

        "feature_schema": {
            "configuration_path":
                "results/reports/final_feature_configuration.json",

            "schema_path":
                "results/reports/final_feature_schema.csv",

            "feature_count":
                schema.feature_count,

            "mask_count":
                len(schema.mask_names),

            "predictor_count":
                schema.predictor_count,

            "identity_columns":
                list(schema.identity_columns),

            "feature_names":
                list(schema.feature_names),

            "availability_mask_names":
                list(schema.mask_names),

            "candidate_predictor_names":
                list(schema.predictor_names),

            "frozen_feature_order_preserved": True
        },

        "feature_extraction_adapter":
            "src/feature_extraction_adapter.py",

        "master_feature_dataset":
            relative_path(MASTER_PATH),

        "task_dataset_paths":
            task_paths,

        "task_dataset_summary":
            task_details,

        "primary_model_targets": {
            "asana": {
                "target_column": "asana_name",
                "classes": 10
            },

            "supervised_correctness": {
                "target_column": "correctness",

                "conditioning_column":
                    "asana_name",

                "supported_asanas": 8,

                "binary_labels": [
                    "Right",
                    "Wrong"
                ]
            }
        },

        "reference_only_asanas": [
            "Sarvangasana",
            "Viparita Karani"
        ],

        "model_preparation_requirements":
            requirements,

        "protected_artifact_sha256":
            registry.hash_mapping(),

        "limitations":
            limitations,

        "feature_engineering_completed": True,

        "feature_configuration_frozen": True,

        "feature_selection_completed": False,

        "preprocessing_parameters_fitted": False,

        "models_trained": 0,

        "anatomical_accuracy_established": False,

        "ready_for_direct_model_fitting": False,

        "ready_for_phase_9": True
    }


# ============================================================
# 15. GENERATE FINAL MARKDOWN REPORT
# ============================================================

def build_completion_report(
    statistics,
    reports,
    task_details,
    requirements,
    limitations,
    inventory_count
):

    validation = reports["validation"]

    visualization = reports["visualization"]

    lines = [
        "# Indian Yoga Posture Detection",

        "## Phase 8 - Feature Engineering Completion",

        "",

        "### 1. Executive Summary",

        "",

        "The geometric feature engineering pipeline "
        "has completed its computational validation.",

        "",

        f"- Primary records: "
        f"{statistics['primary_records']}",

        f"- Geometric features: "
        f"{statistics['geometric_features']}",

        f"- Availability masks: "
        f"{statistics['availability_masks']}",

        f"- Candidate predictors: "
        f"{statistics['candidate_predictors']}",

        f"- Verified input artifacts: {inventory_count}",

        "",

        "### 2. Geometric Feature Families",

        "",

        "| Feature category | Count |",

        "|---|---:|",

        "| 2D joint angles | 10 |",

        "| 3D joint angles | 10 |",

        "| Body orientation | 13 |",

        "| Bilateral symmetry | 40 |",

        "| Normalized skeletal distances | 36 |",

        "| Skeletal distance ratios | 16 |",

        "| Total | 125 |",

        "",

        "The frozen schema may group distances and "
        "ratios under one feature family.",

        "",

        "### 3. Dataset Distribution",

        "",

        "| Partition | Records |",

        "|---|---:|"
    ]

    for split, count in statistics[
        "split_distribution"
    ].items():

        lines.append(
            f"| {split} | {count} |"
        )

    lines.extend([
        "",

        "### 4. Feature Availability",

        "",

        "| Parameter | Result |",

        "|---|---:|",

        f"| Candidate measurements | "
        f"{statistics['candidate_measurements']} |",

        f"| Available measurements | "
        f"{statistics['available_measurements']} |",

        f"| Missing measurements | "
        f"{statistics['missing_measurements']} |",

        f"| Overall availability | "
        f"{statistics['feature_availability_percentage']:.4f}% |",

        f"| Training availability | "
        f"{statistics['training_feature_availability_percentage']:.4f}% |",

        f"| Zero-feature training images | "
        f"{statistics['training_images_with_zero_features']} |",

        f"| Complete-feature training images | "
        f"{statistics['training_images_with_all_features']} |",

        "",

        "### 5. Independent Numerical Validation",

        "",

        f"- Features passed: "
        f"{validation['features_passed']}/125",

        f"- Synthetic tests passed: "
        f"{validation['synthetic_tests_passed']}/26",

        f"- Availability mask mismatches: "
        f"{validation['availability_mask_mismatches']}",

        f"- Numerical feature mismatches: "
        f"{validation['numerical_feature_mismatches']}",

        "",

        "| Feature family | Maximum absolute error |",

        "|---|---:|"
    ])

    for family, error in validation[
        "maximum_absolute_errors_by_family"
    ].items():

        lines.append(
            f"| {family} | {error:.12e} |"
        )

    lines.extend([
        "",

        "### 6. Training Feature EDA",

        "",

        f"- Training records analyzed: "
        f"{visualization['training_records_analyzed']}",

        f"- Highly correlated feature pairs: "
        f"{visualization['high_correlation_feature_pairs']}",

        f"- Constant features: "
        f"{visualization['constant_available_training_features']}",

        f"- Supported correctness comparisons: "
        f"{visualization['correctness_comparisons_with_sufficient_samples']}",

        "- No feature or outlier removal performed.",

        "",

        "### 7. Task-Specific Dataset Coverage",

        "",

        "| Task | Train | Validation | Test | Total | Classes | Coverage |",

        "|---|---:|---:|---:|---:|---:|---:|"
    ])

    for task, result in task_details.items():

        counts = result["split_distribution"]

        lines.append(
            f"| {task} "
            f"| {counts['train']} "
            f"| {counts['validation']} "
            f"| {counts['test']} "
            f"| {result['records_with_features']} "
            f"| {result['classes']} "
            f"| {result['record_coverage_percentage']:.2f}% |"
        )

    lines.extend([
        "",

        "Task datasets overlap and must not be "
        "summed as unique images.",

        "",

        "### 8. Data Integrity",

        "",

        "- Original split assignments preserved.",

        "- Original similarity groups preserved.",

        "- Cross-partition hash leakage: zero.",

        "- Similarity-group leakage: zero.",

        "- Missing measurements preserved as NaN.",

        "- Binary availability masks preserved.",

        "- Frozen feature configuration preserved.",

        "",

        "### 9. Model Preparation Requirements",

        ""
    ])

    for name, value in requirements.items():

        lines.append(
            f"- {name}: {value}"
        )

    lines.extend([
        "",

        "### 10. Limitations",

        ""
    ])

    for limitation in limitations:

        lines.append(
            f"- {limitation}"
        )

    lines.extend([
        "",

        "### 11. Final Conclusion",

        "",

        "Phase 8 computational feature engineering "
        "is complete. The project is ready for Phase 9 "
        "model preparation, but not direct model fitting "
        "until preprocessing and modeling policies are "
        "established.",

        "",

        "Anatomical accuracy, clinical validity and "
        "generalization to independent participants "
        "remain unestablished.",

        ""
    ])

    return "\n".join(lines)


# ============================================================
# 16. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print("PHASE 8.16: FEATURE ENGINEERING COMPLETION")

    print("=" * 70)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    registry = ArtifactRegistry()

    reports = load_source_reports(
        registry
    )

    completion_checks = verify_phase_completion(
        reports
    )

    verify_historical_artifacts(
        reports,
        registry
    )

    schema = verify_frozen_schema(
        registry
    )

    master, statistics = verify_master_dataset(
        schema
    )

    complete_partitions_verified = (
        verify_complete_partitions(
            master,
            schema
        )
    )

    task_datasets_verified, task_details = (
        verify_task_datasets(
            master,
            schema,
            reports["coverage"]
        )
    )

    supporting_reports_verified = (
        verify_supporting_reports(
            registry
        )
    )

    requirements = (
        build_model_preparation_requirements()
    )

    limitations = build_limitations()

    # Final verification before creating new artifacts.

    registry.verify_all()

    schema.verify_implementation_files()

    inventory = registry.to_dataframe()

    require(
        inventory["artifact_path"].is_unique,
        "Duplicate inventory paths."
    )

    inventory.to_csv(
        INVENTORY_PATH,
        index=False
    )

    handover = build_handover(
        schema,
        statistics,
        task_details,
        registry,
        requirements,
        limitations
    )

    write_json(
        HANDOVER_PATH,
        handover
    )

    report = build_completion_report(
        statistics,
        reports,
        task_details,
        requirements,
        limitations,
        len(inventory)
    )

    REPORT_PATH.write_text(
        report,
        encoding="utf-8"
    )

    # Verify newly serialized artifacts.

    loaded_handover = read_json(
        HANDOVER_PATH
    )

    require(
        loaded_handover == handover,
        "Serialized handover mismatch."
    )

    loaded_inventory = pd.read_csv(
        INVENTORY_PATH
    )

    require(
        len(loaded_inventory) == len(inventory),
        "Serialized inventory count mismatch."
    )

    require(
        loaded_inventory["artifact_path"].is_unique,
        "Serialized inventory duplicate paths."
    )

    require(
        loaded_inventory["sha256"].tolist()
        == inventory["sha256"].tolist(),
        "Serialized inventory hash mismatch."
    )

    require(
        REPORT_PATH.read_text(encoding="utf-8")
        == report,
        "Serialized completion report mismatch."
    )

    output_hashes = {
        relative_path(path):
            calculate_sha256(path)

        for path in [
            INVENTORY_PATH,
            HANDOVER_PATH,
            REPORT_PATH
        ]
    }

    # Ensure all source artifacts remain unchanged.

    registry.verify_all()

    schema.verify_implementation_files()

    summary = {
        "phase": "8.16",

        "phase_name":
            "Feature Engineering Completion and Final Handover",

        "completed_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "primary_landmark_source":
            "baseline_mediapipe_full",

        **statistics,

        "tasks_verified":
            len(task_details),

        "task_datasets_verified":
            task_datasets_verified,

        "complete_partitions_verified":
            complete_partitions_verified,

        "supporting_reports_verified":
            supporting_reports_verified,

        "task_summary":
            task_details,

        "independent_features_passed":
            reports["validation"]["features_passed"],

        "independent_numerical_mismatches":
            reports["validation"]["numerical_feature_mismatches"],

        "independent_mask_mismatches":
            reports["validation"]["availability_mask_mismatches"],

        "synthetic_tests_passed":
            reports["validation"]["synthetic_tests_passed"],

        "synthetic_tests_total":
            reports["validation"]["synthetic_tests_total"],

        "independently_comparable_measurements":
            reports["validation"][
                "independently_comparable_measurements"
            ],

        "phase_completion_checks":
            completion_checks,

        "phase_completion_checks_passed":
            sum(completion_checks.values()),

        "phase_completion_checks_total":
            len(completion_checks),

        "artifacts_in_inventory":
            len(inventory),

        "historically_hash_verified_artifacts":
            int(
                inventory[
                    "historical_hash_verified"
                ].sum()
            ),

        "artifact_inventory_total_bytes":
            int(inventory["size_bytes"].sum()),

        "all_registered_artifacts_verified": True,

        "protected_files_unchanged": True,

        "frozen_implementations_unchanged": True,

        "original_split_assignments_preserved": True,

        "original_similarity_groups_preserved": True,

        "all_original_task_classes_retained": True,

        "cross_partition_hash_leakage": 0,

        "similarity_group_leakage": 0,

        "missing_values_preserved_as_nan": True,

        "availability_masks_binary": True,

        "recovered_landmarks_merged": False,

        "feature_selection_applied": False,

        "imputation_applied": False,

        "feature_scaling_applied": False,

        "outlier_removal_applied": False,

        "preprocessing_parameters_fitted": False,

        "validation_used_for_feature_selection": False,

        "test_used_for_feature_selection": False,

        "primary_records_removed": 0,

        "models_trained": 0,

        "anatomical_accuracy_established": False,

        "clinical_validation_completed": False,

        "ready_for_direct_model_fitting": False,

        "limitations_documented":
            len(limitations),

        "completion_report_generated": True,

        "artifact_inventory_generated": True,

        "model_preparation_handover_generated": True,

        "output_file_sha256":
            output_hashes,

        "feature_engineering_completed": True,

        "phase_8_completed": True,

        "ready_for_phase_9": True
    }

    write_json(
        SUMMARY_PATH,
        summary
    )

    require(
        read_json(SUMMARY_PATH) == summary,
        "Serialized completion summary mismatch."
    )

    print("\n" + "=" * 70)

    print("PHASE 8.16 FINAL SUMMARY")

    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nPHASE 8.16 COMPLETED SUCCESSFULLY")

    print("PHASE 8 FEATURE ENGINEERING COMPLETED")

    print("READY FOR PHASE 9: MODEL PREPARATION")


if __name__ == "__main__":

    main()
