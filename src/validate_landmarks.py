
# ============================================================
# PHASE 6: LANDMARK DATASET VALIDATION
# ============================================================

import json
import numpy as np
import pandas as pd

from config import (
    MASTER_SPLIT_PATH,
    SPLITS_DIR,
    SPLIT_NAMES,
    SPLIT_MANIFESTS,
    POSE_LANDMARKS_PATH,
    POSE_WORLD_LANDMARKS_PATH,
    POSE_FAILURES_PATH,
    POSE_EXTRACTION_SUMMARY_PATH,
    LANDMARK_VALIDATION_SUMMARY_PATH,
    LANDMARK_CLASS_COVERAGE_PATH,
    LANDMARK_TASK_DIR,
    POSE_LANDMARK_NAMES,
    LANDMARK_ATTRIBUTES
)

from dataset_splitting import (
    get_stratification_labels
)


# ============================================================
# 1. LOAD DATA
# ============================================================

def read_csv(path):

    return pd.read_csv(
        path,
        dtype={"sha256": "string"}
    )


# ============================================================
# 2. VALIDATE LANDMARK FEATURES
# ============================================================

def validate_features(df, prefix):

    columns = [

        f"{prefix}_{name}_{attribute}"

        for name in POSE_LANDMARK_NAMES

        for attribute in LANDMARK_ATTRIBUTES
    ]

    assert len(columns) == 165

    assert all(
        column in df.columns
        for column in columns
    )

    values = df[columns].to_numpy(
        dtype=float
    )

    assert np.isfinite(values).all(), (
        f"Invalid numeric values in {prefix}"
    )

    for attribute in [
        "visibility",
        "presence"
    ]:

        selected = [

            f"{prefix}_{name}_{attribute}"

            for name in POSE_LANDMARK_NAMES
        ]

        probabilities = df[
            selected
        ].to_numpy(dtype=float)

        assert (
            probabilities >= -1e-6
        ).all()

        assert (
            probabilities <= 1 + 1e-6
        ).all()

    return columns


# ============================================================
# 3. VALIDATE MASTER ASSIGNMENTS
# ============================================================

def validate_assignments(df, master):

    assert df["sha256"].notna().all()

    assert df["sha256"].is_unique

    assert df["split"].isin(
        SPLIT_NAMES
    ).all()

    mapping = master.set_index(
        "sha256"
    )

    assert df["sha256"].isin(
        mapping.index
    ).all()

    assert df["sha256"].map(

        mapping["split"]

    ).eq(
        df["split"]
    ).all()

    assert df["sha256"].map(

        mapping["similarity_group_id"]

    ).eq(
        df["similarity_group_id"]
    ).all()


# ============================================================
# 4. CREATE LANDMARK-AVAILABLE TASK MANIFESTS
# ============================================================

def create_task_manifests(normalized):

    successful_hashes = set(
        normalized["sha256"]
    )

    quality_columns = [

        "sha256",

        "mean_visibility",

        "mean_presence",

        "reliable_landmark_count",

        "reliable_landmark_percentage"
    ]

    quality = normalized[
        quality_columns
    ]

    coverage_rows = []

    for name in SPLIT_MANIFESTS:

        output_dir = (
            LANDMARK_TASK_DIR / name
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for split_name in SPLIT_NAMES:

            source = read_csv(

                SPLITS_DIR

                / name

                / f"{split_name}.csv"
            )

            assert source["split"].eq(
                split_name
            ).all()

            source["class_label"] = (
                get_stratification_labels(
                    name,
                    source
                )
            )

            available = source[

                source["sha256"].isin(
                    successful_hashes
                )

            ].copy()

            available = available.merge(

                quality,

                on="sha256",

                how="left",

                validate="one_to_one"
            )

            available.to_csv(

                output_dir

                / f"{split_name}.csv",

                index=False
            )

            for label, subset in source.groupby(
                "class_label"
            ):

                total = len(subset)

                detected = int(

                    subset["sha256"].isin(
                        successful_hashes
                    ).sum()
                )

                coverage_rows.append({

                    "dataset": name,

                    "split": split_name,

                    "class_label": label,

                    "original_images": total,

                    "available_landmark_images":
                        detected,

                    "failed_images":
                        total - detected,

                    "retention_percentage": round(

                        detected / total * 100,

                        3
                    ),

                    "class_present": detected > 0
                })

    coverage = pd.DataFrame(
        coverage_rows
    )

    coverage.to_csv(

        LANDMARK_CLASS_COVERAGE_PATH,

        index=False
    )

    return coverage


# ============================================================
# 5. MAIN VALIDATION
# ============================================================

def main():

    print("=" * 65)

    print("PHASE 6: LANDMARK DATASET VALIDATION")

    print("=" * 65)

    with open(

        POSE_EXTRACTION_SUMMARY_PATH,

        encoding="utf-8"

    ) as file:

        extraction_summary = json.load(file)

    if not extraction_summary[
        "extraction_complete"
    ]:

        raise RuntimeError(
            "Full extraction must finish before validation."
        )

    master = read_csv(
        MASTER_SPLIT_PATH
    )

    normalized = read_csv(
        POSE_LANDMARKS_PATH
    )

    world = read_csv(
        POSE_WORLD_LANDMARKS_PATH
    )

    failures = read_csv(
        POSE_FAILURES_PATH
    )

    assert master["sha256"].is_unique

    assert len(normalized) > 0

    for df in [
        normalized,
        world,
        failures
    ]:

        validate_assignments(
            df,
            master
        )

    success_hashes = set(
        normalized["sha256"]
    )

    world_hashes = set(
        world["sha256"]
    )

    failure_hashes = set(
        failures["sha256"]
    )

    assert success_hashes == world_hashes

    assert not (
        success_hashes & failure_hashes
    )

    assert (
        success_hashes | failure_hashes
    ) == set(
        master["sha256"]
    )

    normalized_columns = validate_features(
        normalized,
        "lm"
    )

    world_columns = validate_features(
        world,
        "world"
    )

    assert (
        normalized["width"] > 0
    ).all()

    assert (
        normalized["height"] > 0
    ).all()

    assert normalized[
        "reliable_landmark_count"
    ].between(
        0, 33
    ).all()

    group_leakage = int(

        (
            normalized.groupby(
                "similarity_group_id"
            )["split"].nunique() > 1
        ).sum()
    )

    assert group_leakage == 0

    coverage = create_task_manifests(
        normalized
    )

    principal = coverage[
        coverage["dataset"].isin(
            [
                "asana",
                "supervised_correctness"
            ]
        )
    ]

    missing = coverage[
        ~coverage["class_present"]
    ]

    principal_missing = principal[
        ~principal["class_present"]
    ]

    summary = {

        "master_images": len(master),

        "successful_detections": len(normalized),

        "failed_detections": len(failures),

        "detection_rate_percentage": round(

            len(normalized) / len(master) * 100,

            3
        ),

        "all_master_images_accounted_for": True,

        "normalized_features": len(
            normalized_columns
        ),

        "world_features": len(
            world_columns
        ),

        "normalized_world_hashes_match": True,

        "all_landmark_values_finite": True,

        "split_assignments_preserved": True,

        "similarity_group_leakage": group_leakage,

        "principal_tasks_complete_coverage":
            principal_missing.empty,

        "all_tasks_complete_coverage":
            missing.empty,

        "missing_principal_classes": (

            principal_missing[
                [
                    "dataset",
                    "split",
                    "class_label"
                ]
            ].to_dict("records")
        ),

        "missing_auxiliary_classes": (

            missing[
                ~missing["dataset"].isin(
                    [
                        "asana",
                        "supervised_correctness"
                    ]
                )
            ][
                [
                    "dataset",
                    "split",
                    "class_label"
                ]
            ].to_dict("records")
        ),

        "phase_6_core_validation_passed":
            principal_missing.empty
    }

    with open(

        LANDMARK_VALIDATION_SUMMARY_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print(
        json.dumps(
            summary,
            indent=4
        )
    )

    print("\nCLASS RETENTION SUMMARY")

    print(

        coverage.groupby(
            ["dataset", "split"]
        )[
            [
                "original_images",
                "available_landmark_images",
                "failed_images"
            ]
        ].sum().to_string()
    )

    if not missing.empty:

        print("\nMISSING CLASS COVERAGE")

        print(
            missing.to_string(
                index=False
            )
        )

    if not summary[
        "phase_6_core_validation_passed"
    ]:

        raise RuntimeError(
            "Principal class coverage requires investigation."
        )

    print("\nPHASE 6 CORE VALIDATION PASSED")


if __name__ == "__main__":

    main()
