
# ============================================================
# PHASE 5: DATASET SPLIT VALIDATION
# ============================================================

import json
import pandas as pd

from itertools import combinations

from config import (
    SPLITS_DIR,
    SPLIT_NAMES,
    SPLIT_RATIOS,
    SPLIT_MANIFESTS,
    SIMILARITY_GROUPS_PATH,
    MASTER_SPLIT_PATH,
    SPLIT_VALIDATION_SUMMARY_PATH
)

from dataset_splitting import (
    get_stratification_labels
)


# ============================================================
# 1. CSV LOADING
# ============================================================

def read_manifest(path):

    return pd.read_csv(
        path,
        dtype={
            "sha256": "string",
            "similarity_group_id": "string",
            "perceptual_hash": "string"
        }
    )


# ============================================================
# 2. VALIDATE MASTER ASSIGNMENT
# ============================================================

def validate_master_assignment():

    master = read_manifest(
        MASTER_SPLIT_PATH
    )

    source = read_manifest(
        SIMILARITY_GROUPS_PATH
    )

    assert master["sha256"].notna().all()
    assert master["sha256"].is_unique
    assert master["similarity_group_id"].notna().all()

    assert master["split"].isin(
        SPLIT_NAMES
    ).all()

    assert len(master) == len(source)

    assert set(master["sha256"]) == set(
        source["sha256"]
    )

    source_mapping = source.set_index(
        "sha256"
    )["similarity_group_id"]

    assert master["sha256"].map(
        source_mapping
    ).eq(
        master["similarity_group_id"]
    ).all()

    group_split_counts = master.groupby(
        "similarity_group_id"
    )["split"].nunique()

    leaking_groups = int(
        (group_split_counts > 1).sum()
    )

    assert leaking_groups == 0

    group_sizes = master.groupby(
        "similarity_group_id"
    ).size()

    largest_group = group_sizes.idxmax()

    largest_group_split = master.loc[
        master["similarity_group_id"]
        == largest_group,
        "split"
    ].unique().tolist()

    assert largest_group_split == ["train"]

    print("\nMASTER ASSIGNMENT VALIDATION")

    print("Total images:", len(master))

    print(
        "Total similarity groups:",
        len(group_sizes)
    )

    print("Leaking groups:", leaking_groups)

    print("Largest group:", largest_group)

    print(
        "Largest group size:",
        int(group_sizes.max())
    )

    print(
        "Largest group partition:",
        largest_group_split[0]
    )

    return master


# ============================================================
# 3. LOAD DATASET PARTITIONS
# ============================================================

def load_dataset_partitions(name):

    partitions = {}

    for split_name in SPLIT_NAMES:

        path = (
            SPLITS_DIR
            / name
            / f"{split_name}.csv"
        )

        df = read_manifest(path)

        assert df["sha256"].notna().all()
        assert df["sha256"].is_unique

        assert df[
            "similarity_group_id"
        ].notna().all()

        assert df["split"].eq(
            split_name
        ).all()

        partitions[split_name] = df

    return partitions


# ============================================================
# 4. CHECK INTER-PARTITION LEAKAGE
# ============================================================

def check_partition_overlap(partitions):

    overlap_results = {}

    for first, second in combinations(
        SPLIT_NAMES,
        2
    ):

        first_df = partitions[first]
        second_df = partitions[second]

        hash_overlap = set(
            first_df["sha256"]
        ) & set(
            second_df["sha256"]
        )

        group_overlap = set(
            first_df["similarity_group_id"]
        ) & set(
            second_df["similarity_group_id"]
        )

        overlap_results[
            f"{first}_vs_{second}"
        ] = {

            "sha256_overlap": len(hash_overlap),

            "similarity_group_overlap":
                len(group_overlap)
        }

    return overlap_results


# ============================================================
# 5. CHECK CLASS COVERAGE
# ============================================================

def check_class_coverage(
    name,
    source,
    partitions
):

    expected = set(
        get_stratification_labels(
            name,
            source
        )
    )

    coverage = {}

    for split_name, df in partitions.items():

        actual = set(
            get_stratification_labels(
                name,
                df
            )
        )

        missing = sorted(expected - actual)

        unexpected = sorted(actual - expected)

        coverage[split_name] = {

            "expected_classes": len(expected),

            "actual_classes": len(actual),

            "missing_classes": missing,

            "unexpected_classes": unexpected,

            "complete_coverage": (
                not missing and not unexpected
            )
        }

    return coverage


# ============================================================
# 6. VALIDATE INDIVIDUAL DATASET
# ============================================================

def validate_dataset(
    name,
    source_path,
    master
):

    source = read_manifest(source_path)

    partitions = load_dataset_partitions(
        name
    )

    combined = pd.concat(
        partitions.values(),
        ignore_index=True
    )

    # Check preservation of all source images.

    assert len(combined) == len(source)

    assert combined["sha256"].is_unique

    assert set(combined["sha256"]) == set(
        source["sha256"]
    )

    # Check master assignment consistency.

    master_mapping = master.set_index(
        "sha256"
    )["split"]

    master_group_mapping = master.set_index(
        "sha256"
    )["similarity_group_id"]

    expected_splits = combined[
        "sha256"
    ].map(master_mapping)

    expected_groups = combined[
        "sha256"
    ].map(master_group_mapping)

    assert expected_splits.eq(
        combined["split"]
    ).all()

    assert expected_groups.eq(
        combined["similarity_group_id"]
    ).all()

    # Check preservation of original labels and metadata.

    original = source.set_index(
        "sha256"
    ).sort_index()

    reconstructed = combined.set_index(
        "sha256"
    ).sort_index()

    pd.testing.assert_frame_equal(
        original,
        reconstructed[original.columns],
        check_dtype=False
    )

    # Check leakage.

    overlap = check_partition_overlap(
        partitions
    )

    leakage_free = all(

        result["sha256_overlap"] == 0

        and result[
            "similarity_group_overlap"
        ] == 0

        for result in overlap.values()
    )

    assert leakage_free, (
        f"Data leakage detected in {name}"
    )

    # Check class coverage.

    coverage = check_class_coverage(
        name,
        source,
        partitions
    )

    complete_coverage = all(
        result["complete_coverage"]
        for result in coverage.values()
    )

    # Check splitting ratios.

    distribution = {}

    for split_name, df in partitions.items():

        actual_percentage = (
            len(df) / len(source) * 100
        )

        target_percentage = (
            SPLIT_RATIOS[split_name] * 100
        )

        distribution[split_name] = {

            "images": int(len(df)),

            "groups": int(
                df[
                    "similarity_group_id"
                ].nunique()
            ),

            "actual_percentage": round(
                actual_percentage,
                3
            ),

            "target_percentage":
                target_percentage,

            "deviation_percentage_points":
                round(
                    actual_percentage
                    - target_percentage,
                    3
                )
        }

    result = {

        "source_images": int(len(source)),

        "partitioned_images": int(len(combined)),

        "all_images_preserved": True,

        "original_labels_preserved": True,

        "master_assignment_consistent": True,

        "leakage_free": leakage_free,

        "complete_class_coverage":
            complete_coverage,

        "overlap_checks": overlap,

        "class_coverage": coverage,

        "distribution": distribution
    }

    print("\n" + "=" * 65)
    print(name.upper())
    print("=" * 65)

    print("Images preserved:", len(combined))

    print("SHA-256 leakage: NONE")

    print("Similarity group leakage: NONE")

    print(
        "Complete class coverage:",
        complete_coverage
    )

    for split_name in SPLIT_NAMES:

        print(
            split_name,
            distribution[split_name]
        )

        missing = coverage[
            split_name
        ]["missing_classes"]

        if missing:

            print(
                "Missing classes:",
                missing
            )

    return result


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("PHASE 5: DATASET SPLIT VALIDATION")
    print("=" * 65)

    master = validate_master_assignment()

    results = {}

    for name, path in SPLIT_MANIFESTS.items():

        results[name] = validate_dataset(
            name,
            path,
            master
        )

    all_leakage_free = all(

        result["leakage_free"]

        for result in results.values()
    )

    all_images_preserved = all(

        result["all_images_preserved"]

        for result in results.values()
    )

    # Principal classification tasks must
    # contain all available classes.

    principal_tasks = [
        "asana",
        "supervised_correctness"
    ]

    principal_coverage = all(

        results[name][
            "complete_class_coverage"
        ]

        for name in principal_tasks
    )

    summary = {

        "master_images": int(len(master)),

        "master_similarity_groups": int(
            master[
                "similarity_group_id"
            ].nunique()
        ),

        "datasets_validated": len(results),

        "all_images_preserved":
            all_images_preserved,

        "all_datasets_leakage_free":
            all_leakage_free,

        "principal_tasks_complete_coverage":
            principal_coverage,

        "all_datasets_complete_coverage": all(

            result["complete_class_coverage"]

            for result in results.values()
        ),

        "phase_5_core_validation_passed": (

            all_leakage_free

            and all_images_preserved

            and principal_coverage
        ),

        "datasets": results
    }

    with open(
        SPLIT_VALIDATION_SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("FINAL VALIDATION SUMMARY")
    print("=" * 65)

    for key, value in summary.items():

        if key != "datasets":
            print(f"{key}: {value}")

    print(
        "\nReport saved:",
        SPLIT_VALIDATION_SUMMARY_PATH
    )

    if not summary[
        "phase_5_core_validation_passed"
    ]:

        raise RuntimeError(
            "Phase 5 validation requires investigation."
        )

    print("\nPHASE 5 CORE VALIDATION PASSED")

    if not summary[
        "all_datasets_complete_coverage"
    ]:

        print(
            "WARNING: Some auxiliary dataset "
            "classes are missing from partitions."
        )


if __name__ == "__main__":
    main()
