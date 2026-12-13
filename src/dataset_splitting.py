
# ============================================================
# PHASE 5: GROUP-AWARE DATASET SPLITTING
# ============================================================

import json
import numpy as np
import pandas as pd

from tqdm import tqdm

from config import (
    SPLITS_DIR,
    SPLIT_NAMES,
    SPLIT_RATIOS,
    SPLIT_RANDOM_STATE,
    SPLIT_SEARCH_ATTEMPTS,
    SPLIT_MANIFESTS,
    SIMILARITY_GROUPS_PATH,
    MASTER_SPLIT_PATH,
    SPLIT_SUMMARY_PATH,
    SPLIT_CLASS_DISTRIBUTION_PATH,
    SPLIT_GROUP_DISTRIBUTION_PATH
)


# ============================================================
# 1. LOAD MASTER SIMILARITY GROUPS
# ============================================================

def load_master_dataset():

    df = pd.read_csv(
        SIMILARITY_GROUPS_PATH,
        dtype={
            "sha256": "string",
            "perceptual_hash": "string",
            "similarity_group_id": "string"
        }
    )

    required_columns = [
        "sha256",
        "similarity_group_id"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing master column: {column}"
            )

    assert df["sha256"].notna().all()
    assert df["sha256"].is_unique
    assert df["similarity_group_id"].notna().all()

    print("Master images:", len(df))

    print(
        "Master similarity groups:",
        df["similarity_group_id"].nunique()
    )

    return df


# ============================================================
# 2. LOAD TASK-SPECIFIC MANIFESTS
# ============================================================

def load_manifests(master_df):

    manifests = {}

    master_mapping = master_df.set_index(
        "sha256"
    )["similarity_group_id"]

    for name, path in SPLIT_MANIFESTS.items():

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(
            path,
            dtype={
                "sha256": "string",
                "perceptual_hash": "string",
                "similarity_group_id": "string"
            }
        )

        assert df["sha256"].notna().all()
        assert df["sha256"].is_unique
        assert df["similarity_group_id"].notna().all()

        expected_groups = df["sha256"].map(
            master_mapping
        )

        assert expected_groups.notna().all(), (
            f"Unknown image hashes in {name}"
        )

        assert expected_groups.eq(
            df["similarity_group_id"]
        ).all(), (
            f"Inconsistent similarity groups in {name}"
        )

        manifests[name] = df

        print(f"{name}: {len(df)} images")

    return manifests


# ============================================================
# 3. GENERATE STRATIFICATION LABELS
# ============================================================

def get_stratification_labels(name, df):

    if name in ["asana", "reference"]:

        return df["asana_name"].astype(str)

    if name == "correctness":

        return df["correctness"].astype(str)

    if name in [
        "conditioned_correctness",
        "supervised_correctness"
    ]:

        return (
            df["asana_name"].astype(str)
            + "_"
            + df["correctness"].astype(str)
        )

    if name == "step":

        return (
            df["asana_name"].astype(str)
            + "_"
            + df["correctness"].astype(str)
            + "_Step_"
            + df["step_number"].astype(str)
        )

    raise ValueError(f"Unknown dataset: {name}")


# ============================================================
# 4. BUILD GROUP FEATURE MATRIX
# ============================================================

def build_group_matrix(master_df, manifests):

    group_ids = sorted(
        master_df["similarity_group_id"].unique()
    )

    matrix = pd.DataFrame(index=group_ids)

    matrix["master_total"] = (
        master_df.groupby(
            "similarity_group_id"
        ).size().reindex(
            group_ids,
            fill_value=0
        )
    )

    weights = {
        "master_total": 3.0
    }

    # Prioritize the two principal ML tasks.
    task_weights = {
        "asana": 3.0,
        "correctness": 1.0,
        "conditioned_correctness": 1.0,
        "supervised_correctness": 3.0,
        "reference": 1.0,
        "step": 0.5
    }

    for name, df in manifests.items():

        temp = df.copy()

        temp["stratification_label"] = (
            get_stratification_labels(name, temp)
        )

        table = pd.crosstab(
            temp["similarity_group_id"],
            temp["stratification_label"]
        )

        table = table.reindex(
            group_ids,
            fill_value=0
        )

        table.columns = [
            f"{name}::{column}"
            for column in table.columns
        ]

        matrix = matrix.join(table)

        class_weight = (
            task_weights[name]
            / max(len(table.columns), 1)
        )

        for column in table.columns:
            weights[column] = class_weight

    matrix = matrix.fillna(0).astype(int)

    weight_array = np.array([
        weights[column]
        for column in matrix.columns
    ])

    return matrix, weight_array


# ============================================================
# 5. CALCULATE ALLOCATION SCORE
# ============================================================

def calculate_score(
    current_counts,
    targets,
    totals,
    weights,
    coverage_mask
):

    denominator = np.maximum(totals, 1)

    normalized_error = (
        (current_counts - targets)
        / denominator
    )

    balance_score = np.sum(
        normalized_error ** 2
        * weights
    )

    missing_classes = np.sum(
        (current_counts[:, coverage_mask] == 0)
    )

    coverage_penalty = (
        missing_classes * 100.0
    )

    return float(
        balance_score + coverage_penalty
    )


# ============================================================
# 6. SINGLE GROUP ALLOCATION ATTEMPT
# ============================================================

def allocate_groups(matrix, weights, seed):

    rng = np.random.default_rng(seed)

    values = matrix.to_numpy(dtype=float)

    totals = values.sum(axis=0)

    ratios = np.array([
        SPLIT_RATIOS[name]
        for name in SPLIT_NAMES
    ])

    targets = (
        ratios[:, None] * totals[None, :]
    )

    current_counts = np.zeros_like(targets)

    assignments = np.full(
        len(matrix),
        -1,
        dtype=int
    )

    group_sizes = values[:, 0]

    # Classes represented by at least three groups
    # can potentially appear in all three partitions.

    group_coverage = (
        values > 0
    ).sum(axis=0)

    coverage_mask = group_coverage >= 3

    # Allocate the largest group to training.

    largest_index = int(
        np.argmax(group_sizes)
    )

    assignments[largest_index] = 0

    current_counts[0] += values[
        largest_index
    ]

    # Give priority to large groups and groups
    # containing relatively rare classes.

    rarity = (
        values
        / np.maximum(totals, 1)
    ).max(axis=1)

    priority = (
        group_sizes
        + 100 * rarity
        + rng.uniform(0, 1, len(matrix))
    )

    order = np.argsort(-priority)

    denominator = np.maximum(totals, 1)

    # Greedy allocation.

    for index in order:

        if assignments[index] != -1:
            continue

        group = values[index]

        candidate_scores = []

        for split_index in range(3):

            before = (
                current_counts[split_index]
                - targets[split_index]
            ) / denominator

            after = (
                current_counts[split_index]
                + group
                - targets[split_index]
            ) / denominator

            score = np.sum(
                (after ** 2 - before ** 2)
                * weights
            )

            candidate_scores.append(score)

        selected = int(
            np.argmin(candidate_scores)
        )

        assignments[index] = selected

        current_counts[selected] += group

    # Local improvement through whole-group moves.
    # Never move the largest group out of training.

    best_score = calculate_score(
        current_counts,
        targets,
        totals,
        weights,
        coverage_mask
    )

    for _ in range(3):

        improved = False

        for index in rng.permutation(len(matrix)):

            if index == largest_index:
                continue

            old_split = assignments[index]

            group = values[index]

            selected_split = old_split
            selected_score = best_score

            for new_split in range(3):

                if new_split == old_split:
                    continue

                candidate = current_counts.copy()

                candidate[old_split] -= group
                candidate[new_split] += group

                score = calculate_score(
                    candidate,
                    targets,
                    totals,
                    weights,
                    coverage_mask
                )

                if score < selected_score - 1e-12:

                    selected_score = score
                    selected_split = new_split

            if selected_split != old_split:

                current_counts[old_split] -= group

                current_counts[selected_split] += group

                assignments[index] = selected_split

                best_score = selected_score

                improved = True

        if not improved:
            break

    assert (assignments >= 0).all()

    return assignments, best_score


# ============================================================
# 7. SEARCH FOR BEST GROUP ALLOCATION
# ============================================================

def find_best_allocation(matrix, weights):

    best_assignments = None
    best_score = float("inf")
    best_seed = None

    for attempt in tqdm(
        range(SPLIT_SEARCH_ATTEMPTS),
        desc="Searching group allocations"
    ):

        seed = SPLIT_RANDOM_STATE + attempt

        assignments, score = allocate_groups(
            matrix,
            weights,
            seed
        )

        if score < best_score:

            best_assignments = assignments.copy()
            best_score = score
            best_seed = seed

    print("\nBest allocation score:", best_score)
    print("Selected random seed:", best_seed)

    group_assignment = pd.DataFrame({
        "similarity_group_id": matrix.index,
        "split": [
            SPLIT_NAMES[index]
            for index in best_assignments
        ]
    })

    return group_assignment, best_score, best_seed


# ============================================================
# 8. CREATE MASTER SPLIT ASSIGNMENT
# ============================================================

def create_master_assignment(
    master_df,
    group_assignment
):

    master_split = master_df[
        [
            "sha256",
            "similarity_group_id"
        ]
    ].merge(
        group_assignment,
        on="similarity_group_id",
        how="left",
        validate="many_to_one"
    )

    assert master_split["split"].notna().all()
    assert master_split["sha256"].is_unique

    assert (
        master_split.groupby(
            "similarity_group_id"
        )["split"].nunique() == 1
    ).all()

    master_split.to_csv(
        MASTER_SPLIT_PATH,
        index=False
    )

    return master_split


# ============================================================
# 9. GENERATE TASK-SPECIFIC SPLITS
# ============================================================

def generate_task_splits(
    manifests,
    master_split
):

    mapping = master_split.set_index(
        "sha256"
    )["split"]

    class_records = []
    group_records = []
    dataset_summary = {}

    for name, df in manifests.items():

        df = df.copy()

        df["split"] = df["sha256"].map(
            mapping
        )

        assert df["split"].notna().all()

        df["stratification_label"] = (
            get_stratification_labels(name, df)
        )

        output_dir = SPLITS_DIR / name

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        dataset_summary[name] = {
            "total_images": int(len(df))
        }

        for split_name in SPLIT_NAMES:

            subset = df[
                df["split"] == split_name
            ].copy()

            subset.to_csv(
                output_dir / f"{split_name}.csv",
                index=False
            )

            dataset_summary[name][split_name] = {
                "images": int(len(subset)),

                "groups": int(
                    subset[
                        "similarity_group_id"
                    ].nunique()
                ),

                "percentage": round(
                    len(subset)
                    / len(df) * 100,
                    3
                )
            }

            group_records.append({
                "dataset": name,
                "split": split_name,
                "image_count": len(subset),
                "group_count": subset[
                    "similarity_group_id"
                ].nunique()
            })

        for label, label_df in df.groupby(
            "stratification_label"
        ):

            total = len(label_df)

            counts = label_df[
                "split"
            ].value_counts()

            for split_name in SPLIT_NAMES:

                count = int(
                    counts.get(split_name, 0)
                )

                class_records.append({
                    "dataset": name,
                    "class_label": label,
                    "split": split_name,
                    "image_count": count,
                    "class_total": total,

                    "actual_percentage": round(
                        count / total * 100,
                        3
                    ),

                    "target_percentage": (
                        SPLIT_RATIOS[split_name]
                        * 100
                    )
                })

    pd.DataFrame(class_records).to_csv(
        SPLIT_CLASS_DISTRIBUTION_PATH,
        index=False
    )

    pd.DataFrame(group_records).to_csv(
        SPLIT_GROUP_DISTRIBUTION_PATH,
        index=False
    )

    return dataset_summary


# ============================================================
# 10. GENERATE FINAL SUMMARY
# ============================================================

def save_summary(
    master_split,
    dataset_summary,
    score,
    seed
):

    master_distribution = {}

    for split_name in SPLIT_NAMES:

        subset = master_split[
            master_split["split"] == split_name
        ]

        master_distribution[split_name] = {

            "images": int(len(subset)),

            "groups": int(
                subset[
                    "similarity_group_id"
                ].nunique()
            ),

            "percentage": round(
                len(subset)
                / len(master_split) * 100,
                3
            )
        }

    summary = {

        "master_images": int(len(master_split)),

        "master_similarity_groups": int(
            master_split[
                "similarity_group_id"
            ].nunique()
        ),

        "target_ratios": SPLIT_RATIOS,

        "selected_seed": int(seed),

        "search_attempts": SPLIT_SEARCH_ATTEMPTS,

        "allocation_score": float(score),

        "master_distribution":
            master_distribution,

        "datasets": dataset_summary,

        "raw_images_copied": 0,

        "raw_images_deleted": 0,

        "raw_images_modified": 0
    }

    with open(
        SPLIT_SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    return summary


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("PHASE 5: GROUP-AWARE DATASET SPLITTING")
    print("=" * 65)

    assert np.isclose(
        sum(SPLIT_RATIOS.values()),
        1.0
    )

    print("\nLoading master dataset...")

    master_df = load_master_dataset()

    print("\nLoading cleaned manifests...")

    manifests = load_manifests(master_df)

    print("\nBuilding stratification matrix...")

    matrix, weights = build_group_matrix(
        master_df,
        manifests
    )

    print("Matrix shape:", matrix.shape)

    print("\nSearching for best allocation...")

    group_assignment, score, seed = (
        find_best_allocation(matrix, weights)
    )

    print("\nCreating master split assignment...")

    master_split = create_master_assignment(
        master_df,
        group_assignment
    )

    print("\nGenerating task-specific splits...")

    dataset_summary = generate_task_splits(
        manifests,
        master_split
    )

    summary = save_summary(
        master_split,
        dataset_summary,
        score,
        seed
    )

    print("\nMASTER SPLIT DISTRIBUTION")

    print(
        pd.DataFrame(
            summary["master_distribution"]
        ).T.to_string()
    )

    print("\nTASK-SPECIFIC SPLIT DISTRIBUTION")

    for name, details in dataset_summary.items():

        print(f"\n{name.upper()}")

        for split_name in SPLIT_NAMES:

            print(
                split_name,
                details[split_name]
            )

    print("\n" + "=" * 65)
    print("DATASET SPLITTING COMPLETED")
    print("=" * 65)

    print("Master assignment:", MASTER_SPLIT_PATH)
    print("Summary:", SPLIT_SUMMARY_PATH)

    print("No raw images copied or modified.")


if __name__ == "__main__":
    main()
