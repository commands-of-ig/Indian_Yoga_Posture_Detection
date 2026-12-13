
import json
import csv

import pandas as pd

from tqdm import tqdm

from config import (
    IMAGE_QUALITY_PATH,
    ASANA_MANIFEST_PATH,
    CORRECTNESS_MANIFEST_PATH,
    CONDITIONED_CORRECTNESS_MANIFEST_PATH,
    STEP_MANIFEST_PATH,
    NEAR_DUPLICATE_PAIRS_PATH,
    SIMILARITY_GROUPS_PATH,
    NEAR_DUPLICATE_SUMMARY_PATH,
    PHASH_DISTANCE_THRESHOLD,
    create_directories
)


# ==================================================
# DISJOINT SET UNION
# ==================================================

class DisjointSet:

    def __init__(self, size):

        self.parent = list(range(size))

        self.rank = [0] * size

    def find(self, x):

        if self.parent[x] != x:

            self.parent[x] = self.find(
                self.parent[x]
            )

        return self.parent[x]

    def union(self, a, b):

        root_a = self.find(a)

        root_b = self.find(b)

        if root_a == root_b:

            return

        if self.rank[root_a] < self.rank[root_b]:

            self.parent[root_a] = root_b

        elif self.rank[root_a] > self.rank[root_b]:

            self.parent[root_b] = root_a

        else:

            self.parent[root_b] = root_a

            self.rank[root_a] += 1


# ==================================================
# LOAD UNIQUE IMAGES
# ==================================================

def load_unique_images():

    df = pd.read_csv(

        IMAGE_QUALITY_PATH,

        dtype={"perceptual_hash": "string"}

    )

    df = df[

        (df["quality_extraction_success"] == True)

        &

        (df["perceptual_hash"].notna())

        &

        (df["sha256"].notna())

    ].copy()

    df = (

        df.sort_values("image_path")

        .drop_duplicates(subset=["sha256"])

        .sort_values("sha256")

        .reset_index(drop=True)

    )

    df["hash_integer"] = [

        int(value, 16)

        for value in df["perceptual_hash"]

    ]

    print("Unique images loaded:", len(df))

    return df


# ==================================================
# FIND NEAR-DUPLICATE PAIRS
# ==================================================

def find_near_duplicates(df):

    hashes = df["hash_integer"].tolist()

    sha_values = df["sha256"].tolist()

    paths = df["image_path"].tolist()

    total = len(hashes)

    dsu = DisjointSet(total)

    pair_count = 0

    exact_phash_pairs = 0

    distance_distribution = {

        str(distance): 0

        for distance in range(
            PHASH_DISTANCE_THRESHOLD + 1
        )

    }

    comparisons = total * (total - 1) // 2

    print("Total possible comparisons:", comparisons)

    print(
        "Hamming distance threshold:",
        PHASH_DISTANCE_THRESHOLD
    )

    # Stream results directly to CSV to reduce memory use.

    with open(

        NEAR_DUPLICATE_PAIRS_PATH,

        "w",

        newline="",

        encoding="utf-8"

    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            "sha256_a",

            "sha256_b",

            "image_path_a",

            "image_path_b",

            "hamming_distance"

        ])

        for i in tqdm(

            range(total),

            desc="Finding near-duplicate images"

        ):

            hash_a = hashes[i]

            for j in range(i + 1, total):

                distance = (

                    hash_a ^ hashes[j]

                ).bit_count()

                if distance <= PHASH_DISTANCE_THRESHOLD:

                    dsu.union(i, j)

                    pair_count += 1

                    distance_distribution[
                        str(distance)
                    ] += 1

                    if distance == 0:

                        exact_phash_pairs += 1

                    writer.writerow([

                        sha_values[i],

                        sha_values[j],

                        paths[i],

                        paths[j],

                        distance

                    ])

    print("Near-duplicate candidate pairs:", pair_count)

    return (

        dsu,

        pair_count,

        exact_phash_pairs,

        distance_distribution,

        comparisons

    )


# ==================================================
# GENERATE SIMILARITY GROUPS
# ==================================================

def generate_similarity_groups(df, dsu):

    df = df.copy()

    df["root_id"] = [

        dsu.find(i)

        for i in range(len(df))

    ]

    unique_roots = sorted(

        df["root_id"].unique()

    )

    group_mapping = {

        root: f"SG_{i:06d}"

        for i, root in enumerate(

            unique_roots,

            start=1

        )

    }

    df["similarity_group_id"] = (

        df["root_id"].map(group_mapping)

    )

    df["similarity_group_size"] = (

        df.groupby("similarity_group_id")[
            "sha256"
        ].transform("size")

    )

    groups = df[[

        "sha256",

        "image_path",

        "perceptual_hash",

        "similarity_group_id",

        "similarity_group_size"

    ]].copy()

    groups.to_csv(

        SIMILARITY_GROUPS_PATH,

        index=False

    )

    return groups


# ==================================================
# UPDATE ALL CLEANED MANIFESTS
# ==================================================

def update_cleaned_manifests(groups):

    paths = [

        ASANA_MANIFEST_PATH,

        CORRECTNESS_MANIFEST_PATH,

        CONDITIONED_CORRECTNESS_MANIFEST_PATH,

        STEP_MANIFEST_PATH

    ]

    mapping = groups[[

        "sha256",

        "similarity_group_id",

        "similarity_group_size"

    ]]

    for path in paths:

        manifest = pd.read_csv(

            path,

            dtype={"perceptual_hash": "string"}

        )

        manifest = manifest.drop(

            columns=[

                "similarity_group_id",

                "similarity_group_size"

            ],

            errors="ignore"

        )

        manifest = manifest.merge(

            mapping,

            on="sha256",

            how="left",

            validate="one_to_one"

        )

        # Missing hashes must not silently be assigned
        # independent groups.

        if manifest["similarity_group_id"].isna().any():

            raise ValueError(

                f"Missing similarity groups in {path.name}. "

                "Investigate missing perceptual hashes."

            )

        manifest.to_csv(

            path,

            index=False

        )

        print("Updated:", path.name)


# ==================================================
# GENERATE SUMMARY
# ==================================================

def generate_summary(

    df,

    groups,

    pair_count,

    exact_phash_pairs,

    distance_distribution,

    comparisons

):

    sizes = (

        groups.groupby("similarity_group_id")

        .size()

    )

    summary = {

        "unique_images_analyzed":
            int(len(df)),

        "total_pairwise_comparisons":
            int(comparisons),

        "phash_distance_threshold":
            int(PHASH_DISTANCE_THRESHOLD),

        "near_duplicate_candidate_pairs":
            int(pair_count),

        "identical_phash_pairs":
            int(exact_phash_pairs),

        "nonzero_distance_pairs":
            int(pair_count - exact_phash_pairs),

        "total_similarity_groups":
            int(len(sizes)),

        "singleton_groups":
            int((sizes == 1).sum()),

        "multi_image_groups":
            int((sizes > 1).sum()),

        "images_in_multi_image_groups":
            int(sizes[sizes > 1].sum()),

        "largest_similarity_group":
            int(sizes.max()),

        "distance_distribution":
            distance_distribution

    }

    with open(

        NEAR_DUPLICATE_SUMMARY_PATH,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4

        )

    print("\n" + "=" * 70)

    print("NEAR-DUPLICATE ANALYSIS SUMMARY")

    print("=" * 70)

    for key, value in summary.items():

        print(f"{key:40}: {value}")

    return summary


# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    create_directories()

    print("=" * 70)

    print("PHASE 4: NEAR-DUPLICATE ANALYSIS")

    print("=" * 70)

    df = load_unique_images()

    if df.empty:

        raise ValueError(
            "No valid perceptual hashes available."
        )

    (

        dsu,

        pair_count,

        exact_phash_pairs,

        distance_distribution,

        comparisons

    ) = find_near_duplicates(df)

    groups = generate_similarity_groups(

        df,

        dsu

    )

    update_cleaned_manifests(groups)

    generate_summary(

        df,

        groups,

        pair_count,

        exact_phash_pairs,

        distance_distribution,

        comparisons

    )

    print("\nNear-duplicate analysis completed.")


if __name__ == "__main__":

    main()
