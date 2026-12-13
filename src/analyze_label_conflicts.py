
import pandas as pd
import json

from config import (
    MANIFEST_PATH,
    REPORTS_DIR,
    create_directories
)


def analyze_label_conflicts():

    create_directories()

    df = pd.read_csv(MANIFEST_PATH)

    duplicate_images = df[
        df["is_duplicate"] == True
    ].copy()

    records = []

    for file_hash, group in duplicate_images.groupby("sha256"):

        asanas = sorted(
            group["asana_name"].dropna().unique()
        )

        correctness = sorted(
            group["correctness"].dropna().unique()
        )

        steps = sorted(
            group["step_number"].dropna().unique()
        )

        asana_conflict = len(asanas) > 1

        correctness_conflict = len(correctness) > 1

        step_conflict = len(steps) > 1

        conflict_types = []

        if asana_conflict:
            conflict_types.append("Asana")

        if correctness_conflict:
            conflict_types.append("Correctness")

        if step_conflict:
            conflict_types.append("Step")

        conflict_type = (
            " + ".join(conflict_types)
            if conflict_types
            else "No Conflict"
        )

        records.append({

            "sha256": file_hash,

            "image_count": len(group),

            "asana_conflict": asana_conflict,

            "correctness_conflict": correctness_conflict,

            "step_conflict": step_conflict,

            "conflict_type": conflict_type,

            "asana_labels": " | ".join(asanas),

            "correctness_labels": " | ".join(correctness),

            "step_labels": " | ".join(
                str(int(step)) for step in steps
            ),

            "sample_path": group.iloc[0]["image_path"]

        })

    conflict_df = pd.DataFrame(
        records,
        columns=[
            "sha256",
            "image_count",
            "asana_conflict",
            "correctness_conflict",
            "step_conflict",
            "conflict_type",
            "asana_labels",
            "correctness_labels",
            "step_labels",
            "sample_path"
        ]
    )

    # Mutually exclusive conflict categories

    distribution = (
        conflict_df.groupby("conflict_type")
        .agg(
            duplicate_groups=("sha256", "count"),
            affected_images=("image_count", "sum")
        )
        .reset_index()
    )

    summary = {

        "total_images": int(len(df)),

        "duplicate_images": int(len(duplicate_images)),

        "duplicate_groups": int(len(conflict_df)),

        "asana_conflict_groups": int(
            conflict_df["asana_conflict"].sum()
        ),

        "correctness_conflict_groups": int(
            conflict_df["correctness_conflict"].sum()
        ),

        "step_conflict_groups": int(
            conflict_df["step_conflict"].sum()
        ),

        "step_only_conflict_groups": int(
            (
                conflict_df["step_conflict"]
                & ~conflict_df["asana_conflict"]
                & ~conflict_df["correctness_conflict"]
            ).sum()
        ),

        "step_only_conflict_images": int(
            conflict_df.loc[
                conflict_df["step_conflict"]
                & ~conflict_df["asana_conflict"]
                & ~conflict_df["correctness_conflict"],
                "image_count"
            ].sum()
        )

    }

    conflict_df.to_csv(
        REPORTS_DIR / "label_conflict_analysis.csv",
        index=False
    )

    distribution.to_csv(
        REPORTS_DIR / "conflict_distribution.csv",
        index=False
    )

    with open(
        REPORTS_DIR / "conflict_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("=" * 70)
    print("DETAILED LABEL CONFLICT ANALYSIS")
    print("=" * 70)

    for key, value in summary.items():

        print(f"{key:35}: {value}")

    print("\nCONFLICT TYPE DISTRIBUTION\n")

    print(distribution.to_string(index=False))

    print("\nConflict analysis completed.")


if __name__ == "__main__":

    analyze_label_conflicts()
