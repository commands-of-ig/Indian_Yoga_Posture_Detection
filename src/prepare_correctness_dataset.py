
import json
import pandas as pd

from config import (
    CLEANED_DATA_DIR,
    REPORTS_DIR,
    CONDITIONED_CORRECTNESS_MANIFEST_PATH
)


def main():

    print("=" * 65)
    print("SUPERVISED CORRECTNESS DATASET PREPARATION")
    print("=" * 65)

    # Load existing cleaned manifest

    df = pd.read_csv(
        CONDITIONED_CORRECTNESS_MANIFEST_PATH,
        dtype={"perceptual_hash": "string"}
    )

    # Validate required columns

    required_columns = [
        "sha256",
        "asana_name",
        "correctness",
        "similarity_group_id"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    assert df["sha256"].is_unique
    assert df["similarity_group_id"].notna().all()
    assert df["asana_name"].notna().all()
    assert df["correctness"].isin(["Right", "Wrong"]).all()

    # Analyze class coverage

    coverage = pd.crosstab(
        df["asana_name"],
        df["correctness"]
    ).reindex(
        columns=["Right", "Wrong"],
        fill_value=0
    )

    coverage["Total"] = (
        coverage["Right"] + coverage["Wrong"]
    )

    coverage["binary_coverage"] = (
        (coverage["Right"] > 0)
        &
        (coverage["Wrong"] > 0)
    )

    supported_asanas = coverage.index[
        coverage["binary_coverage"]
    ].tolist()

    unsupported_asanas = coverage.index[
        ~coverage["binary_coverage"]
    ].tolist()

    # Prepare supervised correctness dataset

    supervised_df = df[
        df["asana_name"].isin(supported_asanas)
    ].copy()

    reference_df = df[
        df["asana_name"].isin(unsupported_asanas)
        &
        (df["correctness"] == "Right")
    ].copy()

    # Validate supervised dataset

    assert supervised_df["sha256"].is_unique

    assert (
        supervised_df.groupby("asana_name")[
            "correctness"
        ].nunique() == 2
    ).all()

    assert supervised_df[
        "similarity_group_id"
    ].notna().all()

    # Output paths

    supervised_path = (
        CLEANED_DATA_DIR /
        "supervised_correctness_manifest.csv"
    )

    reference_path = (
        CLEANED_DATA_DIR /
        "reference_posture_manifest.csv"
    )

    coverage_path = (
        REPORTS_DIR /
        "correctness_class_coverage.csv"
    )

    summary_path = (
        REPORTS_DIR /
        "correctness_preparation_summary.json"
    )

    # Save results

    supervised_df.to_csv(
        supervised_path,
        index=False
    )

    reference_df.to_csv(
        reference_path,
        index=False
    )

    coverage.to_csv(
        coverage_path
    )

    # Generate summary

    summary = {

        "original_conditioned_images": int(len(df)),

        "supervised_correctness_images":
            int(len(supervised_df)),

        "reference_posture_images":
            int(len(reference_df)),

        "supported_asana_count":
            len(supported_asanas),

        "unsupported_asana_count":
            len(unsupported_asanas),

        "supported_asanas":
            supported_asanas,

        "unsupported_asanas":
            unsupported_asanas,

        "supervised_combined_classes":
            int(
                supervised_df[
                    "combined_class"
                ].nunique()
            ),

        "supervised_right_images":
            int(
                (
                    supervised_df["correctness"]
                    == "Right"
                ).sum()
            ),

        "supervised_wrong_images":
            int(
                (
                    supervised_df["correctness"]
                    == "Wrong"
                ).sum()
            ),

        "raw_images_modified": 0,

        "raw_images_deleted": 0
    }

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nCLASS COVERAGE")
    print(coverage.to_string())

    print("\nSUPPORTED ASANAS")

    for asana in supported_asanas:
        print("-", asana)

    print("\nASANAS REQUIRING ADDITIONAL DATA")

    for asana in unsupported_asanas:
        print("-", asana)

    print("\nPREPARATION SUMMARY")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nGenerated files:")

    print(supervised_path)
    print(reference_path)
    print(coverage_path)
    print(summary_path)

    print("\nCorrectness dataset preparation completed.")
    print("Original dataset remains unchanged.")


if __name__ == "__main__":

    main()
