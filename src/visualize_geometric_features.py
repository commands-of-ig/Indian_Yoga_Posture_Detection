
"""
Phase 8.14 - Feature Visualization and EDA
Indian Yoga Posture Detection

Training-only exploratory analysis.
No feature selection, imputation, scaling,
record removal or model training.
"""

import json
import hashlib

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    REPORTS_DIR
)

from frozen_feature_schema import FrozenFeatureSchema


# ============================================================
# 1. CONFIGURATION
# ============================================================

TRAIN_PATH = (
    DATA_DIR / "features" / "complete"
    / "splits" / "train.csv"
)

ASANA_PATH = (
    DATA_DIR / "splits" / "asana" / "train.csv"
)

CORRECTNESS_PATH = (
    DATA_DIR / "splits"
    / "supervised_correctness" / "train.csv"
)

VALIDATION_SUMMARY_PATH = (
    REPORTS_DIR
    / "independent_feature_validation_summary.json"
)

GENERATION_SUMMARY_PATH = (
    REPORTS_DIR
    / "complete_feature_generation_summary.json"
)

SCHEMA_PATH = (
    REPORTS_DIR / "final_feature_schema.csv"
)

SUMMARY_PATH = (
    REPORTS_DIR / "feature_visualization_summary.json"
)

FIGURES_DIR = (
    PROJECT_ROOT / "results" / "figures"
    / "features" / "eda"
)

EXPECTED_TRAIN_RECORDS = 4846

EXPECTED_FEATURES = 125

MINIMUM_CORRELATION_SAMPLES = 100

MINIMUM_COMPARISON_SAMPLES = 20

RANDOM_STATE = 42

sns.set_theme(style="whitegrid")


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def file_hash(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figure generated:", filename)


def save_report(frame, filename):

    path = REPORTS_DIR / filename

    frame.to_csv(path, index=False)

    print("Report generated:", filename)


def short_name(name):

    return (
        name.replace("_normalized_distance", "_dist")
        .replace("_angle_abs_difference", "_abs_diff")
        .replace("_angle_signed_difference", "_signed_diff")
        .replace("_length_abs_asymmetry", "_abs_asym")
        .replace("_length_signed_asymmetry", "_signed_asym")
    )


# ============================================================
# 3. VERIFY PHASE 8.13 PREREQUISITES
# ============================================================

def verify_prerequisites():

    validation = read_json(
        VALIDATION_SUMMARY_PATH
    )

    generation = read_json(
        GENERATION_SUMMARY_PATH
    )

    require(
        validation[
            "independent_numerical_validation_passed"
        ],
        "Phase 8.13 validation has not passed."
    )

    require(
        validation["ready_for_feature_visualization"],
        "Phase 8.14 handover unavailable."
    )

    require(
        validation["availability_mask_mismatches"] == 0,
        "Availability mask mismatches detected."
    )

    require(
        validation["numerical_feature_mismatches"] == 0,
        "Numerical feature mismatches detected."
    )

    require(
        validation["features_passed"] == 125,
        "Not all geometric features passed."
    )

    require(
        validation[
            "features_without_comparable_measurements"
        ] == 0,
        "Some features lack numerical verification."
    )

    schema = FrozenFeatureSchema(
        verify_implementations=True
    )

    require(
        schema.feature_count == EXPECTED_FEATURES,
        "Unexpected frozen feature count."
    )

    require(
        file_hash(TRAIN_PATH)
        == generation["output_file_sha256"]["train"],
        "Training feature dataset has changed."
    )

    protected_paths = [
        TRAIN_PATH,
        ASANA_PATH,
        CORRECTNESS_PATH,
        SCHEMA_PATH,
        VALIDATION_SUMMARY_PATH,
        GENERATION_SUMMARY_PATH
    ]

    protected_hashes = {
        path: file_hash(path)
        for path in protected_paths
    }

    print("Phase 8.13 prerequisites: PASSED")
    print("Frozen configuration integrity: PASSED")
    print("Training dataset integrity: PASSED")

    return schema, protected_hashes


# ============================================================
# 4. LOAD TRAINING DATA ONLY
# ============================================================

def load_training_data(schema):

    train = pd.read_csv(TRAIN_PATH)

    feature_schema = pd.read_csv(SCHEMA_PATH)

    require(
        train.shape == (4846, 254),
        "Unexpected training dataset shape."
    )

    require(
        train["split"].eq("train").all(),
        "Non-training records detected."
    )

    require(
        train["sha256"].is_unique,
        "Duplicate training records detected."
    )

    schema.validate_dataset(train)

    feature_schema = (
        feature_schema
        .set_index("feature_name")
        .loc[schema.feature_names]
        .reset_index()
    )

    require(
        len(feature_schema) == 125,
        "Feature schema count mismatch."
    )

    values = train[
        schema.feature_names
    ].astype(float)

    raw_masks = train[
        schema.mask_names
    ].to_numpy()

    require(
        np.isin(raw_masks, [0, 1]).all(),
        "Non-binary masks detected."
    )

    masks = raw_masks.astype(bool)

    require(
        np.array_equal(
            np.isfinite(values.to_numpy()),
            masks
        ),
        "Feature-mask consistency failed."
    )

    require(
        not np.isinf(values.to_numpy()).any(),
        "Infinite feature values detected."
    )

    print("Training dataset:", train.shape)
    print("Geometric feature matrix:", values.shape)
    print("Availability mask matrix:", masks.shape)

    return train, values, masks, feature_schema


# ============================================================
# 5. JOIN TASK-SPECIFIC TRAINING LABELS
# ============================================================

def load_task_labels(path, train, label_columns):

    labels = pd.read_csv(path)

    require(
        labels["split"].eq("train").all(),
        f"Non-training labels detected: {path}"
    )

    require(
        labels["sha256"].is_unique,
        f"Duplicate label records: {path}"
    )

    required_columns = [
        "sha256",
        "similarity_group_id",
        *label_columns
    ]

    require(
        all(
            column in labels.columns
            for column in required_columns
        ),
        f"Required label columns missing: {path}"
    )

    merged = train.merge(
        labels[required_columns],
        on="sha256",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_label")
    )

    require(
        merged["similarity_group_id"].equals(
            merged["similarity_group_id_label"]
        ),
        "Label similarity group mismatch."
    )

    require(
        not merged[label_columns].isna().any().any(),
        "Missing task labels."
    )

    merged = merged.drop(
        columns=["similarity_group_id_label"]
    )

    return merged


# ============================================================
# 6. DESCRIPTIVE FEATURE STATISTICS
# ============================================================

def analyze_feature_statistics(
    values,
    masks,
    feature_schema
):

    records = []

    for index, name in enumerate(values.columns):

        available = values[name].dropna()

        count = len(available)

        record = {
            "feature_name": name,

            "feature_family":
                feature_schema.iloc[index][
                    "feature_family"
                ],

            "training_records": len(values),

            "available_count": count,

            "missing_count": len(values) - count,

            "availability_percentage":
                100 * count / len(values),

            "mean": np.nan,
            "standard_deviation": np.nan,
            "minimum": np.nan,
            "q1": np.nan,
            "median": np.nan,
            "q3": np.nan,
            "maximum": np.nan,
            "iqr": np.nan,
            "skewness": np.nan,
            "unique_available_values": 0,
            "iqr_outlier_count": np.nan,
            "iqr_outlier_percentage": np.nan
        }

        if count > 0:

            q1 = available.quantile(0.25)
            q3 = available.quantile(0.75)

            iqr = q3 - q1

            record.update({
                "mean": available.mean(),
                "standard_deviation": available.std(),
                "minimum": available.min(),
                "q1": q1,
                "median": available.median(),
                "q3": q3,
                "maximum": available.max(),
                "iqr": iqr,
                "skewness": available.skew(),
                "unique_available_values":
                    available.nunique()
            })

            # IQR outlier flags are exploratory only.
            # Zero-IQR features are not flagged using
            # the ordinary IQR rule.

            if iqr > 0:

                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr

                outlier_count = int(
                    (
                        (available < lower)
                        | (available > upper)
                    ).sum()
                )

                record["iqr_outlier_count"] = (
                    outlier_count
                )

                record["iqr_outlier_percentage"] = (
                    100 * outlier_count / count
                )

        records.append(record)

    statistics = pd.DataFrame(records)

    require(
        statistics["available_count"].sum()
        == masks.sum(),
        "Availability statistics mismatch."
    )

    save_report(
        statistics,
        "training_geometric_feature_statistics.csv"
    )

    return statistics


# ============================================================
# 7. FEATURE AVAILABILITY VISUALIZATION
# ============================================================

def visualize_availability(statistics, masks):

    family = statistics.groupby(
        "feature_family"
    ).agg(
        features=("feature_name", "count"),
        available=("available_count", "sum"),
        missing=("missing_count", "sum")
    ).reset_index()

    family["availability_percentage"] = (
        100 * family["available"]
        / (family["available"] + family["missing"])
    )

    save_report(
        family,
        "training_feature_family_statistics.csv"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        data=family,
        x="availability_percentage",
        y="feature_family",
        color="steelblue",
        ax=ax
    )

    ax.set_xlim(0, 100)

    ax.set_xlabel("Available measurements (%)")

    ax.set_title(
        "Training Feature Availability by Family"
    )

    save_figure(
        fig,
        "feature_family_availability.png"
    )

    ordered = statistics.sort_values(
        "availability_percentage"
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.bar(
        np.arange(len(ordered)),
        ordered["availability_percentage"],
        color="steelblue"
    )

    ax.set_ylim(0, 100)

    ax.set_xlabel("125 features ordered by availability")
    ax.set_ylabel("Availability (%)")

    ax.set_title(
        "Individual Geometric Feature Availability"
    )

    save_figure(
        fig,
        "individual_feature_availability.png"
    )

    available_per_image = masks.sum(axis=1)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        available_per_image,
        bins=np.arange(-0.5, 130.5, 5),
        color="seagreen",
        edgecolor="black"
    )

    ax.axvline(
        available_per_image.mean(),
        linestyle="--",
        color="red",
        label=(
            f"Mean: "
            f"{available_per_image.mean():.2f}"
        )
    )

    ax.set_xlabel("Available features per image")
    ax.set_ylabel("Training images")
    ax.set_title("Feature Availability per Training Image")

    ax.legend()

    save_figure(
        fig,
        "features_per_training_image.png"
    )

    return family


# ============================================================
# 8. JOINT ANGLE DISTRIBUTIONS
# ============================================================

def visualize_joint_angles(values):

    for source in ["image", "world"]:

        columns = [
            name
            for name in values.columns
            if name.startswith(source + "_")
            and name.endswith("_angle")
        ]

        require(
            len(columns) == 10,
            f"Unexpected joint angle count: {source}"
        )

        fig, axes = plt.subplots(
            2, 5,
            figsize=(17, 7)
        )

        for ax, name in zip(axes.flat, columns):

            available = values[name].dropna()

            ax.hist(
                available,
                bins=np.linspace(0, 180, 19),
                color="steelblue",
                edgecolor="white"
            )

            ax.set_xlim(0, 180)

            ax.set_title(
                name.replace(source + "_", "")
                .replace("_angle", "")
            )

            ax.set_xlabel("Degrees")
            ax.set_ylabel("Frequency")

        fig.suptitle(
            f"{source.capitalize()} Joint Angle Distributions"
        )

        save_figure(
            fig,
            f"{source}_joint_angle_distributions.png"
        )


# ============================================================
# 9. ASANA-WISE FEATURE ANALYSIS
# ============================================================

def analyze_asana_features(asana, feature_names):

    grouped = asana.groupby("asana_name")

    counts = grouped[feature_names].count()

    medians = grouped[feature_names].median()

    class_sizes = grouped.size()

    availability = counts.div(
        class_sizes,
        axis=0
    ) * 100

    save_report(
        class_sizes.rename(
            "training_records"
        ).reset_index(),

        "training_asana_feature_counts.csv"
    )

    save_report(
        medians.reset_index(),
        "training_asana_feature_medians.csv"
    )

    save_report(
        availability.reset_index(),
        "training_asana_feature_availability.csv"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    class_sizes.sort_values().plot.barh(
        ax=ax,
        color="steelblue"
    )

    ax.set_xlabel("Training images")
    ax.set_title("Asana Training Feature Coverage")

    save_figure(
        fig,
        "asana_training_distribution.png"
    )

    for source in ["image", "world"]:

        columns = [
            name
            for name in feature_names
            if name.startswith(source + "_")
            and name.endswith("_angle")
        ]

        matrix = medians[columns].where(
            counts[columns]
            >= MINIMUM_COMPARISON_SAMPLES
        )

        matrix.columns = [
            name.replace(source + "_", "")
            .replace("_angle", "")
            for name in columns
        ]

        fig, ax = plt.subplots(figsize=(13, 7))

        sns.heatmap(
            matrix,
            annot=True,
            fmt=".1f",
            cmap="viridis",
            vmin=0,
            vmax=180,
            mask=matrix.isna(),
            ax=ax,
            cbar_kws={"label": "Median angle (degrees)"}
        )

        ax.set_title(
            f"Asana-wise {source.capitalize()} Joint Angles"
        )

        ax.set_xlabel("Joint")
        ax.set_ylabel("Asana")

        save_figure(
            fig,
            f"asana_{source}_joint_angle_heatmap.png"
        )

    return class_sizes


# ============================================================
# 10. RIGHT VS WRONG POSTURE ANALYSIS
# ============================================================

def analyze_correctness(
    correctness,
    feature_names
):

    records = []

    for asana_name, group in correctness.groupby(
        "asana_name"
    ):

        right = group[
            group["correctness"] == "Right"
        ]

        wrong = group[
            group["correctness"] == "Wrong"
        ]

        for name in feature_names:

            right_values = right[name].dropna()

            wrong_values = wrong[name].dropna()

            sufficient = (
                len(right_values)
                >= MINIMUM_COMPARISON_SAMPLES

                and len(wrong_values)
                >= MINIMUM_COMPARISON_SAMPLES
            )

            right_median = (
                right_values.median()
                if len(right_values) else np.nan
            )

            wrong_median = (
                wrong_values.median()
                if len(wrong_values) else np.nan
            )

            records.append({
                "asana_name": asana_name,
                "feature_name": name,

                "right_records": len(right),
                "wrong_records": len(wrong),

                "right_available": len(right_values),
                "wrong_available": len(wrong_values),

                "right_median": right_median,
                "wrong_median": wrong_median,

                "right_availability_percentage":
                    100 * len(right_values) / len(right)
                    if len(right) else np.nan,

                "wrong_availability_percentage":
                    100 * len(wrong_values) / len(wrong)
                    if len(wrong) else np.nan,

                "sufficient_comparison_samples":
                    sufficient,

                "median_difference_right_minus_wrong":
                    right_median - wrong_median
                    if sufficient else np.nan
            })

    report = pd.DataFrame(records)

    save_report(
        report,
        "training_correctness_feature_comparison.csv"
    )

    class_counts = pd.crosstab(
        correctness["asana_name"],
        correctness["correctness"]
    )

    save_report(
        class_counts.reset_index(),
        "training_correctness_class_counts.csv"
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    class_counts.plot.bar(
        ax=ax,
        color=["seagreen", "indianred"]
    )

    ax.set_ylabel("Training images")
    ax.set_title("Supervised Correctness Training Coverage")

    plt.setp(
        ax.get_xticklabels(),
        rotation=35,
        ha="right"
    )

    save_figure(
        fig,
        "correctness_training_distribution.png"
    )

    for source in ["image", "world"]:

        selected = report[
            report["feature_name"].str.startswith(
                source + "_"
            )
            & report["feature_name"].str.endswith(
                "_angle"
            )
        ]

        matrix = selected.pivot(
            index="asana_name",
            columns="feature_name",
            values=(
                "median_difference_right_minus_wrong"
            )
        )

        matrix.columns = [
            name.replace(source + "_", "")
            .replace("_angle", "")
            for name in matrix.columns
        ]

        fig, ax = plt.subplots(figsize=(13, 7))

        sns.heatmap(
            matrix,
            annot=True,
            fmt=".1f",
            cmap="coolwarm",
            center=0,
            vmin=-180,
            vmax=180,
            mask=matrix.isna(),
            ax=ax,
            cbar_kws={
                "label": "Right - Wrong median (degrees)"
            }
        )

        ax.set_title(
            f"{source.capitalize()} Joint Angle Differences"
        )

        save_figure(
            fig,
            f"correctness_{source}_angle_differences.png"
        )

    return report


# ============================================================
# 11. BODY ORIENTATION ANALYSIS
# ============================================================

def visualize_body_orientation(values):

    columns = [
        "image_torso_inclination",
        "world_torso_inclination",
        "image_shoulder_tilt",
        "world_shoulder_tilt",
        "image_hip_tilt",
        "world_hip_tilt"
    ]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(14, 8)
    )

    for ax, name in zip(axes.flat, columns):

        available = values[name].dropna()

        ax.hist(
            available,
            bins=25,
            color="mediumpurple",
            edgecolor="white"
        )

        ax.set_title(name.replace("_", " "))

        ax.set_xlabel("Degrees")
        ax.set_ylabel("Frequency")

    fig.suptitle(
        "Camera-relative Body Orientation"
    )

    save_figure(
        fig,
        "body_orientation_distributions.png"
    )


# ============================================================
# 12. BILATERAL SYMMETRY ANALYSIS
# ============================================================

def visualize_symmetry(values):

    for source in ["image", "world"]:

        angle_columns = [
            name
            for name in values.columns
            if name.startswith(source + "_")
            and name.endswith("_angle_abs_difference")
        ]

        length_columns = [
            name
            for name in values.columns
            if name.startswith(source + "_")
            and name.endswith("_length_abs_asymmetry")
        ]

        fig, axes = plt.subplots(
            1, 2,
            figsize=(15, 6)
        )

        angle_data = [
            values[name].dropna()
            for name in angle_columns
        ]

        length_data = [
            values[name].dropna()
            for name in length_columns
        ]

        axes[0].boxplot(
            angle_data,
            showfliers=False
        )

        axes[0].set_xticks(
            range(1, len(angle_columns) + 1)
        )

        axes[0].set_xticklabels([
            name.replace(source + "_", "")
            .replace("_angle_abs_difference", "")
            for name in angle_columns
        ], rotation=30)

        axes[0].set_ylabel("Absolute difference (degrees)")

        axes[0].set_title("Joint Angle Symmetry")

        axes[1].boxplot(
            length_data,
            showfliers=False
        )

        axes[1].set_xticks(
            range(1, len(length_columns) + 1)
        )

        axes[1].set_xticklabels([
            name.replace(source + "_", "")
            .replace("_length_abs_asymmetry", "")
            for name in length_columns
        ], rotation=30)

        axes[1].set_ylabel("Dimensionless asymmetry")

        axes[1].set_title("Limb Length Symmetry")

        fig.suptitle(
            f"{source.capitalize()} Bilateral Symmetry"
        )

        save_figure(
            fig,
            f"{source}_bilateral_symmetry.png"
        )


# ============================================================
# 13. SKELETAL DISTANCE AND RATIO ANALYSIS
# ============================================================

def visualize_distances_and_ratios(values):

    for source in ["image", "world"]:

        for suffix, category in [
            ("_normalized_distance", "distances"),
            ("_ratio", "ratios")
        ]:

            columns = [
                name
                for name in values.columns
                if name.startswith(source + "_")
                and name.endswith(suffix)
            ]

            fig, ax = plt.subplots(
                figsize=(13, max(5, len(columns) * 0.4))
            )

            ax.boxplot(
                [
                    values[name].dropna()
                    for name in columns
                ],
                vert=False,
                showfliers=False
            )

            ax.set_yticks(
                range(1, len(columns) + 1)
            )

            ax.set_yticklabels([
                name.replace(source + "_", "")
                .replace(suffix, "")
                for name in columns
            ])

            ax.set_xlabel("Dimensionless measurement")

            ax.set_title(
                f"{source.capitalize()} Skeletal {category}"
            )

            save_figure(
                fig,
                f"{source}_skeletal_{category}.png"
            )


# ============================================================
# 14. FEATURE CORRELATION ANALYSIS
# ============================================================

def analyze_correlations(values, masks):

    correlation = values.corr(
        method="spearman",
        min_periods=MINIMUM_CORRELATION_SAMPLES
    )

    integer_masks = masks.astype(np.int32)

    pair_counts = (
        integer_masks.T @ integer_masks
    )

    pair_count_frame = pd.DataFrame(
        pair_counts,
        index=values.columns,
        columns=values.columns
    )

    correlation.to_csv(
        REPORTS_DIR
        / "training_feature_spearman_correlation.csv"
    )

    pair_count_frame.to_csv(
        REPORTS_DIR
        / "training_feature_correlation_sample_counts.csv"
    )

    records = []

    names = list(values.columns)

    for i in range(len(names)):

        for j in range(i + 1, len(names)):

            coefficient = correlation.iloc[i, j]

            if (
                pd.notna(coefficient)
                and abs(coefficient) >= 0.95
            ):

                records.append({
                    "feature_1": names[i],
                    "feature_2": names[j],

                    "spearman_correlation":
                        coefficient,

                    "absolute_correlation":
                        abs(coefficient),

                    "comparable_training_records":
                        int(pair_counts[i, j])
                })

    correlated_pairs = pd.DataFrame(
        records,
        columns=[
            "feature_1",
            "feature_2",
            "spearman_correlation",
            "absolute_correlation",
            "comparable_training_records"
        ]
    )

    correlated_pairs = correlated_pairs.sort_values(
        "absolute_correlation",
        ascending=False
    )

    save_report(
        correlated_pairs,
        "training_high_correlation_feature_pairs.csv"
    )

    fig, ax = plt.subplots(figsize=(14, 12))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        xticklabels=False,
        yticklabels=False,
        mask=correlation.isna(),
        ax=ax
    )

    ax.set_title(
        "Training Spearman Correlation: All 125 Features"
    )

    save_figure(
        fig,
        "complete_feature_correlation_heatmap.png"
    )

    joint_columns = [
        name
        for name in names
        if name.endswith("_angle")
    ]

    fig, ax = plt.subplots(figsize=(13, 11))

    sns.heatmap(
        correlation.loc[
            joint_columns,
            joint_columns
        ],
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax
    )

    ax.set_title(
        "2D and 3D Joint Angle Correlation"
    )

    save_figure(
        fig,
        "joint_angle_correlation_heatmap.png"
    )

    return correlated_pairs


# ============================================================
# 15. MISSINGNESS ANALYSIS
# ============================================================

def analyze_missingness(train, masks):

    available = masks.sum(axis=1)

    report = train[
        [
            "sha256",
            "image_path",
            "similarity_group_id",
            "split"
        ]
    ].copy()

    report["available_features"] = available

    report["missing_features"] = (
        EXPECTED_FEATURES - available
    )

    report["availability_percentage"] = (
        100 * available / EXPECTED_FEATURES
    )

    save_report(
        report,
        "training_image_feature_missingness.csv"
    )

    rng = np.random.default_rng(RANDOM_STATE)

    sample = rng.choice(
        len(masks),
        size=min(150, len(masks)),
        replace=False
    )

    fig, ax = plt.subplots(figsize=(15, 8))

    sns.heatmap(
        masks[sample].astype(int),
        cmap=["lightcoral", "seagreen"],
        vmin=0,
        vmax=1,
        xticklabels=False,
        yticklabels=False,
        cbar_kws={"ticks": [0.25, 0.75]},
        ax=ax
    )

    ax.collections[0].colorbar.set_ticklabels(
        ["Unavailable", "Available"]
    )

    ax.set_xlabel("Geometric features")
    ax.set_ylabel("Sampled training images")

    ax.set_title(
        "Training Feature Missingness Patterns"
    )

    save_figure(
        fig,
        "training_missingness_heatmap.png"
    )

    return report


# ============================================================
# 16. OUTLIER ANALYSIS
# ============================================================

def visualize_outliers(statistics):

    report = statistics[
        [
            "feature_name",
            "feature_family",
            "available_count",
            "iqr",
            "iqr_outlier_count",
            "iqr_outlier_percentage"
        ]
    ].copy()

    report["outlier_rule_applicable"] = (
        report["iqr"].notna()
        & report["iqr"].gt(0)
    )

    save_report(
        report,
        "training_feature_outlier_analysis.csv"
    )

    selected = (
        report.dropna(
            subset=["iqr_outlier_percentage"]
        )
        .nlargest(
            20,
            "iqr_outlier_percentage"
        )
        .sort_values(
            "iqr_outlier_percentage"
        )
    )

    fig, ax = plt.subplots(figsize=(13, 8))

    ax.barh(
        selected["feature_name"].map(short_name),
        selected["iqr_outlier_percentage"],
        color="darkorange"
    )

    ax.set_xlabel("IQR-flagged measurements (%)")

    ax.set_title(
        "Top 20 Features by Exploratory Outlier Rate"
    )

    save_figure(
        fig,
        "feature_outlier_analysis.png"
    )

    return report


# ============================================================
# 17. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 8.14: FEATURE VISUALIZATION AND EDA")
    print("=" * 70)

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    schema, protected_hashes = (
        verify_prerequisites()
    )

    train, values, masks, feature_schema = (
        load_training_data(schema)
    )

    asana = load_task_labels(
        ASANA_PATH,
        train,
        ["asana_name"]
    )

    correctness = load_task_labels(
        CORRECTNESS_PATH,
        train,
        ["asana_name", "correctness"]
    )

    require(
        len(asana) == 4515,
        "Unexpected asana training coverage."
    )

    require(
        asana["asana_name"].nunique() == 10,
        "Asana class coverage mismatch."
    )

    require(
        len(correctness) == 4416,
        "Unexpected supervised correctness coverage."
    )

    require(
        correctness["asana_name"].nunique() == 8,
        "Supervised correctness asana coverage mismatch."
    )

    require(
        set(correctness["correctness"])
        == {"Right", "Wrong"},
        "Correctness class mismatch."
    )

    require(
        correctness.groupby(
            ["asana_name", "correctness"]
        ).ngroups == 16,
        "Conditioned correctness class mismatch."
    )

    print("Asana training records:", len(asana))

    print(
        "Supervised correctness training records:",
        len(correctness)
    )

    statistics = analyze_feature_statistics(
        values,
        masks,
        feature_schema
    )

    family = visualize_availability(
        statistics,
        masks
    )

    visualize_joint_angles(values)

    asana_counts = analyze_asana_features(
        asana,
        schema.feature_names
    )

    correctness_report = analyze_correctness(
        correctness,
        schema.feature_names
    )

    visualize_body_orientation(values)

    visualize_symmetry(values)

    visualize_distances_and_ratios(values)

    correlated_pairs = analyze_correlations(
        values,
        masks
    )

    missingness = analyze_missingness(
        train,
        masks
    )

    outliers = visualize_outliers(
        statistics
    )

    # Verify protected input files remain unchanged.

    for path, expected_hash in protected_hashes.items():

        require(
            file_hash(path) == expected_hash,
            f"Protected file modified: {path}"
        )

    schema.verify_implementation_files()

    available = int(masks.sum())

    total = int(masks.size)

    missing = total - available

    figure_names = [
        "feature_family_availability.png",
        "individual_feature_availability.png",
        "features_per_training_image.png",
        "image_joint_angle_distributions.png",
        "world_joint_angle_distributions.png",
        "asana_training_distribution.png",
        "asana_image_joint_angle_heatmap.png",
        "asana_world_joint_angle_heatmap.png",
        "correctness_training_distribution.png",
        "correctness_image_angle_differences.png",
        "correctness_world_angle_differences.png",
        "body_orientation_distributions.png",
        "image_bilateral_symmetry.png",
        "world_bilateral_symmetry.png",
        "image_skeletal_distances.png",
        "image_skeletal_ratios.png",
        "world_skeletal_distances.png",
        "world_skeletal_ratios.png",
        "complete_feature_correlation_heatmap.png",
        "joint_angle_correlation_heatmap.png",
        "training_missingness_heatmap.png",
        "feature_outlier_analysis.png"
    ]

    report_names = [
        "training_geometric_feature_statistics.csv",
        "training_feature_family_statistics.csv",
        "training_asana_feature_counts.csv",
        "training_asana_feature_medians.csv",
        "training_asana_feature_availability.csv",
        "training_correctness_feature_comparison.csv",
        "training_correctness_class_counts.csv",
        "training_feature_spearman_correlation.csv",
        "training_feature_correlation_sample_counts.csv",
        "training_high_correlation_feature_pairs.csv",
        "training_image_feature_missingness.csv",
        "training_feature_outlier_analysis.csv"
    ]

    for name in figure_names:

        path = FIGURES_DIR / name

        require(
            path.exists() and path.stat().st_size > 0,
            f"Missing figure: {name}"
        )

    for name in report_names:

        path = REPORTS_DIR / name

        require(
            path.exists() and path.stat().st_size > 0,
            f"Missing report: {name}"
        )

    summary = {
        "phase": "8.14",

        "phase_name":
            "Feature Visualization and EDA",

        "analysis_partition": "train",

        "training_records_analyzed":
            len(train),

        "geometric_features_analyzed":
            len(schema.feature_names),

        "availability_masks_analyzed":
            len(schema.mask_names),

        "candidate_training_measurements":
            total,

        "available_training_measurements":
            available,

        "missing_training_measurements":
            missing,

        "training_feature_availability_percentage":
            100 * available / total,

        "asana_training_records":
            len(asana),

        "asana_classes_analyzed":
            int(asana["asana_name"].nunique()),

        "asana_class_distribution": {
            str(name): int(count)
            for name, count in asana_counts.items()
        },

        "supervised_correctness_training_records":
            len(correctness),

        "supervised_correctness_asanas":
            int(correctness["asana_name"].nunique()),

        "conditioned_correctness_classes":
            correctness.groupby(
                ["asana_name", "correctness"]
            ).ngroups,

        "correctness_comparisons_with_sufficient_samples":
            int(
                correctness_report[
                    "sufficient_comparison_samples"
                ].sum()
            ),

        "minimum_correctness_comparison_samples_per_group":
            MINIMUM_COMPARISON_SAMPLES,

        "minimum_correlation_pair_samples":
            MINIMUM_CORRELATION_SAMPLES,

        "high_absolute_spearman_correlation_threshold":
            0.95,

        "high_correlation_feature_pairs":
            len(correlated_pairs),

        "features_with_zero_training_availability":
            int(
                statistics["available_count"].eq(0).sum()
            ),

        "constant_available_training_features":
            int(
                statistics[
                    "unique_available_values"
                ].eq(1).sum()
            ),

        "training_images_with_zero_available_features":
            int(
                missingness[
                    "available_features"
                ].eq(0).sum()
            ),

        "training_images_with_all_features_available":
            int(
                missingness[
                    "available_features"
                ].eq(125).sum()
            ),

        "mean_available_features_per_training_image":
            float(
                missingness[
                    "available_features"
                ].mean()
            ),

        "iqr_outlier_rule_applicable_features":
            int(
                outliers[
                    "outlier_rule_applicable"
                ].sum()
            ),

        "feature_families_analyzed":
            len(family),

        "figures_generated":
            len(figure_names),

        "csv_reports_generated":
            len(report_names),

        "figure_files":
            figure_names,

        "report_files":
            report_names,

        "protected_input_sha256": {
            str(path.relative_to(PROJECT_ROOT)): digest
            for path, digest in protected_hashes.items()
        },

        "output_report_sha256": {
            name: file_hash(REPORTS_DIR / name)
            for name in report_names
        },

        "output_figure_sha256": {
            name: file_hash(FIGURES_DIR / name)
            for name in figure_names
        },

        "validation_records_analyzed": 0,

        "test_records_analyzed": 0,

        "feature_selection_applied": False,

        "imputation_applied": False,

        "feature_scaling_applied": False,

        "outlier_removal_applied": False,

        "primary_records_removed": 0,

        "models_trained": 0,

        "protected_files_unchanged": True,

        "frozen_implementations_unchanged": True,

        "anatomical_accuracy_established": False,

        "feature_visualization_completed": True,

        "ready_for_task_specific_feature_coverage": True
    }

    temporary = SUMMARY_PATH.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(SUMMARY_PATH)

    print("\n" + "=" * 70)
    print("PHASE 8.14 FINAL SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nPHASE 8.14 COMPLETED SUCCESSFULLY")

    print(
        "READY FOR PHASE 8.15: "
        "TASK-SPECIFIC FEATURE COVERAGE VALIDATION"
    )


if __name__ == "__main__":

    main()
