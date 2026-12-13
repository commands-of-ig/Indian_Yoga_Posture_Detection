
"""
Phase 8.10: Training Feature Availability Analysis.

Training-only statistical analysis of provisional
geometric features and their availability masks.

No imputation, feature removal or model training.
"""

import json
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    ASANA_MANIFEST_PATH,
    FEATURE_RELIABILITY_SUMMARY_PATH,
    UNIFIED_TRAIN_FEATURE_PATH,
    UNIFIED_FEATURE_SCHEMA_PATH,
    FEATURE_RELIABILITY_METADATA_PATH,

    FEATURE_ANALYSIS_VERSION,
    FEATURE_ANALYSIS_FIGURES_DIR,
    FEATURE_ANALYSIS_SUMMARY_PATH,
    FEATURE_STATISTICS_PATH,
    FEATURE_OUTLIER_REPORT_PATH,
    FEATURE_PEARSON_CORRELATION_PATH,
    FEATURE_SPEARMAN_CORRELATION_PATH,
    FEATURE_CORRELATION_SUPPORT_PATH,
    FEATURE_REDUNDANCY_REPORT_PATH,
    FEATURE_CLASS_AVAILABILITY_PATH,
    FEATURE_THRESHOLD_ANALYSIS_PATH,
    FEATURE_RECOMMENDATION_PATH,

    FEATURE_ANALYSIS_EXPECTED_IMAGES,
    FEATURE_ANALYSIS_EXPECTED_FEATURES,
    FEATURE_AVAILABILITY_THRESHOLDS,
    FEATURE_CORRELATION_THRESHOLDS,
    FEATURE_MINIMUM_CORRELATION_SUPPORT,
    FEATURE_NEAR_CONSTANT_RELATIVE_TOLERANCE,
    FEATURE_IQR_MULTIPLIER,
    FEATURE_CLASS_AVAILABILITY_GAP_THRESHOLD
)


# ============================================================
# 1. UTILITY FUNCTIONS
# ============================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    require(
        path.is_file(),
        f"Required file not found: {path}"
    )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, content):

    path.write_text(
        json.dumps(
            content,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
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


def availability_category(percentage):

    if percentage >= 90:
        return "very_high"

    if percentage >= 75:
        return "high"

    if percentage >= 50:
        return "moderate"

    if percentage >= 25:
        return "low"

    return "very_low"


# ============================================================
# 2. VERIFY PHASE 8.9 PREREQUISITES
# ============================================================

def verify_prerequisites():

    summary = read_json(
        FEATURE_RELIABILITY_SUMMARY_PATH
    )

    require(
        summary["feature_reliability_validation_passed"],
        "Phase 8.9 validation has not passed."
    )

    require(
        summary[
            "ready_for_training_feature_availability_analysis"
        ],
        "Phase 8.9 handover is incomplete."
    )

    require(
        summary[
            "independent_integration_validation_passed"
        ],
        "Independent integration validation failed."
    )

    require(
        summary["training_images_retained"]
        == FEATURE_ANALYSIS_EXPECTED_IMAGES,
        "Unexpected training record count."
    )

    require(
        summary["total_geometric_features"]
        == FEATURE_ANALYSIS_EXPECTED_FEATURES,
        "Unexpected feature count."
    )

    require(
        summary["feature_value_mismatches"] == 0
        and summary["availability_mask_mismatches"] == 0,
        "Phase 8.9 contains integration mismatches."
    )

    require(
        summary["validation_images_processed"] == 0
        and summary["test_images_processed"] == 0,
        "Unexpected validation or test processing."
    )

    require(
        not summary["imputation_applied"],
        "Input dataset has already been imputed."
    )

    protected = {
        "unified_training_features":
            UNIFIED_TRAIN_FEATURE_PATH,

        "feature_schema":
            UNIFIED_FEATURE_SCHEMA_PATH,

        "reliability_metadata":
            FEATURE_RELIABILITY_METADATA_PATH
    }

    for name, path in protected.items():

        require(
            path.is_file(),
            f"Protected file missing: {path}"
        )

        require(
            file_hash(path)
            == summary["output_file_sha256"][name],
            f"Protected file hash mismatch: {name}"
        )

    protected["phase_8_9_summary"] = (
        FEATURE_RELIABILITY_SUMMARY_PATH
    )

    protected["resolved_asana_manifest"] = (
        ASANA_MANIFEST_PATH
    )

    require(
        file_hash(ASANA_MANIFEST_PATH)
        == summary["protected_file_sha256"][
            "resolved_asana_manifest"
        ],
        "Resolved asana manifest has changed."
    )

    print("Phase 8.9 prerequisites: PASSED")
    print("Protected input integrity: PASSED")

    return summary, protected


# ============================================================
# 3. LOAD AND VALIDATE TRAINING FEATURES
# ============================================================

def load_training_features(summary):

    frame = pd.read_csv(
        UNIFIED_TRAIN_FEATURE_PATH
    )

    schema = pd.read_csv(
        UNIFIED_FEATURE_SCHEMA_PATH
    )

    metadata = pd.read_csv(
        FEATURE_RELIABILITY_METADATA_PATH
    )

    features = schema[
        "feature_name"
    ].tolist()

    masks = schema[
        "availability_mask_name"
    ].tolist()

    identity = [
        "sha256",
        "image_path",
        "similarity_group_id",
        "split"
    ]

    require(
        frame.shape == (
            FEATURE_ANALYSIS_EXPECTED_IMAGES,
            4 + 2 * FEATURE_ANALYSIS_EXPECTED_FEATURES
        ),
        "Unexpected unified dataset shape."
    )

    require(
        len(features)
        == FEATURE_ANALYSIS_EXPECTED_FEATURES,
        "Incorrect feature schema size."
    )

    require(
        len(set(features)) == len(features),
        "Duplicate feature names."
    )

    require(
        len(set(masks)) == len(masks),
        "Duplicate mask names."
    )

    require(
        masks == [
            name + "_available"
            for name in features
        ],
        "Feature-mask schema mismatch."
    )

    require(
        list(frame.columns)
        == identity + features + masks,
        "Unified feature column order mismatch."
    )

    require(
        frame["sha256"].is_unique,
        "Duplicate training identities."
    )

    require(
        not frame[identity].isna().any().any(),
        "Missing identity metadata."
    )

    require(
        set(frame["split"]) == {"train"},
        "Non-training feature records detected."
    )

    require(
        len(metadata) == len(frame),
        "Reliability metadata count mismatch."
    )

    for column in identity:

        require(
            frame[column].equals(metadata[column]),
            f"Identity mismatch: {column}"
        )

    values = frame[features].to_numpy(
        dtype=np.float64
    )

    mask_values = frame[masks].to_numpy()

    require(
        np.isin(mask_values, [0, 1]).all(),
        "Non-binary availability mask detected."
    )

    available = mask_values.astype(bool)

    require(
        np.array_equal(
            np.isfinite(values),
            available
        ),
        "Finite-value and mask mismatch."
    )

    require(
        np.isnan(values[~available]).all(),
        "Unavailable features must contain NaN."
    )

    require(
        np.array_equal(
            available.sum(axis=1),
            metadata[
                "available_feature_count"
            ].to_numpy()
        ),
        "Per-image availability count mismatch."
    )

    require(
        int(available.sum())
        == summary["available_measurements"],
        "Total available measurement count mismatch."
    )

    require(
        int((~available).sum())
        == summary["unavailable_measurements"],
        "Total unavailable measurement count mismatch."
    )

    print(
        f"Training feature dataset: {frame.shape}"
    )

    print(
        f"Geometric features: {len(features)}"
    )

    return frame, schema, metadata, values, available


# ============================================================
# 4. INDIVIDUAL FEATURE STATISTICS
# ============================================================

def analyze_feature_statistics(
    schema,
    values,
    available
):

    records = []

    for index, definition in schema.iterrows():

        valid = values[
            available[:, index],
            index
        ]

        count = len(valid)

        percentage = (
            100.0 * count / len(values)
        )

        record = {
            "feature_index": index,

            "feature_name":
                definition["feature_name"],

            "feature_family":
                definition["feature_family"],

            "coordinate_source":
                definition["coordinate_source"],

            "training_images": len(values),

            "available_measurements": count,

            "missing_measurements":
                len(values) - count,

            "availability_percentage":
                percentage,

            "availability_category":
                availability_category(percentage),

            "missing_percentage":
                100.0 - percentage,

            "minimum": np.nan,
            "maximum": np.nan,
            "mean": np.nan,
            "median": np.nan,
            "standard_deviation": np.nan,
            "variance": np.nan,
            "range": np.nan,
            "q1": np.nan,
            "q3": np.nan,
            "iqr": np.nan,
            "percentile_01": np.nan,
            "percentile_99": np.nan,
            "skewness": np.nan,

            "unique_values": 0,
            "zero_values": 0,
            "constant_feature": False,
            "near_constant_feature": False,
            "all_missing_feature": count == 0
        }

        if count > 0:

            minimum = float(valid.min())

            maximum = float(valid.max())

            mean = float(valid.mean())

            median = float(np.median(valid))

            std = float(valid.std(ddof=0))

            q1, q3 = np.percentile(
                valid,
                [25, 75]
            )

            scale = max(
                abs(mean),
                abs(minimum),
                abs(maximum),
                1.0
            )

            constant = (
                count >= 2
                and maximum == minimum
            )

            near_constant = (
                count >= 2
                and not constant
                and std / scale
                <= FEATURE_NEAR_CONSTANT_RELATIVE_TOLERANCE
            )

            skewness = np.nan

            if count >= 3 and std > 0:

                skewness = float(
                    pd.Series(valid).skew()
                )

            record.update({
                "minimum": minimum,
                "maximum": maximum,
                "mean": mean,
                "median": median,
                "standard_deviation": std,

                "variance":
                    float(valid.var(ddof=0)),

                "range": maximum - minimum,

                "q1": float(q1),
                "q3": float(q3),
                "iqr": float(q3 - q1),

                "percentile_01":
                    float(np.percentile(valid, 1)),

                "percentile_99":
                    float(np.percentile(valid, 99)),

                "skewness": skewness,

                "unique_values":
                    int(len(np.unique(valid))),

                "zero_values":
                    int((valid == 0).sum()),

                "constant_feature": constant,

                "near_constant_feature":
                    near_constant
            })

        records.append(record)

    report = pd.DataFrame(records)

    print("Individual feature statistics: COMPLETED")

    return report


# ============================================================
# 5. IQR OUTLIER ANALYSIS
# ============================================================

def analyze_outliers(
    statistics,
    values,
    available
):

    records = []

    for index, row in statistics.iterrows():

        valid = values[
            available[:, index],
            index
        ]

        count = len(valid)

        lower = np.nan
        upper = np.nan

        lower_count = 0
        upper_count = 0

        status = "evaluated"

        if count < 4:

            status = "insufficient_observations"

        elif row["iqr"] <= 0:

            status = "zero_iqr_not_evaluated"

        else:

            lower = (
                row["q1"]
                - FEATURE_IQR_MULTIPLIER
                * row["iqr"]
            )

            upper = (
                row["q3"]
                + FEATURE_IQR_MULTIPLIER
                * row["iqr"]
            )

            lower_count = int(
                (valid < lower).sum()
            )

            upper_count = int(
                (valid > upper).sum()
            )

        total = lower_count + upper_count

        records.append({
            "feature_name":
                row["feature_name"],

            "feature_family":
                row["feature_family"],

            "available_measurements": count,

            "lower_iqr_bound": lower,

            "upper_iqr_bound": upper,

            "lower_outliers": lower_count,

            "upper_outliers": upper_count,

            "total_outliers": (
                total
                if status == "evaluated"
                else np.nan
            ),

            "outlier_percentage": (
                100.0 * total / count
                if status == "evaluated"
                else np.nan
            ),

            "analysis_status": status,

            "values_removed": 0
        })

    report = pd.DataFrame(records)

    print("IQR outlier analysis: COMPLETED")

    return report


# ============================================================
# 6. CORRELATION ANALYSIS
# ============================================================

def analyze_correlations(
    schema,
    values,
    available
):

    names = schema[
        "feature_name"
    ].tolist()

    feature_frame = pd.DataFrame(
        values,
        columns=names
    )

    support_matrix = (
        available.astype(np.int64).T
        @ available.astype(np.int64)
    )

    support = pd.DataFrame(
        support_matrix,
        index=names,
        columns=names
    )

    pearson = feature_frame.corr(
        method="pearson",
        min_periods=FEATURE_MINIMUM_CORRELATION_SUPPORT
    )

    spearman = feature_frame.corr(
        method="spearman",
        min_periods=FEATURE_MINIMUM_CORRELATION_SUPPORT
    )

    insufficient = (
        support_matrix
        < FEATURE_MINIMUM_CORRELATION_SUPPORT
    )

    pearson = pearson.mask(insufficient)

    spearman = spearman.mask(insufficient)

    require(
        np.array_equal(
            support_matrix,
            support_matrix.T
        ),
        "Correlation support matrix is not symmetric."
    )

    require(
        np.array_equal(
            np.diag(support_matrix),
            available.sum(axis=0)
        ),
        "Correlation support diagonal mismatch."
    )

    for matrix in [pearson, spearman]:

        array = matrix.to_numpy()

        require(
            np.allclose(
                array,
                array.T,
                equal_nan=True
            ),
            "Correlation matrix is not symmetric."
        )

        finite = array[np.isfinite(array)]

        require(
            (np.abs(finite) <= 1.0 + 1e-10).all(),
            "Invalid correlation coefficient."
        )

    print("Pearson correlation: COMPLETED")
    print("Spearman correlation: COMPLETED")

    return pearson, spearman, support


# ============================================================
# 7. REDUNDANCY CANDIDATES
# ============================================================

def analyze_redundancy(
    schema,
    statistics,
    pearson,
    spearman,
    support
):

    records = []

    names = schema[
        "feature_name"
    ].tolist()

    minimum_threshold = min(
        FEATURE_CORRELATION_THRESHOLDS
    )

    for i in range(len(names)):

        for j in range(i + 1, len(names)):

            p = pearson.iloc[i, j]

            s = spearman.iloc[i, j]

            joint_count = int(
                support.iloc[i, j]
            )

            if joint_count < (
                FEATURE_MINIMUM_CORRELATION_SUPPORT
            ):
                continue

            valid_correlations = [
                abs(value)
                for value in [p, s]
                if np.isfinite(value)
            ]

            if not valid_correlations:
                continue

            strength = max(valid_correlations)

            if strength < minimum_threshold:
                continue

            records.append({
                "feature_a": names[i],
                "feature_b": names[j],

                "family_a":
                    schema.iloc[i]["feature_family"],

                "family_b":
                    schema.iloc[j]["feature_family"],

                "coordinate_source_a":
                    schema.iloc[i]["coordinate_source"],

                "coordinate_source_b":
                    schema.iloc[j]["coordinate_source"],

                "pearson_correlation": p,

                "spearman_correlation": s,

                "maximum_absolute_correlation":
                    strength,

                "jointly_available_images":
                    joint_count,

                "joint_availability_percentage":
                    100.0 * joint_count
                    / FEATURE_ANALYSIS_EXPECTED_IMAGES,

                "availability_a":
                    statistics.iloc[i][
                        "availability_percentage"
                    ],

                "availability_b":
                    statistics.iloc[j][
                        "availability_percentage"
                    ],

                "threshold_090": strength >= 0.90,

                "threshold_095": strength >= 0.95,

                "threshold_099": strength >= 0.99,

                "recommended_action":
                    "review_before_feature_selection"
            })

    columns = [
        "feature_a",
        "feature_b",
        "family_a",
        "family_b",
        "coordinate_source_a",
        "coordinate_source_b",
        "pearson_correlation",
        "spearman_correlation",
        "maximum_absolute_correlation",
        "jointly_available_images",
        "joint_availability_percentage",
        "availability_a",
        "availability_b",
        "threshold_090",
        "threshold_095",
        "threshold_099",
        "recommended_action"
    ]

    report = pd.DataFrame(
        records,
        columns=columns
    )

    if not report.empty:

        report = report.sort_values(
            "maximum_absolute_correlation",
            ascending=False
        ).reset_index(drop=True)

    print(
        f"Potential redundancy pairs: {len(report)}"
    )

    return report


# ============================================================
# 8. CLASS-WISE FEATURE AVAILABILITY
# ============================================================

def analyze_class_availability(
    frame,
    schema,
    available
):

    labels = pd.read_csv(
        ASANA_MANIFEST_PATH,
        usecols=[
            "sha256",
            "asana_name"
        ]
    )

    require(
        labels["sha256"].is_unique,
        "Duplicate resolved asana labels."
    )

    label_lookup = labels.set_index(
        "sha256"
    )["asana_name"]

    training_labels = frame[
        "sha256"
    ].map(label_lookup)

    classes = sorted(
        training_labels.dropna().unique()
    )

    require(
        len(classes) == 10,
        "Unexpected asana class count."
    )

    require(
        int(training_labels.notna().sum()) == 4515,
        "Unexpected labeled training count."
    )

    records = []

    for asana in classes:

        selected = (
            training_labels == asana
        ).to_numpy()

        class_masks = available[selected]

        count = int(selected.sum())

        for index, definition in schema.iterrows():

            valid_count = int(
                class_masks[:, index].sum()
            )

            records.append({
                "asana_name": asana,

                "feature_name":
                    definition["feature_name"],

                "feature_family":
                    definition["feature_family"],

                "coordinate_source":
                    definition["coordinate_source"],

                "training_images": count,

                "available_measurements":
                    valid_count,

                "missing_measurements":
                    count - valid_count,

                "availability_percentage":
                    100.0 * valid_count / count
            })

    report = pd.DataFrame(records)

    class_gaps = report.groupby(
        "feature_name"
    )["availability_percentage"].agg(
        ["min", "max", "mean"]
    )

    class_gaps.columns = [
        "minimum_class_availability",
        "maximum_class_availability",
        "macro_mean_class_availability"
    ]

    class_gaps[
        "class_availability_gap"
    ] = (
        class_gaps["maximum_class_availability"]
        - class_gaps["minimum_class_availability"]
    )

    class_gaps[
        "large_class_availability_gap"
    ] = (
        class_gaps["class_availability_gap"]
        >= FEATURE_CLASS_AVAILABILITY_GAP_THRESHOLD
    )

    print("Class-wise availability analysis: COMPLETED")

    return (
        report,
        class_gaps.reset_index(),
        training_labels
    )


# ============================================================
# 9. AVAILABILITY THRESHOLD SENSITIVITY
# ============================================================

def analyze_threshold_sensitivity(
    statistics,
    available
):

    percentages = statistics[
        "availability_percentage"
    ].to_numpy()

    records = []

    for threshold in FEATURE_AVAILABILITY_THRESHOLDS:

        selected = percentages >= threshold

        retained = int(selected.sum())

        subset = available[:, selected]

        if retained > 0:

            complete_images = int(
                subset.all(axis=1).sum()
            )

            images_with_any = int(
                subset.any(axis=1).sum()
            )

            mean_coverage = float(
                100.0 * subset.mean()
            )

        else:

            complete_images = 0
            images_with_any = 0
            mean_coverage = np.nan

        records.append({
            "minimum_feature_availability":
                threshold,

            "candidate_features_retained":
                retained,

            "candidate_features_excluded":
                len(percentages) - retained,

            "feature_retention_percentage":
                100.0 * retained / len(percentages),

            "mean_subset_availability":
                mean_coverage,

            "images_with_all_subset_features":
                complete_images,

            "images_with_any_subset_features":
                images_with_any,

            "training_images_removed": 0,

            "feature_selection_applied": False
        })

    report = pd.DataFrame(records)

    require(
        (
            report[
                "candidate_features_retained"
            ].diff().dropna() <= 0
        ).all(),
        "Threshold sensitivity is not monotonic."
    )

    print("Threshold sensitivity analysis: COMPLETED")

    return report


# ============================================================
# 10. GENERATE FEATURE RECOMMENDATIONS
# ============================================================

def generate_recommendations(
    statistics,
    redundancy,
    thresholds
):

    def names_where(condition):

        return statistics.loc[
            condition,
            "feature_name"
        ].tolist()

    recommendations = {
        "phase": "8.10",

        "recommendation_status":
            "provisional_training_analysis",

        "feature_configuration_frozen": False,

        "feature_selection_applied": False,

        "analysis_partition": "train",

        "candidate_features":
            len(statistics),

        "all_missing_features":
            names_where(
                statistics["all_missing_feature"]
            ),

        "constant_features":
            names_where(
                statistics["constant_feature"]
            ),

        "near_constant_features":
            names_where(
                statistics["near_constant_feature"]
            ),

        "very_low_availability_features":
            names_where(
                statistics["availability_percentage"]
                < 25.0
            ),

        "below_50_percent_availability_features":
            names_where(
                statistics["availability_percentage"]
                < 50.0
            ),

        "below_75_percent_availability_features":
            names_where(
                statistics["availability_percentage"]
                < 75.0
            ),

        "class_sensitive_availability_features":
            names_where(
                statistics[
                    "large_class_availability_gap"
                ]
            ),

        "correlation_candidate_counts": {
            str(threshold): int(
                (
                    redundancy[
                        "maximum_absolute_correlation"
                    ] >= threshold
                ).sum()
            )
            for threshold
            in FEATURE_CORRELATION_THRESHOLDS
        },

        "candidate_feature_counts_by_threshold": {
            str(row["minimum_feature_availability"]):
                int(row["candidate_features_retained"])
            for _, row in thresholds.iterrows()
        },

        "recommended_policy": {
            "retain_provisional_feature_schema": True,

            "automatically_remove_features": False,

            "automatically_remove_outliers": False,

            "preserve_availability_masks": True,

            "preserve_missing_values_as_nan": True,

            "review_class_dependent_missingness": True,

            "review_correlated_features": True,

            "evaluate_mask_predictors_separately": True,

            "fit_future_imputers_on_training_only": True,

            "fit_future_scalers_on_training_only": True,

            "use_test_data_for_feature_selection": False
        },

        "limitations": [
            "Availability is not anatomical accuracy.",

            "IQR outliers can represent legitimate poses.",

            "Correlation does not establish interchangeability.",

            "Class-dependent missingness may reflect "
            "pose geometry or detector bias.",

            "Training-only statistics do not establish "
            "generalization to independent participants."
        ],

        "ready_for_feature_configuration_review": True
    }

    return recommendations


# ============================================================
# 11. INDEPENDENT NUMERICAL CHECKS
# ============================================================

def validate_analysis(
    statistics,
    class_report,
    thresholds,
    values,
    available
):

    expected_counts = np.count_nonzero(
        available,
        axis=0
    )

    require(
        np.array_equal(
            expected_counts,
            statistics[
                "available_measurements"
            ].to_numpy()
        ),
        "Independent feature availability mismatch."
    )

    require(
        np.allclose(
            expected_counts * 100.0 / len(values),
            statistics[
                "availability_percentage"
            ].to_numpy()
        ),
        "Independent availability percentage mismatch."
    )

    require(
        int(
            statistics[
                "available_measurements"
            ].sum()
        ) == int(available.sum()),
        "Aggregate availability mismatch."
    )

    require(
        int(
            statistics[
                "missing_measurements"
            ].sum()
        ) == int((~available).sum()),
        "Aggregate missingness mismatch."
    )

    require(
        len(class_report)
        == 10 * FEATURE_ANALYSIS_EXPECTED_FEATURES,
        "Unexpected class analysis size."
    )

    require(
        (
            class_report["available_measurements"]
            + class_report["missing_measurements"]
            == class_report["training_images"]
        ).all(),
        "Class availability accounting mismatch."
    )

    require(
        len(thresholds)
        == len(FEATURE_AVAILABILITY_THRESHOLDS),
        "Threshold analysis count mismatch."
    )

    verified_statistics = 0

    for index in range(values.shape[1]):

        valid = values[
            available[:, index],
            index
        ]

        if len(valid) == 0:
            continue

        row = statistics.iloc[index]

        expected_mean = (
            np.sum(valid, dtype=np.float64)
            / len(valid)
        )

        expected_variance = (
            np.sum(
                (valid - expected_mean) ** 2
            ) / len(valid)
        )

        require(
            np.isclose(
                row["mean"],
                expected_mean
            ),
            "Independent mean mismatch."
        )

        require(
            np.isclose(
                row["variance"],
                expected_variance
            ),
            "Independent variance mismatch."
        )

        verified_statistics += 2

    print("Independent statistical validation: PASSED")

    return {
        "independently_verified_feature_counts":
            values.shape[1],

        "independently_verified_mean_variance_values":
            verified_statistics,

        "independent_statistical_validation_passed":
            True
    }


# ============================================================
# 12. VISUALIZATIONS
# ============================================================

def create_figures(
    statistics,
    outliers,
    pearson,
    spearman,
    class_report,
    thresholds,
    values
):

    def save(fig, filename):

        fig.tight_layout()

        fig.savefig(
            FEATURE_ANALYSIS_FIGURES_DIR / filename,
            dpi=160,
            bbox_inches="tight"
        )

        plt.close(fig)

    # Figure 1: Availability distribution.

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.hist(
        statistics["availability_percentage"],
        bins=np.linspace(0, 100, 21),
        edgecolor="black"
    )

    ax.set_xlabel("Feature availability (%)")

    ax.set_ylabel("Number of features")

    ax.set_title(
        "Training Feature Availability Distribution"
    )

    save(fig, "feature_availability_distribution.png")

    # Figure 2: Availability categories.

    categories = [
        "very_high",
        "high",
        "moderate",
        "low",
        "very_low"
    ]

    counts = statistics[
        "availability_category"
    ].value_counts().reindex(
        categories,
        fill_value=0
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        counts.index,
        counts.values
    )

    ax.bar_label(bars)

    ax.set_ylabel("Number of features")

    ax.set_title("Feature Availability Categories")

    save(fig, "feature_availability_categories.png")

    # Figure 3: Threshold sensitivity.

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        thresholds[
            "minimum_feature_availability"
        ],
        thresholds[
            "candidate_features_retained"
        ],
        marker="o"
    )

    ax.set_xlabel(
        "Minimum required feature availability (%)"
    )

    ax.set_ylabel("Candidate features retained")

    ax.set_ylim(0, 135)

    ax.grid(alpha=0.3)

    ax.set_title(
        "Feature Availability Threshold Sensitivity"
    )

    save(fig, "feature_threshold_sensitivity.png")

    # Figure 4 and 5: Correlation heatmaps.

    for matrix, method in [
        (pearson, "pearson"),
        (spearman, "spearman")
    ]:

        fig, ax = plt.subplots(
            figsize=(13, 11)
        )

        sns.heatmap(
            matrix,
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            xticklabels=False,
            yticklabels=False,
            ax=ax
        )

        ax.set_xlabel("Feature index")

        ax.set_ylabel("Feature index")

        ax.set_title(
            f"{method.title()} Feature Correlation"
        )

        save(
            fig,
            f"{method}_correlation_heatmap.png"
        )

    # Figure 6: Class-family availability.

    grouped = class_report.groupby(
        ["asana_name", "feature_family"]
    )[
        [
            "available_measurements",
            "training_images"
        ]
    ].sum().reset_index()

    grouped["availability_percentage"] = (
        100.0
        * grouped["available_measurements"]
        / grouped["training_images"]
    )

    matrix = grouped.pivot(
        index="asana_name",
        columns="feature_family",
        values="availability_percentage"
    )

    fig, ax = plt.subplots(figsize=(13, 7))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".1f",
        cmap="viridis",
        vmin=0,
        vmax=100,
        ax=ax
    )

    ax.set_title(
        "Asana-wise Feature Family Availability (%)"
    )

    save(fig, "class_family_availability.png")

    # Figure 7: Largest class availability gaps.

    largest = statistics.nlargest(
        20,
        "class_availability_gap"
    ).sort_values(
        "class_availability_gap"
    )

    fig, ax = plt.subplots(figsize=(13, 10))

    ax.barh(
        largest["feature_name"],
        largest["class_availability_gap"]
    )

    ax.set_xlabel(
        "Maximum minus minimum class availability "
        "(percentage points)"
    )

    ax.set_title(
        "Features with Largest Class Availability Gaps"
    )

    save(fig, "class_availability_gaps.png")

    # Figure 8: IQR outlier percentages.

    highest = outliers.dropna(
        subset=["outlier_percentage"]
    ).nlargest(
        20,
        "outlier_percentage"
    ).sort_values(
        "outlier_percentage"
    )

    fig, ax = plt.subplots(figsize=(13, 10))

    ax.barh(
        highest["feature_name"],
        highest["outlier_percentage"]
    )

    ax.set_xlabel("Flagged available measurements (%)")

    ax.set_title(
        "Features with Highest IQR Outlier Rates"
    )

    save(fig, "feature_outlier_percentages.png")

    # Figure 9: Representative feature distributions.
    # Select the most available feature per family.

    representatives = (
        statistics.sort_values(
            "availability_percentage",
            ascending=False
        )
        .groupby("feature_family", sort=False)
        .head(1)
    )

    count = len(representatives)

    fig, axes = plt.subplots(
        count,
        1,
        figsize=(11, 3 * count),
        squeeze=False
    )

    for ax, (_, row) in zip(
        axes.ravel(),
        representatives.iterrows()
    ):

        index = int(row["feature_index"])

        valid = values[:, index]

        valid = valid[np.isfinite(valid)]

        ax.hist(
            valid,
            bins=35,
            edgecolor="black"
        )

        ax.set_title(row["feature_name"])

        ax.set_ylabel("Training images")

    save(fig, "representative_feature_distributions.png")

    print("Nine analysis figures generated.")


# ============================================================
# 13. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)

    print(
        "PHASE 8.10: TRAINING FEATURE "
        "AVAILABILITY ANALYSIS"
    )

    print("=" * 70)

    previous_summary, protected = (
        verify_prerequisites()
    )

    initial_hashes = {
        name: file_hash(path)
        for name, path in protected.items()
    }

    (
        frame,
        schema,
        metadata,
        values,
        available
    ) = load_training_features(previous_summary)

    statistics = analyze_feature_statistics(
        schema,
        values,
        available
    )

    outliers = analyze_outliers(
        statistics,
        values,
        available
    )

    pearson, spearman, support = (
        analyze_correlations(
            schema,
            values,
            available
        )
    )

    redundancy = analyze_redundancy(
        schema,
        statistics,
        pearson,
        spearman,
        support
    )

    (
        class_report,
        class_gaps,
        training_labels
    ) = analyze_class_availability(
        frame,
        schema,
        available
    )

    statistics = statistics.merge(
        class_gaps,
        on="feature_name",
        how="left",
        validate="one_to_one",
        sort=False
    )

    require(
        statistics["feature_name"].tolist()
        == schema["feature_name"].tolist(),
        "Feature statistics order changed."
    )

    thresholds = analyze_threshold_sensitivity(
        statistics,
        available
    )

    recommendations = generate_recommendations(
        statistics,
        redundancy,
        thresholds
    )

    validation = validate_analysis(
        statistics,
        class_report,
        thresholds,
        values,
        available
    )

    create_figures(
        statistics,
        outliers,
        pearson,
        spearman,
        class_report,
        thresholds,
        values
    )

    outputs = {
        "feature_statistics": (
            statistics,
            FEATURE_STATISTICS_PATH,
            False
        ),

        "outlier_report": (
            outliers,
            FEATURE_OUTLIER_REPORT_PATH,
            False
        ),

        "pearson_correlation": (
            pearson,
            FEATURE_PEARSON_CORRELATION_PATH,
            True
        ),

        "spearman_correlation": (
            spearman,
            FEATURE_SPEARMAN_CORRELATION_PATH,
            True
        ),

        "correlation_support": (
            support,
            FEATURE_CORRELATION_SUPPORT_PATH,
            True
        ),

        "redundancy_candidates": (
            redundancy,
            FEATURE_REDUNDANCY_REPORT_PATH,
            False
        ),

        "class_availability": (
            class_report,
            FEATURE_CLASS_AVAILABILITY_PATH,
            False
        ),

        "threshold_sensitivity": (
            thresholds,
            FEATURE_THRESHOLD_ANALYSIS_PATH,
            False
        )
    }

    output_hashes = {}

    for name, (table, path, index) in outputs.items():

        table.to_csv(
            path,
            index=index
        )

        output_hashes[name] = file_hash(path)

    write_json(
        FEATURE_RECOMMENDATION_PATH,
        recommendations
    )

    output_hashes["feature_recommendations"] = (
        file_hash(FEATURE_RECOMMENDATION_PATH)
    )

    final_hashes = {
        name: file_hash(path)
        for name, path in protected.items()
    }

    require(
        initial_hashes == final_hashes,
        "Protected input files changed."
    )

    category_counts = {
        name: int(count)
        for name, count in statistics[
            "availability_category"
        ].value_counts().items()
    }

    correlation_counts = {
        str(threshold): int(
            (
                redundancy[
                    "maximum_absolute_correlation"
                ] >= threshold
            ).sum()
        )
        for threshold
        in FEATURE_CORRELATION_THRESHOLDS
    }

    upper_triangle = np.triu(
        np.ones(
            pearson.shape,
            dtype=bool
        ),
        k=1
    )

    summary = {
        "phase": "8.10",

        "phase_name":
            "Training Feature Availability Analysis",

        "analysis_version":
            FEATURE_ANALYSIS_VERSION,

        "analysis_partition": "train",

        "training_images_analyzed":
            len(frame),

        "training_images_retained":
            len(frame),

        "asana_labeled_training_images":
            int(training_labels.notna().sum()),

        "unlabeled_training_images":
            int(training_labels.isna().sum()),

        "asana_classes_analyzed":
            int(training_labels.nunique()),

        "geometric_features_analyzed":
            len(schema),

        "availability_masks_analyzed":
            len(schema),

        "candidate_measurements":
            int(values.size),

        "available_measurements":
            int(available.sum()),

        "missing_measurements":
            int((~available).sum()),

        "overall_availability_percentage":
            float(100.0 * available.mean()),

        "mean_feature_availability_percentage":
            float(
                statistics[
                    "availability_percentage"
                ].mean()
            ),

        "minimum_feature_availability_percentage":
            float(
                statistics[
                    "availability_percentage"
                ].min()
            ),

        "maximum_feature_availability_percentage":
            float(
                statistics[
                    "availability_percentage"
                ].max()
            ),

        "availability_category_counts":
            category_counts,

        "all_missing_features":
            int(
                statistics[
                    "all_missing_feature"
                ].sum()
            ),

        "constant_features":
            int(
                statistics[
                    "constant_feature"
                ].sum()
            ),

        "near_constant_features":
            int(
                statistics[
                    "near_constant_feature"
                ].sum()
            ),

        "features_below_50_percent_availability":
            int(
                (
                    statistics[
                        "availability_percentage"
                    ] < 50.0
                ).sum()
            ),

        "features_with_large_class_availability_gap":
            int(
                statistics[
                    "large_class_availability_gap"
                ].sum()
            ),

        "class_gap_threshold_percentage_points":
            FEATURE_CLASS_AVAILABILITY_GAP_THRESHOLD,

        "features_evaluated_for_iqr_outliers":
            int(
                (
                    outliers["analysis_status"]
                    == "evaluated"
                ).sum()
            ),

        "total_flagged_outlier_measurements":
            int(
                outliers["total_outliers"].sum()
            ),

        "outlier_values_removed": 0,

        "pearson_correlation_matrix_shape":
            list(pearson.shape),

        "spearman_correlation_matrix_shape":
            list(spearman.shape),

        "possible_unique_feature_pairs":
            len(schema) * (len(schema) - 1) // 2,

        "valid_pearson_feature_pairs":
            int(
                (
                    np.isfinite(pearson.to_numpy())
                    & upper_triangle
                ).sum()
            ),

        "valid_spearman_feature_pairs":
            int(
                (
                    np.isfinite(spearman.to_numpy())
                    & upper_triangle
                ).sum()
            ),

        "minimum_correlation_support":
            FEATURE_MINIMUM_CORRELATION_SUPPORT,

        "redundancy_candidate_pairs":
            len(redundancy),

        "correlation_threshold_counts":
            correlation_counts,

        "feature_statistics_records":
            len(statistics),

        "class_availability_records":
            len(class_report),

        "availability_thresholds_evaluated":
            len(thresholds),

        "visualization_figures_generated": 9,

        "protected_files_verified":
            len(final_hashes),

        "protected_files_unchanged": True,

        "protected_file_sha256":
            final_hashes,

        "output_file_sha256":
            output_hashes,

        "validation_images_processed": 0,

        "test_images_processed": 0,

        "imputation_applied": False,

        "feature_scaling_applied": False,

        "feature_selection_applied": False,

        "features_removed": 0,

        "primary_records_removed": 0,

        "models_trained": 0,

        "recovered_landmarks_merged": False,

        "feature_definitions_frozen": False,

        "anatomical_accuracy_established": False,

        **validation,

        "feature_availability_analysis_completed": True,

        "ready_for_feature_configuration_freezing": True
    }

    write_json(
        FEATURE_ANALYSIS_SUMMARY_PATH,
        summary
    )

    print("\nAVAILABILITY THRESHOLD SENSITIVITY")

    print(
        thresholds.to_string(index=False)
    )

    print("\nLOWEST AVAILABILITY FEATURES")

    print(
        statistics.nsmallest(
            10,
            "availability_percentage"
        )[
            [
                "feature_name",
                "availability_percentage"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("FEATURE AVAILABILITY ANALYSIS SUMMARY")

    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print("\nPHASE 8.10 COMPLETED SUCCESSFULLY")

    print(
        "READY FOR PHASE 8.11: "
        "FEATURE CONFIGURATION FREEZING"
    )


if __name__ == "__main__":

    main()
