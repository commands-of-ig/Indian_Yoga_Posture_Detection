
"""
Phase 9.6 - Feature Importance and Relevance Engine

Methods:
    1. ANOVA F-score
    2. Mutual Information
    3. Fold-wise feature ranking

Geometric features and availability masks
are analyzed independently.
"""

import warnings

import numpy as np
import pandas as pd

from sklearn.feature_selection import (
    f_classif,
    mutual_info_classif
)


class FeatureRelevanceEngine:

    def __init__(
        self,
        min_samples_per_class=10,
        min_total_samples=30,
        random_state=42
    ):

        self.min_samples_per_class = (
            min_samples_per_class
        )

        self.min_total_samples = (
            min_total_samples
        )

        self.random_state = random_state

    # ========================================================
    # 1. VALIDATE INPUT
    # ========================================================

    def validate_input(self, values, targets):

        values = np.asarray(
            values,
            dtype=np.float64
        )

        targets = np.asarray(targets)

        if values.ndim != 1:

            raise ValueError(
                "Expected one-dimensional feature values."
            )

        if targets.ndim != 1:

            raise ValueError(
                "Expected one-dimensional target labels."
            )

        if len(values) != len(targets):

            raise ValueError(
                "Feature and target lengths differ."
            )

        if np.isinf(values).any():

            raise ValueError(
                "Infinite feature values detected."
            )

        if pd.isna(targets).any():

            raise ValueError(
                "Missing target labels detected."
            )

        return values, targets

    # ========================================================
    # 2. CALCULATE FEATURE RELEVANCE
    # ========================================================

    def calculate_relevance(
        self,
        values,
        targets,
        discrete=False
    ):

        values, targets = self.validate_input(
            values,
            targets
        )

        if discrete and not np.isin(
            values,
            [0, 1]
        ).all():

            raise ValueError(
                "Availability masks must be binary."
            )

        observed = np.isfinite(values)

        observed_values = values[observed]

        observed_targets = targets[observed]

        expected_classes = np.unique(targets)

        classes, counts = np.unique(
            observed_targets,
            return_counts=True
        )

        result = {

            "total_records": len(values),

            "observed_records":
                int(observed.sum()),

            "missing_records":
                int((~observed).sum()),

            "availability_percentage":
                float(observed.mean() * 100)
                if len(values) else 0.0,

            "expected_classes":
                len(expected_classes),

            "observed_classes":
                len(classes),

            "minimum_class_records":
                int(counts.min())
                if len(counts) else 0,

            "anova_f_score": np.nan,

            "anova_p_value": np.nan,

            "mutual_information": np.nan,

            "constant_feature": False,

            "eligible": False,

            "reason": "not_evaluated"
        }

        if len(expected_classes) < 2:

            result["reason"] = (
                "insufficient_target_classes"
            )

            return result

        if len(observed_values) < (
            self.min_total_samples
        ):

            result["reason"] = (
                "insufficient_total_samples"
            )

            return result

        if len(classes) != len(expected_classes):

            result["reason"] = (
                "missing_target_class"
            )

            return result

        if counts.min() < (
            self.min_samples_per_class
        ):

            result["reason"] = (
                "insufficient_class_samples"
            )

            return result

        if np.ptp(observed_values) == 0:

            result.update({

                "anova_f_score": 0.0,

                "anova_p_value": 1.0,

                "mutual_information": 0.0,

                "constant_feature": True,

                "eligible": True,

                "reason": "constant_feature"
            })

            return result

        X = observed_values.reshape(-1, 1)

        # ====================================================
        # ANOVA F-SCORE
        # ====================================================

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore",
                RuntimeWarning
            )

            f_scores, p_values = f_classif(
                X,
                observed_targets
            )

        f_score = float(f_scores[0])

        p_value = float(p_values[0])

        # Positive infinity may represent perfect
        # separation with zero within-class variance.
        # Preserve this distinction in the CSV report.

        if np.isnan(f_score):

            result["reason"] = (
                "undefined_anova_score"
            )

            return result

        # ====================================================
        # MUTUAL INFORMATION
        # ====================================================

        mi = mutual_info_classif(

            X,

            observed_targets,

            discrete_features=discrete,

            n_neighbors=3,

            random_state=self.random_state
        )

        mi_score = float(mi[0])

        if not np.isfinite(mi_score):

            result["reason"] = (
                "invalid_mutual_information"
            )

            return result

        result.update({

            "anova_f_score": f_score,

            "anova_p_value": p_value,

            "mutual_information": mi_score,

            "eligible": True,

            "reason": "success"
        })

        return result

    # ========================================================
    # 3. SCORE COMPLETE PREDICTOR MATRIX
    # ========================================================

    def score_matrix(
        self,
        X,
        targets,
        predictor_names,
        feature_indices,
        mask_indices
    ):

        X = np.asarray(
            X,
            dtype=np.float64
        )

        targets = np.asarray(targets)

        if X.ndim != 2 or X.shape[1] != 250:

            raise ValueError(
                "Expected 250 candidate predictors."
            )

        if len(X) != len(targets):

            raise ValueError(
                "Predictor-target alignment mismatch."
            )

        if len(predictor_names) != 250:

            raise ValueError(
                "Incorrect predictor name count."
            )

        feature_indices = list(feature_indices)

        mask_indices = list(mask_indices)

        if (
            len(feature_indices) != 125
            or len(mask_indices) != 125
            or sorted(feature_indices + mask_indices)
            != list(range(250))
        ):

            raise ValueError(
                "Invalid frozen predictor indices."
            )

        geometry = X[:, feature_indices]

        masks = X[:, mask_indices]

        if np.isinf(geometry).any():

            raise ValueError(
                "Infinite geometric measurements."
            )

        if not np.isin(masks, [0, 1]).all():

            raise ValueError(
                "Nonbinary availability masks."
            )

        if not np.array_equal(
            np.isfinite(geometry),
            masks.astype(bool)
        ):

            raise ValueError(
                "Geometry-mask consistency failure."
            )

        mask_set = set(mask_indices)

        rows = []

        for index, name in enumerate(
            predictor_names
        ):

            discrete = index in mask_set

            result = self.calculate_relevance(

                X[:, index],

                targets,

                discrete=discrete
            )

            result.update({

                "predictor_index": index,

                "predictor_name": name,

                "predictor_type":
                    "availability_mask"
                    if discrete
                    else "geometric_feature"
            })

            rows.append(result)

        report = pd.DataFrame(rows)

        # Rank geometric features and masks separately.
        # Missing or unsupported scores remain unranked.

        for score, rank in [

            ("anova_f_score", "anova_rank"),

            ("mutual_information", "mi_rank")
        ]:

            report[rank] = (
                report.groupby(
                    "predictor_type"
                )[score]
                .rank(
                    ascending=False,
                    method="average"
                )
            )

        report["consensus_rank"] = (

            report["anova_rank"]

            + report["mi_rank"]

        ) / 2

        # Normalize ranks to account for different
        # eligible feature counts across folds.
        # 0 = highest relevance, 1 = lowest.

        eligible_counts = (
            report.groupby(
                "predictor_type"
            )["eligible"]
            .transform("sum")
        )

        report["normalized_rank"] = (

            report["consensus_rank"] - 1

        ) / np.maximum(
            eligible_counts - 1,
            1
        )

        return report

    # ========================================================
    # 4. CLASS-CONDITIONAL STATISTICS
    # ========================================================

    def class_statistics(
        self,
        X,
        targets,
        predictor_names,
        feature_indices
    ):

        X = np.asarray(
            X,
            dtype=np.float64
        )

        targets = np.asarray(targets)

        rows = []

        for label in np.unique(targets):

            class_mask = targets == label

            for index in feature_indices:

                values = X[
                    class_mask,
                    index
                ]

                observed = values[
                    np.isfinite(values)
                ]

                count = len(observed)

                rows.append({

                    "target_class": str(label),

                    "predictor_index": index,

                    "predictor_name":
                        predictor_names[index],

                    "class_records":
                        len(values),

                    "observed_records":
                        count,

                    "missing_records":
                        len(values) - count,

                    "availability_percentage":
                        100 * count / len(values),

                    "mean":
                        float(observed.mean())
                        if count else np.nan,

                    "median":
                        float(np.median(observed))
                        if count else np.nan,

                    "standard_deviation":
                        float(observed.std())
                        if count else np.nan,

                    "minimum":
                        float(observed.min())
                        if count else np.nan,

                    "maximum":
                        float(observed.max())
                        if count else np.nan
                })

        return pd.DataFrame(rows)

    # ========================================================
    # 5. AGGREGATE FOLD RANKINGS
    # ========================================================

    @staticmethod
    def aggregate_rankings(fold_scores):

        keys = [

            "task",

            "analysis_scope",

            "predictor_index",

            "predictor_name",

            "predictor_type",

            "feature_family"
        ]

        ranking = (
            fold_scores.groupby(
                keys,
                as_index=False
            )
            .agg(

                evaluated_folds=(
                    "fold",
                    "nunique"
                ),

                eligible_folds=(
                    "eligible",
                    "sum"
                ),

                mean_anova_rank=(
                    "anova_rank",
                    "mean"
                ),

                mean_mi_rank=(
                    "mi_rank",
                    "mean"
                ),

                mean_normalized_rank=(
                    "normalized_rank",
                    "mean"
                ),

                rank_standard_deviation=(
                    "normalized_rank",
                    "std"
                ),

                mean_mutual_information=(
                    "mutual_information",
                    "mean"
                ),

                mean_availability_percentage=(
                    "availability_percentage",
                    "mean"
                )
            )
        )

        ranking["stable_eligibility"] = (

            ranking["eligible_folds"]

            == ranking["evaluated_folds"]

        )

        ranking["ranking_eligible"] = (

            ranking["stable_eligibility"]

            & ranking["evaluated_folds"].eq(3)

        )

        ranking["final_rank"] = np.nan

        eligible = ranking[
            ranking["ranking_eligible"]
        ]

        ranking.loc[
            eligible.index,
            "final_rank"
        ] = (
            eligible.groupby([

                "task",

                "analysis_scope",

                "predictor_type"

            ])["mean_normalized_rank"]
            .rank(
                ascending=True,
                method="average"
            )
        )

        return ranking.sort_values([

            "task",

            "analysis_scope",

            "predictor_type",

            "final_rank",

            "predictor_index"

        ]).reset_index(drop=True)
