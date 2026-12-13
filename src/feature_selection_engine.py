
"""
Phase 9.7 - Feature Redundancy and Selection Engine

Provides:
    - Pearson correlation
    - Spearman correlation
    - Variance analysis
    - ANOVA selection
    - Mutual Information selection
    - Consensus selection
    - Correlation-based pruning
    - Geometry-mask pairing
    - Fold-specific fit and transform

Original feature matrices remain unchanged.
"""

import numpy as np
import pandas as pd

from feature_relevance_engine import (
    FeatureRelevanceEngine
)


class FeatureSelectionEngine:

    VALID_METHODS = {
        "anova",
        "mutual_information",
        "consensus"
    }

    VALID_MODES = {
        "geometry",
        "masks",
        "paired"
    }

    def __init__(
        self,
        predictor_names,
        feature_indices,
        mask_indices,
        min_pair_samples=100,
        near_constant_threshold=0.99,
        random_state=42
    ):

        self.predictor_names = list(
            predictor_names
        )

        self.feature_indices = list(
            feature_indices
        )

        self.mask_indices = list(
            mask_indices
        )

        self.min_pair_samples = min_pair_samples

        self.near_constant_threshold = (
            near_constant_threshold
        )

        self.random_state = random_state

        if len(self.predictor_names) != 250:
            raise ValueError(
                "Expected 250 predictors."
            )

        if len(set(self.predictor_names)) != 250:
            raise ValueError(
                "Duplicate predictor names."
            )

        if (
            len(self.feature_indices) != 125
            or len(self.mask_indices) != 125
            or sorted(
                self.feature_indices
                + self.mask_indices
            ) != list(range(250))
        ):
            raise ValueError(
                "Invalid predictor indices."
            )

        self.feature_to_mask = dict(
            zip(
                self.feature_indices,
                self.mask_indices
            )
        )

        self.relevance_engine = (
            FeatureRelevanceEngine(
                min_samples_per_class=10,
                min_total_samples=30,
                random_state=random_state
            )
        )

        self.fitted_ = False

    # ========================================================
    # 1. VALIDATE MATRIX
    # ========================================================

    def validate_matrix(self, X):

        X = np.asarray(
            X,
            dtype=np.float64
        )

        if X.ndim != 2 or X.shape[1] != 250:
            raise ValueError(
                "Expected matrix with 250 columns."
            )

        geometry = X[:, self.feature_indices]

        masks = X[:, self.mask_indices]

        if np.isinf(geometry).any():
            raise ValueError(
                "Infinite geometric measurements."
            )

        if not np.isin(masks, [0, 1]).all():
            raise ValueError(
                "Availability masks must be binary."
            )

        if not np.array_equal(
            np.isfinite(geometry),
            masks.astype(bool)
        ):
            raise ValueError(
                "Geometry-mask consistency failure."
            )

        return X

    # ========================================================
    # 2. VARIANCE AND CONSTANT FEATURE ANALYSIS
    # ========================================================

    def analyze_variance(self, X):

        X = self.validate_matrix(X)

        mask_set = set(self.mask_indices)

        rows = []

        for index, name in enumerate(
            self.predictor_names
        ):

            values = X[:, index]

            observed = values[
                np.isfinite(values)
            ]

            count = len(observed)

            if count:

                unique, counts = np.unique(
                    observed,
                    return_counts=True
                )

                variance = float(
                    np.var(observed)
                )

                dominant_fraction = float(
                    counts.max() / count
                )

                constant = len(unique) == 1

                near_constant = (
                    not constant
                    and dominant_fraction
                    >= self.near_constant_threshold
                )

            else:

                variance = np.nan

                dominant_fraction = np.nan

                constant = False

                near_constant = False

            rows.append({

                "predictor_index": index,

                "predictor_name": name,

                "predictor_type":
                    "availability_mask"
                    if index in mask_set
                    else "geometric_feature",

                "observed_records": count,

                "missing_records":
                    len(values) - count,

                "variance": variance,

                "dominant_value_fraction":
                    dominant_fraction,

                "constant_feature": constant,

                "near_constant_feature":
                    near_constant,

                "all_missing": count == 0
            })

        return pd.DataFrame(rows)

    # ========================================================
    # 3. PAIRWISE CORRELATION ANALYSIS
    # ========================================================

    def analyze_correlations(self, X):

        X = self.validate_matrix(X)

        geometry = X[:, self.feature_indices]

        frame = pd.DataFrame(
            geometry,
            columns=self.feature_indices
        )

        observed = np.isfinite(
            geometry
        ).astype(np.int64)

        pair_counts = (
            observed.T @ observed
        )

        pearson = frame.corr(

            method="pearson",

            min_periods=self.min_pair_samples
        )

        spearman = frame.corr(

            method="spearman",

            min_periods=self.min_pair_samples
        )

        rows = []

        for i in range(125):

            for j in range(i + 1, 125):

                index_a = self.feature_indices[i]

                index_b = self.feature_indices[j]

                p = pearson.iloc[i, j]

                s = spearman.iloc[i, j]

                valid = [

                    abs(float(value))

                    for value in [p, s]

                    if np.isfinite(value)
                ]

                maximum = (
                    max(valid)
                    if valid
                    else np.nan
                )

                rows.append({

                    "feature_index_a": index_a,

                    "feature_index_b": index_b,

                    "feature_a":
                        self.predictor_names[index_a],

                    "feature_b":
                        self.predictor_names[index_b],

                    "joint_observations":
                        int(pair_counts[i, j]),

                    "pearson_correlation": p,

                    "spearman_correlation": s,

                    "max_absolute_correlation":
                        maximum,

                    "sufficient_support":
                        pair_counts[i, j]
                        >= self.min_pair_samples
                })

        return pd.DataFrame(rows)

    # ========================================================
    # 4. FIT RESEARCH SELECTOR
    # ========================================================

    def fit(self, X, y):

        X = self.validate_matrix(X)

        y = np.asarray(y)

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError(
                "Invalid target alignment."
            )

        if pd.isna(y).any():
            raise ValueError(
                "Missing target labels."
            )

        if len(np.unique(y)) < 2:
            raise ValueError(
                "At least two classes required."
            )

        self.variance_report_ = (
            self.analyze_variance(X)
        )

        self.correlation_report_ = (
            self.analyze_correlations(X)
        )

        self.relevance_report_ = (
            self.relevance_engine.score_matrix(

                X,

                y,

                self.predictor_names,

                self.feature_indices,

                self.mask_indices
            )
        )

        self.ranking_report_ = (

            self.relevance_report_.merge(

                self.variance_report_[[

                    "predictor_index",

                    "constant_feature",

                    "near_constant_feature",

                    "all_missing"

                ]],

                on="predictor_index",

                suffixes=("", "_variance"),

                validate="one_to_one"
            )
        )

        self.ranking_report_[
            "selection_eligible"
        ] = (

            self.ranking_report_["eligible"]

            & ~self.ranking_report_[
                "constant_feature_variance"
            ]

            & ~self.ranking_report_[
                "all_missing"
            ]
        )

        self.correlation_lookup_ = {}

        for row in (
            self.correlation_report_
            .itertuples(index=False)
        ):

            if (
                row.sufficient_support
                and np.isfinite(
                    row.max_absolute_correlation
                )
            ):

                key = tuple(sorted([

                    row.feature_index_a,

                    row.feature_index_b
                ]))

                self.correlation_lookup_[key] = (
                    row.max_absolute_correlation
                )

        self.fit_records_ = len(X)

        self.fitted_ = True

        return self

    # ========================================================
    # 5. CREATE CANDIDATE FEATURE SUBSET
    # ========================================================

    def select(
        self,
        k,
        method="consensus",
        mode="paired",
        correlation_threshold=None
    ):

        if not self.fitted_:
            raise RuntimeError(
                "Fit the selector first."
            )

        if method not in self.VALID_METHODS:
            raise ValueError(
                "Invalid selection method."
            )

        if mode not in self.VALID_MODES:
            raise ValueError(
                "Invalid predictor mode."
            )

        if not isinstance(k, int) or not 1 <= k <= 125:
            raise ValueError(
                "K must be between 1 and 125."
            )

        if correlation_threshold is not None:

            if not 0 < correlation_threshold <= 1:
                raise ValueError(
                    "Invalid correlation threshold."
                )

            if mode == "masks":
                raise ValueError(
                    "Geometry correlation pruning "
                    "is not applicable to masks-only."
                )

        predictor_type = (

            "availability_mask"

            if mode == "masks"

            else "geometric_feature"
        )

        report = self.ranking_report_

        candidates = report[

            report["selection_eligible"]

            & report["predictor_type"].eq(
                predictor_type
            )
        ].copy()

        score_column = {

            "anova": "anova_rank",

            "mutual_information": "mi_rank",

            "consensus": "consensus_rank"

        }[method]

        candidates = (

            candidates.dropna(
                subset=[score_column]
            )

            .sort_values([

                score_column,

                "predictor_index"
            ])
        )

        selected = []

        pruned = []

        for row in candidates.itertuples(
            index=False
        ):

            if len(selected) >= k:
                break

            index = int(row.predictor_index)

            redundant = False

            if correlation_threshold is not None:

                for existing in selected:

                    key = tuple(
                        sorted([index, existing])
                    )

                    correlation = (
                        self.correlation_lookup_
                        .get(key, np.nan)
                    )

                    if (
                        np.isfinite(correlation)
                        and correlation
                        >= correlation_threshold
                    ):

                        redundant = True

                        break

            if redundant:

                pruned.append(index)

            else:

                selected.append(index)

        base_indices = list(selected)

        if mode == "paired":

            selected += [

                self.feature_to_mask[index]

                for index in base_indices
            ]

        # Restore original frozen predictor order.
        selected = sorted(set(selected))

        return {

            "method": method,

            "mode": mode,

            "requested_k": k,

            "correlation_threshold":
                correlation_threshold,

            "eligible_candidates":
                len(candidates),

            "selected_base_count":
                len(base_indices),

            "selected_predictor_count":
                len(selected),

            "selected_indices": selected,

            "selected_names": [

                self.predictor_names[index]

                for index in selected
            ],

            "pruned_candidate_count":
                len(pruned),

            "requested_k_reached":
                len(base_indices) == k,

            "empty_subset":
                len(selected) == 0
        }

    # ========================================================
    # 6. UNFILTERED BASELINES
    # ========================================================

    def baseline(self, mode):

        if mode == "geometry":

            indices = self.feature_indices

        elif mode == "masks":

            indices = self.mask_indices

        elif mode == "paired":

            indices = list(range(250))

        else:

            raise ValueError(
                "Invalid baseline mode."
            )

        indices = sorted(indices)

        return {

            "method": "baseline",

            "mode": mode,

            "requested_k": 125,

            "correlation_threshold": None,

            "eligible_candidates": 125,

            "selected_base_count": 125,

            "selected_predictor_count":
                len(indices),

            "selected_indices": indices,

            "selected_names": [

                self.predictor_names[index]

                for index in indices
            ],

            "pruned_candidate_count": 0,

            "requested_k_reached": True,

            "empty_subset": False
        }

    # ========================================================
    # 7. APPLY FROZEN SUBSET
    # ========================================================

    def transform(self, X, selected_indices):

        X = self.validate_matrix(X)

        indices = list(selected_indices)

        if not indices:
            raise ValueError(
                "Cannot transform an empty subset."
            )

        if indices != sorted(set(indices)):
            raise ValueError(
                "Predictor order must be unique "
                "and follow the frozen schema."
            )

        if any(
            index < 0 or index >= 250
            for index in indices
        ):
            raise ValueError(
                "Invalid selected predictor index."
            )

        return X[:, indices].copy()

    # ========================================================
    # 8. FEATURE SUBSET STABILITY
    # ========================================================

    @staticmethod
    def jaccard_similarity(indices_a, indices_b):

        a = set(indices_a)

        b = set(indices_b)

        union = a | b

        if not union:
            return np.nan

        return len(a & b) / len(union)
