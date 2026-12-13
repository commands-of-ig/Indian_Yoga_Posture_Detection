
"""
Phase 9.4 - Reusable Missing Value Transformer

Indian Yoga Posture Detection

Supports:
    native
    median
    mean

Predictor modes:
    geometry
    masks
    combined

Compatible with scikit-learn pipelines.
"""

import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class MissingValueTransformer(
    BaseEstimator,
    TransformerMixin
):

    def __init__(
        self,
        feature_indices,
        mask_indices,
        strategy="native",
        predictor_mode="combined",
        empty_feature_fill=0.0
    ):

        self.feature_indices = feature_indices
        self.mask_indices = mask_indices
        self.strategy = strategy
        self.predictor_mode = predictor_mode
        self.empty_feature_fill = empty_feature_fill

    # ========================================================
    # 1. CONFIGURATION VALIDATION
    # ========================================================

    def _validate_configuration(self):

        if self.strategy not in {
            "native",
            "median",
            "mean"
        }:

            raise ValueError(
                f"Unsupported strategy: {self.strategy}"
            )

        if self.predictor_mode not in {
            "geometry",
            "masks",
            "combined"
        }:

            raise ValueError(
                f"Unsupported predictor mode: "
                f"{self.predictor_mode}"
            )

        if not np.isfinite(
            self.empty_feature_fill
        ):

            raise ValueError(
                "Empty feature fallback must be finite."
            )

        feature_indices = np.asarray(
            self.feature_indices,
            dtype=int
        )

        mask_indices = np.asarray(
            self.mask_indices,
            dtype=int
        )

        if (
            feature_indices.ndim != 1
            or mask_indices.ndim != 1
        ):

            raise ValueError(
                "Predictor indices must be one-dimensional."
            )

        if len(feature_indices) != 125:

            raise ValueError(
                "Expected 125 geometric feature indices."
            )

        if len(mask_indices) != 125:

            raise ValueError(
                "Expected 125 availability mask indices."
            )

        all_indices = np.concatenate([
            feature_indices,
            mask_indices
        ])

        if not np.array_equal(
            np.sort(all_indices),
            np.arange(250)
        ):

            raise ValueError(
                "Predictor indices must cover "
                "all 250 columns exactly once."
            )

        return feature_indices, mask_indices

    # ========================================================
    # 2. INPUT VALIDATION
    # ========================================================

    def _validate_input(self, X):

        X = np.asarray(
            X,
            dtype=np.float64
        )

        if X.ndim != 2:

            raise ValueError(
                "X must be a two-dimensional matrix."
            )

        if X.shape[1] != 250:

            raise ValueError(
                f"Expected 250 predictors, "
                f"received {X.shape[1]}."
            )

        if len(X) == 0:

            raise ValueError(
                "Input contains no records."
            )

        feature_indices, mask_indices = (
            self._validate_configuration()
        )

        values = X[:, feature_indices]

        masks = X[:, mask_indices]

        if np.isinf(values).any():

            raise ValueError(
                "Infinite geometric measurements detected."
            )

        if not np.isin(
            masks,
            [0, 1]
        ).all():

            raise ValueError(
                "Availability masks must be binary."
            )

        if not np.array_equal(
            np.isfinite(values),
            masks.astype(bool)
        ):

            raise ValueError(
                "Geometric feature-mask mismatch."
            )

        return X, values, masks

    # ========================================================
    # 3. FIT TRAINING STATISTICS
    # ========================================================

    def fit(self, X, y=None):

        X, values, masks = (
            self._validate_input(X)
        )

        self.n_features_in_ = X.shape[1]

        self.training_records_ = len(X)

        self.observed_counts_ = (
            masks.sum(axis=0).astype(int)
        )

        self.empty_feature_indices_ = (
            np.flatnonzero(
                self.observed_counts_ == 0
            )
        )

        self.statistics_ = np.full(
            125,
            np.nan,
            dtype=np.float64
        )

        self.uses_imputation_ = (
            self.strategy in {"median", "mean"}
            and self.predictor_mode != "masks"
        )

        if self.uses_imputation_:

            for index in range(125):

                observed = values[
                    masks[:, index] == 1,
                    index
                ]

                if len(observed) == 0:

                    self.statistics_[index] = (
                        self.empty_feature_fill
                    )

                elif self.strategy == "median":

                    self.statistics_[index] = (
                        np.median(observed)
                    )

                elif self.strategy == "mean":

                    self.statistics_[index] = (
                        np.mean(observed)
                    )

            if not np.isfinite(
                self.statistics_
            ).all():

                raise ValueError(
                    "Nonfinite imputation statistics."
                )

        self.output_feature_count_ = (
            250
            if self.predictor_mode == "combined"
            else 125
        )

        self.is_fitted_ = True

        return self

    # ========================================================
    # 4. TRANSFORM USING FITTED STATISTICS
    # ========================================================

    def transform(self, X):

        check_is_fitted(
            self,
            "is_fitted_"
        )

        X, values, masks = (
            self._validate_input(X)
        )

        if self.predictor_mode == "masks":

            return masks.copy()

        values = values.copy()

        if self.uses_imputation_:

            missing_rows, missing_columns = (
                np.where(np.isnan(values))
            )

            values[
                missing_rows,
                missing_columns
            ] = self.statistics_[
                missing_columns
            ]

            if not np.isfinite(values).all():

                raise RuntimeError(
                    "Imputation left nonfinite values."
                )

        if self.predictor_mode == "geometry":

            return values

        # Combined output retains the frozen input order.

        transformed = X.copy()

        transformed[
            :,
            np.asarray(
                self.feature_indices,
                dtype=int
            )
        ] = values

        return transformed

    # ========================================================
    # 5. FEATURE AVAILABILITY
    # ========================================================

    def available_feature_counts(self, X):

        _, _, masks = self._validate_input(X)

        return masks.sum(
            axis=1
        ).astype(int)

    def eligibility_mask(
        self,
        X,
        minimum_available_features=1
    ):

        if not isinstance(
            minimum_available_features,
            (int, np.integer)
        ):

            raise ValueError(
                "Availability threshold must be an integer."
            )

        if not (
            0 <= minimum_available_features <= 125
        ):

            raise ValueError(
                "Availability threshold must be "
                "between 0 and 125."
            )

        counts = self.available_feature_counts(X)

        return (
            counts >= minimum_available_features
        )

    # ========================================================
    # 6. OUTPUT FEATURE NAMES
    # ========================================================

    def get_feature_names_out(
        self,
        input_features=None
    ):

        check_is_fitted(
            self,
            "is_fitted_"
        )

        if input_features is None:

            input_features = np.asarray([
                f"x{i}"
                for i in range(250)
            ], dtype=object)

        else:

            input_features = np.asarray(
                input_features,
                dtype=object
            )

        if len(input_features) != 250:

            raise ValueError(
                "Expected 250 input feature names."
            )

        if self.predictor_mode == "geometry":

            return input_features[
                np.asarray(
                    self.feature_indices,
                    dtype=int
                )
            ]

        if self.predictor_mode == "masks":

            return input_features[
                np.asarray(
                    self.mask_indices,
                    dtype=int
                )
            ]

        return input_features.copy()
