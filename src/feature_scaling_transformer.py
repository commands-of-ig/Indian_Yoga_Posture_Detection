
"""
Phase 9.5 - Feature Scaling Transformer

Indian Yoga Posture Detection

Supported scaling strategies:
    none
    standard
    minmax
    robust

Supported predictor modes:
    geometry
    masks
    combined

Preserves binary availability masks.
Compatible with scikit-learn pipelines.
"""

import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)

from sklearn.utils.validation import check_is_fitted


class FeatureScalingTransformer(
    BaseEstimator,
    TransformerMixin
):

    def __init__(
        self,
        feature_indices,
        mask_indices,
        strategy="none",
        predictor_mode="combined"
    ):

        self.feature_indices = feature_indices
        self.mask_indices = mask_indices
        self.strategy = strategy
        self.predictor_mode = predictor_mode

    # ========================================================
    # 1. CONFIGURATION VALIDATION
    # ========================================================

    def _validate_configuration(self):

        if self.strategy not in {
            "none",
            "standard",
            "minmax",
            "robust"
        }:

            raise ValueError(
                f"Unsupported scaling strategy: "
                f"{self.strategy}"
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

        features = np.asarray(
            self.feature_indices,
            dtype=int
        )

        masks = np.asarray(
            self.mask_indices,
            dtype=int
        )

        if (
            features.shape != (125,)
            or masks.shape != (125,)
        ):

            raise ValueError(
                "Expected 125 feature indices "
                "and 125 mask indices."
            )

        combined = np.concatenate([
            features,
            masks
        ])

        if not np.array_equal(
            np.sort(combined),
            np.arange(250)
        ):

            raise ValueError(
                "Invalid frozen predictor indices."
            )

        return features, masks

    # ========================================================
    # 2. INPUT VALIDATION
    # ========================================================

    def _validate_input(self, X):

        features, masks = (
            self._validate_configuration()
        )

        X = np.asarray(
            X,
            dtype=np.float64
        )

        if X.ndim != 2:

            raise ValueError(
                "Expected a two-dimensional matrix."
            )

        expected_columns = (
            250
            if self.predictor_mode == "combined"
            else 125
        )

        if X.shape[1] != expected_columns:

            raise ValueError(
                f"Expected {expected_columns} columns, "
                f"received {X.shape[1]}."
            )

        if len(X) == 0:

            raise ValueError(
                "Input contains no records."
            )

        if np.isinf(X).any():

            raise ValueError(
                "Infinite input values detected."
            )

        if self.predictor_mode == "combined":

            mask_values = X[:, masks]

            if not np.isin(
                mask_values,
                [0, 1]
            ).all():

                raise ValueError(
                    "Availability masks must be binary."
                )

            # Observed values cannot be missing.
            # Unavailable values may already be imputed.

            if np.any(
                (mask_values == 1)
                & np.isnan(X[:, features])
            ):

                raise ValueError(
                    "Observed geometric values contain NaNs."
                )

        elif self.predictor_mode == "masks":

            if not np.isin(X, [0, 1]).all():

                raise ValueError(
                    "Mask-only input must be binary."
                )

        return X

    # ========================================================
    # 3. EXTRACT GEOMETRIC VALUES
    # ========================================================

    def _extract_geometry(self, X):

        if self.predictor_mode == "combined":

            return X[
                :,
                np.asarray(
                    self.feature_indices,
                    dtype=int
                )
            ]

        if self.predictor_mode == "geometry":

            return X

        return None

    # ========================================================
    # 4. FIT SCALING PARAMETERS
    # ========================================================

    def fit(self, X, y=None):

        X = self._validate_input(X)

        self.n_features_in_ = X.shape[1]

        self.training_records_ = len(X)

        self.scaler_ = None

        self.center_ = np.zeros(
            125,
            dtype=np.float64
        )

        self.scale_ = np.ones(
            125,
            dtype=np.float64
        )

        self.observed_counts_ = np.zeros(
            125,
            dtype=int
        )

        self.empty_feature_indices_ = (
            np.array([], dtype=int)
        )

        self.constant_feature_indices_ = (
            np.array([], dtype=int)
        )

        self.active_feature_indices_ = (
            np.array([], dtype=int)
        )

        self.scaling_applied_ = (
            self.strategy != "none"
            and self.predictor_mode != "masks"
        )

        geometry = self._extract_geometry(X)

        if geometry is not None:

            self.observed_counts_ = (
                np.isfinite(geometry)
                .sum(axis=0)
                .astype(int)
            )

            self.empty_feature_indices_ = (
                np.flatnonzero(
                    self.observed_counts_ == 0
                )
            )

            self.active_feature_indices_ = (
                np.flatnonzero(
                    self.observed_counts_ > 0
                )
            )

            constant_indices = []

            for index in self.active_feature_indices_:

                values = geometry[:, index]

                observed = values[
                    np.isfinite(values)
                ]

                if np.max(observed) == np.min(observed):

                    constant_indices.append(index)

            self.constant_feature_indices_ = (
                np.asarray(
                    constant_indices,
                    dtype=int
                )
            )

        if (
            self.scaling_applied_
            and len(self.active_feature_indices_) > 0
        ):

            active = self.active_feature_indices_

            if self.strategy == "standard":

                self.scaler_ = StandardScaler()

            elif self.strategy == "minmax":

                self.scaler_ = MinMaxScaler(
                    feature_range=(0, 1),
                    clip=False
                )

            elif self.strategy == "robust":

                self.scaler_ = RobustScaler(
                    quantile_range=(25.0, 75.0)
                )

            self.scaler_.fit(
                geometry[:, active]
            )

            if self.strategy == "standard":

                self.center_[active] = (
                    self.scaler_.mean_
                )

                self.scale_[active] = (
                    self.scaler_.scale_
                )

            elif self.strategy == "minmax":

                self.center_[active] = (
                    self.scaler_.data_min_
                )

                self.scale_[active] = (
                    1.0 / self.scaler_.scale_
                )

            elif self.strategy == "robust":

                self.center_[active] = (
                    self.scaler_.center_
                )

                self.scale_[active] = (
                    self.scaler_.scale_
                )

        if not np.isfinite(self.center_).all():

            raise RuntimeError(
                "Nonfinite scaling centers."
            )

        if not np.isfinite(self.scale_).all():

            raise RuntimeError(
                "Nonfinite scaling denominators."
            )

        if not (self.scale_ > 0).all():

            raise RuntimeError(
                "Invalid scaling denominators."
            )

        self.is_fitted_ = True

        return self

    # ========================================================
    # 5. TRANSFORM USING FITTED PARAMETERS
    # ========================================================

    def transform(self, X):

        check_is_fitted(
            self,
            "is_fitted_"
        )

        X = self._validate_input(X)

        transformed = X.copy()

        if not self.scaling_applied_:

            return transformed

        geometry = self._extract_geometry(
            transformed
        ).copy()

        active = self.active_feature_indices_

        if (
            self.scaler_ is not None
            and len(active) > 0
        ):

            geometry[:, active] = (
                self.scaler_.transform(
                    geometry[:, active]
                )
            )

        # Entirely missing fitting columns are left
        # unchanged because no scaling statistics
        # could be estimated.

        if self.predictor_mode == "combined":

            transformed[
                :,
                np.asarray(
                    self.feature_indices,
                    dtype=int
                )
            ] = geometry

        else:

            transformed = geometry

        if np.isinf(transformed).any():

            raise RuntimeError(
                "Scaling produced infinite values."
            )

        if not np.array_equal(
            np.isnan(X),
            np.isnan(transformed)
        ):

            raise RuntimeError(
                "Scaling modified the missingness pattern."
            )

        return transformed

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

            return np.asarray([
                f"x{index}"
                for index in range(
                    self.n_features_in_
                )
            ], dtype=object)

        names = np.asarray(
            input_features,
            dtype=object
        )

        if names.shape != (
            self.n_features_in_,
        ):

            raise ValueError(
                "Incorrect input feature name count."
            )

        return names.copy()
