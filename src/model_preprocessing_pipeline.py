
"""
Phase 9.10 - Machine Learning Preprocessing Pipelines

Provides:
    1. Frozen predictor schema integration
    2. Missing-value handling
    3. Feature scaling
    4. Feature representation selection
    5. Training-fitted feature selection
    6. Class imbalance handling
    7. Inference eligibility checks
    8. Scikit-learn-compatible preprocessing
"""

import numpy as np
import pandas as pd

from sklearn.base import (
    BaseEstimator,
    TransformerMixin
)

from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
    MinMaxScaler
)

from sklearn.utils.validation import check_is_fitted

from sklearn.utils.class_weight import (
    compute_sample_weight
)

from frozen_feature_schema import FrozenFeatureSchema


# ============================================================
# 1. CANDIDATE PIPELINE REGISTRY
# ============================================================

def get_candidate_pipeline_registry():

    definitions = [

        ("P01", "combined", "native", "none", None),

        ("P02", "geometry", "native", "none", None),

        ("P03", "masks", "native", "none", None),

        ("P04", "combined", "median", "none", None),

        ("P05", "combined", "median", "standard", None),

        ("P06", "combined", "median", "robust", None),

        ("P07", "combined", "median", "minmax", None),

        ("P08", "combined", "mean", "standard", None),

        ("P09", "geometry", "median", "standard", None),

        ("P10", "geometry", "median", "robust", None),

        ("P11", "combined", "median", "standard", 100),

        ("P12", "combined", "median", "standard", 50)
    ]

    registry = {}

    for pipeline_id, view, missing, scaling, top_k in definitions:

        registry[pipeline_id] = {

            "representation": view,

            "missing_strategy": missing,

            "scaling_strategy": scaling,

            "top_k": top_k,

            "requires_native_nan_support": (

                missing == "native"

                and view != "masks"
            )
        }

    return registry


# ============================================================
# 2. REUSABLE PREPROCESSING TRANSFORMER
# ============================================================

class YogaPreprocessingPipeline(
    TransformerMixin,
    BaseEstimator
):

    def __init__(
        self,
        predictor_names,
        feature_names,
        mask_names,
        representation="combined",
        missing_strategy="median",
        scaling_strategy="standard",
        top_k=None
    ):

        self.predictor_names = predictor_names

        self.feature_names = feature_names

        self.mask_names = mask_names

        self.representation = representation

        self.missing_strategy = missing_strategy

        self.scaling_strategy = scaling_strategy

        self.top_k = top_k

    # ========================================================
    # 3. VALIDATE CONFIGURATION
    # ========================================================

    def _validate_configuration(self):

        if self.representation not in {

            "geometry", "masks", "combined"

        }:

            raise ValueError(
                "Unknown feature representation."
            )

        if self.missing_strategy not in {

            "native", "median", "mean"

        }:

            raise ValueError(
                "Unknown missing-value strategy."
            )

        if self.scaling_strategy not in {

            "none", "standard", "robust", "minmax"

        }:

            raise ValueError(
                "Unknown scaling strategy."
            )

        if (

            self.representation != "masks"

            and self.missing_strategy == "native"

            and self.scaling_strategy != "none"
        ):

            raise ValueError(

                "Native NaN pipelines must use "
                "no scaling in this implementation."
            )

        if (

            self.representation == "masks"

            and self.scaling_strategy != "none"
        ):

            raise ValueError(
                "Availability masks must not be scaled."
            )

        if self.top_k is not None:

            if (

                not isinstance(self.top_k, int)

                or self.top_k <= 0
            ):

                raise ValueError("Invalid top_k.")

            if (

                self.missing_strategy == "native"

                and self.representation != "masks"
            ):

                raise ValueError(

                    "Top-K selection requires finite "
                    "transformed predictors."
                )

    # ========================================================
    # 4. VALIDATE FROZEN SCHEMA
    # ========================================================

    def _get_indices(self):

        names = list(self.predictor_names)

        features = list(self.feature_names)

        masks = list(self.mask_names)

        if len(names) != len(set(names)):

            raise ValueError(
                "Duplicate predictor names."
            )

        if len(features) != len(masks):

            raise ValueError(
                "Feature-mask count mismatch."
            )

        if masks != [

            f"{name}_available"

            for name in features
        ]:

            raise ValueError(
                "Feature-mask alignment mismatch."
            )

        if (

            set(features).intersection(masks)

            or set(names) != set(features + masks)

            or len(names) != len(features) + len(masks)
        ):

            raise ValueError(
                "Invalid predictor schema."
            )

        feature_indices = np.array([

            names.index(name)

            for name in features

        ], dtype=int)

        mask_indices = np.array([

            names.index(name)

            for name in masks

        ], dtype=int)

        return feature_indices, mask_indices

    # ========================================================
    # 5. VALIDATE INPUT MATRIX
    # ========================================================

    def _validate_matrix(self, X):

        if isinstance(X, pd.DataFrame):

            if list(X.columns) != list(
                self.predictor_names
            ):

                raise ValueError(
                    "Predictor column order mismatch."
                )

        X = np.asarray(
            X,
            dtype=np.float64
        )

        if X.ndim != 2:

            raise ValueError(
                "Expected a two-dimensional matrix."
            )

        if X.shape[1] != len(
            self.predictor_names
        ):

            raise ValueError(
                "Incorrect predictor count."
            )

        if len(X) == 0:

            raise ValueError("Empty input matrix.")

        feature_indices, mask_indices = (
            self._get_indices()
        )

        geometry = X[:, feature_indices].copy()

        masks = X[:, mask_indices].copy()

        if not np.isin(masks, [0, 1]).all():

            raise ValueError(
                "Availability masks must be binary."
            )

        if np.isinf(geometry).any():

            raise ValueError(
                "Infinite geometric values detected."
            )

        if not np.array_equal(

            np.isfinite(geometry),

            masks.astype(bool)
        ):

            raise ValueError(
                "Geometry-mask consistency failure."
            )

        return geometry, masks

    # ========================================================
    # 6. INFERENCE ELIGIBILITY
    # ========================================================

    def assess_eligibility(
        self,
        X,
        minimum_available_features=1
    ):

        if not (

            1 <= minimum_available_features

            <= len(self.feature_names)
        ):

            raise ValueError(
                "Invalid availability threshold."
            )

        _, masks = self._validate_matrix(X)

        counts = masks.sum(axis=1).astype(int)

        return {

            "available_features": counts,

            "availability_percentage":

                counts / len(self.feature_names) * 100,

            "zero_feature_records":

                counts == 0,

            "candidate_eligible":

                counts >= minimum_available_features
        }

    # ========================================================
    # 7. FIT IMPUTATION STATISTICS
    # ========================================================

    def _fit_imputation(self, geometry):

        self.imputation_statistics_ = np.full(

            geometry.shape[1],

            np.nan
        )

        self.all_missing_features_ = (

            np.isnan(geometry).all(axis=0)
        )

        if self.missing_strategy == "native":

            return

        for column in range(geometry.shape[1]):

            observed = geometry[:, column]

            observed = observed[
                np.isfinite(observed)
            ]

            if len(observed) == 0:

                # Fixed-width fallback for an entirely
                # unobserved fitting-fold feature.
                self.imputation_statistics_[column] = 0.0

            elif self.missing_strategy == "median":

                self.imputation_statistics_[column] = (

                    np.median(observed)
                )

            else:

                self.imputation_statistics_[column] = (

                    np.mean(observed)
                )

    # ========================================================
    # 8. APPLY FITTED IMPUTATION
    # ========================================================

    def _apply_imputation(self, geometry):

        geometry = geometry.copy()

        if self.missing_strategy == "native":

            return geometry

        # Features never observed during fitting must not
        # acquire a learned scale from held-out measurements.
        geometry[:, self.all_missing_features_] = 0.0

        missing_rows, missing_columns = np.where(

            np.isnan(geometry)
        )

        geometry[missing_rows, missing_columns] = (

            self.imputation_statistics_[missing_columns]
        )

        if not np.isfinite(geometry).all():

            raise RuntimeError(
                "Imputation produced nonfinite values."
            )

        return geometry

    # ========================================================
    # 9. CREATE SCALER
    # ========================================================

    def _create_scaler(self):

        if self.scaling_strategy == "standard":

            return StandardScaler()

        if self.scaling_strategy == "robust":

            return RobustScaler()

        if self.scaling_strategy == "minmax":

            return MinMaxScaler()

        return None

    # ========================================================
    # 10. BUILD REPRESENTATION
    # ========================================================

    def _build_representation(
        self,
        geometry,
        masks
    ):

        if self.representation == "masks":

            return masks.copy()

        geometry = self._apply_imputation(
            geometry
        )

        if self.scaler_ is not None:

            geometry = self.scaler_.transform(
                geometry
            )

        if self.representation == "geometry":

            return geometry

        # Preserve frozen predictor ordering.
        combined = np.empty(

            (
                len(geometry),

                len(self.predictor_names)
            ),

            dtype=np.float64
        )

        feature_indices, mask_indices = (
            self._get_indices()
        )

        combined[:, feature_indices] = geometry

        combined[:, mask_indices] = masks

        return combined

    # ========================================================
    # 11. SUPERVISED FEATURE RANKING
    # ========================================================

    @staticmethod
    def _fisher_scores(X, y):

        """
        Multiclass between-class / within-class
        variance ratio.

        Ranking is fitted using fitting-fold labels only.
        """

        if not np.isfinite(X).all():

            raise ValueError(
                "Feature ranking requires finite values."
            )

        y = np.asarray(y)

        if y.ndim != 1 or len(y) != len(X):

            raise ValueError(
                "Feature ranking target mismatch."
            )

        if pd.isna(y).any():

            raise ValueError(
                "Missing feature ranking labels."
            )

        classes = np.unique(y)

        if len(classes) < 2:

            raise ValueError(
                "At least two classes are required."
            )

        global_mean = X.mean(axis=0)

        between = np.zeros(X.shape[1])

        within = np.zeros(X.shape[1])

        for label in classes:

            subset = X[y == label]

            class_mean = subset.mean(axis=0)

            between += (

                len(subset)

                * (class_mean - global_mean) ** 2
            )

            within += (

                (subset - class_mean) ** 2
            ).sum(axis=0)

        scores = between / np.maximum(

            within,

            1e-12
        )

        scores[(between == 0) & (within == 0)] = 0

        return scores

    # ========================================================
    # 12. FIT PIPELINE
    # ========================================================

    def fit(self, X, y=None):

        self._validate_configuration()

        geometry, masks = self._validate_matrix(X)

        self.n_features_in_ = len(
            self.predictor_names
        )

        self.fitting_records_ = len(X)

        self.scaler_ = None

        self.all_missing_features_ = (

            np.isnan(geometry).all(axis=0)
        )

        self.imputation_statistics_ = np.full(

            len(self.feature_names),

            np.nan
        )

        if self.representation != "masks":

            self._fit_imputation(geometry)

            imputed = self._apply_imputation(
                geometry
            )

            self.scaler_ = self._create_scaler()

            if self.scaler_ is not None:

                self.scaler_.fit(imputed)

        transformed = self._build_representation(

            geometry,

            masks
        )

        if self.representation == "geometry":

            names = list(self.feature_names)

        elif self.representation == "masks":

            names = list(self.mask_names)

        else:

            names = list(self.predictor_names)

        self.representation_names_ = np.asarray(

            names,

            dtype=object
        )

        self.feature_scores_ = None

        self.selected_indices_ = np.arange(

            len(names),

            dtype=int
        )

        if self.top_k is not None:

            if y is None:

                raise ValueError(
                    "Top-K selection requires targets."
                )

            if self.top_k > len(names):

                raise ValueError(
                    "top_k exceeds predictor count."
                )

            self.feature_scores_ = self._fisher_scores(

                transformed,

                y
            )

            ranked = np.argsort(

                -self.feature_scores_,

                kind="stable"
            )

            self.selected_indices_ = np.sort(

                ranked[:self.top_k]
            )

        self.output_feature_names_ = (

            self.representation_names_[

                self.selected_indices_
            ]
        )

        self.n_features_out_ = len(

            self.output_feature_names_
        )

        self.is_fitted_ = True

        return self

    # ========================================================
    # 13. TRANSFORM DATA
    # ========================================================

    def transform(self, X):

        check_is_fitted(self, "is_fitted_")

        geometry, masks = self._validate_matrix(X)

        transformed = self._build_representation(

            geometry,

            masks
        )

        output = transformed[

            :, self.selected_indices_
        ]

        if np.isinf(output).any():

            raise RuntimeError(
                "Infinite transformed values."
            )

        if (

            self.missing_strategy != "native"

            or self.representation == "masks"
        ):

            if not np.isfinite(output).all():

                raise RuntimeError(
                    "Unexpected nonfinite output."
                )

        return output

    # ========================================================
    # 14. OUTPUT FEATURE NAMES
    # ========================================================

    def get_feature_names_out(
        self,
        input_features=None
    ):

        check_is_fitted(self, "is_fitted_")

        if input_features is not None:

            if list(input_features) != list(
                self.predictor_names
            ):

                raise ValueError(
                    "Input feature names mismatch."
                )

        return self.output_feature_names_.copy()

    # ========================================================
    # 15. PIPELINE DIAGNOSTICS
    # ========================================================

    def get_diagnostics(self):

        check_is_fitted(self, "is_fitted_")

        return {

            "representation":
                self.representation,

            "missing_strategy":
                self.missing_strategy,

            "scaling_strategy":
                self.scaling_strategy,

            "top_k":
                self.top_k,

            "fitting_records":
                self.fitting_records_,

            "input_predictors":
                self.n_features_in_,

            "output_predictors":
                self.n_features_out_,

            "all_missing_fitting_features":

                int(self.all_missing_features_.sum()),

            "output_geometry_features":

                len(set(self.output_feature_names_)

                    .intersection(self.feature_names)),

            "output_availability_masks":

                len(set(self.output_feature_names_)

                    .intersection(self.mask_names)),

            "output_feature_names":

                self.output_feature_names_.tolist()
        }


# ============================================================
# 16. PIPELINE FACTORY
# ============================================================

def build_preprocessing_pipeline(
    pipeline_id,
    schema=None
):

    registry = get_candidate_pipeline_registry()

    if pipeline_id not in registry:

        raise ValueError(
            f"Unknown pipeline: {pipeline_id}"
        )

    if schema is None:

        schema = FrozenFeatureSchema(

            verify_implementations=True
        )

    configuration = registry[pipeline_id].copy()

    configuration.pop(
        "requires_native_nan_support"
    )

    return YogaPreprocessingPipeline(

        predictor_names=tuple(
            schema.predictor_names
        ),

        feature_names=tuple(
            schema.feature_names
        ),

        mask_names=tuple(
            schema.mask_names
        ),

        **configuration
    )


# ============================================================
# 17. TRAINING-ONLY CLASS IMBALANCE HANDLING
# ============================================================

def prepare_training_data(
    X,
    y,
    strategy="none",
    random_state=42
):

    X = np.asarray(X)

    y = np.asarray(y)

    if (

        X.ndim != 2

        or y.ndim != 1

        or len(X) != len(y)

        or len(y) == 0
    ):

        raise ValueError(
            "Invalid training data alignment."
        )

    if pd.isna(y).any():

        raise ValueError(
            "Missing training targets."
        )

    if np.isinf(X).any():

        raise ValueError(
            "Infinite training predictors."
        )

    classes, counts = np.unique(

        y,

        return_counts=True
    )

    if len(classes) < 2:

        raise ValueError(
            "At least two classes are required."
        )

    indices = np.arange(len(y))

    weights = None

    if strategy == "balanced_weights":

        weights = compute_sample_weight(

            class_weight="balanced",

            y=y
        )

    elif strategy == "random_oversampling":

        rng = np.random.default_rng(

            random_state
        )

        maximum_count = int(counts.max())

        selected = [indices]

        for label, count in zip(classes, counts):

            required = maximum_count - int(count)

            if required > 0:

                candidates = np.flatnonzero(

                    y == label
                )

                sampled = rng.choice(

                    candidates,

                    size=required,

                    replace=True
                )

                selected.append(sampled)

        indices = np.concatenate(selected)

        rng.shuffle(indices)

    elif strategy != "none":

        raise ValueError(
            f"Unsupported imbalance strategy: {strategy}"
        )

    return {

        "X": X[indices].copy(),

        "y": y[indices].copy(),

        "sample_weight": weights,

        "source_indices": indices,

        "strategy": strategy,

        "original_records": len(y),

        "prepared_records": len(indices)
    }
