
"""
Phase 11.7: Reusable Correctness Inference Engine.

Supports:
- Global correctness classification
- Asana-conditioned correctness classification
- Frozen feature validation
- Insufficient-feature abstention
- Unsupported-asana abstention
- Single-record and batch inference

No model training is performed.
"""

import time

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from threadpoolctl import threadpool_limits

from correctness_conditioning_engine import (
    SUPPORTED_ASANAS,
    REFERENCE_ONLY_ASANAS,
    CONDITIONING_FEATURE_NAMES,
    append_asana_conditioning
)

from correctness_cv_engine import (
    require,
    sha256_file
)


class CorrectnessInferenceEngine:

    def __init__(self, bundle):

        self.bundle = bundle

        self.classifier = bundle["classifier"]

        self.pipeline = bundle[
            "preprocessing_pipeline"
        ]

        self.experiment_id = bundle[
            "experiment_id"
        ]

        self.classifier_family = bundle[
            "classifier_family"
        ]

        self.pipeline_id = bundle["pipeline_id"]

        self.conditioning_mode = bundle[
            "conditioning_mode"
        ]

        self.class_names = ["Wrong", "Right"]

        self.raw_predictor_names = list(
            bundle["raw_predictor_names"]
        )

        self.transformed_feature_names = list(
            bundle["transformed_feature_names"]
        )

        self.supported_asanas = list(
            bundle["supported_asanas"]
        )

        self.reference_only_asanas = list(
            bundle["reference_only_asanas"]
        )

        self.minimum_available_features = int(
            bundle["minimum_available_features"]
        )

        self.maximum_threads = 2

        self.validate_bundle()

    # ========================================================
    # LOAD TRUSTED LOCAL MODEL
    # ========================================================

    @classmethod
    def load(cls, model_path, expected_sha256):

        model_path = Path(model_path)

        require(
            model_path.is_file(),
            f"Correctness model not found: {model_path}"
        )

        require(
            sha256_file(model_path) == expected_sha256,
            "Correctness model hash mismatch."
        )

        # Only deserialize trusted, locally generated models.

        bundle = joblib.load(model_path)

        return cls(bundle)

    # ========================================================
    # VALIDATE MODEL BUNDLE
    # ========================================================

    def validate_bundle(self):

        require(
            self.bundle["task"]
            == "supervised_correctness",
            "Unexpected correctness task."
        )

        require(
            self.bundle["artifact_version"] == "1.0",
            "Unsupported artifact version."
        )

        require(
            self.bundle["target_encoding"]
            == {"Wrong": 0, "Right": 1},
            "Unexpected target encoding."
        )

        require(
            list(self.bundle["class_names"])
            == self.class_names,
            "Incorrect class ordering."
        )

        require(
            np.array_equal(
                self.classifier.classes_,
                [0, 1]
            ),
            "Unexpected classifier classes."
        )

        require(
            self.conditioning_mode in {
                "pooled",
                "one_hot_asana"
            },
            "Unsupported conditioning mode."
        )

        require(
            len(self.raw_predictor_names) == 250,
            "Expected 250 raw predictors."
        )

        require(
            len(set(self.raw_predictor_names)) == 250,
            "Duplicate predictor names."
        )

        require(
            self.minimum_available_features == 1,
            "Unexpected feature eligibility policy."
        )

        require(
            set(self.supported_asanas)
            == set(SUPPORTED_ASANAS),
            "Supported asana policy mismatch."
        )

        require(
            set(self.reference_only_asanas)
            == set(REFERENCE_ONLY_ASANAS),
            "Reference-only asana policy mismatch."
        )

        require(
            self.bundle["training_records"] == 4416,
            "Unexpected training cohort."
        )

        require(
            self.bundle["test_records_analyzed"] == 0,
            "Test isolation policy violated."
        )

        require(
            self.bundle["software_environment"][
                "scikit_learn"
            ] == sklearn.__version__,
            "Scikit-learn version mismatch."
        )

        expected_names = list(
            self.pipeline.get_feature_names_out()
        )

        if self.conditioning_mode == "one_hot_asana":

            require(
                list(self.bundle[
                    "conditioning_feature_names"
                ]) == list(CONDITIONING_FEATURE_NAMES),
                "Conditioning feature order mismatch."
            )

            expected_names += list(
                CONDITIONING_FEATURE_NAMES
            )

        else:

            require(
                not self.bundle[
                    "conditioning_feature_names"
                ],
                "Unexpected conditioning features."
            )

        require(
            expected_names
            == self.transformed_feature_names,
            "Transformed feature schema mismatch."
        )

        require(
            self.classifier.n_features_in_
            == len(expected_names),
            "Classifier feature width mismatch."
        )

    # ========================================================
    # VALIDATE RAW FEATURES
    # ========================================================

    def validate_input(self, X):

        if isinstance(X, pd.DataFrame):

            require(
                list(X.columns)
                == self.raw_predictor_names,
                "Incorrect DataFrame predictor ordering."
            )

            X = X.to_numpy(dtype=np.float64)

        else:

            X = np.asarray(
                X,
                dtype=np.float64
            )

        if X.ndim == 1:

            X = X.reshape(1, -1)

        require(
            X.ndim == 2,
            "Expected a two-dimensional feature matrix."
        )

        require(
            X.shape[0] > 0,
            "Empty inference input."
        )

        require(
            X.shape[1] == 250,
            "Expected exactly 250 predictors."
        )

        require(
            not np.isinf(X).any(),
            "Infinite predictor values are not allowed."
        )

        geometry = X[:, :125]

        masks = X[:, 125:]

        require(
            np.isin(masks, [0, 1]).all(),
            "Availability masks must be binary."
        )

        require(
            np.array_equal(
                np.isfinite(geometry),
                masks.astype(bool)
            ),
            "Geometric values and masks disagree."
        )

        available = masks.sum(
            axis=1
        ).astype(np.int64)

        return X, available

    # ========================================================
    # VALIDATE ASANA IDENTITIES
    # ========================================================

    def validate_asana_names(
        self,
        asana_names,
        records
    ):

        if isinstance(asana_names, str):

            asana_names = [asana_names]

        names = np.asarray(
            asana_names,
            dtype=object
        )

        require(
            names.ndim == 1,
            "Asana names must be one-dimensional."
        )

        require(
            len(names) == records,
            "Asana count differs from feature records."
        )

        return names

    # ========================================================
    # BATCH PREDICTION
    # ========================================================

    def predict_batch(
        self,
        X,
        asana_names,
        include_probabilities=True
    ):

        start = time.perf_counter()

        X, available = self.validate_input(X)

        records = len(X)

        names = self.validate_asana_names(
            asana_names,
            records
        )

        sufficient = (
            available
            >= self.minimum_available_features
        )

        supported = np.isin(
            names,
            self.supported_asanas
        )

        reference_only = np.isin(
            names,
            self.reference_only_asanas
        )

        eligible = sufficient & supported

        predictions = np.full(
            records,
            -1,
            dtype=np.int64
        )

        probabilities = np.full(
            (records, 2),
            np.nan,
            dtype=np.float64
        )

        confidence = np.full(
            records,
            np.nan,
            dtype=np.float64
        )

        statuses = np.full(
            records,
            "asana_unavailable_or_unknown",
            dtype=object
        )

        statuses[reference_only] = (
            "correctness_assessment_unavailable"
        )

        statuses[~sufficient] = (
            "insufficient_features"
        )

        statuses[eligible] = (
            "prediction_available"
        )

        classifier_calls = 0

        # ----------------------------------------------------
        # PREPROCESS ONLY ELIGIBLE RECORDS
        # ----------------------------------------------------

        if eligible.any():

            with threadpool_limits(
                limits=self.maximum_threads
            ):

                transformed = self.pipeline.transform(
                    X[eligible]
                )

                if (
                    self.conditioning_mode
                    == "one_hot_asana"
                ):

                    transformed = (
                        append_asana_conditioning(
                            transformed,
                            names[eligible]
                        )
                    )

                require(
                    transformed.shape[1]
                    == self.classifier.n_features_in_,
                    "Inference feature width mismatch."
                )

                # Reproduce Phase 11.6 prediction policy.

                if hasattr(
                    self.classifier,
                    "predict_proba"
                ):

                    local_probabilities = (
                        self.classifier.predict_proba(
                            transformed
                        )
                    )

                    require(
                        local_probabilities.shape
                        == (int(eligible.sum()), 2),
                        "Unexpected probability shape."
                    )

                    require(
                        np.isfinite(
                            local_probabilities
                        ).all(),
                        "Invalid classifier probabilities."
                    )

                    require(
                        np.all(
                            local_probabilities >= 0
                        )
                        and np.all(
                            local_probabilities <= 1
                        ),
                        "Probabilities outside valid range."
                    )

                    require(
                        np.allclose(
                            local_probabilities.sum(axis=1),
                            1.0,
                            atol=1e-6
                        ),
                        "Probability normalization failed."
                    )

                    predictions[eligible] = (
                        self.classifier.classes_[
                            np.argmax(
                                local_probabilities,
                                axis=1
                            )
                        ]
                    )

                    if include_probabilities:

                        probabilities[eligible] = (
                            local_probabilities
                        )

                        confidence[eligible] = (
                            local_probabilities.max(
                                axis=1
                            )
                        )

                else:

                    predictions[eligible] = (
                        self.classifier.predict(
                            transformed
                        )
                    )

                classifier_calls = 1

        require(
            np.isin(
                predictions,
                [-1, 0, 1]
            ).all(),
            "Invalid correctness prediction."
        )

        require(
            np.array_equal(
                predictions == -1,
                ~eligible
            ),
            "Correctness eligibility gate violated."
        )

        labels = np.select(
            [
                predictions == 0,
                predictions == 1
            ],
            [
                "Wrong",
                "Right"
            ],
            default="Unavailable"
        )

        elapsed = time.perf_counter() - start

        return {
            "predicted_ids": predictions,

            "predicted_correctness": labels,

            "confidence": confidence,

            "probabilities": probabilities,

            "available_features": available,

            "eligible": eligible,

            "abstained": predictions == -1,

            "statuses": statuses,

            "records": records,

            "covered_records": int(
                eligible.sum()
            ),

            "abstained_records": int(
                (~eligible).sum()
            ),

            "prediction_coverage": float(
                eligible.mean()
            ),

            "classifier_prediction_calls":
                classifier_calls,

            "inference_time_seconds":
                elapsed,

            "probabilities_are_calibrated":
                False
        }

    # ========================================================
    # SINGLE-RECORD PREDICTION
    # ========================================================

    def predict_one(
        self,
        X,
        asana_name
    ):

        X, _ = self.validate_input(X)

        require(
            len(X) == 1,
            "predict_one requires exactly one record."
        )

        result = self.predict_batch(
            X,
            [asana_name],
            include_probabilities=True
        )

        confidence = result["confidence"][0]

        scores = result["probabilities"][0]

        return {
            "experiment_id":
                self.experiment_id,

            "asana_name":
                asana_name,

            "predicted_id":
                int(result["predicted_ids"][0]),

            "predicted_correctness":
                str(result[
                    "predicted_correctness"
                ][0]),

            "confidence":
                float(confidence)
                if np.isfinite(confidence)
                else None,

            "class_probabilities": {
                name: float(value)
                if np.isfinite(value)
                else None

                for name, value in zip(
                    self.class_names,
                    scores
                )
            },

            "available_features":
                int(result["available_features"][0]),

            "abstained":
                bool(result["abstained"][0]),

            "status":
                str(result["statuses"][0]),

            "inference_time_ms":
                result["inference_time_seconds"]
                * 1000,

            "probabilities_are_calibrated":
                False
        }

    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    def get_model_information(self):

        return {
            "experiment_id":
                self.experiment_id,

            "classifier_family":
                self.classifier_family,

            "pipeline_id":
                self.pipeline_id,

            "conditioning_mode":
                self.conditioning_mode,

            "raw_predictors":
                len(self.raw_predictor_names),

            "transformed_predictors":
                len(self.transformed_feature_names),

            "class_names":
                self.class_names,

            "supported_asanas":
                self.supported_asanas,

            "reference_only_asanas":
                self.reference_only_asanas,

            "minimum_available_features":
                self.minimum_available_features,

            "artifact_version":
                self.bundle["artifact_version"],

            "artifact_status":
                self.bundle["artifact_status"],

            "final_model_frozen":
                self.bundle["final_model_frozen"]
        }
