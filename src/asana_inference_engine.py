
"""
Phase 10.13: Reusable asana inference engine.

Raw input: 250 frozen predictors.
Classifier input: 125 geometric predictors.
No classifier training during inference.
"""

import hashlib
import time

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from threadpoolctl import threadpool_limits


ARTIFACT_VERSION = "1.0"

ABSTENTION_LABEL = -1

RAW_PREDICTORS = 250

GEOMETRIC_FEATURES = 125

MAXIMUM_THREADS = 2


# ============================================================
# 1. UTILITIES
# ============================================================

def require(condition, message):

    if not bool(condition):

        raise RuntimeError(message)


def sha256_file(path):

    with Path(path).open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


# ============================================================
# 2. INFERENCE ENGINE
# ============================================================

class AsanaInferenceEngine:

    def __init__(self, bundle):

        self.bundle = bundle

        self.validate_bundle()

        self.classifier = bundle["classifier"]

        self.pipeline = bundle["preprocessing_pipeline"]

        self.class_names = list(
            bundle["class_names"]
        )

        self.predictor_names = list(
            bundle["raw_predictor_names"]
        )

        self.feature_names = list(
            bundle["transformed_feature_names"]
        )

        self.minimum_available_features = int(
            bundle["minimum_available_features"]
        )


    # --------------------------------------------------------
    # Load trusted serialized model
    # --------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_path,
        expected_sha256=None
    ):

        model_path = Path(model_path)

        require(
            model_path.is_file(),
            f"Model file missing: {model_path}"
        )

        if expected_sha256 is not None:

            require(

                sha256_file(model_path)
                == expected_sha256,

                "Serialized model hash mismatch."
            )

        # Joblib uses pickle internally.
        # Load only trusted locally generated artifacts.

        bundle = joblib.load(model_path)

        return cls(bundle)


    # --------------------------------------------------------
    # Validate serialized bundle
    # --------------------------------------------------------

    def validate_bundle(self):

        bundle = self.bundle

        required_keys = {

            "artifact_version",

            "task",

            "experiment_id",

            "family",

            "pipeline_id",

            "imbalance_strategy",

            "classifier",

            "preprocessing_pipeline",

            "class_names",

            "raw_predictor_names",

            "transformed_feature_names",

            "minimum_available_features",

            "software_environment"
        }

        require(

            required_keys.issubset(bundle),

            "Incomplete serialized model bundle."
        )

        require(

            bundle["artifact_version"]
            == ARTIFACT_VERSION,

            "Unsupported artifact version."
        )

        require(
            bundle["task"] == "asana",
            "Incorrect model task."
        )

        require(
            bundle["experiment_id"] == "SC001",
            "Unexpected candidate model."
        )

        require(
            bundle["family"] == "HGB",
            "Unexpected classifier family."
        )

        require(
            bundle["pipeline_id"] == "P02",
            "Unexpected preprocessing pipeline."
        )

        require(

            len(bundle["class_names"]) == 10,

            "Incorrect number of output classes."
        )

        require(

            len(set(bundle["class_names"])) == 10,

            "Duplicate class names."
        )

        require(

            len(bundle["raw_predictor_names"])
            == RAW_PREDICTORS,

            "Incorrect raw predictor count."
        )

        require(

            len(bundle["transformed_feature_names"])
            == GEOMETRIC_FEATURES,

            "Incorrect transformed predictor count."
        )

        require(

            bundle["minimum_available_features"] == 1,

            "Unexpected abstention threshold."
        )

        require(

            bundle["software_environment"]["scikit_learn"]
            == sklearn.__version__,

            "Scikit-learn version mismatch."
        )

        classifier = bundle["classifier"]

        pipeline = bundle["preprocessing_pipeline"]

        require(

            classifier.n_features_in_
            == GEOMETRIC_FEATURES,

            "Classifier feature dimension mismatch."
        )

        require(

            np.array_equal(

                classifier.classes_,

                np.arange(10)
            ),

            "Classifier target encoding mismatch."
        )

        require(

            list(pipeline.get_feature_names_out())

            == list(
                bundle["transformed_feature_names"]
            ),

            "Serialized preprocessing feature mismatch."
        )

        require(

            list(bundle["transformed_feature_names"])

            == list(bundle["raw_predictor_names"][:125]),

            "Unexpected geometry feature ordering."
        )


    # --------------------------------------------------------
    # Validate raw feature input
    # --------------------------------------------------------

    def validate_input(self, X):

        if isinstance(X, pd.DataFrame):

            require(

                list(X.columns) == self.predictor_names,

                "Input DataFrame feature order mismatch."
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

            "Input must be a feature vector or matrix."
        )

        require(

            X.shape[1] == RAW_PREDICTORS,

            f"Expected 250 raw predictors, got {X.shape[1]}."
        )

        require(

            len(X) > 0,

            "Empty inference input."
        )

        geometry = X[:, :125]

        masks = X[:, 125:]

        require(

            not np.isinf(X).any(),

            "Infinite input predictors."
        )

        require(

            np.isin(masks, [0, 1]).all(),

            "Availability masks must be binary."
        )

        require(

            np.array_equal(

                np.isfinite(geometry),

                masks.astype(bool)
            ),

            "Geometry and availability masks are inconsistent."
        )

        available_features = masks.sum(

            axis=1

        ).astype(np.int64)

        return X, available_features


    # --------------------------------------------------------
    # Batch inference
    # --------------------------------------------------------

    def predict_batch(
        self,
        X,
        include_probabilities=True
    ):

        start = time.perf_counter()

        X, available_features = self.validate_input(X)

        eligible = (

            available_features

            >= self.minimum_available_features
        )

        records = len(X)

        predictions = np.full(

            records,

            ABSTENTION_LABEL,

            dtype=np.int64
        )

        confidence = np.full(

            records,

            np.nan,

            dtype=np.float64
        )

        probabilities = None

        if include_probabilities:

            probabilities = np.full(

                (records, len(self.class_names)),

                np.nan,

                dtype=np.float64
            )

        classifier_calls = 0

        if eligible.any():

            transformed = self.pipeline.transform(

                X[eligible]
            )

            require(

                transformed.shape[1]
                == GEOMETRIC_FEATURES,

                "Transformed inference dimension mismatch."
            )

            require(

                not np.isinf(transformed).any(),

                "Infinite transformed inference values."
            )

            with threadpool_limits(
                limits=MAXIMUM_THREADS
            ):

                if include_probabilities:

                    predicted_probabilities = (
                        self.classifier.predict_proba(
                            transformed
                        )
                    )

                    require(

                        np.isfinite(
                            predicted_probabilities
                        ).all(),

                        "Invalid classifier probabilities."
                    )

                    require(

                        np.allclose(

                            predicted_probabilities.sum(axis=1),

                            1.0,

                            atol=1e-7
                        ),

                        "Probability normalization failure."
                    )

                    require(

                        np.all(
                            predicted_probabilities >= 0
                        ),

                        "Negative classifier probabilities."
                    )

                    predicted_ids = self.classifier.classes_[

                        np.argmax(

                            predicted_probabilities,

                            axis=1
                        )
                    ]

                    probabilities[eligible] = (
                        predicted_probabilities
                    )

                    confidence[eligible] = (

                        predicted_probabilities.max(
                            axis=1
                        )
                    )

                else:

                    predicted_ids = self.classifier.predict(

                        transformed
                    )

            classifier_calls = 1

            predictions[eligible] = predicted_ids

        predicted_names = np.asarray([

            self.class_names[class_id]

            if class_id >= 0

            else "Abstained"

            for class_id in predictions

        ], dtype=object)

        elapsed = time.perf_counter() - start

        return {

            "predicted_ids":
                predictions,

            "predicted_asanas":
                predicted_names,

            "confidence":
                confidence,

            "probabilities":
                probabilities,

            "available_features":
                available_features,

            "eligible":
                eligible,

            "abstained":
                ~eligible,

            "records":
                records,

            "covered_records":
                int(eligible.sum()),

            "abstained_records":
                int((~eligible).sum()),

            "prediction_coverage":
                float(eligible.mean()),

            "classifier_prediction_calls":
                classifier_calls,

            "inference_time_seconds":
                elapsed
        }


    # --------------------------------------------------------
    # Single-record inference
    # --------------------------------------------------------

    def predict_one(self, X):

        result = self.predict_batch(

            X,

            include_probabilities=True
        )

        require(

            result["records"] == 1,

            "predict_one requires exactly one record."
        )

        abstained = bool(

            result["abstained"][0]
        )

        probabilities = None

        confidence = None

        if not abstained:

            confidence = float(

                result["confidence"][0]
            )

            probabilities = {

                class_name: float(probability)

                for class_name, probability in zip(

                    self.class_names,

                    result["probabilities"][0]
                )
            }

        return {

            "predicted_id":

                int(result["predicted_ids"][0]),

            "predicted_asana":

                str(result["predicted_asanas"][0]),

            "confidence":
                confidence,

            "class_probabilities":
                probabilities,

            "available_features":

                int(result["available_features"][0]),

            "abstained":
                abstained,

            "status":

                "insufficient_features"

                if abstained

                else "prediction_available",

            "inference_time_ms":

                result["inference_time_seconds"] * 1000
        }


    # --------------------------------------------------------
    # Model information
    # --------------------------------------------------------

    def get_model_information(self):

        return {

            "experiment_id":
                self.bundle["experiment_id"],

            "family":
                self.bundle["family"],

            "pipeline_id":
                self.bundle["pipeline_id"],

            "raw_predictors":
                RAW_PREDICTORS,

            "transformed_predictors":
                GEOMETRIC_FEATURES,

            "class_names":
                self.class_names,

            "minimum_available_features":
                self.minimum_available_features,

            "artifact_version":
                ARTIFACT_VERSION
        }
