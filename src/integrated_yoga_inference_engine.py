
"""
Phase 11.7: Integrated Yoga Inference Engine.

Input:
    Frozen 250-dimensional predictor vector.

Output:
    Asana recognition and correctness classification.

No classifier or preprocessing fitting.
"""

import time

from pathlib import Path

import numpy as np

from asana_inference_engine import (
    AsanaInferenceEngine
)

from correctness_inference_engine import (
    CorrectnessInferenceEngine
)

from correctness_cv_engine import (
    require,
    read_json
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]


class IntegratedYogaInferenceEngine:

    def __init__(
        self,
        asana_engine,
        correctness_engine
    ):

        self.asana_engine = asana_engine

        self.correctness_engine = (
            correctness_engine
        )

        self.raw_predictor_names = list(
            correctness_engine.raw_predictor_names
        )

        require(
            list(
                asana_engine.bundle[
                    "raw_predictor_names"
                ]
            ) == self.raw_predictor_names,
            "Asana and correctness schemas differ."
        )

        asana_information = (
            asana_engine.get_model_information()
        )

        require(
            asana_information["experiment_id"]
            == "SC001",
            "Unexpected asana candidate."
        )

        require(
            set(asana_information["class_names"])
            == (
                set(
                    correctness_engine.supported_asanas
                )
                | set(
                    correctness_engine.reference_only_asanas
                )
            ),
            "Integrated asana class policy mismatch."
        )

    # ========================================================
    # LOAD BOTH MODELS
    # ========================================================

    @classmethod
    def load(
        cls,
        manifest_path=None
    ):

        if manifest_path is None:

            manifest_path = PROJECT_ROOT / (
                "models/correctness/"
                "integrated_yoga_model_manifest.json"
            )

        manifest = read_json(
            Path(manifest_path)
        )

        require(
            manifest["manifest_version"] == "1.0",
            "Unsupported integration manifest."
        )

        require(
            manifest["test_records_analyzed"] == 0,
            "Unexpected test analysis."
        )

        asana = AsanaInferenceEngine.load(
            PROJECT_ROOT / manifest["asana_model_path"],
            expected_sha256=manifest[
                "asana_model_sha256"
            ]
        )

        correctness = CorrectnessInferenceEngine.load(
            PROJECT_ROOT
            / manifest["correctness_model_path"],

            expected_sha256=manifest[
                "correctness_model_sha256"
            ]
        )

        require(
            correctness.experiment_id
            == manifest["correctness_candidate_id"],
            "Correctness candidate identity mismatch."
        )

        return cls(
            asana,
            correctness
        )

    # ========================================================
    # BATCH INFERENCE
    # ========================================================

    def predict_batch(
        self,
        X,
        include_probabilities=True
    ):

        start = time.perf_counter()

        X, available = (
            self.correctness_engine.validate_input(X)
        )

        # ----------------------------------------------------
        # STAGE 1: ASANA RECOGNITION
        # ----------------------------------------------------

        asana = self.asana_engine.predict_batch(
            X,
            include_probabilities=include_probabilities
        )

        names = np.asarray(
            asana["predicted_asanas"],
            dtype=object
        ).copy()

        ids = np.asarray(
            asana["predicted_ids"]
        )

        names[ids == -1] = None

        # ----------------------------------------------------
        # STAGE 2: CORRECTNESS CLASSIFICATION
        # ----------------------------------------------------

        correctness = (
            self.correctness_engine.predict_batch(
                X,
                names,
                include_probabilities=(
                    include_probabilities
                )
            )
        )

        require(
            np.array_equal(
                available,
                correctness["available_features"]
            ),
            "Integrated feature availability mismatch."
        )

        require(
            np.all(
                correctness["abstained"][
                    ids == -1
                ]
            ),
            "Correctness predicted without asana identity."
        )

        elapsed = time.perf_counter() - start

        return {
            "asana": asana,

            "correctness": correctness,

            "available_features": available,

            "records": len(X),

            "inference_time_seconds": elapsed,

            "inference_ms_per_record":
                elapsed * 1000 / len(X),

            "probabilities_are_calibrated": False,

            "clinical_safety_validated": False
        }

    # ========================================================
    # SINGLE-RECORD INFERENCE
    # ========================================================

    def predict_one(self, X):

        X, _ = (
            self.correctness_engine.validate_input(X)
        )

        require(
            len(X) == 1,
            "predict_one requires exactly one record."
        )

        result = self.predict_batch(
            X,
            include_probabilities=True
        )

        asana = result["asana"]

        correctness = result["correctness"]

        asana_id = int(
            asana["predicted_ids"][0]
        )

        asana_name = (
            str(asana["predicted_asanas"][0])
            if asana_id != -1
            else None
        )

        def finite_or_none(value):

            return (
                float(value)
                if np.isfinite(value)
                else None
            )

        available = int(
            result["available_features"][0]
        )

        return {
            "asana_id":
                asana_id,

            "asana_name":
                asana_name,

            "asana_confidence":
                finite_or_none(
                    asana["confidence"][0]
                ),

            "asana_abstained":
                asana_id == -1,

            "correctness_id":
                int(correctness[
                    "predicted_ids"
                ][0]),

            "correctness":
                str(correctness[
                    "predicted_correctness"
                ][0]),

            "correctness_confidence":
                finite_or_none(
                    correctness["confidence"][0]
                ),

            "wrong_probability":
                finite_or_none(
                    correctness["probabilities"][0, 0]
                ),

            "right_probability":
                finite_or_none(
                    correctness["probabilities"][0, 1]
                ),

            "correctness_abstained":
                bool(correctness["abstained"][0]),

            "status":
                str(correctness["statuses"][0]),

            "available_features":
                available,

            "total_geometric_features":
                125,

            "feature_availability_percentage":
                available / 125 * 100,

            "inference_time_ms":
                result["inference_time_seconds"]
                * 1000,

            "probabilities_are_calibrated":
                False,

            "clinical_safety_validated":
                False
        }

    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    def get_model_information(self):

        return {
            "asana_model":
                self.asana_engine.get_model_information(),

            "correctness_model":
                self.correctness_engine.get_model_information(),

            "raw_predictors": 250,

            "geometric_features": 125,

            "availability_masks": 125,

            "probabilities_are_calibrated": False,

            "clinical_safety_validated": False
        }
