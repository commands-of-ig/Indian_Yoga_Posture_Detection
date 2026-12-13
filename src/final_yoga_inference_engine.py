
"""
Phase 12.4: Final Yoga Inference Engine.

Combines:
    SC001 asana recognition
    CH001 correctness classification
    Temperature scaling
    Confidence threshold gating
    Feature availability gating

No model training.
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import json
import time
import hashlib

from pathlib import Path

import numpy as np

from threadpoolctl import threadpool_limits

from integrated_yoga_inference_engine import (
    IntegratedYogaInferenceEngine
)

from decision_threshold_engine import (
    validate_configuration,
    gate_asana,
    gate_correctness
)


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MANIFEST = (
    ROOT / "models/final/final_yoga_model_manifest.json"
)


def require(condition, message):

    if not bool(condition):
        raise RuntimeError(message)


def read_json(path):

    with Path(path).open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def sha256_file(path):

    with Path(path).open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def verify_registry(registry):

    for filename, expected in registry.items():

        path = ROOT / filename

        require(
            path.is_file(),
            f"Missing protected artifact: {filename}"
        )

        require(
            sha256_file(path) == expected,
            f"Artifact hash mismatch: {filename}"
        )

    return len(registry)


# ============================================================
# DEPLOYMENT TEMPERATURE SCALING
# ============================================================

def apply_temperature(probabilities, temperature):

    p = np.asarray(
        probabilities,
        dtype=np.float64
    )

    temperature = float(temperature)

    require(
        p.ndim == 2,
        "Expected two-dimensional probabilities."
    )

    require(
        np.isfinite(temperature)
        and temperature > 0,
        "Invalid deployment temperature."
    )

    missing = np.isnan(p).all(axis=1)
    eligible = np.isfinite(p).all(axis=1)

    require(
        np.all(missing | eligible),
        "Invalid partially missing probabilities."
    )

    output = np.full_like(p, np.nan)

    if not eligible.any():
        return output

    valid = p[eligible]

    require(
        np.all((valid >= 0) & (valid <= 1)),
        "Probabilities outside valid range."
    )

    require(
        np.allclose(
            valid.sum(axis=1),
            1.0,
            atol=1e-6
        ),
        "Probabilities do not sum to one."
    )

    if temperature == 1.0:

        output[eligible] = valid

        return output

    # Preserve zero probabilities and avoid log(0).
    with np.errstate(divide="ignore"):

        logits = np.log(valid) / temperature

    logits -= logits.max(
        axis=1,
        keepdims=True
    )

    exp_logits = np.exp(logits)

    calibrated = (
        exp_logits
        / exp_logits.sum(
            axis=1,
            keepdims=True
        )
    )

    require(
        np.array_equal(
            calibrated.argmax(axis=1),
            valid.argmax(axis=1)
        ),
        "Temperature scaling changed argmax."
    )

    output[eligible] = calibrated

    return output


def prepare_probabilities(probabilities):

    p = np.asarray(
        probabilities,
        dtype=float
    )

    eligible = np.isfinite(p).all(axis=1)

    predictions = np.full(
        len(p),
        -1,
        dtype=int
    )

    confidence = np.full(
        len(p),
        np.nan
    )

    predictions[eligible] = (
        p[eligible].argmax(axis=1)
    )

    confidence[eligible] = (
        p[eligible].max(axis=1)
    )

    return {
        "probabilities": p,
        "eligible": eligible,
        "predictions": predictions,
        "confidence": confidence
    }


# ============================================================
# FINAL INFERENCE ENGINE
# ============================================================

class FinalYogaInferenceEngine:

    def __init__(
        self,
        integrated_engine,
        calibration,
        policy,
        frozen=False
    ):

        self.integrated_engine = integrated_engine
        self.calibration = calibration
        self.policy = policy
        self.frozen = bool(frozen)

        self.configuration = (
            validate_configuration(
                policy["selected_configuration"]
            )
        )

        self.asana_names = list(
            policy["asana_class_names"]
        )

        self.supported_ids = np.asarray(
            policy["supported_asana_ids"],
            dtype=int
        )

        self.reference_only_asanas = list(
            policy["reference_only_asanas"]
        )

        self.asana_temperature = float(
            calibration["asana"]["temperature"]
        )

        self.correctness_temperature = float(
            calibration["correctness"]["temperature"]
        )

        require(
            len(self.asana_names) == 10,
            "Expected ten asana classes."
        )

        require(
            len(set(self.supported_ids)) == 8,
            "Expected eight supervised asanas."
        )

        require(
            policy["correctness_target_encoding"]
            == {"Wrong": 0, "Right": 1},
            "Incorrect binary target encoding."
        )

        for artifact in [calibration, policy]:

            require(
                artifact["asana_candidate_id"]
                == "SC001",
                "Unexpected asana candidate."
            )

            require(
                artifact["correctness_candidate_id"]
                == "CH001",
                "Unexpected correctness candidate."
            )

            require(
                artifact["test_records_analyzed"] == 0,
                "Test isolation violation."
            )

        require(
            policy["preserve_original_argmax"],
            "Argmax preservation policy required."
        )

        for temperature in [
            self.asana_temperature,
            self.correctness_temperature
        ]:

            require(
                np.isfinite(temperature)
                and temperature > 0,
                "Invalid calibration temperature."
            )

        info = (
            integrated_engine.get_model_information()
        )

        require(
            info["raw_predictors"] == 250,
            "Feature schema mismatch."
        )

    # --------------------------------------------------------
    # LOAD FROZEN ARTIFACTS
    # --------------------------------------------------------

    @classmethod
    def load(cls, manifest_path=None):

        if manifest_path is None:
            manifest_path = DEFAULT_MANIFEST

        manifest = read_json(manifest_path)

        require(
            manifest["final_models_frozen"],
            "Model manifest is not frozen."
        )

        require(
            manifest["test_records_analyzed"] == 0,
            "Unexpected test usage in freeze manifest."
        )

        verify_registry(
            manifest["frozen_artifact_sha256"]
        )

        integrated = (
            IntegratedYogaInferenceEngine.load(
                ROOT
                / manifest["integration_manifest_path"]
            )
        )

        calibration = read_json(
            ROOT / manifest["calibration_path"]
        )

        policy = read_json(
            ROOT / manifest["decision_policy_path"]
        )

        return cls(
            integrated,
            calibration,
            policy,
            frozen=True
        )

    # --------------------------------------------------------
    # ASANA-ONLY BATCH PREDICTION
    # --------------------------------------------------------

    def predict_asana_batch(self, X):

        start = time.perf_counter()

        with threadpool_limits(limits=2):

            raw = (
                self.integrated_engine
                .asana_engine
                .predict_batch(
                    X,
                    include_probabilities=True
                )
            )

        calibrated = apply_temperature(
            raw["probabilities"],
            self.asana_temperature
        )

        prepared = prepare_probabilities(
            calibrated
        )

        features = np.asarray(
            raw["available_features"]
        )

        predictions = gate_asana(
            prepared,
            features,
            self.configuration
        )

        return {

            "predicted_ids": predictions,

            "predicted_asanas": np.asarray([

                self.asana_names[value]
                if value >= 0
                else "Uncertain"

                for value in predictions
            ]),

            "raw_predicted_ids":
                np.asarray(raw["predicted_ids"]),

            "raw_probabilities":
                raw["probabilities"],

            "probabilities":
                calibrated,

            "confidence":
                prepared["confidence"],

            "available_features":
                features,

            "abstained":
                predictions == -1,

            "records":
                len(predictions),

            "prediction_coverage":
                float((predictions != -1).mean()),

            "inference_time_seconds":
                time.perf_counter() - start
        }

    # --------------------------------------------------------
    # INTEGRATED BATCH PREDICTION
    # --------------------------------------------------------

    def predict_batch(self, X):

        start = time.perf_counter()

        with threadpool_limits(limits=2):

            raw = (
                self.integrated_engine.predict_batch(
                    X,
                    include_probabilities=True
                )
            )

        features = np.asarray(
            raw["available_features"]
        )

        ap = apply_temperature(
            raw["asana"]["probabilities"],
            self.asana_temperature
        )

        cp = apply_temperature(
            raw["correctness"]["probabilities"],
            self.correctness_temperature
        )

        asana = prepare_probabilities(ap)
        correctness = prepare_probabilities(cp)

        asana_ids = gate_asana(
            asana,
            features,
            self.configuration
        )

        correctness_ids = gate_correctness(
            correctness,
            asana_ids,
            features,
            self.supported_ids,
            self.configuration
        )

        statuses = np.full(
            len(features),
            "prediction_available",
            dtype=object
        )

        statuses[
            correctness_ids == -1
        ] = "low_correctness_confidence"

        statuses[
            ~correctness["eligible"]
        ] = "correctness_probability_unavailable"

        statuses[
            ~np.isin(
                asana_ids,
                self.supported_ids
            )
        ] = "correctness_assessment_unavailable"

        statuses[
            asana_ids == -1
        ] = "asana_uncertain_or_unavailable"

        statuses[
            features
            < self.configuration[
                "minimum_available_features"
            ]
        ] = "insufficient_features"

        elapsed = time.perf_counter() - start

        return {

            "asana_ids": asana_ids,

            "asana_names": np.asarray([

                self.asana_names[value]
                if value >= 0
                else "Uncertain"

                for value in asana_ids
            ]),

            "correctness_ids":
                correctness_ids,

            "correctness_labels": np.asarray([

                "Right" if value == 1

                else "Wrong" if value == 0

                else "Uncertain"

                for value in correctness_ids
            ]),

            "asana_confidence":
                asana["confidence"],

            "correctness_confidence":
                correctness["confidence"],

            "asana_probabilities":
                ap,

            "correctness_probabilities":
                cp,

            "raw_asana_ids":
                raw["asana"]["predicted_ids"],

            "raw_correctness_ids":
                raw["correctness"]["predicted_ids"],

            "available_features":
                features,

            "asana_abstained":
                asana_ids == -1,

            "correctness_abstained":
                correctness_ids == -1,

            "statuses":
                statuses,

            "records":
                len(features),

            "asana_coverage":
                float((asana_ids != -1).mean()),

            "correctness_coverage":
                float(
                    (correctness_ids != -1).mean()
                ),

            "inference_time_seconds":
                elapsed,

            "inference_ms_per_record":
                elapsed * 1000 / len(features),

            "temperature_scaling_applied":
                (
                    self.asana_temperature != 1.0
                    or self.correctness_temperature != 1.0
                ),

            "final_models_frozen":
                self.frozen,

            "clinical_safety_validated":
                False
        }

    # --------------------------------------------------------
    # SINGLE RECORD PREDICTION
    # --------------------------------------------------------

    def predict_one(self, X):

        result = self.predict_batch(X)

        require(
            result["records"] == 1,
            "predict_one requires exactly one record."
        )

        def optional_float(value):

            return (
                float(value)
                if np.isfinite(value)
                else None
            )

        asana_id = int(
            result["asana_ids"][0]
        )

        correctness_id = int(
            result["correctness_ids"][0]
        )

        return {

            "asana_id":
                asana_id,

            "asana_name":
                str(result["asana_names"][0]),

            "asana_confidence":
                optional_float(
                    result["asana_confidence"][0]
                )
                if asana_id >= 0 else None,

            "correctness_id":
                correctness_id,

            "correctness":
                str(
                    result["correctness_labels"][0]
                ),

            "correctness_confidence":
                optional_float(
                    result["correctness_confidence"][0]
                )
                if correctness_id >= 0 else None,

            "right_probability":
                optional_float(
                    result[
                        "correctness_probabilities"
                    ][0, 1]
                )
                if correctness_id >= 0 else None,

            "wrong_probability":
                optional_float(
                    result[
                        "correctness_probabilities"
                    ][0, 0]
                )
                if correctness_id >= 0 else None,

            "available_features":
                int(
                    result["available_features"][0]
                ),

            "total_geometric_features":
                125,

            "asana_abstained":
                asana_id == -1,

            "correctness_abstained":
                correctness_id == -1,

            "status":
                str(result["statuses"][0]),

            "inference_time_ms":
                result["inference_time_seconds"]
                * 1000,

            "temperature_scaling_applied":
                result["temperature_scaling_applied"],

            "final_models_frozen":
                self.frozen,

            "clinical_safety_validated":
                False
        }

    # --------------------------------------------------------
    # MODEL INFORMATION
    # --------------------------------------------------------

    def get_model_information(self):

        return {

            "asana_candidate_id": "SC001",

            "correctness_candidate_id": "CH001",

            "asana_classes":
                self.asana_names,

            "correctness_classes":
                ["Wrong", "Right"],

            "asana_temperature":
                self.asana_temperature,

            "correctness_temperature":
                self.correctness_temperature,

            "selected_configuration":
                self.configuration,

            "supported_asanas": [

                self.asana_names[index]

                for index in self.supported_ids
            ],

            "reference_only_asanas":
                self.reference_only_asanas,

            "raw_predictors": 250,

            "geometric_features": 125,

            "availability_masks": 125,

            "maximum_threads": 2,

            "final_models_frozen":
                self.frozen,

            "clinical_safety_validated":
                False
        }
