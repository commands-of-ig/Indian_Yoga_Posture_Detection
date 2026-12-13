"""
Phase 12.8
Comparative preliminary and optimized yoga inference.

Uses existing trained models.
No fitting or threshold optimization.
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

from integrated_yoga_inference_engine import (
    IntegratedYogaInferenceEngine
)

from probability_calibration_engine import (
    apply_temperature
)

from decision_threshold_engine import (
    validate_configuration,
    prepare_probabilities,
    gate_asana,
    gate_correctness
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models/optimized"

COMPLETION = (
    ROOT / "results/reports/optimization/completion"
)

ASANA_CLASSES = [
    "Anantasana",
    "Ardhakati Chakrasana",
    "Bhujangasana",
    "Kati Chakrasana",
    "Marjariasana",
    "Parvatasana",
    "Sarvangasana",
    "Tadasana",
    "Vajrasana",
    "Viparita Karani"
]

CORRECTNESS_CLASSES = ["Wrong", "Right"]


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def read_json(path):

    with Path(path).open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


def sha256_file(path):

    with Path(path).open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def verify_hash(path, expected):

    require(
        path.is_file(),
        f"Missing artifact: {path}"
    )

    require(
        sha256_file(path) == expected,
        f"Artifact hash mismatch: {path}"
    )


def scalar(value):

    return np.asarray(value).reshape(-1)[0].item()


def safe_float(value):

    value = float(value)

    return value if np.isfinite(value) else None


class ComparativeYogaInference:

    def __init__(self):

        self.summary_path = (
            COMPLETION
            / "model_optimization_completion_summary.json"
        )

        self.handover_path = (
            COMPLETION
            / "posture_correction_handover.json"
        )

        self.calibration_path = (
            MODEL_DIR
            / "probability_calibration_parameters.json"
        )

        self.policy_path = (
            MODEL_DIR
            / "optimized_decision_policy.json"
        )

        self.summary = read_json(self.summary_path)

        self.handover = read_json(self.handover_path)

        require(
            self.summary["phase12_completed"],
            "Phase 12.7 must be completed first."
        )

        require(
            self.summary["final_models_frozen"],
            "Final models are not frozen."
        )

        require(
            self.summary["final_test_evaluation_completed"],
            "Final held-out evaluation is incomplete."
        )

        self.registry = {}

        for registry_name in [
            "protected_artifact_sha256",
            "source_code_sha256",
            "output_artifact_sha256"
        ]:

            for name, digest in self.summary[
                registry_name
            ].items():

                if name in self.registry:

                    require(
                        self.registry[name] == digest,
                        f"Conflicting hashes: {name}"
                    )

                self.registry[name] = digest

        # Phase 12.8 local MediaPipe integrity baseline.
        # This digest was observed on the installed model; it is not
        # independently authenticated historical Phase 6 evidence.
        pose_model_relative = "models/mediapipe/pose_landmarker_full.task"
        expected_pose_hash = (
            "5134a3aad27a58b93da0088d431f366da"
            "362b44e3ccfbe3462b3827a839011b1"
        )
        if pose_model_relative in self.registry:
            require(
                self.registry[pose_model_relative].lower() == expected_pose_hash,
                "Conflicting MediaPipe artifact hash."
            )

        verify_hash(ROOT / pose_model_relative, expected_pose_hash)
        self.registry[pose_model_relative] = expected_pose_hash
        print("[PASS] MediaPipe model registered and verified")

        self.verify_registered(self.handover_path)

        self.verify_registered(self.calibration_path)

        self.verify_registered(self.policy_path)

        self.calibration = read_json(
            self.calibration_path
        )

        self.policy = read_json(
            self.policy_path
        )

        require(
            self.policy["asana_candidate_id"] == "SC001",
            "Unexpected asana candidate."
        )

        require(
            self.policy["correctness_candidate_id"] == "CH001",
            "Unexpected correctness candidate."
        )

        require(
            self.calibration["asana_candidate_id"] == "SC001",
            "Calibration candidate mismatch."
        )

        require(
            self.calibration["correctness_candidate_id"] == "CH001",
            "Calibration candidate mismatch."
        )

        require(
            self.policy["asana_class_names"] == ASANA_CLASSES,
            "Asana encoding mismatch."
        )

        require(
            self.policy["correctness_target_encoding"]
            == {"Wrong": 0, "Right": 1},
            "Correctness encoding mismatch."
        )

        self.configuration = self.policy[
            "selected_configuration"
        ]

        validate_configuration(self.configuration)

        self.supported_ids = [
            int(value)
            for value in self.policy[
                "supported_asana_ids"
            ]
        ]

        self.provisional_policy = self.summary[
            "provisional_policy"
        ]

        self.asana_temperature = self.get_temperature(
            "asana"
        )

        self.correctness_temperature = self.get_temperature(
            "correctness"
        )

        self.verify_frozen_model_artifacts()

        self.base = IntegratedYogaInferenceEngine.load()

        print("[PASS] Existing integrated models loaded")

        print("[PASS] Registered calibration verified")

        print("[PASS] Registered decision policy verified")

        print(
            "Asana temperature:",
            self.asana_temperature
        )

        print(
            "Correctness temperature:",
            self.correctness_temperature
        )

        print(
            "Frozen configuration:",
            self.configuration
        )

        print(
            "Provisional policy:",
            self.provisional_policy
        )

    def verify_registered(self, path):

        relative = path.resolve().relative_to(
            ROOT.resolve()
        ).as_posix()

        require(
            relative in self.registry,
            f"Unregistered artifact: {relative}"
        )

        verify_hash(
            path,
            self.registry[relative]
        )

    def verify_frozen_model_artifacts(self):

        # Verify model and inference-related artifacts,
        # without repeatedly hashing the complete dataset.

        count = 0

        for filename, digest in self.registry.items():

            if filename.startswith(
                ("models/", "src/")
            ):

                verify_hash(
                    ROOT / filename,
                    digest
                )

                count += 1

        require(
            count > 0,
            "No registered model artifacts."
        )

        asana_path = (
            ROOT
            / "models/asana/asana_candidate_SC001.joblib"
        )

        correctness_path = (
            ROOT
            / "models/correctness/correctness_candidate_CH001.joblib"
        )

        self.verify_registered(asana_path)

        self.verify_registered(correctness_path)

        verify_hash(
            asana_path,
            self.policy["asana_model_sha256"]
        )

        verify_hash(
            correctness_path,
            self.policy["correctness_model_sha256"]
        )

        verify_hash(
            self.calibration_path,
            self.policy["calibration_parameters_sha256"]
        )

        self.verify_registered(
            ROOT
            / "models/correctness/integrated_yoga_model_manifest.json"
        )

        print(
            f"[PASS] {count} model/source artifacts verified"
        )

    def get_temperature(self, task):

        configuration = self.calibration[task]

        method = configuration["method"]

        if method == "uncalibrated":

            return 1.0

        require(
            method == "temperature_scaling",
            f"Unsupported calibration method: {method}"
        )

        temperature = float(
            configuration["temperature"]
        )

        require(
            np.isfinite(temperature)
            and temperature > 0,
            "Invalid calibration temperature."
        )

        return temperature

    def predict(self, feature_vector):

        start = time.perf_counter()

        X = np.asarray(
            feature_vector,
            dtype=np.float64
        ).reshape(1, -1)

        require(
            X.shape == (1, 250),
            f"Unexpected input shape: {X.shape}"
        )

        base_start = time.perf_counter()

        result = self.base.predict_batch(
            X,
            include_probabilities=True
        )

        base_ms = (
            time.perf_counter() - base_start
        ) * 1000

        asana = result["asana"]

        correctness = result["correctness"]

        available = int(
            scalar(result["available_features"])
        )

        features = np.array(
            [available],
            dtype=int
        )

        raw_asana = np.asarray(
            asana["probabilities"],
            dtype=float
        )

        raw_correctness = np.asarray(
            correctness["probabilities"],
            dtype=float
        )

        require(
            raw_asana.shape == (1, 10),
            "Invalid asana probability shape."
        )

        require(
            raw_correctness.shape == (1, 2),
            "Invalid correctness probability shape."
        )

        base_asana_id = int(
            scalar(asana["predicted_ids"])
        )

        base_correctness_id = int(
            scalar(correctness["predicted_ids"])
        )

        calibration_start = time.perf_counter()

        calibrated_asana = apply_temperature(
            raw_asana,
            self.asana_temperature
        )

        calibrated_correctness = apply_temperature(
            raw_correctness,
            self.correctness_temperature
        )

        prepared_asana = prepare_probabilities(
            calibrated_asana
        )

        prepared_correctness = prepare_probabilities(
            calibrated_correctness
        )

        optimized_asana_id = int(
            scalar(
                gate_asana(
                    prepared_asana,
                    features,
                    self.configuration
                )
            )
        )

        optimized_correctness_id = int(
            scalar(
                gate_correctness(
                    prepared_correctness,
                    np.array([optimized_asana_id]),
                    features,
                    self.supported_ids,
                    self.configuration
                )
            )
        )

        # Calibration and gating must not silently
        # change the underlying predicted class.

        require(
            optimized_asana_id == -1
            or optimized_asana_id == base_asana_id,
            "Optimized asana argmax changed unexpectedly."
        )

        require(
            optimized_correctness_id == -1
            or optimized_correctness_id
            == base_correctness_id,
            "Optimized correctness argmax changed."
        )

        minimum_features = int(
            self.configuration[
                "minimum_available_features"
            ]
        )

        if available < minimum_features:

            status = "insufficient_features"

        elif optimized_asana_id == -1:

            status = "asana_uncertain"

        elif optimized_asana_id not in self.supported_ids:

            status = "correctness_unsupported"

        elif optimized_correctness_id == -1:

            status = "correctness_uncertain"

        else:

            status = "prediction_available"

        if optimized_correctness_id >= 0:

            optimized_correctness = (
                CORRECTNESS_CLASSES[
                    optimized_correctness_id
                ]
            )

        elif status == "correctness_unsupported":

            optimized_correctness = "Unavailable"

        else:

            optimized_correctness = "Uncertain"

        calibration_ms = (
            time.perf_counter() - calibration_start
        ) * 1000

        return {

            "available_features": available,

            "feature_availability_percentage":
                available / 125 * 100,

            "base_asana_id": base_asana_id,

            "base_asana":
                ASANA_CLASSES[base_asana_id]
                if base_asana_id >= 0
                else "Uncertain",

            "base_asana_confidence":
                safe_float(
                    scalar(asana["confidence"])
                ),

            "base_correctness_id":
                base_correctness_id,

            "base_correctness":
                CORRECTNESS_CLASSES[
                    base_correctness_id
                ]
                if base_correctness_id >= 0
                else "Unavailable",

            "base_correctness_confidence":
                safe_float(
                    scalar(correctness["confidence"])
                ),

            "optimized_asana_id":
                optimized_asana_id,

            "optimized_asana":
                ASANA_CLASSES[optimized_asana_id]
                if optimized_asana_id >= 0
                else "Uncertain",

            "optimized_asana_confidence":
                safe_float(
                    scalar(
                        prepared_asana["confidence"]
                    )
                ),

            "optimized_correctness_id":
                optimized_correctness_id,

            "optimized_correctness":
                optimized_correctness,

            "optimized_correctness_confidence":
                safe_float(
                    scalar(
                        prepared_correctness["confidence"]
                    )
                ),

            "raw_wrong_probability":
                safe_float(raw_correctness[0, 0]),

            "raw_right_probability":
                safe_float(raw_correctness[0, 1]),

            "calibrated_wrong_probability":
                safe_float(
                    calibrated_correctness[0, 0]
                ),

            "calibrated_right_probability":
                safe_float(
                    calibrated_correctness[0, 1]
                ),

            "asana_abstained":
                optimized_asana_id == -1,

            "correctness_abstained":
                optimized_correctness_id == -1,

            "status": status,

            "base_inference_ms": base_ms,

            "calibration_and_gating_ms":
                calibration_ms,

            "comparative_inference_ms":
                (time.perf_counter() - start) * 1000,

            "provisional_policy":
                self.provisional_policy,

            "clinical_safety_validated": False
        }
