
"""
Phase 11.8: Preliminary Webcam Inference Engine.

Reuses existing trained models and frozen feature extraction.

No classifier fitting.
No preprocessing fitting.
No test dataset access.
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from feature_extraction_adapter import (
    CompleteFeatureExtractor
)

from integrated_yoga_inference_engine import (
    IntegratedYogaInferenceEngine
)

from correctness_cv_engine import (
    require,
    read_json,
    sha256_file
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

POSE_MODEL_PATH = PROJECT_ROOT / (
    "models/mediapipe/pose_landmarker_full.task"
)

SERIALIZATION_DIR = PROJECT_ROOT / (
    "results/reports/correctness/serialization"
)

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21),
    (17, 19),
    (12, 14), (14, 16),
    (16, 18), (16, 20), (16, 22),
    (18, 20),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28),
    (28, 30), (30, 32), (28, 32)
]


def verify_webcam_prerequisites():

    summary = read_json(
        SERIALIZATION_DIR
        / "correctness_serialization_summary.json"
    )

    handover = read_json(
        SERIALIZATION_DIR
        / "correctness_serialization_handover.json"
    )

    checks = {
        "Correct previous phase":
            str(summary["phase"]) == "11.7",

        "Serialization completed":
            summary["correctness_serialization_completed"],

        "Integrated inference validated":
            summary["integrated_inference_validated"],

        "Ready for Phase 11.8":
            summary["ready_for_phase_11_8"],

        "Correct handover destination":
            handover["destination_phase"] == "11.8",

        "All previous integrity checks passed":
            summary["integrity_checks_total"]
            == summary["integrity_checks_passed"],

        "All previous inference tests passed":
            summary["inference_tests_passed"]
            == summary["inference_tests_total"],

        "955 correctness predictions reproduced":
            summary["validation_predictions_reproduced"]
            == 955,

        "955 asana predictions reproduced":
            summary["asana_predictions_reproduced"]
            == 955,

        "Correct asana candidate":
            summary["asana_candidate_id"] == "SC001",

        "Correct correctness candidate":
            summary["correctness_candidate_id"] == "CH001",

        "No additional serialization fits":
            summary["additional_classifier_fits"] == 0,

        "Test dataset remains reserved":
            summary["test_records_analyzed"] == 0,

        "MediaPipe model exists":
            POSE_MODEL_PATH.is_file()
    }

    for name, passed in checks.items():

        print(
            "[PASS]" if passed else "[FAIL]",
            name,
            flush=True
        )

        require(bool(passed), name)

    for registry in [
        summary["source_code_sha256"],
        summary["output_report_sha256"],
        summary["model_artifact_sha256"]
    ]:

        for filename, expected_hash in registry.items():

            path = PROJECT_ROOT / filename

            require(
                path.is_file()
                and sha256_file(path) == expected_hash,
                f"Artifact verification failed: {filename}"
            )

    print("[PASS] Serialization artifacts verified")

    return summary, handover


class PreliminaryWebcamEngine:

    def __init__(self):

        self.summary, self.handover = (
            verify_webcam_prerequisites()
        )

        self.inference_engine = (
            IntegratedYogaInferenceEngine.load()
        )

        self.feature_extractor = (
            CompleteFeatureExtractor()
        )

        self.last_timestamp_ms = -1

        self.start_time = time.perf_counter()

        self.closed = False

        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(POSE_MODEL_PATH),
                delegate=python.BaseOptions.Delegate.CPU
            ),

            running_mode=vision.RunningMode.VIDEO,

            num_poses=1,

            min_pose_detection_confidence=0.5,

            min_pose_presence_confidence=0.5,

            min_tracking_confidence=0.5,

            output_segmentation_masks=False
        )

        self.landmarker = (
            vision.PoseLandmarker.create_from_options(
                options
            )
        )

    # ========================================================
    # TIMESTAMP MANAGEMENT
    # ========================================================

    def get_timestamp_ms(self):

        timestamp = int(
            (time.perf_counter() - self.start_time)
            * 1000
        )

        timestamp = max(
            timestamp,
            self.last_timestamp_ms + 1
        )

        self.last_timestamp_ms = timestamp

        return timestamp

    # ========================================================
    # LANDMARK CONVERSION
    # ========================================================

    @staticmethod
    def landmarks_to_array(landmarks):

        require(
            len(landmarks) == 33,
            "Expected exactly 33 landmarks."
        )

        values = []

        for landmark in landmarks:

            visibility = getattr(
                landmark,
                "visibility",
                None
            )

            presence = getattr(
                landmark,
                "presence",
                None
            )

            values.append([
                landmark.x,
                landmark.y,
                landmark.z,

                visibility
                if visibility is not None
                else np.nan,

                presence
                if presence is not None
                else np.nan
            ])

        return np.asarray(
            values,
            dtype=np.float64
        )

    # ========================================================
    # EMPTY PREDICTION
    # ========================================================

    @staticmethod
    def empty_prediction(status):

        return {
            "asana_id": -1,
            "asana_name": None,
            "asana_confidence": None,
            "asana_abstained": True,
            "correctness_id": -1,
            "correctness": "Unavailable",
            "correctness_confidence": None,
            "wrong_probability": None,
            "right_probability": None,
            "correctness_abstained": True,
            "available_features": 0,
            "total_geometric_features": 125,
            "feature_availability_percentage": 0.0,
            "inference_time_ms": 0.0,
            "status": status,
            "probabilities_are_calibrated": False,
            "clinical_safety_validated": False
        }

    # ========================================================
    # PROCESS SINGLE WEBCAM FRAME
    # ========================================================

    def process_frame(self, frame):

        require(
            not self.closed,
            "Webcam engine has already been closed."
        )

        require(
            frame is not None
            and frame.ndim == 3
            and frame.shape[2] == 3,
            "Invalid webcam frame."
        )

        start = time.perf_counter()

        height, width = frame.shape[:2]

        # Do not mirror the input before feature extraction.

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_frame)
        )

        pose_start = time.perf_counter()

        pose_result = self.landmarker.detect_for_video(
            mp_image,
            self.get_timestamp_ms()
        )

        pose_ms = (
            time.perf_counter() - pose_start
        ) * 1000

        # ----------------------------------------------------
        # NO PERSON DETECTED
        # ----------------------------------------------------

        if not pose_result.pose_landmarks:

            return {
                "pose_detected": False,
                "landmarks": None,

                "prediction":
                    self.empty_prediction(
                        "no_pose_detected"
                    ),

                "mediapipe_ms": pose_ms,
                "feature_extraction_ms": 0.0,
                "model_inference_ms": 0.0,

                "total_processing_ms":
                    (time.perf_counter() - start)
                    * 1000
            }

        image_landmarks = (
            self.landmarks_to_array(
                pose_result.pose_landmarks[0]
            )
        )

        # Preserve missing world landmarks as unavailable.

        if not pose_result.pose_world_landmarks:

            return {
                "pose_detected": True,

                "landmarks": image_landmarks,

                "prediction":
                    self.empty_prediction(
                        "world_landmarks_unavailable"
                    ),

                "mediapipe_ms": pose_ms,
                "feature_extraction_ms": 0.0,
                "model_inference_ms": 0.0,

                "total_processing_ms":
                    (time.perf_counter() - start)
                    * 1000
            }

        world_landmarks = (
            self.landmarks_to_array(
                pose_result.pose_world_landmarks[0]
            )
        )

        # ----------------------------------------------------
        # FROZEN FEATURE EXTRACTION
        # ----------------------------------------------------

        feature_start = time.perf_counter()

        features = self.feature_extractor.extract(
            image_landmarks=image_landmarks,
            world_landmarks=world_landmarks,
            width=width,
            height=height
        )

        vector = np.asarray(
            features["feature_vector"],
            dtype=np.float64
        ).reshape(-1)

        require(
            vector.shape == (250,),
            "Frozen feature vector must contain 250 values."
        )

        require(
            int(vector[125:].sum())
            == int(features["available_features"]),
            "Feature availability mismatch."
        )

        feature_ms = (
            time.perf_counter() - feature_start
        ) * 1000

        # ----------------------------------------------------
        # INTEGRATED ML INFERENCE
        # ----------------------------------------------------

        model_start = time.perf_counter()

        prediction = (
            self.inference_engine.predict_one(vector)
        )

        model_ms = (
            time.perf_counter() - model_start
        ) * 1000

        return {
            "pose_detected": True,

            "landmarks": image_landmarks,

            "prediction": prediction,

            "mediapipe_ms": pose_ms,

            "feature_extraction_ms": feature_ms,

            "model_inference_ms": model_ms,

            "total_processing_ms":
                (time.perf_counter() - start)
                * 1000
        }

    # ========================================================
    # DRAW BODY SKELETON
    # ========================================================

    @staticmethod
    def draw_skeleton(frame, landmarks):

        if landmarks is None:

            return frame

        height, width = frame.shape[:2]

        points = {}

        for index, landmark in enumerate(landmarks):

            x, y, z, visibility, presence = landmark

            valid = (
                np.isfinite(landmark).all()
                and 0.5 <= visibility <= 1.0
                and 0.5 <= presence <= 1.0
                and 0 <= x <= 1
                and 0 <= y <= 1
            )

            if valid:

                points[index] = (
                    min(width - 1, int(x * width)),
                    min(height - 1, int(y * height))
                )

        for first, second in POSE_CONNECTIONS:

            if first in points and second in points:

                cv2.line(
                    frame,
                    points[first],
                    points[second],
                    (0, 220, 0),
                    2,
                    cv2.LINE_AA
                )

        for point in points.values():

            cv2.circle(
                frame,
                point,
                3,
                (0, 255, 255),
                -1,
                cv2.LINE_AA
            )

        return frame

    # ========================================================
    # RESOURCE CLEANUP
    # ========================================================

    def close(self):

        if not self.closed:

            self.landmarker.close()

            self.closed = True
