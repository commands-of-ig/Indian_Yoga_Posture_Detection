"""
Phase 12.9.2 - Adaptive MediaPipe Pose Recovery Engine.
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

from feature_extraction_adapter import CompleteFeatureExtractor


ROOT = Path(__file__).resolve().parents[1]

POSE_MODEL = (
    ROOT / "models/mediapipe/pose_landmarker_full.task"
)

METHODS = {
    "PR001": "Original",
    "PR002": "Aspect-preserving upscaling",
    "PR003": "CLAHE contrast enhancement"
}

TOTAL_FEATURES = 125


class AdaptivePoseRecovery:

    def __init__(self):

        if not POSE_MODEL.is_file():
            raise FileNotFoundError(POSE_MODEL)

        cv2.setNumThreads(2)

        self.extractor = CompleteFeatureExtractor()

        self.clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(POSE_MODEL),
                delegate=mp.tasks.BaseOptions.Delegate.CPU
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False
        )

        self.detector = (
            mp.tasks.vision.PoseLandmarker
            .create_from_options(options)
        )

        self.inference_calls = 0

    # ======================================================
    # IMAGE VALIDATION
    # ======================================================

    @staticmethod
    def validate_image(image):

        if image is None:
            raise ValueError("Image is empty.")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image.")

        if image.dtype != np.uint8:
            raise ValueError("Expected uint8 image.")

        if image.shape[0] < 16 or image.shape[1] < 16:
            raise ValueError("Image dimensions are too small.")

    # ======================================================
    # RECOVERY METHOD 1: ORIGINAL IMAGE
    # ======================================================

    def original(self, image):

        return image

    # ======================================================
    # RECOVERY METHOD 2: UPSCALING
    # ======================================================

    def upscale(self, image):

        height, width = image.shape[:2]

        longest_side = max(height, width)

        target_side = min(
            longest_side * 1.5,
            960
        )

        scale = max(
            1.0,
            target_side / longest_side
        )

        if scale <= 1.0:
            return image

        new_width = max(
            1,
            round(width * scale)
        )

        new_height = max(
            1,
            round(height * scale)
        )

        return cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_LINEAR
        )

    # ======================================================
    # RECOVERY METHOD 3: CLAHE
    # ======================================================

    def enhance_contrast(self, image):

        lab = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2LAB
        )

        lightness, a, b = cv2.split(lab)

        enhanced_lightness = self.clahe.apply(
            lightness
        )

        enhanced = cv2.merge([
            enhanced_lightness,
            a,
            b
        ])

        return cv2.cvtColor(
            enhanced,
            cv2.COLOR_LAB2BGR
        )

    # ======================================================
    # APPLY RECOVERY METHOD
    # ======================================================

    def transform(self, image, method_id):

        self.validate_image(image)

        if method_id == "PR001":
            return self.original(image)

        if method_id == "PR002":
            return self.upscale(image)

        if method_id == "PR003":
            return self.enhance_contrast(image)

        raise ValueError(
            f"Unknown recovery method: {method_id}"
        )

    # ======================================================
    # LANDMARK RELIABILITY
    # ======================================================

    @staticmethod
    def landmark_reliability(landmarks):

        reliable = []

        for landmark in landmarks:

            values = [
                landmark.x,
                landmark.y,
                landmark.z,
                landmark.visibility,
                landmark.presence
            ]

            valid = (
                np.isfinite(values).all()
                and 0.5 <= landmark.visibility <= 1.0
                and 0.5 <= landmark.presence <= 1.0
            )

            reliable.append(bool(valid))

        return np.asarray(
            reliable,
            dtype=bool
        )

    # ======================================================
    # POSE DETECTION AND FEATURE EXTRACTION
    # ======================================================

    def detect(self, image, method_id="PR001"):

        total_start = time.perf_counter()

        transform_start = time.perf_counter()

        processed = self.transform(
            image,
            method_id
        )

        transform_ms = (
            time.perf_counter() - transform_start
        ) * 1000

        height, width = processed.shape[:2]

        rgb = cv2.cvtColor(
            processed,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb)
        )

        detection_start = time.perf_counter()

        result = self.detector.detect(
            mp_image
        )

        self.inference_calls += 1

        detection_ms = (
            time.perf_counter() - detection_start
        ) * 1000

        output = {
            "method_id": method_id,
            "method_name": METHODS[method_id],
            "image_width": width,
            "image_height": height,
            "pose_detected": False,
            "reliable_image_landmarks": 0,
            "reliable_world_landmarks": 0,
            "available_features": 0,
            "feature_availability_pct": 0.0,
            "feature_vector": None,
            "image_landmarks": None,
            "world_landmarks": None,
            "transform_ms": float(transform_ms),
            "mediapipe_ms": float(detection_ms),
            "feature_extraction_ms": 0.0,
            "total_processing_ms": 0.0,
            "status": "no_pose_detected"
        }

        if not result.pose_landmarks:

            output["total_processing_ms"] = (
                time.perf_counter() - total_start
            ) * 1000

            return output

        output["pose_detected"] = True

        if not result.pose_world_landmarks:

            output["status"] = "missing_world_landmarks"

            output["total_processing_ms"] = (
                time.perf_counter() - total_start
            ) * 1000

            return output

        image_landmarks = result.pose_landmarks[0]

        world_landmarks = result.pose_world_landmarks[0]

        output["image_landmarks"] = image_landmarks
        output["world_landmarks"] = world_landmarks

        output["reliable_image_landmarks"] = int(
            self.landmark_reliability(
                image_landmarks
            ).sum()
        )

        output["reliable_world_landmarks"] = int(
            self.landmark_reliability(
                world_landmarks
            ).sum()
        )

        feature_start = time.perf_counter()

        extracted = self.extractor.extract(
            np.asarray([
                [
                    lm.x,
                    lm.y,
                    lm.z,
                    lm.visibility,
                    lm.presence
                ]
                for lm in image_landmarks
            ], dtype=np.float64),
            np.asarray([
                [
                    lm.x,
                    lm.y,
                    lm.z,
                    lm.visibility,
                    lm.presence
                ]
                for lm in world_landmarks
            ], dtype=np.float64),
            width,
            height
        )

        feature_ms = (
            time.perf_counter() - feature_start
        ) * 1000

        available = int(
            extracted["available_features"]
        )

        if not 0 <= available <= TOTAL_FEATURES:

            raise RuntimeError(
                "Invalid feature availability."
            )

        output.update({
            "available_features": available,
            "feature_availability_pct": (
                available / TOTAL_FEATURES * 100
            ),
            "feature_vector": extracted["feature_vector"],
            "feature_extraction_ms": float(feature_ms),
            "status": (
                "features_available"
                if available > 0
                else "no_available_features"
            )
        })

        output["total_processing_ms"] = (
            time.perf_counter() - total_start
        ) * 1000

        return output

    # ======================================================
    # ADAPTIVE RECOVERY EXPERIMENT
    # ======================================================

    def evaluate_methods(self, image):

        outputs = []

        for method_id in METHODS:

            output = self.detect(
                image,
                method_id
            )

            outputs.append(output)

        return outputs

    # ======================================================
    # RESOURCE MANAGEMENT
    # ======================================================

    def close(self):

        if self.detector is not None:

            self.detector.close()

            self.detector = None

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()