"""
Phase 6B: MediaPipe Pose Recovery Engine

Supports:
- Image rotation
- Image padding
- Detection confidence adjustment
- Inverse coordinate transformation
- Preliminary landmark quality assessment
"""

import cv2
import numpy as np
import mediapipe as mp

from PIL import Image, ImageOps

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from config import (
    POSE_RECOVERY_MODEL_PATH,
    RECOVERY_EXPECTED_LANDMARKS,
    RECOVERY_MIN_RELIABLE_LANDMARKS,
    RECOVERY_VISIBILITY_THRESHOLD,
    RECOVERY_PRESENCE_THRESHOLD,
)


class PoseRecovery:

    def __init__(self):

        self.detectors = {}

        if not POSE_RECOVERY_MODEL_PATH.exists():

            raise FileNotFoundError(
                POSE_RECOVERY_MODEL_PATH
            )

    def get_detector(self, confidence):

        confidence = float(confidence)

        if confidence not in self.detectors:

            options = vision.PoseLandmarkerOptions(

                base_options=BaseOptions(
                    model_asset_path=str(
                        POSE_RECOVERY_MODEL_PATH
                    )
                ),

                running_mode=vision.RunningMode.IMAGE,

                num_poses=1,

                min_pose_detection_confidence=confidence,

                min_pose_presence_confidence=confidence,

                min_tracking_confidence=0.5,

                output_segmentation_masks=False
            )

            self.detectors[confidence] = (
                vision.PoseLandmarker
                .create_from_options(options)
            )

        return self.detectors[confidence]

    @staticmethod
    def load_image(image_path):

        with Image.open(image_path) as image:

            image = ImageOps.exif_transpose(
                image
            ).convert("RGB")

            return np.array(image)

    @staticmethod
    def transform_image(
        image,
        rotation,
        padding_ratio
    ):

        height, width = image.shape[:2]

        rotation = int(rotation)

        if rotation == 0:

            rotated = image.copy()

            matrix = np.array(
                [[1, 0, 0],
                 [0, 1, 0]],
                dtype=np.float64
            )

        elif rotation == 90:

            rotated = cv2.rotate(
                image,
                cv2.ROTATE_90_CLOCKWISE
            )

            matrix = np.array(
                [[0, -1, height - 1],
                 [1, 0, 0]],
                dtype=np.float64
            )

        elif rotation == 180:

            rotated = cv2.rotate(
                image,
                cv2.ROTATE_180
            )

            matrix = np.array(
                [[-1, 0, width - 1],
                 [0, -1, height - 1]],
                dtype=np.float64
            )

        elif rotation == 270:

            rotated = cv2.rotate(
                image,
                cv2.ROTATE_90_COUNTERCLOCKWISE
            )

            matrix = np.array(
                [[0, 1, 0],
                 [-1, 0, width - 1]],
                dtype=np.float64
            )

        else:

            raise ValueError(
                f"Unsupported rotation: {rotation}"
            )

        rotated_height, rotated_width = (
            rotated.shape[:2]
        )

        pad_x = int(
            rotated_width * padding_ratio
        )

        pad_y = int(
            rotated_height * padding_ratio
        )

        transformed = cv2.copyMakeBorder(

            rotated,

            pad_y,
            pad_y,
            pad_x,
            pad_x,

            borderType=cv2.BORDER_CONSTANT,

            value=(114, 114, 114)
        )

        matrix[0, 2] += pad_x

        matrix[1, 2] += pad_y

        inverse_matrix = (
            cv2.invertAffineTransform(matrix)
        )

        metadata = {

            "original_width": width,

            "original_height": height,

            "transformed_width":
                transformed.shape[1],

            "transformed_height":
                transformed.shape[0],

            "inverse_matrix": inverse_matrix,

            "rotation_matrix": matrix[:, :2],

            "rotation": rotation,

            "padding_ratio": padding_ratio
        }

        return transformed, metadata

    @staticmethod
    def landmarks_to_array(landmarks):

        return np.asarray(

            [
                [
                    landmark.x,
                    landmark.y,
                    landmark.z,
                    landmark.visibility,
                    landmark.presence
                ]

                for landmark in landmarks
            ],

            dtype=np.float64
        )

    @staticmethod
    def restore_normalized_landmarks(
        landmarks,
        metadata
    ):

        restored = landmarks.copy()

        transformed_width = metadata[
            "transformed_width"
        ]

        transformed_height = metadata[
            "transformed_height"
        ]

        original_width = metadata[
            "original_width"
        ]

        original_height = metadata[
            "original_height"
        ]

        coordinates = landmarks[:, :2].copy()

        coordinates[:, 0] *= transformed_width

        coordinates[:, 1] *= transformed_height

        homogeneous = np.column_stack(

            [
                coordinates,
                np.ones(len(coordinates))
            ]
        )

        original_coordinates = (

            homogeneous

            @ metadata["inverse_matrix"].T
        )

        restored[:, 0] = (

            original_coordinates[:, 0]

            / original_width
        )

        restored[:, 1] = (

            original_coordinates[:, 1]

            / original_height
        )

        # MediaPipe normalized z uses a scale
        # approximately comparable to image x.

        restored[:, 2] *= (

            transformed_width

            / original_width
        )

        return restored

    @staticmethod
    def restore_world_landmarks(
        landmarks,
        metadata
    ):

        restored = landmarks.copy()

        inverse_rotation = np.linalg.inv(
            metadata["rotation_matrix"]
        )

        restored[:, :2] = (

            landmarks[:, :2]

            @ inverse_rotation.T
        )

        # In-plane rotation does not change
        # the camera depth axis.

        return restored

    @staticmethod
    def assess_quality(normalized, world):

        expected_shape = (
            RECOVERY_EXPECTED_LANDMARKS,
            5
        )

        if normalized.shape != expected_shape:

            return {
                "accepted": False,
                "reason": "invalid_normalized_shape"
            }

        if world.shape != expected_shape:

            return {
                "accepted": False,
                "reason": "invalid_world_shape"
            }

        if not (

            np.isfinite(normalized).all()

            and np.isfinite(world).all()
        ):

            return {
                "accepted": False,
                "reason": "non_finite_landmarks"
            }

        visibility = normalized[:, 3]

        presence = normalized[:, 4]

        if (

            (visibility < 0).any()

            or (visibility > 1).any()

            or (presence < 0).any()

            or (presence > 1).any()
        ):

            return {
                "accepted": False,
                "reason": "invalid_confidence_values"
            }

        reliable = (

            (visibility >= RECOVERY_VISIBILITY_THRESHOLD)

            &

            (presence >= RECOVERY_PRESENCE_THRESHOLD)
        )

        reliable_count = int(reliable.sum())

        mean_visibility = float(
            visibility.mean()
        )

        mean_presence = float(
            presence.mean()
        )

        # Shoulders and hips

        torso_indices = [11, 12, 23, 24]

        reliable_torso = int(

            reliable[torso_indices].sum()
        )

        # Check reliable landmarks against
        # the original image boundaries.

        in_frame = (

            (normalized[:, 0] >= 0)

            & (normalized[:, 0] <= 1)

            & (normalized[:, 1] >= 0)

            & (normalized[:, 1] <= 1)
        )

        reliable_in_frame = int(

            (reliable & in_frame).sum()
        )

        # Reject collapsed skeletal geometry.

        torso = world[torso_indices, :3]

        shoulder_center = (
            torso[0] + torso[1]
        ) / 2

        hip_center = (
            torso[2] + torso[3]
        ) / 2

        torso_length = float(

            np.linalg.norm(
                shoulder_center - hip_center
            )
        )

        accepted = (

            reliable_count
            >= RECOVERY_MIN_RELIABLE_LANDMARKS

            and reliable_torso >= 3

            and reliable_in_frame
            >= RECOVERY_MIN_RELIABLE_LANDMARKS

            and torso_length > 0.001
        )

        quality_score = float(

            0.4 * mean_visibility

            + 0.3 * mean_presence

            + 0.3 * (
                reliable_count
                / RECOVERY_EXPECTED_LANDMARKS
            )
        )

        return {

            "accepted": bool(accepted),

            "reason": (
                "accepted"
                if accepted
                else "quality_threshold_failed"
            ),

            "mean_visibility": mean_visibility,

            "mean_presence": mean_presence,

            "reliable_landmarks": reliable_count,

            "reliable_torso_landmarks":
                reliable_torso,

            "reliable_in_frame":
                reliable_in_frame,

            "torso_length": torso_length,

            "quality_score": quality_score
        }

    def recover(
        self,
        image,
        rotation=0,
        padding_ratio=0.0,
        confidence=0.5
    ):

        transformed, metadata = (
            self.transform_image(

                image,

                rotation,

                padding_ratio
            )
        )

        mp_image = mp.Image(

            image_format=mp.ImageFormat.SRGB,

            data=np.ascontiguousarray(
                transformed
            )
        )

        detector = self.get_detector(
            confidence
        )

        result = detector.detect(mp_image)

        if not result.pose_landmarks:

            return {

                "detected": False,

                "accepted": False,

                "reason": "no_pose_detected"
            }

        if not result.pose_world_landmarks:

            return {

                "detected": True,

                "accepted": False,

                "reason": "no_world_landmarks"
            }

        normalized = self.landmarks_to_array(

            result.pose_landmarks[0]
        )

        world = self.landmarks_to_array(

            result.pose_world_landmarks[0]
        )

        normalized = (
            self.restore_normalized_landmarks(
                normalized,
                metadata
            )
        )

        world = self.restore_world_landmarks(
            world,
            metadata
        )

        quality = self.assess_quality(
            normalized,
            world
        )

        return {

            "detected": True,

            **quality,

            "normalized_landmarks": normalized,

            "world_landmarks": world,

            "rotation": rotation,

            "padding_ratio": padding_ratio,

            "confidence": confidence
        }

    def close(self):

        for detector in self.detectors.values():

            detector.close()

        self.detectors.clear()

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()


def test_coordinate_transformations():

    image = np.zeros(
        (120, 200, 3),
        dtype=np.uint8
    )

    original_point = np.array(
        [60.0, 40.0, 1.0]
    )

    for rotation in [0, 90, 180, 270]:

        for padding in [0.0, 0.1, 0.2]:

            _, metadata = (
                PoseRecovery.transform_image(

                    image,

                    rotation,

                    padding
                )
            )

            forward = cv2.invertAffineTransform(

                metadata["inverse_matrix"]
            )

            transformed_point = (
                forward @ original_point
            )

            restored_point = (

                metadata["inverse_matrix"]

                @ np.append(
                    transformed_point,
                    1.0
                )
            )

            assert np.allclose(

                restored_point,

                original_point[:2],

                atol=1e-6
            )

    print(
        "All 12 coordinate transformation tests passed."
    )


if __name__ == "__main__":

    test_coordinate_transformations()

    with PoseRecovery() as recovery:

        recovery.get_detector(0.5)

        print(
            "Pose recovery engine initialized successfully."
        )

        print(
            "Model:",
            POSE_RECOVERY_MODEL_PATH
        )