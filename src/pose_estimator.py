
# ============================================================
# PHASE 6: MEDIAPIPE POSE ESTIMATOR
# ============================================================

import cv2
import numpy as np
import mediapipe as mp

from PIL import Image, ImageOps

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from config import (
    POSE_MODEL_PATH,
    NUM_POSES,
    NUM_POSE_LANDMARKS,
    MIN_POSE_DETECTION_CONFIDENCE,
    MIN_POSE_PRESENCE_CONFIDENCE,
    LANDMARK_VISIBILITY_THRESHOLD,
    LANDMARK_PRESENCE_THRESHOLD,
    LANDMARK_ATTRIBUTES,
    POSE_CONNECTIONS
)


class PoseEstimator:

    def __init__(self):

        if not POSE_MODEL_PATH.exists():

            raise FileNotFoundError(
                f"Pose model not found: {POSE_MODEL_PATH}"
            )

        options = vision.PoseLandmarkerOptions(

            base_options=BaseOptions(
                model_asset_path=str(POSE_MODEL_PATH)
            ),

            running_mode=vision.RunningMode.IMAGE,

            num_poses=NUM_POSES,

            min_pose_detection_confidence=(
                MIN_POSE_DETECTION_CONFIDENCE
            ),

            min_pose_presence_confidence=(
                MIN_POSE_PRESENCE_CONFIDENCE
            ),

            output_segmentation_masks=False
        )

        self.detector = (
            vision.PoseLandmarker.create_from_options(
                options
            )
        )

    # --------------------------------------------------------
    # LOAD IMAGE
    # --------------------------------------------------------

    @staticmethod
    def load_image(image_path):

        with Image.open(image_path) as image:

            image = ImageOps.exif_transpose(image)

            image = image.convert("RGB")

            rgb_image = np.array(
                image,
                dtype=np.uint8
            )

        return np.ascontiguousarray(rgb_image)

    # --------------------------------------------------------
    # CONVERT LANDMARKS INTO NUMPY ARRAY
    # --------------------------------------------------------

    @staticmethod
    def landmarks_to_array(landmarks):

        values = []

        for landmark in landmarks:

            row = []

            for attribute in LANDMARK_ATTRIBUTES:

                value = getattr(
                    landmark,
                    attribute,
                    None
                )

                row.append(
                    float(value)
                    if value is not None
                    else np.nan
                )

            values.append(row)

        return np.asarray(
            values,
            dtype=np.float32
        )

    # --------------------------------------------------------
    # DETECT POSE FROM RGB IMAGE
    # --------------------------------------------------------

    def detect(self, rgb_image):

        if rgb_image is None:

            raise ValueError("Image is empty.")

        if (
            rgb_image.ndim != 3
            or rgb_image.shape[2] != 3
        ):

            raise ValueError(
                "Expected an RGB image with 3 channels."
            )

        rgb_image = np.ascontiguousarray(
            rgb_image,
            dtype=np.uint8
        )

        height, width = rgb_image.shape[:2]

        mp_image = mp.Image(

            image_format=mp.ImageFormat.SRGB,

            data=rgb_image
        )

        result = self.detector.detect(
            mp_image
        )

        if not result.pose_landmarks:

            return {
                "success": False,
                "reason": "no_pose_detected"
            }

        if not result.pose_world_landmarks:

            return {
                "success": False,
                "reason": "world_landmarks_missing"
            }

        normalized = self.landmarks_to_array(
            result.pose_landmarks[0]
        )

        world = self.landmarks_to_array(
            result.pose_world_landmarks[0]
        )

        expected_shape = (
            NUM_POSE_LANDMARKS,
            len(LANDMARK_ATTRIBUTES)
        )

        if (
            normalized.shape != expected_shape
            or world.shape != expected_shape
        ):

            return {
                "success": False,
                "reason": "invalid_landmark_shape"
            }

        if not np.isfinite(normalized).all():

            return {
                "success": False,
                "reason": "nonfinite_normalized_landmarks"
            }

        if not np.isfinite(world).all():

            return {
                "success": False,
                "reason": "nonfinite_world_landmarks"
            }

        visibility = normalized[:, 3]

        presence = normalized[:, 4]

        reliable = (

            (visibility >= LANDMARK_VISIBILITY_THRESHOLD)

            &

            (presence >= LANDMARK_PRESENCE_THRESHOLD)
        )

        return {

            "success": True,

            "normalized": normalized,

            "world": world,

            "width": int(width),

            "height": int(height),

            "mean_visibility": float(
                visibility.mean()
            ),

            "mean_presence": float(
                presence.mean()
            ),

            "minimum_visibility": float(
                visibility.min()
            ),

            "reliable_landmark_count": int(
                reliable.sum()
            ),

            "reliable_landmark_percentage": float(
                reliable.mean() * 100
            )
        }

    # --------------------------------------------------------
    # DETECT POSE FROM IMAGE FILE
    # --------------------------------------------------------

    def detect_image(self, image_path):

        rgb_image = self.load_image(
            image_path
        )

        return self.detect(rgb_image)

    # --------------------------------------------------------
    # DRAW POSE LANDMARKS
    # --------------------------------------------------------

    @staticmethod
    def draw_landmarks(
        rgb_image,
        landmarks,
        visibility_threshold=0.5
    ):

        output = rgb_image.copy()

        height, width = output.shape[:2]

        points = {}

        for index, landmark in enumerate(landmarks):

            x, y, z, visibility, presence = landmark

            if (
                visibility < visibility_threshold
                or presence < LANDMARK_PRESENCE_THRESHOLD
            ):

                continue

            if not (
                0 <= x <= 1
                and 0 <= y <= 1
            ):

                continue

            px = min(
                width - 1,
                int(x * width)
            )

            py = min(
                height - 1,
                int(y * height)
            )

            points[index] = (px, py)

        for start, end in POSE_CONNECTIONS:

            if start in points and end in points:

                cv2.line(

                    output,

                    points[start],

                    points[end],

                    (40, 220, 80),

                    2,

                    cv2.LINE_AA
                )

        for point in points.values():

            cv2.circle(

                output,

                point,

                4,

                (255, 70, 70),

                -1,

                cv2.LINE_AA
            )

        return output

    # --------------------------------------------------------
    # RELEASE RESOURCES
    # --------------------------------------------------------

    def close(self):

        self.detector.close()

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()


# ============================================================
# INITIALIZATION TEST
# ============================================================

if __name__ == "__main__":

    with PoseEstimator() as estimator:

        print(
            "MediaPipe PoseEstimator "
            "initialized successfully."
        )

        print("Model:", POSE_MODEL_PATH)

        print(
            "Expected landmarks:",
            NUM_POSE_LANDMARKS
        )
