
"""
Phase 8.6: Reusable Body Orientation Engine.

Calculates camera-relative orientation features from
reliable MediaPipe image and world landmarks.
"""

import numpy as np

from config import (
    ORIENTATION_VISIBILITY_THRESHOLD,
    ORIENTATION_PRESENCE_THRESHOLD,
    ORIENTATION_VECTOR_EPSILON
)


class BodyOrientationEngine:

    def __init__(self):

        self.visibility_threshold = (
            ORIENTATION_VISIBILITY_THRESHOLD
        )

        self.presence_threshold = (
            ORIENTATION_PRESENCE_THRESHOLD
        )

        self.epsilon = ORIENTATION_VECTOR_EPSILON

    @staticmethod
    def feature_names(source):

        if source not in {"image", "world"}:
            raise ValueError("Invalid coordinate source.")

        names = [
            "torso_inclination",
            "torso_direction_x",
            "torso_direction_y"
        ]

        if source == "world":
            names.append("torso_direction_z")

        names.extend([
            "shoulder_tilt",
            "hip_tilt",
            "shoulder_hip_alignment"
        ])

        return [
            f"{source}_{name}"
            for name in names
        ]

    def reliability_mask(self, landmarks):

        visibility = landmarks[:, 3]
        presence = landmarks[:, 4]

        return (
            np.isfinite(landmarks).all(axis=1)
            & (visibility >= self.visibility_threshold)
            & (visibility <= 1.0)
            & (presence >= self.presence_threshold)
            & (presence <= 1.0)
        )

    def unit_vector(self, vector):

        vector = np.asarray(vector, dtype=np.float64)

        magnitude = np.linalg.norm(vector)

        if (
            not np.isfinite(vector).all()
            or not np.isfinite(magnitude)
            or magnitude <= self.epsilon
        ):
            return None

        return vector / magnitude

    def angle_between(self, vector_a, vector_b):

        a = self.unit_vector(vector_a)
        b = self.unit_vector(vector_b)

        if a is None or b is None:
            return np.nan

        cosine = np.clip(
            np.dot(a, b),
            -1.0,
            1.0
        )

        return float(
            np.degrees(np.arccos(cosine))
        )

    def extract(
        self,
        landmarks,
        source,
        width=None,
        height=None
    ):

        landmarks = np.asarray(
            landmarks,
            dtype=np.float64
        )

        if landmarks.shape != (33, 5):
            raise ValueError(
                "Landmarks must have shape (33, 5)."
            )

        features = self.feature_names(source)

        values = {
            name: np.nan
            for name in features
        }

        masks = {
            name + "_available": 0
            for name in features
        }

        reasons = {
            name: "unreliable_required_landmarks"
            for name in features
        }

        reliable = self.reliability_mask(landmarks)

        if source == "image":

            if (
                width is None
                or height is None
                or not np.isfinite([width, height]).all()
                or width <= 0
                or height <= 0
            ):
                raise ValueError("Invalid image dimensions.")

            coordinates = landmarks[:, :2].copy()

            coordinates[:, 1] *= height / width

            up = np.array([0.0, -1.0])

        else:

            coordinates = landmarks[:, :3].copy()

            up = np.array([0.0, -1.0, 0.0])

        def store(name, value, reason="degenerate_vector"):

            feature = f"{source}_{name}"

            if np.isfinite(value):

                values[feature] = float(value)

                masks[feature + "_available"] = 1

                reasons.pop(feature, None)

            else:

                reasons[feature] = reason

        # ----------------------------------------------------
        # 1. Torso inclination and direction
        # ----------------------------------------------------

        if reliable[[11, 12, 23, 24]].all():

            shoulder_center = (
                coordinates[11] + coordinates[12]
            ) / 2.0

            hip_center = (
                coordinates[23] + coordinates[24]
            ) / 2.0

            torso = shoulder_center - hip_center

            direction = self.unit_vector(torso)

            store(
                "torso_inclination",
                self.angle_between(torso, up)
            )

            axes = (
                ["x", "y"]
                if source == "image"
                else ["x", "y", "z"]
            )

            for index, axis in enumerate(axes):

                store(
                    f"torso_direction_{axis}",
                    direction[index]
                    if direction is not None
                    else np.nan
                )

        # ----------------------------------------------------
        # 2. Shoulder alignment
        # ----------------------------------------------------

        shoulder_vector = None

        if reliable[[11, 12]].all():

            shoulder_vector = (
                coordinates[12] - coordinates[11]
            )

            shoulder_unit = self.unit_vector(
                shoulder_vector
            )

            shoulder_tilt = np.nan

            if shoulder_unit is not None:

                shoulder_tilt = np.degrees(
                    np.arcsin(
                        np.clip(
                            abs(shoulder_unit[1]),
                            0.0,
                            1.0
                        )
                    )
                )

            store("shoulder_tilt", shoulder_tilt)

        # ----------------------------------------------------
        # 3. Hip alignment
        # ----------------------------------------------------

        hip_vector = None

        if reliable[[23, 24]].all():

            hip_vector = (
                coordinates[24] - coordinates[23]
            )

            hip_unit = self.unit_vector(hip_vector)

            hip_tilt = np.nan

            if hip_unit is not None:

                hip_tilt = np.degrees(
                    np.arcsin(
                        np.clip(
                            abs(hip_unit[1]),
                            0.0,
                            1.0
                        )
                    )
                )

            store("hip_tilt", hip_tilt)

        # ----------------------------------------------------
        # 4. Shoulder-hip relative alignment
        # ----------------------------------------------------

        if (
            shoulder_vector is not None
            and hip_vector is not None
        ):

            alignment = self.angle_between(
                shoulder_vector,
                hip_vector
            )

            store(
                "shoulder_hip_alignment",
                alignment
            )

        return {
            "feature_values": values,
            "availability_masks": masks,
            "failure_reasons": reasons,
            "available_features": sum(masks.values()),
            "unavailable_features":
                len(features) - sum(masks.values())
        }

    def extract_image(self, landmarks, width, height):

        return self.extract(
            landmarks,
            source="image",
            width=width,
            height=height
        )

    def extract_world(self, landmarks):

        return self.extract(
            landmarks,
            source="world"
        )
