
"""
Phase 8.7: Reusable Bilateral Symmetry Engine.

Calculates left-right joint-angle differences and
relative limb-length asymmetry features.
"""

import numpy as np

from config import (
    SYMMETRY_JOINTS,
    SYMMETRY_LIMB_PAIRS,
    SYMMETRY_VISIBILITY_THRESHOLD,
    SYMMETRY_PRESENCE_THRESHOLD,
    SYMMETRY_VECTOR_EPSILON
)


class BilateralSymmetryEngine:

    def __init__(self):

        self.epsilon = SYMMETRY_VECTOR_EPSILON

        self.visibility_threshold = (
            SYMMETRY_VISIBILITY_THRESHOLD
        )

        self.presence_threshold = (
            SYMMETRY_PRESENCE_THRESHOLD
        )

    @staticmethod
    def feature_names(source):

        if source not in {"image", "world"}:
            raise ValueError("Invalid coordinate source.")

        names = []

        for joint in SYMMETRY_JOINTS:

            names.extend([
                f"{source}_{joint}_angle_abs_difference",
                f"{source}_{joint}_angle_signed_difference"
            ])

        for segment in SYMMETRY_LIMB_PAIRS:

            names.extend([
                f"{source}_{segment}_length_abs_asymmetry",
                f"{source}_{segment}_length_signed_asymmetry"
            ])

        return names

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

    @staticmethod
    def angle_difference(left, right):

        if not np.isfinite([left, right]).all():
            return np.nan, np.nan

        if not (
            0 <= left <= 180
            and 0 <= right <= 180
        ):
            return np.nan, np.nan

        signed = float(left - right)

        return abs(signed), signed

    def length_asymmetry(self, left, right):

        if not np.isfinite([left, right]).all():
            return np.nan, np.nan

        if left <= self.epsilon or right <= self.epsilon:
            return np.nan, np.nan

        denominator = left + right

        if (
            not np.isfinite(denominator)
            or denominator <= self.epsilon
        ):
            return np.nan, np.nan

        signed = float(
            (left - right) / denominator
        )

        return abs(signed), signed

    def extract(
        self,
        landmarks,
        source,
        angle_values,
        angle_masks,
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
            feature: np.nan
            for feature in features
        }

        masks = {
            feature + "_available": 0
            for feature in features
        }

        reasons = {}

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

        else:

            coordinates = landmarks[:, :3].copy()

        def store(feature, value, reason):

            if np.isfinite(value):

                values[feature] = float(value)
                masks[feature + "_available"] = 1

            else:

                reasons[feature] = reason

        # ----------------------------------------------------
        # 1. Joint-angle symmetry
        # ----------------------------------------------------

        for joint in SYMMETRY_JOINTS:

            left_name = f"{source}_left_{joint}_angle"
            right_name = f"{source}_right_{joint}_angle"

            abs_name = (
                f"{source}_{joint}_angle_abs_difference"
            )

            signed_name = (
                f"{source}_{joint}_angle_signed_difference"
            )

            left_available = angle_masks[
                left_name + "_available"
            ]

            right_available = angle_masks[
                right_name + "_available"
            ]

            if (
                left_available not in (0, 1)
                or right_available not in (0, 1)
            ):
                raise ValueError("Non-binary angle mask.")

            if not (left_available and right_available):

                store(
                    abs_name,
                    np.nan,
                    "unavailable_bilateral_angles"
                )

                store(
                    signed_name,
                    np.nan,
                    "unavailable_bilateral_angles"
                )

                continue

            absolute, signed = self.angle_difference(
                angle_values[left_name],
                angle_values[right_name]
            )

            store(abs_name, absolute, "invalid_angle_value")

            store(signed_name, signed, "invalid_angle_value")

        # ----------------------------------------------------
        # 2. Bilateral limb-length symmetry
        # ----------------------------------------------------

        for segment, pair in SYMMETRY_LIMB_PAIRS.items():

            left_pair, right_pair = pair

            required = [
                *left_pair,
                *right_pair
            ]

            abs_name = (
                f"{source}_{segment}_length_abs_asymmetry"
            )

            signed_name = (
                f"{source}_{segment}_length_signed_asymmetry"
            )

            if not reliable[required].all():

                store(
                    abs_name,
                    np.nan,
                    "unreliable_required_landmarks"
                )

                store(
                    signed_name,
                    np.nan,
                    "unreliable_required_landmarks"
                )

                continue

            left_length = np.linalg.norm(
                coordinates[left_pair[0]]
                - coordinates[left_pair[1]]
            )

            right_length = np.linalg.norm(
                coordinates[right_pair[0]]
                - coordinates[right_pair[1]]
            )

            absolute, signed = self.length_asymmetry(
                left_length,
                right_length
            )

            store(
                abs_name,
                absolute,
                "degenerate_limb_length"
            )

            store(
                signed_name,
                signed,
                "degenerate_limb_length"
            )

        return {
            "feature_values": values,
            "availability_masks": masks,
            "failure_reasons": reasons,
            "available_features": sum(masks.values()),
            "unavailable_features":
                len(features) - sum(masks.values())
        }

    def extract_image(
        self,
        landmarks,
        angle_values,
        angle_masks,
        width,
        height
    ):

        return self.extract(
            landmarks,
            source="image",
            angle_values=angle_values,
            angle_masks=angle_masks,
            width=width,
            height=height
        )

    def extract_world(
        self,
        landmarks,
        angle_values,
        angle_masks
    ):

        return self.extract(
            landmarks,
            source="world",
            angle_values=angle_values,
            angle_masks=angle_masks
        )
