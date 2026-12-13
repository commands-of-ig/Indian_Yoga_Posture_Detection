
"""
Phase 8.8: Reusable Skeletal Distance and Ratio Engine.

Normalized distances use torso-normalized coordinates.
Distance ratios use reliable raw landmark geometry.
"""

import numpy as np

from config import (
    SKELETAL_DISTANCE_PAIRS,
    SKELETAL_RATIO_PAIRS,
    DISTANCE_VECTOR_EPSILON,
    DISTANCE_VISIBILITY_THRESHOLD,
    DISTANCE_PRESENCE_THRESHOLD
)


class SkeletalDistanceEngine:

    def __init__(self):

        self.epsilon = DISTANCE_VECTOR_EPSILON

        self.visibility_threshold = (
            DISTANCE_VISIBILITY_THRESHOLD
        )

        self.presence_threshold = (
            DISTANCE_PRESENCE_THRESHOLD
        )

    @staticmethod
    def feature_names(source):

        if source not in {"image", "world"}:
            raise ValueError("Invalid coordinate source.")

        distances = [
            f"{source}_{name}_normalized_distance"
            for name in SKELETAL_DISTANCE_PAIRS
        ]

        ratios = [
            f"{source}_{name}_ratio"
            for name in SKELETAL_RATIO_PAIRS
        ]

        return distances + ratios

    @staticmethod
    def validate_landmarks(landmarks):

        landmarks = np.asarray(
            landmarks,
            dtype=np.float64
        )

        if landmarks.shape != (33, 5):
            raise ValueError(
                "Landmarks must have shape (33, 5)."
            )

        return landmarks

    def reliability_mask(self, landmarks):

        return (
            np.isfinite(landmarks).all(axis=1)
            & (
                landmarks[:, 3]
                >= self.visibility_threshold
            )
            & (landmarks[:, 3] <= 1.0)
            & (
                landmarks[:, 4]
                >= self.presence_threshold
            )
            & (landmarks[:, 4] <= 1.0)
        )

    @staticmethod
    def euclidean_distance(point_a, point_b):

        a = np.asarray(point_a, dtype=float)
        b = np.asarray(point_b, dtype=float)

        if a.shape != b.shape:
            raise ValueError("Point dimensions differ.")

        if not (
            np.isfinite(a).all()
            and np.isfinite(b).all()
        ):
            return np.nan

        distance = np.linalg.norm(a - b)

        if not np.isfinite(distance):
            return np.nan

        return float(distance)

    def safe_ratio(self, numerator, denominator):

        if not np.isfinite(
            [numerator, denominator]
        ).all():
            return np.nan

        if numerator < 0:
            return np.nan

        if denominator <= self.epsilon:
            return np.nan

        result = numerator / denominator

        return (
            float(result)
            if np.isfinite(result)
            else np.nan
        )

    def extract(
        self,
        raw_landmarks,
        normalized_landmarks,
        coordinate_mask,
        source,
        width=None,
        height=None
    ):

        if source not in {"image", "world"}:
            raise ValueError("Invalid coordinate source.")

        raw = self.validate_landmarks(
            raw_landmarks
        )

        normalized = self.validate_landmarks(
            normalized_landmarks
        )

        coordinate_mask = np.asarray(
            coordinate_mask
        )

        if coordinate_mask.shape != (33,):
            raise ValueError(
                "Coordinate mask must contain 33 values."
            )

        if not np.isin(
            coordinate_mask, [0, 1]
        ).all():
            raise ValueError("Non-binary coordinate mask.")

        coordinate_mask = coordinate_mask.astype(bool)

        reliable = self.reliability_mask(raw)

        dimensions = 2 if source == "image" else 3

        raw_coordinates = raw[
            :, :dimensions
        ].copy()

        normalized_coordinates = normalized[
            :, :dimensions
        ].copy()

        if source == "image":

            if (
                width is None
                or height is None
                or not np.isfinite([width, height]).all()
                or width <= 0
                or height <= 0
            ):
                raise ValueError("Invalid image dimensions.")

            raw_coordinates[:, 1] *= height / width

        # Normalized image coordinates have already
        # received aspect-ratio correction in Phase 7.

        available_coordinates = (
            coordinate_mask
            & reliable
            & np.isfinite(
                normalized_coordinates
            ).all(axis=1)
        )

        names = self.feature_names(source)

        values = {
            name: np.nan
            for name in names
        }

        masks = {
            name + "_available": 0
            for name in names
        }

        failures = {}

        def store(name, value, reason):

            if np.isfinite(value):

                values[name] = float(value)
                masks[name + "_available"] = 1

            else:

                failures[name] = reason

        # ----------------------------------------------------
        # 1. Torso-normalized skeletal distances
        # ----------------------------------------------------

        for name, (a, b) in (
            SKELETAL_DISTANCE_PAIRS.items()
        ):

            feature = (
                f"{source}_{name}_normalized_distance"
            )

            if not available_coordinates[[a, b]].all():

                store(
                    feature,
                    np.nan,
                    "unavailable_normalized_coordinates"
                )

                continue

            distance = self.euclidean_distance(
                normalized_coordinates[a],
                normalized_coordinates[b]
            )

            store(
                feature,
                distance,
                "invalid_normalized_distance"
            )

        # ----------------------------------------------------
        # 2. Skeletal distance ratios
        # ----------------------------------------------------

        for name, pairs in SKELETAL_RATIO_PAIRS.items():

            feature = f"{source}_{name}_ratio"

            (a, b), (c, d) = pairs

            if not reliable[[a, b, c, d]].all():

                store(
                    feature,
                    np.nan,
                    "unreliable_required_landmarks"
                )

                continue

            numerator = self.euclidean_distance(
                raw_coordinates[a],
                raw_coordinates[b]
            )

            denominator = self.euclidean_distance(
                raw_coordinates[c],
                raw_coordinates[d]
            )

            ratio = self.safe_ratio(
                numerator,
                denominator
            )

            store(
                feature,
                ratio,
                "invalid_or_degenerate_denominator"
            )

        return {
            "feature_values": values,
            "availability_masks": masks,
            "failure_reasons": failures,
            "available_features": sum(masks.values()),
            "unavailable_features":
                len(names) - sum(masks.values())
        }

    def extract_image(
        self,
        raw_landmarks,
        normalized_landmarks,
        coordinate_mask,
        width,
        height
    ):

        return self.extract(
            raw_landmarks,
            normalized_landmarks,
            coordinate_mask,
            source="image",
            width=width,
            height=height
        )

    def extract_world(
        self,
        raw_landmarks,
        normalized_landmarks,
        coordinate_mask
    ):

        return self.extract(
            raw_landmarks,
            normalized_landmarks,
            coordinate_mask,
            source="world"
        )
