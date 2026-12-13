
"""
Phase 8.9: Feature Reliability and Availability Engine.

Validates geometric features and their availability masks.
Designed for offline datasets and future webcam inference.
"""

import numpy as np

from config import (
    FEATURE_RELIABILITY_EXPECTED_FEATURES
)


class FeatureReliabilityEngine:

    def __init__(self, expected_features=None):

        self.expected_features = (
            FEATURE_RELIABILITY_EXPECTED_FEATURES
            if expected_features is None
            else expected_features
        )

    @staticmethod
    def validate_feature_names(feature_names):

        names = list(feature_names)

        if not names:
            raise ValueError("No feature names supplied.")

        if len(names) != len(set(names)):
            raise ValueError("Duplicate feature names.")

        if any(
            not isinstance(name, str)
            or not name.strip()
            or name.endswith("_available")
            for name in names
        ):
            raise ValueError("Invalid feature name.")

        return names

    @staticmethod
    def validate_feature_matrix(values, masks):

        values = np.asarray(
            values,
            dtype=np.float64
        )

        masks = np.asarray(masks)

        if values.ndim != 2:
            raise ValueError(
                "Feature values must be a 2D matrix."
            )

        if masks.shape != values.shape:
            raise ValueError(
                "Feature and mask shapes differ."
            )

        if not np.isin(masks, [0, 1]).all():
            raise ValueError(
                "Availability masks must be binary."
            )

        available = masks.astype(bool)

        if not np.isfinite(
            values[available]
        ).all():

            raise ValueError(
                "Available features contain NaN or infinity."
            )

        if not np.isnan(
            values[~available]
        ).all():

            raise ValueError(
                "Unavailable features must contain NaN."
            )

        return values, available

    def summarize_matrix(
        self,
        values,
        masks,
        feature_names
    ):

        names = self.validate_feature_names(
            feature_names
        )

        values, available = (
            self.validate_feature_matrix(
                values,
                masks
            )
        )

        if values.shape[1] != len(names):
            raise ValueError(
                "Feature names do not match matrix width."
            )

        if len(names) != self.expected_features:
            raise ValueError(
                "Unexpected number of geometric features."
            )

        if values.shape[0] == 0:
            raise ValueError("Empty feature matrix.")

        available_counts = available.sum(axis=1)

        missing_counts = (
            len(names) - available_counts
        )

        coverage = (
            available_counts / len(names)
        )

        return {
            "available_counts": available_counts,
            "missing_counts": missing_counts,
            "availability_fraction": coverage,

            "availability_percentage":
                coverage * 100,

            "feature_available_counts":
                available.sum(axis=0),

            "feature_missing_counts":
                (~available).sum(axis=0),

            "complete_records":
                available.all(axis=1),

            "empty_records":
                ~available.any(axis=1),

            "total_available":
                int(available.sum()),

            "total_missing":
                int((~available).sum())
        }

    def validate_single_record(
        self,
        feature_values,
        availability_masks,
        feature_names
    ):

        names = self.validate_feature_names(
            feature_names
        )

        expected_masks = [
            name + "_available"
            for name in names
        ]

        if set(feature_values) != set(names):
            raise ValueError(
                "Feature dictionary does not match schema."
            )

        if set(availability_masks) != set(expected_masks):
            raise ValueError(
                "Availability dictionary does not match schema."
            )

        values = np.array([
            feature_values[name]
            for name in names
        ], dtype=float).reshape(1, -1)

        masks = np.array([
            availability_masks[name]
            for name in expected_masks
        ]).reshape(1, -1)

        result = self.summarize_matrix(
            values,
            masks,
            names
        )

        return {
            "available_features":
                int(result["available_counts"][0]),

            "unavailable_features":
                int(result["missing_counts"][0]),

            "availability_percentage":
                float(result["availability_percentage"][0]),

            "all_features_available":
                bool(result["complete_records"][0]),

            "no_features_available":
                bool(result["empty_records"][0]),

            "unavailable_feature_names": [
                name
                for index, name in enumerate(names)
                if masks[0, index] == 0
            ]
        }
