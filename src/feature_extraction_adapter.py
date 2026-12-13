
"""
Phase 8.12: Complete Feature Extraction Adapter.

Combines all geometric feature extraction engines
for offline dataset generation and future
real-time webcam inference.
"""

import numpy as np

from landmark_normalizer import LandmarkNormalizer
from joint_angle_engine import JointAngleEngine
from body_orientation_engine import BodyOrientationEngine
from bilateral_symmetry_engine import BilateralSymmetryEngine
from skeletal_distance_engine import SkeletalDistanceEngine
from frozen_feature_schema import FrozenFeatureSchema


class CompleteFeatureExtractor:

    def __init__(self):

        self.schema = FrozenFeatureSchema(
            verify_implementations=True
        )

        self.normalizer = LandmarkNormalizer()

        self.angle_engine = JointAngleEngine()

        self.orientation_engine = BodyOrientationEngine()

        self.symmetry_engine = BilateralSymmetryEngine()

        self.distance_engine = SkeletalDistanceEngine()


    @staticmethod
    def validate_landmarks(landmarks):

        landmarks = np.asarray(
            landmarks,
            dtype=np.float64
        )

        if landmarks.shape != (33, 5):

            raise ValueError(
                "Expected landmark shape (33, 5)."
            )

        return landmarks.copy()


    @staticmethod
    def merge_features(
        values,
        masks,
        new_values,
        new_masks
    ):

        duplicate_features = (
            set(values).intersection(new_values)
        )

        duplicate_masks = (
            set(masks).intersection(new_masks)
        )

        if duplicate_features:

            raise RuntimeError(
                f"Duplicate features: {duplicate_features}"
            )

        if duplicate_masks:

            raise RuntimeError(
                f"Duplicate masks: {duplicate_masks}"
            )

        values.update(new_values)
        masks.update(new_masks)


    def extract(
        self,
        image_landmarks,
        world_landmarks,
        width,
        height
    ):

        # ====================================================
        # 1. INPUT VALIDATION
        # ====================================================

        image_landmarks = self.validate_landmarks(
            image_landmarks
        )

        world_landmarks = self.validate_landmarks(
            world_landmarks
        )

        if (
            not np.isfinite([width, height]).all()
            or width <= 0
            or height <= 0
        ):

            raise ValueError(
                "Invalid image dimensions."
            )

        feature_values = {}
        availability_masks = {}


        # ====================================================
        # 2. LANDMARK NORMALIZATION
        # ====================================================

        image_normalization = (
            self.normalizer.normalize_image(
                image_landmarks,
                width,
                height
            )
        )

        world_normalization = (
            self.normalizer.normalize_world(
                world_landmarks
            )
        )


        # ====================================================
        # 3. 2D JOINT ANGLES
        # ====================================================

        image_angles = (
            self.angle_engine.extract_image_angles(
                image_landmarks,
                width,
                height
            )
        )

        self.merge_features(
            feature_values,
            availability_masks,
            image_angles["angle_values"],
            image_angles["availability_masks"]
        )


        # ====================================================
        # 4. 3D JOINT ANGLES
        # ====================================================

        world_angles = (
            self.angle_engine.extract_world_angles(
                world_landmarks
            )
        )

        self.merge_features(
            feature_values,
            availability_masks,
            world_angles["angle_values"],
            world_angles["availability_masks"]
        )


        # ====================================================
        # 5. BODY ORIENTATION FEATURES
        # ====================================================

        image_orientation = (
            self.orientation_engine.extract_image(
                image_landmarks,
                width,
                height
            )
        )

        world_orientation = (
            self.orientation_engine.extract_world(
                world_landmarks
            )
        )

        for result in [
            image_orientation,
            world_orientation
        ]:

            self.merge_features(
                feature_values,
                availability_masks,
                result["feature_values"],
                result["availability_masks"]
            )


        # ====================================================
        # 6. BILATERAL SYMMETRY FEATURES
        # ====================================================

        image_symmetry = (
            self.symmetry_engine.extract_image(
                image_landmarks,
                image_angles["angle_values"],
                image_angles["availability_masks"],
                width,
                height
            )
        )

        world_symmetry = (
            self.symmetry_engine.extract_world(
                world_landmarks,
                world_angles["angle_values"],
                world_angles["availability_masks"]
            )
        )

        for result in [
            image_symmetry,
            world_symmetry
        ]:

            self.merge_features(
                feature_values,
                availability_masks,
                result["feature_values"],
                result["availability_masks"]
            )


        # ====================================================
        # 7. SKELETAL DISTANCES AND RATIOS
        # ====================================================

        image_distances = (
            self.distance_engine.extract_image(
                image_landmarks,
                image_normalization["landmarks"],
                image_normalization["coordinate_mask"],
                width,
                height
            )
        )

        world_distances = (
            self.distance_engine.extract_world(
                world_landmarks,
                world_normalization["landmarks"],
                world_normalization["coordinate_mask"]
            )
        )

        for result in [
            image_distances,
            world_distances
        ]:

            self.merge_features(
                feature_values,
                availability_masks,
                result["feature_values"],
                result["availability_masks"]
            )


        # ====================================================
        # 8. VERIFY COMPLETE FEATURE SCHEMA
        # ====================================================

        expected_features = set(
            self.schema.feature_names
        )

        actual_features = set(feature_values)

        if expected_features != actual_features:

            raise RuntimeError(
                "Feature schema mismatch.\n"
                f"Missing: {expected_features - actual_features}\n"
                f"Unexpected: {actual_features - expected_features}"
            )

        expected_masks = set(
            self.schema.mask_names
        )

        actual_masks = set(availability_masks)

        if expected_masks != actual_masks:

            raise RuntimeError(
                "Availability mask schema mismatch.\n"
                f"Missing: {expected_masks - actual_masks}\n"
                f"Unexpected: {actual_masks - expected_masks}"
            )


        # ====================================================
        # 9. PRESERVE FROZEN FEATURE ORDER
        # ====================================================

        ordered_values = {
            name: float(feature_values[name])
            for name in self.schema.feature_names
        }

        ordered_masks = {}

        for name in self.schema.mask_names:

            value = availability_masks[name]

            if value not in (0, 1):

                raise ValueError(
                    f"Invalid availability mask: {name}"
                )

            ordered_masks[name] = int(value)


        # ====================================================
        # 10. FINAL NUMERICAL VALIDATION
        # ====================================================

        vector = self.schema.build_feature_vector(
            ordered_values,
            ordered_masks,
            include_masks=True
        )

        if vector.shape != (1, 250):

            raise RuntimeError(
                "Unexpected complete feature vector shape."
            )

        available_count = sum(
            ordered_masks.values()
        )

        return {
            "feature_values": ordered_values,

            "availability_masks": ordered_masks,

            "feature_vector": vector,

            "total_features": len(ordered_values),

            "available_features": available_count,

            "unavailable_features":
                len(ordered_values) - available_count,

            "image_normalization_valid":
                image_normalization["normalization_valid"],

            "world_normalization_valid":
                world_normalization["normalization_valid"]
        }
