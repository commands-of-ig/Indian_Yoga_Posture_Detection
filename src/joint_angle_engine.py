"""
Phase 8.3: Reusable Vector and Angle Calculation Engine.

Supports:
- Aspect-corrected image-based 2D angles.
- Estimated world-based 3D angles.
- Landmark reliability masking.
- Degenerate vector rejection.
- Numerical cosine clipping.
- Offline and future real-time feature extraction.
"""

import json
import numpy as np

from config import (
    JOINT_ANGLE_DEFINITIONS_PATH,
    JOINT_ANGLE_NAMES,
    JOINT_ANGLE_TRIPLETS,
    JOINT_ANGLE_ENGINE_VERSION,
    JOINT_ANGLE_ENGINE_EXPECTED_SHAPE,
    FEATURE_VECTOR_EPSILON,
    FEATURE_VISIBILITY_THRESHOLD,
    FEATURE_PRESENCE_THRESHOLD
)


class JointAngleEngine:

    # ========================================================
    # 1. INITIALIZATION
    # ========================================================

    def __init__(self):

        if not JOINT_ANGLE_DEFINITIONS_PATH.is_file():

            raise FileNotFoundError(
                "Joint-angle definitions missing. "
                "Complete Phase 8.2 first."
            )

        self.policy = json.loads(
            JOINT_ANGLE_DEFINITIONS_PATH.read_text(
                encoding="utf-8-sig"
            )
        )

        if not self.policy[
            "ready_for_vector_angle_engine"
        ]:

            raise RuntimeError(
                "Phase 8.2 prerequisites failed."
            )

        self.version = JOINT_ANGLE_ENGINE_VERSION

        self.epsilon = float(
            FEATURE_VECTOR_EPSILON
        )

        self.visibility_threshold = float(
            FEATURE_VISIBILITY_THRESHOLD
        )

        self.presence_threshold = float(
            FEATURE_PRESENCE_THRESHOLD
        )

        self.joint_names = tuple(
            JOINT_ANGLE_NAMES
        )

        self.triplets = {
            name: tuple(indices)

            for name, indices in
            JOINT_ANGLE_TRIPLETS.items()
        }

        self.verify_configuration()

    # ========================================================
    # 2. CONFIGURATION VERIFICATION
    # ========================================================

    def verify_configuration(self):

        expected_triplets = {

            record["joint_name"]:
                tuple(record["landmark_indices"])

            for record in self.policy[
                "joint_definitions"
            ]
        }

        if expected_triplets != self.triplets:

            raise RuntimeError(
                "Joint-angle configuration differs "
                "from Phase 8.2 definitions."
            )

        confidence = self.policy[
            "confidence_policy"
        ]

        geometry = self.policy[
            "angle_geometry"
        ]

        if confidence["visibility_threshold"] != (
            self.visibility_threshold
        ):

            raise RuntimeError(
                "Visibility threshold mismatch."
            )

        if confidence["presence_threshold"] != (
            self.presence_threshold
        ):

            raise RuntimeError(
                "Presence threshold mismatch."
            )

        if geometry["proposed_vector_epsilon"] != (
            self.epsilon
        ):

            raise RuntimeError(
                "Vector epsilon mismatch."
            )

        if not np.isfinite(self.epsilon):

            raise ValueError(
                "Vector epsilon must be finite."
            )

        if self.epsilon <= 0:

            raise ValueError(
                "Vector epsilon must be positive."
            )

        if not 0 <= self.visibility_threshold <= 1:

            raise ValueError(
                "Invalid visibility threshold."
            )

        if not 0 <= self.presence_threshold <= 1:

            raise ValueError(
                "Invalid presence threshold."
            )

        if len(self.joint_names) != 10:

            raise RuntimeError(
                "Expected ten principal joint angles."
            )

        if len(set(self.joint_names)) != 10:

            raise RuntimeError(
                "Duplicate joint names."
            )

    # ========================================================
    # 3. VALIDATE LANDMARK ARRAY
    # ========================================================

    def validate_landmarks(self, landmarks):

        array = np.asarray(
            landmarks,
            dtype=np.float64
        ).copy()

        if array.shape != (
            JOINT_ANGLE_ENGINE_EXPECTED_SHAPE
        ):

            raise ValueError(
                f"Expected landmark shape (33, 5), "
                f"received {array.shape}."
            )

        return array

    # ========================================================
    # 4. CREATE LANDMARK RELIABILITY MASK
    # ========================================================

    def create_reliability_mask(
        self,
        landmarks
    ):

        array = self.validate_landmarks(
            landmarks
        )

        finite = np.isfinite(
            array
        ).all(axis=1)

        visibility = array[:, 3]

        presence = array[:, 4]

        confidence_in_range = (

            (visibility >= 0.0)

            & (visibility <= 1.0)

            & (presence >= 0.0)

            & (presence <= 1.0)
        )

        reliability = (

            finite

            & confidence_in_range

            & (
                visibility
                >= self.visibility_threshold
            )

            & (
                presence
                >= self.presence_threshold
            )
        )

        return reliability

    # ========================================================
    # 5. CONVERT IMAGE COORDINATES
    # ========================================================

    def convert_image_geometry(
        self,
        landmarks,
        width,
        height
    ):

        array = self.validate_landmarks(
            landmarks
        )

        width = float(width)

        height = float(height)

        if not np.isfinite(
            [width, height]
        ).all():

            raise ValueError(
                "Image dimensions must be finite."
            )

        if width <= 0 or height <= 0:

            raise ValueError(
                "Image dimensions must be positive."
            )

        coordinates = array[:, :2].copy()

        coordinates[:, 1] *= (
            height / width
        )

        return coordinates

    # ========================================================
    # 6. CONVERT WORLD COORDINATES
    # ========================================================

    def convert_world_geometry(
        self,
        landmarks
    ):

        array = self.validate_landmarks(
            landmarks
        )

        return array[:, :3].copy()

    # ========================================================
    # 7. CREATE VECTOR
    # ========================================================

    @staticmethod
    def calculate_vector(
        start,
        end
    ):

        start = np.asarray(
            start,
            dtype=np.float64
        )

        end = np.asarray(
            end,
            dtype=np.float64
        )

        if start.shape != end.shape:

            raise ValueError(
                "Vector endpoints must have "
                "matching dimensions."
            )

        if start.shape not in [
            (2,),
            (3,)
        ]:

            raise ValueError(
                "Only 2D and 3D vectors "
                "are supported."
            )

        return end - start

    # ========================================================
    # 8. CALCULATE VECTOR MAGNITUDE
    # ========================================================

    @staticmethod
    def vector_magnitude(vector):

        vector = np.asarray(
            vector,
            dtype=np.float64
        )

        if vector.shape not in [
            (2,),
            (3,)
        ]:

            raise ValueError(
                "Expected a 2D or 3D vector."
            )

        return float(
            np.linalg.norm(vector)
        )

    # ========================================================
    # 9. CREATE UNAVAILABLE ANGLE RESULT
    # ========================================================

    @staticmethod
    def unavailable_result(reason):

        return {

            "angle": float("nan"),

            "available": False,

            "reason": reason,

            "vector_u_norm": float("nan"),

            "vector_v_norm": float("nan"),

            "cosine": float("nan")
        }

    # ========================================================
    # 10. CALCULATE ANGLE BETWEEN VECTORS
    # ========================================================

    def calculate_vector_angle(
        self,
        vector_u,
        vector_v
    ):

        u = np.asarray(
            vector_u,
            dtype=np.float64
        )

        v = np.asarray(
            vector_v,
            dtype=np.float64
        )

        if u.shape != v.shape:

            raise ValueError(
                "Vector dimensions do not match."
            )

        if u.shape not in [
            (2,),
            (3,)
        ]:

            raise ValueError(
                "Expected 2D or 3D vectors."
            )

        if not (
            np.isfinite(u).all()

            and np.isfinite(v).all()
        ):

            return self.unavailable_result(
                "non_finite_vector"
            )

        with np.errstate(
            over="ignore",
            invalid="ignore"
        ):

            norm_u = self.vector_magnitude(u)

            norm_v = self.vector_magnitude(v)

        if not np.isfinite(
            [norm_u, norm_v]
        ).all():

            return self.unavailable_result(
                "non_finite_vector_norm"
            )

        if (
            norm_u <= self.epsilon

            or norm_v <= self.epsilon
        ):

            return self.unavailable_result(
                "degenerate_vector"
            )

        # Normalize vectors before the dot product.
        # This avoids multiplying two large norms.

        unit_u = u / norm_u

        unit_v = v / norm_v

        cosine = float(
            np.dot(unit_u, unit_v)
        )

        if not np.isfinite(cosine):

            return self.unavailable_result(
                "non_finite_cosine"
            )

        cosine = float(
            np.clip(cosine, -1.0, 1.0)
        )

        angle = float(
            np.degrees(
                np.arccos(cosine)
            )
        )

        if not np.isfinite(angle):

            return self.unavailable_result(
                "non_finite_angle"
            )

        if not 0.0 <= angle <= 180.0:

            return self.unavailable_result(
                "angle_out_of_range"
            )

        return {

            "angle": angle,

            "available": True,

            "reason": "valid_angle",

            "vector_u_norm": norm_u,

            "vector_v_norm": norm_v,

            "cosine": cosine
        }

    # ========================================================
    # 11. CALCULATE THREE-POINT JOINT ANGLE
    # ========================================================

    def calculate_three_point_angle(
        self,
        point_a,
        point_b,
        point_c
    ):

        with np.errstate(
            over="ignore",
            invalid="ignore"
        ):

            vector_u = self.calculate_vector(
                point_b,
                point_a
            )

            vector_v = self.calculate_vector(
                point_b,
                point_c
            )

        return self.calculate_vector_angle(
            vector_u,
            vector_v
        )

    # ========================================================
    # 12. CALCULATE ONE ANATOMICAL JOINT ANGLE
    # ========================================================

    def calculate_joint_angle(
        self,
        coordinates,
        reliability_mask,
        joint_name
    ):

        if joint_name not in self.triplets:

            raise KeyError(
                f"Unknown joint: {joint_name}"
            )

        coordinates = np.asarray(
            coordinates,
            dtype=np.float64
        )

        reliability_mask = np.asarray(
            reliability_mask
        )

        if coordinates.shape not in [
            (33, 2),
            (33, 3)
        ]:

            raise ValueError(
                "Expected coordinate shape "
                "(33, 2) or (33, 3)."
            )

        if reliability_mask.shape != (33,):

            raise ValueError(
                "Expected reliability mask "
                "shape (33,)."
            )

        if not np.isin(
            reliability_mask,
            [False, True]
        ).all():

            raise ValueError(
                "Reliability mask must be binary."
            )

        reliability_mask = (
            reliability_mask.astype(bool)
        )

        a, b, c = self.triplets[joint_name]

        if not reliability_mask[
            [a, b, c]
        ].all():

            return self.unavailable_result(
                "unreliable_angle_landmark"
            )

        points = coordinates[
            [a, b, c]
        ]

        if not np.isfinite(points).all():

            return self.unavailable_result(
                "non_finite_angle_coordinate"
            )

        return self.calculate_three_point_angle(
            coordinates[a],
            coordinates[b],
            coordinates[c]
        )

    # ========================================================
    # 13. CALCULATE ALL JOINT ANGLES
    # ========================================================

    def calculate_all_angles(
        self,
        coordinates,
        reliability_mask,
        source
    ):

        if source not in [
            "image",
            "world"
        ]:

            raise ValueError(
                f"Unsupported source: {source}"
            )

        coordinates = np.asarray(
            coordinates,
            dtype=np.float64
        )

        expected_shape = (

            (33, 2)

            if source == "image"

            else (33, 3)
        )

        if coordinates.shape != expected_shape:

            raise ValueError(
                f"Expected {expected_shape} "
                f"for {source} geometry."
            )

        values = {}

        masks = {}

        reasons = {}

        details = {}

        for joint_name in self.joint_names:

            result = self.calculate_joint_angle(
                coordinates,
                reliability_mask,
                joint_name
            )

            feature_name = (
                f"{source}_{joint_name}_angle"
            )

            mask_name = (
                feature_name + "_available"
            )

            values[feature_name] = (
                result["angle"]
            )

            masks[mask_name] = (
                result["available"]
            )

            reasons[feature_name] = (
                result["reason"]
            )

            details[feature_name] = result

        return {

            "source": source,

            "angle_values": values,

            "availability_masks": masks,

            "failure_reasons": reasons,

            "angle_details": details,

            "total_angles": len(values),

            "available_angles": sum(
                masks.values()
            ),

            "unavailable_angles": (
                len(values)
                - sum(masks.values())
            )
        }

    # ========================================================
    # 14. EXTRACT IMAGE-BASED 2D ANGLES
    # ========================================================

    def extract_image_angles(
        self,
        landmarks,
        width,
        height
    ):

        array = self.validate_landmarks(
            landmarks
        )

        reliability = (
            self.create_reliability_mask(
                array
            )
        )

        coordinates = (
            self.convert_image_geometry(
                array,
                width,
                height
            )
        )

        return self.calculate_all_angles(
            coordinates,
            reliability,
            source="image"
        )

    # ========================================================
    # 15. EXTRACT WORLD-BASED 3D ANGLES
    # ========================================================

    def extract_world_angles(
        self,
        landmarks
    ):

        array = self.validate_landmarks(
            landmarks
        )

        reliability = (
            self.create_reliability_mask(
                array
            )
        )

        coordinates = (
            self.convert_world_geometry(
                array
            )
        )

        return self.calculate_all_angles(
            coordinates,
            reliability,
            source="world"
        )

    # ========================================================
    # 16. COMBINED FEATURE EXTRACTION
    # ========================================================

    def extract_combined_angles(
        self,
        image_landmarks,
        world_landmarks,
        width,
        height
    ):

        image_result = (
            self.extract_image_angles(
                image_landmarks,
                width,
                height
            )
        )

        world_result = (
            self.extract_world_angles(
                world_landmarks
            )
        )

        values = {

            **image_result["angle_values"],

            **world_result["angle_values"]
        }

        masks = {

            **image_result["availability_masks"],

            **world_result["availability_masks"]
        }

        return {

            "angle_values": values,

            "availability_masks": masks,

            "image_result": image_result,

            "world_result": world_result,

            "total_angles": len(values),

            "available_angles": sum(
                masks.values()
            ),

            "unavailable_angles": (
                len(values)
                - sum(masks.values())
            )
        }