"""
Reusable landmark normalization module.

Phase 7.4:
    - Landmark input validation
    - Image aspect-ratio correction
    - Confidence-based reliability masks
    - Hip-centred translation

Future phases:
    - Body-scale normalization
    - Final coordinate masking
    - Real-time inference integration
"""

import json

import numpy as np

from config import (
    FINAL_NORMALIZATION_POLICY_PATH
)


class LandmarkNormalizer:

    EXPECTED_LANDMARKS = 33
    EXPECTED_ATTRIBUTES = 5

    def __init__(self):

        if not FINAL_NORMALIZATION_POLICY_PATH.exists():

            raise FileNotFoundError(
                "Final normalization policy not found."
            )

        self.policy = json.loads(

            FINAL_NORMALIZATION_POLICY_PATH.read_text(
                encoding="utf-8-sig"
            )
        )

        if not self.policy[
            "normalization_configuration_frozen"
        ]:

            raise ValueError(
                "Normalization policy is not frozen."
            )

        confidence_policy = self.policy[
            "confidence_policy"
        ]

        self.visibility_threshold = float(

            confidence_policy[
                "visibility_threshold"
            ]
        )

        self.presence_threshold = float(

            confidence_policy[
                "presence_threshold"
            ]
        )

        self.hip_indices = np.asarray(

            self.policy[
                "translation"
            ]["hip_indices"],

            dtype=int
        )

        self.shoulder_indices = np.asarray(

            self.policy[
                "scale_normalization"
            ]["shoulder_indices"],

            dtype=int
        )

    # ========================================================
    # 1. VALIDATE LANDMARK INPUT
    # ========================================================

    def validate_landmarks(self, landmarks):

        array = np.asarray(
            landmarks,
            dtype=np.float64
        )

        expected_shape = (

            self.EXPECTED_LANDMARKS,

            self.EXPECTED_ATTRIBUTES
        )

        if array.shape != expected_shape:

            raise ValueError(

                f"Expected shape {expected_shape}, "

                f"received {array.shape}"
            )

        return array.copy()

    # ========================================================
    # 2. GENERATE LANDMARK RELIABILITY MASK
    # ========================================================

    def create_reliability_mask(
        self,
        landmarks
    ):

        array = self.validate_landmarks(
            landmarks
        )

        visibility = array[:, 3]

        presence = array[:, 4]

        finite_attributes = np.isfinite(
            array
        ).all(axis=1)

        valid_confidence = (

            (visibility >= 0.0)

            & (visibility <= 1.0)

            & (presence >= 0.0)

            & (presence <= 1.0)
        )

        reliable = (

            finite_attributes

            & valid_confidence

            & (
                visibility >=
                self.visibility_threshold
            )

            & (
                presence >=
                self.presence_threshold
            )
        )

        return reliable

    # ========================================================
    # 3. IMAGE COORDINATE CONVERSION
    # ========================================================

    def convert_image_coordinates(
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

        # Convert y into image-width units.
        # x and estimated z remain unchanged.

        array[:, 1] *= height / width

        return array

    # ========================================================
    # 4. CALCULATE HIP CENTRE
    # ========================================================

    def calculate_hip_center(
        self,
        landmarks,
        reliability_mask
    ):

        array = self.validate_landmarks(
            landmarks
        )

        mask = np.asarray(
            reliability_mask,
            dtype=bool
        )

        if mask.shape != (33,):

            raise ValueError(
                "Invalid reliability mask shape."
            )

        if not mask[
            self.hip_indices
        ].all():

            return None

        hip_coordinates = array[
            self.hip_indices,
            :3
        ]

        if not np.isfinite(
            hip_coordinates
        ).all():

            return None

        return hip_coordinates.mean(
            axis=0
        )

    # ========================================================
    # 5. HIP-CENTRED TRANSLATION
    # ========================================================

    def translate_landmarks(
        self,
        landmarks,
        source,
        width=None,
        height=None
    ):

        original = self.validate_landmarks(
            landmarks
        )

        if source == "image":

            if width is None or height is None:

                raise ValueError(
                    "Image dimensions are required."
                )

            converted = (
                self.convert_image_coordinates(

                    original,

                    width,

                    height
                )
            )

        elif source == "world":

            converted = original.copy()

        else:

            raise ValueError(
                f"Unknown landmark source: {source}"
            )

        reliability_mask = (
            self.create_reliability_mask(
                original
            )
        )

        reliability_mask &= np.isfinite(
            converted[:, :3]
        ).all(axis=1)

        hip_center = self.calculate_hip_center(

            converted,

            reliability_mask
        )

        translated = converted.copy()

        # Unavailable coordinates remain NaN.
        # Confidence attributes remain unchanged.

        translated[:, :3] = np.nan

        coordinate_mask = np.zeros(
            33,
            dtype=bool
        )

        if hip_center is None:

            return {

                "source": source,

                "translation_valid": False,

                "reason":
                    "unreliable_hip_anchors",

                "hip_center":
                    np.full(3, np.nan),

                "landmarks":
                    translated,

                "reliability_mask":
                    reliability_mask,

                "coordinate_mask":
                    coordinate_mask
            }

        # Translate reliable coordinates only.

        translated[
            reliability_mask,
            :3
        ] = (

            converted[
                reliability_mask,
                :3
            ]

            - hip_center
        )

        coordinate_mask = (

            reliability_mask

            & np.isfinite(
                translated[:, :3]
            ).all(axis=1)
        )

        translated[
            ~coordinate_mask,
            :3
        ] = np.nan

        return {

            "source": source,

            "translation_valid": True,

            "reason": "translated",

            "hip_center": hip_center,

            "landmarks": translated,

            "reliability_mask":
                reliability_mask,

            "coordinate_mask":
                coordinate_mask
        }

    # ========================================================
    # 6. SOURCE-SPECIFIC INTERFACES
    # ========================================================

    def translate_image(
        self,
        landmarks,
        width,
        height
    ):

        return self.translate_landmarks(

            landmarks,

            source="image",

            width=width,

            height=height
        )

    def translate_world(
        self,
        landmarks
    ):

        return self.translate_landmarks(

            landmarks,

            source="world"
        )

        # ========================================================
    # 7. CALCULATE IMAGE TORSO SCALE
    # ========================================================

    def calculate_image_torso_scale(
        self,
        translation_result
    ):

        if translation_result["source"] != "image":

            raise ValueError(
                "Image-space translation is required."
            )

        if not translation_result[
            "translation_valid"
        ]:

            return {
                "scale_valid": False,
                "torso_scale": np.nan,
                "reason": "unreliable_hip_anchors"
            }

        landmarks = translation_result[
            "landmarks"
        ]

        mask = translation_result[
            "coordinate_mask"
        ]

        required_indices = np.concatenate([

            self.hip_indices,

            self.shoulder_indices
        ])

        if not mask[required_indices].all():

            return {
                "scale_valid": False,
                "torso_scale": np.nan,
                "reason": "unreliable_torso_anchors"
            }

        hip_center = landmarks[
            self.hip_indices,
            :2
        ].mean(axis=0)

        shoulder_center = landmarks[
            self.shoulder_indices,
            :2
        ].mean(axis=0)

        torso_scale = float(

            np.linalg.norm(
                shoulder_center - hip_center
            )
        )

        scale_policy = self.policy[
            "scale_normalization"
        ]

        minimum_scale = float(
            scale_policy["image_minimum_scale"]
        )

        epsilon = float(
            scale_policy["numerical_epsilon"]
        )

        if (
            not np.isfinite(torso_scale)
            or torso_scale <= epsilon
        ):

            return {
                "scale_valid": False,
                "torso_scale": torso_scale,
                "reason": "invalid_numerical_scale"
            }

        if torso_scale < minimum_scale:

            return {
                "scale_valid": False,
                "torso_scale": torso_scale,
                "reason": "torso_scale_below_threshold"
            }

        return {
            "scale_valid": True,
            "torso_scale": torso_scale,
            "reason": "valid_torso_scale"
        }

    # ========================================================
    # 8. IMAGE BODY-SCALE NORMALIZATION
    # ========================================================

    def normalize_image(
        self,
        landmarks,
        width,
        height
    ):

        translation = self.translate_image(

            landmarks,

            width,

            height
        )

        scale_result = (
            self.calculate_image_torso_scale(
                translation
            )
        )

        normalized = translation[
            "landmarks"
        ].copy()

        # Preserve confidence attributes.
        # Initialize unavailable coordinates as NaN.

        normalized[:, :3] = np.nan

        coordinate_mask = np.zeros(
            33,
            dtype=bool
        )

        if not scale_result["scale_valid"]:

            return {

                "source": "image",

                "normalization_valid": False,

                "translation_valid":
                    translation["translation_valid"],

                "reason":
                    scale_result["reason"],

                "torso_scale":
                    scale_result["torso_scale"],

                "hip_center":
                    translation["hip_center"],

                "landmarks":
                    normalized,

                "reliability_mask":
                    translation["reliability_mask"],

                "coordinate_mask":
                    coordinate_mask
            }

        torso_scale = scale_result[
            "torso_scale"
        ]

        mask = translation[
            "coordinate_mask"
        ]

        normalized[mask, :3] = (

            translation["landmarks"][mask, :3]

            / torso_scale
        )

        coordinate_mask = (

            mask

            & np.isfinite(
                normalized[:, :3]
            ).all(axis=1)
        )

        normalized[
            ~coordinate_mask,
            :3
        ] = np.nan

        return {

            "source": "image",

            "normalization_valid": True,

            "translation_valid": True,

            "reason": "normalized",

            "torso_scale": torso_scale,

            "hip_center":
                translation["hip_center"],

            "landmarks":
                normalized,

            "reliability_mask":
                translation["reliability_mask"],

            "coordinate_mask":
                coordinate_mask
        }

        # ========================================================
    # 9. CALCULATE WORLD TORSO SCALE
    # ========================================================

    def calculate_world_torso_scale(
        self,
        translation_result
    ):

        if translation_result["source"] != "world":

            raise ValueError(
                "World-space translation is required."
            )

        if not translation_result["translation_valid"]:

            return {
                "scale_valid": False,
                "torso_scale": np.nan,
                "reason": "unreliable_hip_anchors"
            }

        landmarks = translation_result["landmarks"]

        mask = translation_result["coordinate_mask"]

        required_indices = np.concatenate([
            self.hip_indices,
            self.shoulder_indices
        ])

        if not mask[required_indices].all():

            return {
                "scale_valid": False,
                "torso_scale": np.nan,
                "reason": "unreliable_torso_anchors"
            }

        # Use all three coordinate dimensions.

        hip_center = landmarks[
            self.hip_indices, :3
        ].mean(axis=0)

        shoulder_center = landmarks[
            self.shoulder_indices, :3
        ].mean(axis=0)

        torso_scale = float(
            np.linalg.norm(
                shoulder_center - hip_center
            )
        )

        scale_policy = self.policy[
            "scale_normalization"
        ]

        minimum_scale = float(
            scale_policy["world_minimum_scale"]
        )

        epsilon = float(
            scale_policy["numerical_epsilon"]
        )

        if (
            not np.isfinite(torso_scale)
            or torso_scale <= epsilon
        ):

            return {
                "scale_valid": False,
                "torso_scale": torso_scale,
                "reason": "invalid_numerical_scale"
            }

        if torso_scale < minimum_scale:

            return {
                "scale_valid": False,
                "torso_scale": torso_scale,
                "reason": "torso_scale_below_threshold"
            }

        return {
            "scale_valid": True,
            "torso_scale": torso_scale,
            "reason": "valid_torso_scale"
        }

    # ========================================================
    # 10. WORLD BODY-SCALE NORMALIZATION
    # ========================================================

    def normalize_world(self, landmarks):

        translation = self.translate_world(
            landmarks
        )

        scale_result = self.calculate_world_torso_scale(
            translation
        )

        normalized = translation["landmarks"].copy()

        # Preserve visibility and presence.

        normalized[:, :3] = np.nan

        coordinate_mask = np.zeros(
            33,
            dtype=bool
        )

        if not scale_result["scale_valid"]:

            return {

                "source": "world",

                "normalization_valid": False,

                "translation_valid":
                    translation["translation_valid"],

                "reason":
                    scale_result["reason"],

                "torso_scale":
                    scale_result["torso_scale"],

                "hip_center":
                    translation["hip_center"],

                "landmarks":
                    normalized,

                "reliability_mask":
                    translation["reliability_mask"],

                "coordinate_mask":
                    coordinate_mask
            }

        torso_scale = scale_result["torso_scale"]

        mask = translation["coordinate_mask"]

        normalized[mask, :3] = (
            translation["landmarks"][mask, :3]
            / torso_scale
        )

        coordinate_mask = (
            mask
            & np.isfinite(
                normalized[:, :3]
            ).all(axis=1)
        )

        normalized[~coordinate_mask, :3] = np.nan

        required_indices = np.concatenate([
            self.hip_indices,
            self.shoulder_indices
        ])

        normalization_valid = bool(
            coordinate_mask[required_indices].all()
        )

        if not normalization_valid:

            normalized[:, :3] = np.nan

            coordinate_mask[:] = False

        return {

            "source": "world",

            "normalization_valid":
                normalization_valid,

            "translation_valid": True,

            "reason": (
                "normalized"
                if normalization_valid
                else "nonfinite_normalized_anchors"
            ),

            "torso_scale": torso_scale,

            "hip_center":
                translation["hip_center"],

            "landmarks":
                normalized,

            "reliability_mask":
                translation["reliability_mask"],

            "coordinate_mask":
                coordinate_mask
        }