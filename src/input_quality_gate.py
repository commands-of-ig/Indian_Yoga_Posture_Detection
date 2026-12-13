"""
Phase 12.9.3
Landmark Reliability and Input Quality Gating.
"""

from dataclasses import dataclass, asdict
from itertools import product

import numpy as np


TOTAL_FEATURES = 125
TOTAL_LANDMARKS = 33

TORSO_INDICES = (11, 12, 23, 24)

UPPER_BODY_INDICES = (
    11, 12, 13, 14, 15, 16
)

LOWER_BODY_INDICES = (
    23, 24, 25, 26, 27, 28
)


# ==========================================================
# 1. QUALITY CONFIGURATION
# ==========================================================

@dataclass(frozen=True)
class QualityConfiguration:

    configuration_id: str

    minimum_available_features: int = 1

    minimum_reliable_landmarks: int = 0

    minimum_asana_confidence: float = 0.0

    require_reliable_torso: bool = False

    require_upper_and_lower_body: bool = False

    def __post_init__(self):

        if not 1 <= self.minimum_available_features <= 125:
            raise ValueError("Invalid feature threshold.")

        if not 0 <= self.minimum_reliable_landmarks <= 33:
            raise ValueError("Invalid landmark threshold.")

        if not 0 <= self.minimum_asana_confidence <= 1:
            raise ValueError("Invalid confidence threshold.")

    def to_dict(self):

        return asdict(self)


# ==========================================================
# 2. GENERATE CONTROLLED CONFIGURATIONS
# ==========================================================

def generate_quality_configurations():

    configurations = []

    combinations = product(
        [1, 15, 25, 40],
        [0, 12, 18],
        [0.0, 0.70, 0.85]
    )

    for index, values in enumerate(
        combinations,
        start=1
    ):

        features, landmarks, confidence = values

        configurations.append(
            QualityConfiguration(
                configuration_id=f"QG{index:03d}",
                minimum_available_features=features,
                minimum_reliable_landmarks=landmarks,
                minimum_asana_confidence=confidence
            )
        )

    return configurations


# ==========================================================
# 3. LANDMARK CONVERSION
# ==========================================================

def landmarks_to_array(landmarks):

    if landmarks is None:

        return np.full(
            (33, 5),
            np.nan,
            dtype=np.float64
        )

    if isinstance(landmarks, np.ndarray):

        array = np.asarray(
            landmarks,
            dtype=np.float64
        )

    else:

        rows = []

        for landmark in landmarks:

            rows.append([
                landmark.x,
                landmark.y,
                landmark.z,
                getattr(
                    landmark,
                    "visibility",
                    np.nan
                ),
                getattr(
                    landmark,
                    "presence",
                    np.nan
                )
            ])

        array = np.asarray(
            rows,
            dtype=np.float64
        )

    if array.shape != (33, 5):

        raise ValueError(
            f"Expected landmark shape (33, 5), "
            f"received {array.shape}"
        )

    return array


# ==========================================================
# 4. LANDMARK RELIABILITY ASSESSMENT
# ==========================================================

def assess_landmarks(landmarks):

    array = landmarks_to_array(
        landmarks
    )

    finite = np.isfinite(
        array
    ).all(axis=1)

    visibility = array[:, 3]

    presence = array[:, 4]

    reliable = (
        finite
        & (visibility >= 0.5)
        & (visibility <= 1.0)
        & (presence >= 0.5)
        & (presence <= 1.0)
    )

    in_frame = (
        reliable
        & (array[:, 0] >= 0.0)
        & (array[:, 0] <= 1.0)
        & (array[:, 1] >= 0.0)
        & (array[:, 1] <= 1.0)
    )

    torso_count = int(
        in_frame[list(TORSO_INDICES)].sum()
    )

    upper_count = int(
        in_frame[list(UPPER_BODY_INDICES)].sum()
    )

    lower_count = int(
        in_frame[list(LOWER_BODY_INDICES)].sum()
    )

    return {
        "reliable_landmarks": int(
            reliable.sum()
        ),
        "reliable_in_frame_landmarks": int(
            in_frame.sum()
        ),
        "reliable_torso_landmarks": torso_count,
        "reliable_upper_body_landmarks": upper_count,
        "reliable_lower_body_landmarks": lower_count,
        "torso_reliable": torso_count == 4,
        "upper_and_lower_body_available": (
            upper_count >= 3
            and lower_count >= 3
        ),
        "landmark_reliability_percentage": (
            float(reliable.sum()) / 33 * 100
        )
    }


# ==========================================================
# 5. INPUT QUALITY ASSESSMENT
# ==========================================================

class InputQualityGate:

    def __init__(self, configuration):

        if isinstance(configuration, dict):

            configuration = QualityConfiguration(
                **configuration
            )

        self.configuration = configuration

    def assess(
        self,
        pose_detected,
        available_features,
        reliable_landmarks=None,
        asana_confidence=None,
        torso_reliable=None,
        upper_and_lower_body_available=None
    ):

        config = self.configuration

        reasons = []

        if not 0 <= available_features <= 125:

            raise ValueError(
                "Invalid available feature count."
            )

        if not pose_detected:

            reasons.append(
                "no_pose_detected"
            )

        if (
            available_features
            < config.minimum_available_features
        ):

            reasons.append(
                "insufficient_geometric_features"
            )

        if config.minimum_reliable_landmarks > 0:

            if reliable_landmarks is None:

                reasons.append(
                    "landmark_reliability_unavailable"
                )

            elif (
                reliable_landmarks
                < config.minimum_reliable_landmarks
            ):

                reasons.append(
                    "insufficient_reliable_landmarks"
                )

        if config.require_reliable_torso:

            if torso_reliable is not True:

                reasons.append(
                    "unreliable_or_unavailable_torso"
                )

        if config.require_upper_and_lower_body:

            if upper_and_lower_body_available is not True:

                reasons.append(
                    "insufficient_body_coverage"
                )

        if config.minimum_asana_confidence > 0:

            if (
                asana_confidence is None
                or not np.isfinite(asana_confidence)
            ):

                reasons.append(
                    "asana_confidence_unavailable"
                )

            elif (
                asana_confidence
                < config.minimum_asana_confidence
            ):

                reasons.append(
                    "low_asana_confidence"
                )

        return {
            "quality_passed": len(reasons) == 0,
            "quality_reasons": reasons,
            "available_features": int(
                available_features
            ),
            "feature_availability_percentage": (
                available_features / 125 * 100
            ),
            "configuration_id": (
                config.configuration_id
            )
        }

    # ======================================================
    # 6. PREDICTION GATING
    # ======================================================

    def gate_prediction(
        self,
        prediction,
        quality
    ):

        output = dict(prediction)

        output["quality_passed"] = (
            quality["quality_passed"]
        )

        output["quality_reasons"] = (
            quality["quality_reasons"]
        )

        if not quality["quality_passed"]:

            output.update({
                "optimized_asana": "Uncertain",
                "optimized_asana_id": -1,
                "optimized_correctness": "Unavailable",
                "optimized_correctness_id": -1,
                "asana_abstained": True,
                "correctness_abstained": True,
                "status": "input_quality_rejected"
            })

        return output


# ==========================================================
# 7. USER-FACING FEEDBACK
# ==========================================================

def quality_feedback(reasons):

    messages = {
        "no_pose_detected":
            "Move into the camera view.",

        "insufficient_geometric_features":
            "Make more of your body visible.",

        "insufficient_reliable_landmarks":
            "Improve lighting and reduce body occlusion.",

        "landmark_reliability_unavailable":
            "Body landmark reliability is unavailable.",

        "unreliable_or_unavailable_torso":
            "Keep your shoulders and hips visible.",

        "insufficient_body_coverage":
            "Adjust the camera to include your body.",

        "low_asana_confidence":
            "Pose uncertain. Hold the posture steadily.",

        "asana_confidence_unavailable":
            "Posture classification is unavailable."
    }

    return [
        messages.get(
            reason,
            "Input quality is insufficient."
        )
        for reason in reasons
    ]


# ==========================================================
# 8. SYNTHETIC UNIT TESTS
# ==========================================================

def run_quality_tests():

    configuration = QualityConfiguration(
        configuration_id="TEST",
        minimum_available_features=25,
        minimum_reliable_landmarks=12,
        minimum_asana_confidence=0.70
    )

    gate = InputQualityGate(
        configuration
    )

    assert gate.assess(
        False, 0, 0, 0.0
    )["quality_passed"] is False

    assert gate.assess(
        True, 2, 5, 0.99
    )["quality_passed"] is False

    assert gate.assess(
        True, 50, 20, 0.95
    )["quality_passed"] is True

    assert gate.assess(
        True, 50, 20, 0.40
    )["quality_passed"] is False

    assert gate.assess(
        True, 50, None, 0.95
    )["quality_passed"] is False

    assert gate.assess(
        True, 25, 12, 0.70
    )["quality_passed"] is True

    landmarks = np.zeros(
        (33, 5),
        dtype=float
    )

    landmarks[:, :2] = 0.5

    landmarks[:, 3:] = 0.9

    quality = assess_landmarks(
        landmarks
    )

    assert quality["reliable_landmarks"] == 33

    assert quality["torso_reliable"] is True

    landmarks[23, 0] = 1.5

    quality = assess_landmarks(
        landmarks
    )

    assert quality["torso_reliable"] is False

    assert len(
        generate_quality_configurations()
    ) == 36

    return 10


if __name__ == "__main__":

    passed = run_quality_tests()

    print(
        f"[PASS] {passed} synthetic quality tests."
    )