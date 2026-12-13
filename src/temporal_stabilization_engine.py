"""
Phase 12.9.6
Lightweight temporal prediction stabilization.

No classifier training or additional pose inference.
"""

from collections import deque, defaultdict
from dataclasses import dataclass, asdict
from itertools import product
import math


ASANA_CLASSES = (
    "Anantasana",
    "Ardhakati Chakrasana",
    "Bhujangasana",
    "Kati Chakrasana",
    "Marjariasana",
    "Parvatasana",
    "Sarvangasana",
    "Tadasana",
    "Vajrasana",
    "Viparita Karani"
)

REFERENCE_ONLY_ASANAS = (
    "Sarvangasana",
    "Viparita Karani"
)

SUPPORTED_ASANAS = tuple(
    name for name in ASANA_CLASSES
    if name not in REFERENCE_ONLY_ASANAS
)

UNCERTAIN = "Uncertain"


# ==========================================================
# 1. TEMPORAL CONFIGURATION
# ==========================================================

@dataclass(frozen=True)
class TemporalConfiguration:

    configuration_id: str = "TS000"

    window_size: int = 3

    voting_method: str = "confidence"

    confirmation_frames: int = 2

    minimum_vote_share: float = 0.60

    maximum_frame_gap_seconds: float = 1.0

    def __post_init__(self):

        if self.window_size not in (1, 3, 5, 7):
            raise ValueError("Invalid window size")

        if self.voting_method not in (
            "uniform",
            "confidence"
        ):
            raise ValueError("Invalid voting method")

        if not (
            1 <= self.confirmation_frames
            <= self.window_size
        ):
            raise ValueError(
                "Invalid confirmation frame count"
            )

        if not (
            0.5 <= self.minimum_vote_share <= 1
        ):
            raise ValueError("Invalid vote share")

        if self.maximum_frame_gap_seconds <= 0:
            raise ValueError("Invalid frame gap")

    def to_dict(self):

        return asdict(self)


def generate_configurations():

    configurations = []

    for index, parameters in enumerate(
        product(
            [3, 5, 7],
            ["uniform", "confidence"],
            [2, 3]
        ),
        start=1
    ):

        window, voting, confirmation = parameters

        configurations.append(
            TemporalConfiguration(
                configuration_id=f"TS{index:03d}",
                window_size=window,
                voting_method=voting,
                confirmation_frames=confirmation
            )
        )

    return configurations


# ==========================================================
# 2. INPUT VALIDATION
# ==========================================================

def normalize_confidence(value):

    try:

        value = float(value)

    except (TypeError, ValueError):

        return 0.0

    if not math.isfinite(value):

        return 0.0

    if not 0 <= value <= 1:

        raise ValueError(
            "Confidence must be between 0 and 1"
        )

    return value


def normalize_asana(value):

    return (
        value
        if value in ASANA_CLASSES
        else UNCERTAIN
    )


def normalize_correctness(value):

    return (
        value
        if value in ("Right", "Wrong")
        else UNCERTAIN
    )


# ==========================================================
# 3. TEMPORAL ENGINE
# ==========================================================

class TemporalStabilizationEngine:

    def __init__(self, configuration=None):

        self.configuration = (
            configuration
            or TemporalConfiguration()
        )

        self.asana_history = deque(
            maxlen=self.configuration.window_size
        )

        self.correctness_history = deque(
            maxlen=self.configuration.window_size
        )

        self.last_timestamp = None

        self.last_raw_asana = None

        self.last_raw_correctness = None

        self.asana_run_length = 0

        self.correctness_run_length = 0

        self.reset_count = 0

    def reset(self):

        self.asana_history.clear()

        self.correctness_history.clear()

        self.last_timestamp = None

        self.last_raw_asana = None

        self.last_raw_correctness = None

        self.asana_run_length = 0

        self.correctness_run_length = 0

        self.reset_count += 1

    def clear_correctness(self):

        self.correctness_history.clear()

        self.last_raw_correctness = None

        self.correctness_run_length = 0

    def vote(self, history):

        if not history:

            return UNCERTAIN, 0.0

        scores = defaultdict(float)

        for label, confidence in history:

            weight = (
                1.0
                if self.configuration.voting_method
                == "uniform"
                else max(confidence, 1e-6)
            )

            scores[label] += weight

        ranked = sorted(
            scores.items(),
            key=lambda item: (
                -item[1],
                item[0]
            )
        )

        winner, score = ranked[0]

        total = sum(scores.values())

        share = score / total

        if len(ranked) > 1:

            if math.isclose(
                ranked[0][1],
                ranked[1][1],
                rel_tol=1e-9,
                abs_tol=1e-12
            ):

                return UNCERTAIN, share

        if share < (
            self.configuration.minimum_vote_share
        ):

            return UNCERTAIN, share

        return winner, share

    def abstention_result(self, reason):

        return {
            "stabilized_asana": UNCERTAIN,

            "stabilized_correctness": UNCERTAIN,

            "asana_vote_share": 0.0,

            "correctness_vote_share": 0.0,

            "asana_history_size": len(
                self.asana_history
            ),

            "correctness_history_size": len(
                self.correctness_history
            ),

            "status": reason,

            "reset_count": self.reset_count
        }

    def update(
        self,
        pose_detected,
        asana,
        asana_confidence,
        correctness,
        correctness_confidence,
        quality_accepted=True,
        timestamp=None
    ):

        # --------------------------------------------------
        # A. Handle time discontinuities
        # --------------------------------------------------

        if timestamp is not None:

            timestamp = float(timestamp)

            if not math.isfinite(timestamp):

                raise ValueError("Invalid timestamp")

            if self.last_timestamp is not None:

                gap = timestamp - self.last_timestamp

                if (
                    gap < 0
                    or gap >
                    self.configuration
                    .maximum_frame_gap_seconds
                ):

                    self.reset()

            self.last_timestamp = timestamp

        # --------------------------------------------------
        # B. Immediate pose-loss and quality reset
        # --------------------------------------------------

        if not pose_detected:

            self.reset()

            return self.abstention_result(
                "pose_not_detected"
            )

        if not quality_accepted:

            self.reset()

            return self.abstention_result(
                "input_quality_rejected"
            )

        asana = normalize_asana(asana)

        correctness = normalize_correctness(
            correctness
        )

        asana_confidence = normalize_confidence(
            asana_confidence
        )

        correctness_confidence = (
            normalize_confidence(
                correctness_confidence
            )
        )

        if asana == UNCERTAIN:

            self.reset()

            return self.abstention_result(
                "current_asana_uncertain"
            )

        # --------------------------------------------------
        # C. Asana temporal voting
        # --------------------------------------------------

        if asana == self.last_raw_asana:

            self.asana_run_length += 1

        else:

            self.asana_run_length = 1

            self.clear_correctness()

        self.last_raw_asana = asana

        self.asana_history.append(
            (asana, asana_confidence)
        )

        asana_winner, asana_share = self.vote(
            self.asana_history
        )

        asana_confirmed = (
            asana_winner == asana

            and self.asana_run_length
            >= self.configuration.confirmation_frames
        )

        stable_asana = (
            asana
            if asana_confirmed
            else UNCERTAIN
        )

        stable_correctness = UNCERTAIN

        correctness_share = 0.0

        status = "asana_confirmation_pending"

        # --------------------------------------------------
        # D. Correctness stabilization
        # --------------------------------------------------

        if stable_asana == UNCERTAIN:

            self.clear_correctness()

        elif stable_asana not in SUPPORTED_ASANAS:

            self.clear_correctness()

            status = "reference_only_asana"

        elif correctness == UNCERTAIN:

            self.clear_correctness()

            status = "current_correctness_uncertain"

        elif correctness == "Wrong":

            # Never preserve a historical Right
            # decision over a current Wrong decision.

            self.clear_correctness()

            self.correctness_history.append(
                ("Wrong", correctness_confidence)
            )

            self.last_raw_correctness = "Wrong"

            self.correctness_run_length = 1

            stable_correctness = "Wrong"

            correctness_share = 1.0

            status = "current_wrong_preserved"

        else:

            # Right requires temporal confirmation.

            if correctness == (
                self.last_raw_correctness
            ):

                self.correctness_run_length += 1

            else:

                self.correctness_run_length = 1

            self.last_raw_correctness = correctness

            self.correctness_history.append(
                (
                    correctness,
                    correctness_confidence
                )
            )

            winner, correctness_share = self.vote(
                self.correctness_history
            )

            if (
                winner == "Right"

                and self.correctness_run_length
                >= self.configuration
                .confirmation_frames
            ):

                stable_correctness = "Right"

                status = "prediction_stabilized"

            else:

                status = "right_confirmation_pending"

        return {
            "stabilized_asana": stable_asana,

            "stabilized_correctness":
                stable_correctness,

            "asana_vote_share": float(
                asana_share
            ),

            "correctness_vote_share": float(
                correctness_share
            ),

            "asana_history_size": len(
                self.asana_history
            ),

            "correctness_history_size": len(
                self.correctness_history
            ),

            "status": status,

            "reset_count": self.reset_count
        }


# ==========================================================
# 4. SYNTHETIC UNIT TESTS
# ==========================================================

def run_temporal_tests():

    engine = TemporalStabilizationEngine()

    def update(
        asana="Tadasana",
        correctness="Right",
        pose=True,
        quality=True,
        timestamp=None
    ):

        return engine.update(
            pose_detected=pose,

            asana=asana,

            asana_confidence=0.95,

            correctness=correctness,

            correctness_confidence=0.90,

            quality_accepted=quality,

            timestamp=timestamp
        )

    tests = []

    def verify(name, condition):

        assert condition, name

        tests.append(name)

    # Test 1: Initial confirmation.

    result = update()

    verify(
        "initial_asana_confirmation",
        result["stabilized_asana"] == UNCERTAIN
    )

    # Test 2: Stable repeated asana.

    result = update()

    verify(
        "repeated_asana_confirmed",
        result["stabilized_asana"] == "Tadasana"
    )

    # Test 3: Stable Right.

    result = update()

    verify(
        "right_confirmation",
        result["stabilized_correctness"] == "Right"
    )

    # Test 4: Immediate Wrong preservation.

    result = update(correctness="Wrong")

    verify(
        "wrong_not_overridden",
        result["stabilized_correctness"] == "Wrong"
    )

    # Test 5: No historical Right persistence.

    result = update(correctness="Uncertain")

    verify(
        "uncertain_preserved",
        result["stabilized_correctness"]
        == UNCERTAIN
    )

    # Test 6: Isolated asana disagreement.

    result = update(asana="Kati Chakrasana")

    verify(
        "isolated_asana_abstention",
        result["stabilized_asana"] == UNCERTAIN
    )

    # Test 7: Pose loss.

    result = update(pose=False)

    verify(
        "pose_loss_reset",
        result["asana_history_size"] == 0

        and result["correctness_history_size"] == 0

        and result["stabilized_asana"] == UNCERTAIN
    )

    # Test 8: Quality rejection.

    update()

    result = update(quality=False)

    verify(
        "quality_rejection_reset",
        result["asana_history_size"] == 0
    )

    # Test 9: Reference-only correctness.

    for _ in range(5):

        result = update(
            asana="Sarvangasana"
        )

    verify(
        "reference_only_correctness_abstention",
        result["stabilized_asana"] == "Sarvangasana"

        and result["stabilized_correctness"]
        == UNCERTAIN
    )

    # Test 10: Explicit uncertainty.

    result = update(asana="Uncertain")

    verify(
        "current_asana_uncertainty",
        result["asana_history_size"] == 0

        and result["stabilized_asana"] == UNCERTAIN
    )

    # Test 11: Bounded history.

    for _ in range(100):

        result = update()

    verify(
        "bounded_temporal_memory",
        result["asana_history_size"] <= 3

        and result["correctness_history_size"] <= 3
    )

    # Test 12: Time-gap reset.

    update(timestamp=1.0)

    result = update(timestamp=5.0)

    verify(
        "timestamp_gap_reset",
        result["asana_history_size"] == 1

        and result["stabilized_asana"] == UNCERTAIN
    )

    # Test 13: Configuration grid.

    verify(
        "configuration_grid_size",
        len(generate_configurations()) == 12
    )

    return tests


if __name__ == "__main__":

    results = run_temporal_tests()

    for name in results:

        print("[PASS]", name)

    print(
        f"[PASS] {len(results)} temporal tests."
    )