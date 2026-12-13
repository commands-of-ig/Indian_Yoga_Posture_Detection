"""
Phase 12.9.8
Experimental refined inference engine.
"""

import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
):
    os.environ[variable] = "2"

import copy
import time

import numpy as np

from refined_model_registry import (
    RefinedModelRegistry
)

from comparative_yoga_inference import (
    ComparativeYogaInference
)


class RefinedYogaInference:

    def __init__(self, baseline_engine=None):

        self.registry = RefinedModelRegistry(
            verify_integrity=True
        )

        self.baseline_engine = (
            baseline_engine
            if baseline_engine is not None
            else ComparativeYogaInference()
        )

        self.eligible_components = (
            self.registry
            .get_experimental_components()
        )

        self.adapters = {}

        self.processed_records = 0

    def register_adapter(
        self,
        component,
        adapter
    ):

        if component not in self.eligible_components:

            raise RuntimeError(
                f"Component not eligible: {component}"
            )

        if not callable(
            getattr(adapter, "apply", None)
        ):

            raise TypeError(
                "Adapter must implement apply()"
            )

        policy = (
            self.registry.load_component_policy(
                component,
                experimental=True
            )
        )

        self.adapters[component] = {
            "adapter": adapter,
            "policy": policy
        }

    def reset(self):

        for item in self.adapters.values():

            reset = getattr(
                item["adapter"],
                "reset",
                None
            )

            if callable(reset):

                reset()

    def describe(self):

        active = list(self.adapters)

        return {
            "eligible_components":
                self.eligible_components,

            "integrated_components":
                active,

            "unintegrated_components": [
                name
                for name in self.eligible_components
                if name not in active
            ],

            "full_integration_available":
                set(active)
                == set(self.eligible_components),

            "deployment_approved": False
        }

    @staticmethod
    def normalize_prediction(result):

        if not isinstance(result, dict):

            raise TypeError(
                "Expected dictionary prediction"
            )

        required = [
            "optimized_asana",
            "optimized_correctness",
            "optimized_asana_confidence",
            "optimized_correctness_confidence"
        ]

        missing = [
            key for key in required
            if key not in result
        ]

        if missing:

            raise KeyError(
                f"Missing prediction keys: {missing}. "
                f"Available keys: {list(result)}"
            )

        return {
            "asana": result["optimized_asana"],

            "correctness":
                result["optimized_correctness"],

            "asana_confidence":
                result["optimized_asana_confidence"],

            "correctness_confidence":
                result[
                    "optimized_correctness_confidence"
                ]
        }

    @staticmethod
    def validate_prediction(prediction):

        if prediction["asana"] in (
            "Sarvangasana",
            "Viparita Karani"
        ):

            if prediction["correctness"] in (
                "Right",
                "Wrong"
            ):

                raise RuntimeError(
                    "Reference-only correctness violation"
                )

        if prediction["asana"] in (
            None,
            "Uncertain",
            "Unavailable"
        ):

            if prediction["correctness"] in (
                "Right",
                "Wrong"
            ):

                raise RuntimeError(
                    "Correctness without recognized asana"
                )

        for key in (
            "asana_confidence",
            "correctness_confidence"
        ):

            value = prediction.get(key)

            if value is None:

                continue

            value = float(value)

            if np.isinf(value):

                raise ValueError(
                    f"Invalid confidence: {key}"
                )

            if np.isfinite(value):

                if not 0 <= value <= 1:

                    raise ValueError(
                        f"Confidence outside range: {key}"
                    )

    def predict(
        self,
        feature_vector,
        context=None,
        mode="image"
    ):

        context = dict(context or {})

        start = time.perf_counter()

        baseline_raw = (
            self.baseline_engine.predict(
                feature_vector
            )
        )

        baseline = self.normalize_prediction(
            baseline_raw
        )

        baseline_ms = (
            time.perf_counter() - start
        ) * 1000

        refined = copy.deepcopy(baseline)

        refinement_start = time.perf_counter()

        applied = []

        pose_detected = context.get(
            "pose_detected",
            True
        )

        if not pose_detected:

            self.reset()

        else:

            execution_order = [
                "input_quality_gating",
                "geometric_reference_verification",
                "asana_conditioned_correctness",
                "temporal_stabilization"
            ]

            for component in execution_order:

                if component not in self.adapters:

                    continue

                if (
                    component
                    == "temporal_stabilization"
                    and mode == "image"
                ):

                    continue

                item = self.adapters[component]

                refined = item["adapter"].apply(
                    prediction=copy.deepcopy(refined),

                    feature_vector=feature_vector,

                    context=context,

                    policy=item["policy"]
                )

                self.validate_prediction(refined)

                applied.append(component)

        refinement_ms = (
            time.perf_counter()
            - refinement_start
        ) * 1000

        self.validate_prediction(baseline)

        self.validate_prediction(refined)

        self.processed_records += 1

        return {
            "version_1": baseline,

            "version_2": refined,

            "applied_components": applied,

            "asana_changed": (
                baseline["asana"]
                != refined["asana"]
            ),

            "correctness_changed": (
                baseline["correctness"]
                != refined["correctness"]
            ),

            "baseline_inference_ms":
                baseline_ms,

            "additional_refinement_ms":
                refinement_ms,

            "total_inference_ms":
                baseline_ms + refinement_ms
        }


if __name__ == "__main__":

    engine = RefinedYogaInference()

    print(engine.describe())

    print(
        "[PASS] Refined inference interface initialized"
    )