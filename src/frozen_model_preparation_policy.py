
"""
Phase 9.13 - Frozen Model Preparation Policy

Reusable policy loader for model training,
evaluation and future real-time inference.
"""

import json
import hashlib

import numpy as np

from config import PROJECT_ROOT, REPORTS_DIR
from frozen_feature_schema import FrozenFeatureSchema


POLICY_PATH = (
    REPORTS_DIR / "final_model_preparation_policy.json"
)

SUMMARY_PATH = (
    REPORTS_DIR
    / "model_preparation_policy_freeze_summary.json"
)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def require(condition, message):

    if not bool(condition):

        raise RuntimeError(message)


class FrozenModelPreparationPolicy:

    def __init__(self, verify_artifacts=True):

        require(
            POLICY_PATH.is_file(),
            "Frozen model preparation policy is missing."
        )

        require(
            SUMMARY_PATH.is_file(),
            "Policy freeze completion summary is missing."
        )

        self.policy = json.loads(
            POLICY_PATH.read_text(
                encoding="utf-8-sig"
            )
        )

        self.summary = json.loads(
            SUMMARY_PATH.read_text(
                encoding="utf-8-sig"
            )
        )

        require(
            self.policy["policy_status"] == "frozen",
            "Model preparation policy is not frozen."
        )

        require(
            self.summary[
                "model_preparation_policy_frozen"
            ],
            "Policy freeze did not complete."
        )

        require(
            sha256_file(POLICY_PATH)
            == self.summary["policy_sha256"],
            "Frozen policy integrity verification failed."
        )

        self.schema = FrozenFeatureSchema(
            verify_implementations=verify_artifacts
        )

        self.predictor_names = list(
            self.policy["predictor_policy"][
                "predictor_names"
            ]
        )

        self.feature_indices = tuple(
            self.policy["predictor_policy"][
                "feature_indices"
            ]
        )

        self.mask_indices = tuple(
            self.policy["predictor_policy"][
                "mask_indices"
            ]
        )

        self.pipeline_ids = tuple(
            self.policy["preprocessing_policy"][
                "candidate_pipeline_ids"
            ]
        )

        self.imbalance_strategies = tuple(
            self.policy["imbalance_policy"][
                "candidate_strategies"
            ]
        )

        self.asana_classes = tuple(
            self.policy["target_policy"][
                "asana_classes"
            ]
        )

        self.supported_correctness_asanas = tuple(
            self.policy["target_policy"][
                "supported_correctness_asanas"
            ]
        )

        self.reference_only_asanas = tuple(
            self.policy["target_policy"][
                "reference_only_asanas"
            ]
        )

        self.random_state = int(
            self.policy["random_state"]
        )

        self.cv_fold_counts = dict(
            self.policy["cross_validation_policy"][
                "formal_fold_counts"
            ]
        )

        require(
            self.predictor_names
            == list(self.schema.predictor_names),
            "Frozen predictor order mismatch."
        )

        require(
            len(self.feature_indices) == 125
            and len(self.mask_indices) == 125,
            "Invalid frozen predictor indices."
        )

        require(
            set(self.feature_indices)
            .isdisjoint(self.mask_indices),
            "Geometry and mask indices overlap."
        )

        require(
            set(self.feature_indices)
            | set(self.mask_indices)
            == set(range(250)),
            "Predictor indices do not cover schema."
        )

        require(
            len(self.pipeline_ids) == 12,
            "Invalid candidate pipeline count."
        )

        require(
            len(self.imbalance_strategies) == 3,
            "Invalid imbalance strategy count."
        )

        if verify_artifacts:

            self.verify_protected_artifacts()

    def verify_protected_artifacts(self):

        registry = self.policy[
            "protected_artifact_sha256"
        ]

        for name, expected in registry.items():

            path = PROJECT_ROOT / name

            require(
                path.is_file(),
                f"Missing protected artifact: {name}"
            )

            require(
                sha256_file(path) == expected,
                f"Protected artifact changed: {name}"
            )

        return len(registry)

    def validate_pipeline_id(self, pipeline_id):

        require(
            pipeline_id in self.pipeline_ids,
            f"Unapproved pipeline: {pipeline_id}"
        )

        return True

    def validate_imbalance_strategy(self, strategy):

        require(
            strategy in self.imbalance_strategies,
            f"Unapproved imbalance strategy: {strategy}"
        )

        return True

    def validate_correctness_asana(self, asana):

        require(
            asana in self.supported_correctness_asanas,
            f"Binary correctness unavailable for: {asana}"
        )

        return True

    def validate_raw_predictors(self, X):

        X = np.asarray(X, dtype=np.float64)

        require(
            X.ndim == 2 and X.shape[1] == 250,
            "Expected predictor matrix with 250 columns."
        )

        geometry = X[:, self.feature_indices]

        masks = X[:, self.mask_indices]

        require(
            np.isin(masks, [0, 1]).all(),
            "Availability masks must be binary."
        )

        require(
            not np.isinf(geometry).any(),
            "Infinite geometric features detected."
        )

        require(
            np.array_equal(
                np.isfinite(geometry),
                masks.astype(bool)
            ),
            "Geometry and availability masks disagree."
        )

        return X

    def available_feature_counts(self, X):

        X = self.validate_raw_predictors(X)

        return X[:, self.mask_indices].sum(
            axis=1
        ).astype(int)

    def minimum_inference_eligibility(self, X):

        counts = self.available_feature_counts(X)

        # This is only a mandatory minimum gate.
        # It is not a guarantee of reliable prediction.

        return counts > 0

    def inference_status(self, X):

        counts = self.available_feature_counts(X)

        return [
            {
                "available_features": int(count),
                "total_features": 125,
                "availability_percentage":
                    float(count / 125 * 100),
                "minimum_gate_passed":
                    bool(count > 0),
                "status": (
                    "eligible_for_further_quality_checks"
                    if count > 0
                    else "abstain_no_geometric_features"
                )
            }
            for count in counts
        ]

    def get_evaluation_policy(self, task):

        require(
            task in (
                "asana",
                "supervised_correctness"
            ),
            f"Unsupported primary task: {task}"
        )

        return dict(
            self.policy["evaluation_policy"][task]
        )

    def get_policy_summary(self):

        return {
            "policy_version":
                self.policy["policy_version"],
            "policy_status":
                self.policy["policy_status"],
            "raw_predictors":
                len(self.predictor_names),
            "geometric_features":
                len(self.feature_indices),
            "availability_masks":
                len(self.mask_indices),
            "candidate_pipelines":
                len(self.pipeline_ids),
            "imbalance_strategies":
                len(self.imbalance_strategies),
            "asana_classes":
                len(self.asana_classes),
            "supported_correctness_asanas":
                len(self.supported_correctness_asanas),
            "reference_only_asanas":
                list(self.reference_only_asanas),
            "random_state":
                self.random_state,
            "primary_selection_metric":
                "macro_f1",
            "final_model_selected":
                False
        }
