
"""
Reusable frozen feature schema.

Used by offline feature generation and future
real-time webcam inference.
"""

import json
import hashlib

import numpy as np
import pandas as pd

from config import (
    PROJECT_ROOT,
    FINAL_FEATURE_CONFIGURATION_PATH,
    FEATURE_GENERATION_HANDOVER_PATH
)


class FrozenFeatureSchema:

    def __init__(
        self,
        verify_implementations=False
    ):

        handover = json.loads(
            FEATURE_GENERATION_HANDOVER_PATH.read_text(
                encoding="utf-8-sig"
            )
        )

        expected_hash = handover[
            "configuration_sha256"
        ]

        actual_hash = self.file_hash(
            FINAL_FEATURE_CONFIGURATION_PATH
        )

        if actual_hash != expected_hash:

            raise RuntimeError(
                "Frozen configuration hash mismatch."
            )

        self.configuration = json.loads(
            FINAL_FEATURE_CONFIGURATION_PATH.read_text(
                encoding="utf-8-sig"
            )
        )

        if not self.configuration[
            "feature_schema_frozen"
        ]:

            raise RuntimeError(
                "Feature schema is not frozen."
            )

        self.feature_names = self.configuration[
            "ordered_geometric_features"
        ]

        self.mask_names = self.configuration[
            "ordered_availability_masks"
        ]

        self.predictor_names = self.configuration[
            "ordered_candidate_predictors"
        ]

        self.dataset_columns = self.configuration[
            "ordered_dataset_columns"
        ]

        self.identity_columns = self.configuration[
            "identity_columns"
        ]

        self.feature_count = len(
            self.feature_names
        )

        self.predictor_count = len(
            self.predictor_names
        )

        self.validate_schema()

        if verify_implementations:

            self.verify_implementation_files()

    @staticmethod
    def file_hash(path):

        digest = hashlib.sha256()

        with path.open("rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                digest.update(chunk)

        return digest.hexdigest()

    def validate_schema(self):

        if self.feature_count != 125:

            raise ValueError(
                "Expected 125 geometric features."
            )

        if len(self.mask_names) != 125:

            raise ValueError(
                "Expected 125 availability masks."
            )

        if self.predictor_count != 250:

            raise ValueError(
                "Expected 250 candidate predictors."
            )

        if len(set(self.predictor_names)) != 250:

            raise ValueError(
                "Duplicate predictor names."
            )

        if self.mask_names != [
            name + "_available"
            for name in self.feature_names
        ]:

            raise ValueError(
                "Invalid feature-mask mapping."
            )

        if self.predictor_names != (
            self.feature_names + self.mask_names
        ):

            raise ValueError(
                "Invalid predictor ordering."
            )

        if self.dataset_columns != (
            self.identity_columns
            + self.predictor_names
        ):

            raise ValueError(
                "Invalid dataset column ordering."
            )

    def verify_implementation_files(self):

        files = {
            **self.configuration[
                "implementation_file_sha256"
            ],

            **self.configuration[
                "definition_file_sha256"
            ]
        }

        for relative_path, record in files.items():

            path = PROJECT_ROOT / relative_path

            if not path.is_file():

                raise FileNotFoundError(path)

            if self.file_hash(path) != record["sha256"]:

                raise RuntimeError(
                    f"Frozen implementation changed: "
                    f"{relative_path}"
                )

        return True

    def validate_matrix(
        self,
        values,
        masks
    ):

        values = np.asarray(
            values,
            dtype=np.float64
        )

        masks = np.asarray(masks)

        if values.ndim != 2:

            raise ValueError(
                "Expected a two-dimensional matrix."
            )

        if values.shape[1] != self.feature_count:

            raise ValueError(
                "Incorrect geometric feature count."
            )

        if values.shape != masks.shape:

            raise ValueError(
                "Feature-mask shape mismatch."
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
                "Available features must be finite."
            )

        if not np.isnan(
            values[~available]
        ).all():

            raise ValueError(
                "Unavailable features must be NaN."
            )

        return values, available

    def build_feature_vector(
        self,
        feature_values,
        availability_masks,
        include_masks=True
    ):

        if set(feature_values) != set(
            self.feature_names
        ):

            raise ValueError(
                "Feature dictionary does not match "
                "the frozen schema."
            )

        if set(availability_masks) != set(
            self.mask_names
        ):

            raise ValueError(
                "Availability dictionary does not match "
                "the frozen schema."
            )

        values = np.array([
            feature_values[name]
            for name in self.feature_names
        ], dtype=float).reshape(1, -1)

        masks = np.array([
            availability_masks[name]
            for name in self.mask_names
        ]).reshape(1, -1)

        values, available = self.validate_matrix(
            values,
            masks
        )

        if include_masks:

            return np.concatenate(
                [
                    values,
                    available.astype(float)
                ],
                axis=1
            )

        return values

    def build_feature_dataframe(
        self,
        feature_values,
        availability_masks,
        include_masks=True
    ):

        vector = self.build_feature_vector(
            feature_values,
            availability_masks,
            include_masks
        )

        columns = (
            self.predictor_names
            if include_masks
            else self.feature_names
        )

        return pd.DataFrame(
            vector,
            columns=columns
        )

    def validate_dataset(self, frame):

        if list(frame.columns) != (
            self.dataset_columns
        ):

            raise ValueError(
                "Dataset columns do not match "
                "the frozen schema."
            )

        if not frame["sha256"].is_unique:

            raise ValueError(
                "Duplicate dataset identities."
            )

        if frame[
            self.identity_columns
        ].isna().any().any():

            raise ValueError(
                "Missing identity metadata."
            )

        values = frame[
            self.feature_names
        ].to_numpy(dtype=float)

        masks = frame[
            self.mask_names
        ].to_numpy()

        values, available = self.validate_matrix(
            values,
            masks
        )

        return {
            "dataset_rows": len(frame),

            "geometric_features":
                self.feature_count,

            "candidate_predictors":
                self.predictor_count,

            "available_measurements":
                int(available.sum()),

            "missing_measurements":
                int((~available).sum()),

            "dataset_validation_passed":
                True
        }
