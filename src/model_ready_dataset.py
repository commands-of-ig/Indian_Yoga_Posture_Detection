
"""
Phase 9.11 - Model-Ready Dataset Engine

Provides:
    - Dataset loading
    - Reversible target encoding
    - Asana-conditioned correctness datasets
    - Group-aware cross-validation
    - Fold-specific preprocessing
    - Training-only imbalance handling
    - Dataset integrity verification
"""

import json
import hashlib

import numpy as np
import pandas as pd

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    REPORTS_DIR
)

from frozen_feature_schema import FrozenFeatureSchema

from model_preprocessing_pipeline import (
    build_preprocessing_pipeline,
    prepare_training_data
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEPARATED_ROOT = (
    DATA_DIR
    / "model_preparation"
    / "separated"
)

MODEL_READY_ROOT = (
    DATA_DIR
    / "model_preparation"
    / "model_ready"
)

ENCODING_PATH = (
    MODEL_READY_ROOT
    / "target_encodings.json"
)

REGISTRY_PATH = (
    MODEL_READY_ROOT
    / "dataset_registry.json"
)

TASKS = (
    "asana",
    "correctness",
    "conditioned_correctness",
    "supervised_correctness",
    "reference",
    "step"
)

SPLITS = (
    "train",
    "validation",
    "test"
)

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

SUPPORTED_CORRECTNESS_ASANAS = tuple(
    name
    for name in ASANA_CLASSES
    if name not in REFERENCE_ONLY_ASANAS
)

EXPECTED_COUNTS = {
    "asana": {
        "train": 4515,
        "validation": 975,
        "test": 939
    },
    "correctness": {
        "train": 4785,
        "validation": 1044,
        "test": 1003
    },
    "conditioned_correctness": {
        "train": 4515,
        "validation": 975,
        "test": 939
    },
    "supervised_correctness": {
        "train": 4416,
        "validation": 955,
        "test": 915
    },
    "reference": {
        "train": 99,
        "validation": 20,
        "test": 24
    },
    "step": {
        "train": 4005,
        "validation": 858,
        "test": 826
    }
}


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def require(condition, message):

    if not bool(condition):
        raise RuntimeError(message)


def read_json(path):

    require(
        path.is_file(),
        f"Missing JSON artifact: {path}"
    )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256_file(path):

    require(
        path.is_file(),
        f"Missing artifact: {path}"
    )

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def verify_hash_registry(registry):

    for name, expected in registry.items():

        require(
            sha256_file(
                PROJECT_ROOT / name
            ) == expected,
            f"Artifact integrity failure: {name}"
        )


# ============================================================
# 3. REVERSIBLE TARGET ENCODER
# ============================================================

class YogaTargetEncoder:

    def __init__(self, classes):

        self.classes = tuple(classes)

        require(
            len(self.classes) > 0,
            "Empty target encoding."
        )

        require(
            len(self.classes) == len(set(self.classes)),
            "Duplicate target classes."
        )

        self.label_to_id = {
            label: index
            for index, label in enumerate(self.classes)
        }

        self.id_to_label = {
            index: label
            for label, index in self.label_to_id.items()
        }

    def encode(self, labels):

        labels = np.asarray(labels)

        require(
            labels.ndim == 1,
            "Expected one-dimensional labels."
        )

        require(
            not pd.isna(labels).any(),
            "Missing target labels."
        )

        unknown = (
            set(labels) - set(self.classes)
        )

        require(
            not unknown,
            f"Unknown target labels: {unknown}"
        )

        return np.array(
            [
                self.label_to_id[label]
                for label in labels
            ],
            dtype=np.int64
        )

    def decode(self, encoded):

        encoded = np.asarray(encoded)

        require(
            encoded.ndim == 1,
            "Expected one-dimensional encoded targets."
        )

        require(
            np.issubdtype(encoded.dtype, np.integer),
            "Encoded labels must be integers."
        )

        require(
            np.all(encoded >= 0)
            and np.all(encoded < len(self.classes)),
            "Invalid numerical target."
        )

        return np.array(
            [
                self.id_to_label[int(value)]
                for value in encoded
            ],
            dtype=object
        )

    def to_dict(self):

        return {
            "classes": list(self.classes),
            "class_count": len(self.classes),
            "label_to_id": self.label_to_id
        }


# ============================================================
# 4. DATASET LOADER
# ============================================================

class ModelReadyDatasetLoader:

    def __init__(
        self,
        verify_integrity=True,
        require_registry=True
    ):

        self.schema = FrozenFeatureSchema(
            verify_implementations=True
        )

        self.cv_handover = read_json(
            REPORTS_DIR
            / "group_cv_handover.json"
        )

        self.encodings = read_json(
            ENCODING_PATH
        )

        self.registry = None

        if require_registry:

            self.registry = read_json(
                REGISTRY_PATH
            )

            if verify_integrity:

                verify_hash_registry(
                    self.registry["source_sha256"]
                )

                require(
                    sha256_file(ENCODING_PATH)
                    == self.registry["encoding_sha256"],
                    "Target encoding integrity failure."
                )

        self.verify_integrity = verify_integrity

    # ========================================================
    # 5. VALIDATE RAW PREDICTORS
    # ========================================================

    def validate_predictors(self, X):

        require(
            X.ndim == 2
            and X.shape[1]
            == self.schema.predictor_count,
            "Incorrect predictor dimensions."
        )

        names = list(
            self.schema.predictor_names
        )

        feature_indices = [
            names.index(name)
            for name in self.schema.feature_names
        ]

        mask_indices = [
            names.index(name)
            for name in self.schema.mask_names
        ]

        geometry = X[:, feature_indices]

        masks = X[:, mask_indices]

        require(
            np.isin(masks, [0, 1]).all(),
            "Nonbinary availability masks."
        )

        require(
            not np.isinf(geometry).any(),
            "Infinite geometric predictors."
        )

        require(
            np.array_equal(
                np.isfinite(geometry),
                masks.astype(bool)
            ),
            "Feature-mask consistency failure."
        )

        return masks.sum(axis=1).astype(int)

    # ========================================================
    # 6. LOAD FORMAL FOLD ASSIGNMENTS
    # ========================================================

    def load_fold_assignments(
        self,
        task,
        metadata,
        labels
    ):

        require(
            task in (
                "asana",
                "supervised_correctness"
            ),
            "Formal CV unavailable for this task."
        )

        path = (
            PROJECT_ROOT
            / self.cv_handover[
                "fold_assignment_paths"
            ][task]
        )

        require(
            sha256_file(path)
            == self.cv_handover[
                "fold_assignment_sha256"
            ][task],
            "Formal CV assignment integrity failure."
        )

        assignments = pd.read_csv(path)

        require(
            len(assignments) == len(metadata),
            "CV assignment row count mismatch."
        )

        require(
            np.array_equal(
                assignments["row_index"],
                metadata["row_index"]
            ),
            "CV row-index mismatch."
        )

        for column in (
            "sha256",
            "similarity_group_id",
            "asana_name",
            "task_class"
        ):

            require(
                np.array_equal(
                    assignments[column].astype(str),
                    metadata[column].astype(str)
                ),
                f"CV alignment failure: {column}"
            )

        require(
            np.array_equal(
                assignments["target"].astype(str),
                labels
            ),
            "CV target mismatch."
        )

        require(
            assignments["split"].eq("train").all(),
            "Nontraining CV records detected."
        )

        require(
            assignments.groupby(
                "similarity_group_id"
            )["heldout_fold"].nunique().eq(1).all(),
            "CV group leakage detected."
        )

        folds = assignments[
            "heldout_fold"
        ].to_numpy(dtype=np.int64)

        n_splits = self.cv_handover[
            "selected_configurations"
        ][task]["n_splits"]

        require(
            set(folds) == set(
                range(1, n_splits + 1)
            ),
            "Invalid CV fold identifiers."
        )

        return folds

    # ========================================================
    # 7. LOAD DATASET
    # ========================================================

    def load(
        self,
        task,
        split="train",
        asana=None
    ):

        require(
            task in TASKS,
            f"Unknown task: {task}"
        )

        require(
            split in SPLITS,
            f"Unknown split: {split}"
        )

        if asana is not None:

            require(
                task in (
                    "supervised_correctness",
                    "reference"
                ),
                "Unsupported asana-conditioned task."
            )

            supported = (
                SUPPORTED_CORRECTNESS_ASANAS
                if task == "supervised_correctness"
                else REFERENCE_ONLY_ASANAS
            )

            require(
                asana in supported,
                f"Unsupported asana: {asana}"
            )

        directory = (
            SEPARATED_ROOT
            / task
            / split
        )

        X = np.load(
            directory / "X.npy",
            allow_pickle=False
        )

        targets = pd.read_csv(
            directory / "y.csv"
        )

        groups = pd.read_csv(
            directory / "groups.csv"
        )

        metadata = pd.read_csv(
            directory / "metadata.csv"
        )

        expected = EXPECTED_COUNTS[task][split]

        require(
            X.shape == (
                expected,
                self.schema.predictor_count
            ),
            "Unexpected predictor matrix shape."
        )

        require(
            X.dtype == np.float64,
            "Unexpected predictor data type."
        )

        for frame in (
            targets,
            groups,
            metadata
        ):

            require(
                len(frame) == expected,
                "Dataset row count mismatch."
            )

            require(
                np.array_equal(
                    frame["row_index"],
                    np.arange(expected)
                ),
                "Dataset row alignment failure."
            )

        require(
            metadata["split"].eq(split).all(),
            "Dataset split mismatch."
        )

        require(
            metadata["sha256"].is_unique,
            "Duplicate image hashes."
        )

        require(
            not metadata[
                ["sha256", "similarity_group_id"]
            ].isna().any().any(),
            "Missing dataset identities."
        )

        require(
            not targets["target"].isna().any(),
            "Missing target labels."
        )

        labels = targets[
            "target"
        ].astype(str).to_numpy()

        group_values = groups[
            "similarity_group_id"
        ].astype(str).to_numpy()

        require(
            np.array_equal(
                group_values,
                metadata[
                    "similarity_group_id"
                ].astype(str)
            ),
            "Similarity group alignment failure."
        )

        require(
            np.array_equal(
                targets["task_class"].astype(str),
                metadata["task_class"].astype(str)
            ),
            "Task-class alignment failure."
        )

        available_features = (
            self.validate_predictors(X)
        )

        encoder = YogaTargetEncoder(
            self.encodings[task]["classes"]
        )

        y = encoder.encode(labels)

        require(
            np.array_equal(
                encoder.decode(y),
                labels
            ),
            "Target encoding roundtrip failure."
        )

        folds = None

        if (
            split == "train"
            and task in (
                "asana",
                "supervised_correctness"
            )
        ):

            folds = self.load_fold_assignments(
                task,
                metadata,
                labels
            )

        if asana is None:

            selected = np.arange(len(X))

        else:

            selected = np.flatnonzero(
                metadata[
                    "asana_name"
                ].eq(asana).to_numpy()
            )

        require(
            len(selected) > 0,
            "Empty model-ready dataset."
        )

        return {
            "task": task,
            "split": split,
            "asana": asana,
            "X": X[selected].copy(),
            "y": y[selected].copy(),
            "labels": labels[selected].copy(),
            "groups": group_values[selected].copy(),
            "metadata": metadata.iloc[
                selected
            ].reset_index(drop=True),
            "source_indices": selected,
            "available_features":
                available_features[selected],
            "folds": (
                None
                if folds is None
                else folds[selected].copy()
            ),
            "encoder": encoder,
            "predictor_names":
                list(self.schema.predictor_names),
            "reference_only": task == "reference"
        }

    # ========================================================
    # 8. FORMAL CROSS-VALIDATION INTERFACE
    # ========================================================

    def iter_cv_folds(self, dataset):

        require(
            dataset["split"] == "train",
            "CV must use the original training split."
        )

        require(
            dataset["folds"] is not None,
            "Formal CV assignments unavailable."
        )

        require(
            not dataset["reference_only"],
            "Reference datasets cannot train classifiers."
        )

        folds = dataset["folds"]

        y = dataset["y"]

        groups = dataset["groups"]

        for fold in sorted(np.unique(folds)):

            fit_indices = np.flatnonzero(
                folds != fold
            )

            eval_indices = np.flatnonzero(
                folds == fold
            )

            require(
                len(fit_indices) > 0
                and len(eval_indices) > 0,
                "Empty CV partition."
            )

            require(
                not set(
                    groups[fit_indices]
                ).intersection(
                    groups[eval_indices]
                ),
                "Cross-validation group leakage."
            )

            require(
                set(y[fit_indices])
                == set(y[eval_indices])
                == set(y),
                "Cross-validation class coverage failure."
            )

            yield {
                "fold": int(fold),
                "fit_indices": fit_indices,
                "eval_indices": eval_indices
            }

    # ========================================================
    # 9. PREPARE INDIVIDUAL TRAINING FOLD
    # ========================================================

    def prepare_fold(
        self,
        dataset,
        fold,
        pipeline_id="P05",
        imbalance_strategy="none",
        random_state=42
    ):

        require(
            dataset["split"] == "train",
            "Preprocessing fitting requires training data."
        )

        require(
            not dataset["reference_only"],
            "Reference dataset cannot train a classifier."
        )

        require(
            dataset["task"] in (
                "asana",
                "supervised_correctness"
            ),
            "Unsupported primary model task."
        )

        selected = None

        for assignment in self.iter_cv_folds(dataset):

            if assignment["fold"] == fold:

                selected = assignment
                break

        require(
            selected is not None,
            f"Unknown fold: {fold}"
        )

        fit_idx = selected["fit_indices"]

        eval_idx = selected["eval_indices"]

        X_fit = dataset["X"][fit_idx]

        y_fit = dataset["y"][fit_idx]

        X_eval = dataset["X"][eval_idx]

        y_eval = dataset["y"][eval_idx]

        pipeline = build_preprocessing_pipeline(
            pipeline_id,
            schema=self.schema
        )

        # Fit only on the fitting fold.
        transformed_fit = pipeline.fit_transform(
            X_fit,
            y_fit
        )

        # Never fit on the evaluation fold.
        transformed_eval = pipeline.transform(
            X_eval
        )

        prepared = prepare_training_data(
            transformed_fit,
            y_fit,
            strategy=imbalance_strategy,
            random_state=random_state
        )

        source = prepared["source_indices"]

        prepared_indices = fit_idx[source]

        require(
            not set(
                dataset["groups"][prepared_indices]
            ).intersection(
                dataset["groups"][eval_idx]
            ),
            "Group leakage after resampling."
        )

        return {
            "task": dataset["task"],
            "asana": dataset["asana"],
            "fold": fold,
            "pipeline_id": pipeline_id,
            "pipeline": pipeline,
            "X_fit": prepared["X"],
            "y_fit": prepared["y"],
            "X_eval": transformed_eval,
            "y_eval": y_eval.copy(),
            "sample_weight":
                prepared["sample_weight"],
            "original_fit_indices": fit_idx,
            "prepared_fit_indices":
                prepared_indices,
            "eval_indices": eval_idx,
            "fit_groups":
                dataset["groups"][prepared_indices],
            "eval_groups":
                dataset["groups"][eval_idx],
            "evaluation_available_features":
                dataset["available_features"][eval_idx],
            "feature_names":
                pipeline.get_feature_names_out(),
            "imbalance_strategy":
                imbalance_strategy
        }
