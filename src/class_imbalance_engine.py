
"""
Phase 9.8 - Class Imbalance Engine

Supports:
    B01 - Original distribution
    B02 - Balanced class weights
    B03 - Square-root class weights
    B04 - Similarity-group weights
    B05 - Group and class weights
    B06 - Partial random oversampling
    B07 - Full random oversampling
    B08 - Partial random undersampling
    B09 - Full random undersampling

All operations must be applied to fitting data only.
"""

import numpy as np
import pandas as pd


class ClassImbalanceEngine:

    STRATEGIES = {

        "B01": "original_distribution",

        "B02": "balanced_class_weights",

        "B03": "square_root_class_weights",

        "B04": "similarity_group_weights",

        "B05": "group_and_class_weights",

        "B06": "partial_random_oversampling",

        "B07": "full_random_oversampling",

        "B08": "partial_random_undersampling",

        "B09": "full_random_undersampling"
    }

    def __init__(self, random_state=42):

        self.random_state = random_state

    # ========================================================
    # 1. INPUT VALIDATION
    # ========================================================

    def validate_inputs(self, y, groups):

        y = np.asarray(y)

        groups = np.asarray(groups)

        if y.ndim != 1:

            raise ValueError(
                "Targets must be one-dimensional."
            )

        if groups.ndim != 1:

            raise ValueError(
                "Groups must be one-dimensional."
            )

        if len(y) == 0:

            raise ValueError(
                "Empty fitting dataset."
            )

        if len(y) != len(groups):

            raise ValueError(
                "Target-group alignment mismatch."
            )

        if pd.isna(y).any():

            raise ValueError(
                "Missing target labels."
            )

        if pd.isna(groups).any():

            raise ValueError(
                "Missing similarity groups."
            )

        if len(np.unique(y)) < 2:

            raise ValueError(
                "At least two classes are required."
            )

        return y, groups

    # ========================================================
    # 2. CLASS DISTRIBUTION
    # ========================================================

    @staticmethod
    def class_distribution(y):

        classes, counts = np.unique(
            y,
            return_counts=True
        )

        return {

            str(label): int(count)

            for label, count in zip(
                classes,
                counts
            )
        }

    @staticmethod
    def imbalance_ratio(y):

        _, counts = np.unique(
            y,
            return_counts=True
        )

        if len(counts) == 0:

            raise ValueError(
                "Empty class distribution."
            )

        return float(
            counts.max() / counts.min()
        )

    # ========================================================
    # 3. NORMALIZE SAMPLE WEIGHTS
    # ========================================================

    @staticmethod
    def normalize_weights(weights):

        weights = np.asarray(
            weights,
            dtype=np.float64
        )

        if not np.isfinite(weights).all():

            raise ValueError(
                "Nonfinite sample weights."
            )

        if (weights <= 0).any():

            raise ValueError(
                "Weights must be positive."
            )

        return weights / weights.mean()

    # ========================================================
    # 4. CLASS WEIGHT CALCULATION
    # ========================================================

    def calculate_class_weights(
        self,
        y,
        exponent=1.0
    ):

        if not 0 <= exponent <= 1:

            raise ValueError(
                "Exponent must be between 0 and 1."
            )

        classes, counts = np.unique(
            y,
            return_counts=True
        )

        total = len(y)

        class_count = len(classes)

        weights = {

            label: (
                total / (class_count * count)
            ) ** exponent

            for label, count in zip(
                classes,
                counts
            )
        }

        sample_weights = np.array([

            weights[label]

            for label in y

        ], dtype=np.float64)

        sample_weights = (
            self.normalize_weights(
                sample_weights
            )
        )

        normalized_class_weights = {

            str(label): float(
                sample_weights[y == label][0]
            )

            for label in classes
        }

        return (
            normalized_class_weights,
            sample_weights
        )

    # ========================================================
    # 5. SIMILARITY-GROUP WEIGHTS
    # ========================================================

    def calculate_group_weights(
        self,
        groups
    ):

        unique_groups, counts = np.unique(

            groups,

            return_counts=True
        )

        group_sizes = dict(zip(

            unique_groups,

            counts
        ))

        weights = np.array([

            1.0 / group_sizes[group]

            for group in groups

        ], dtype=np.float64)

        return self.normalize_weights(
            weights
        )

    # ========================================================
    # 6. GROUP AND CLASS WEIGHTS
    # ========================================================

    def calculate_group_class_weights(
        self,
        y,
        groups
    ):

        group_weights = (
            self.calculate_group_weights(
                groups
            )
        )

        combined_weights = (
            group_weights.copy()
        )

        for label in np.unique(y):

            mask = y == label

            class_mass = (
                group_weights[mask].sum()
            )

            combined_weights[mask] /= (
                class_mass
            )

        return self.normalize_weights(
            combined_weights
        )

    # ========================================================
    # 7. RANDOM OVERSAMPLING
    # ========================================================

    def random_oversample(
        self,
        y,
        strength=1.0
    ):

        if not 0 <= strength <= 1:

            raise ValueError(
                "Strength must be between 0 and 1."
            )

        rng = np.random.default_rng(
            self.random_state
        )

        classes, counts = np.unique(

            y,

            return_counts=True
        )

        majority_count = int(
            counts.max()
        )

        selected = list(
            range(len(y))
        )

        for label, count in zip(
            classes,
            counts
        ):

            indices = np.flatnonzero(
                y == label
            )

            target_count = int(

                np.ceil(

                    count

                    + strength * (
                        majority_count - count
                    )
                )
            )

            extra_count = (
                target_count - count
            )

            if extra_count > 0:

                extra_indices = rng.choice(

                    indices,

                    size=extra_count,

                    replace=True
                )

                selected.extend(
                    extra_indices.tolist()
                )

        selected = np.asarray(

            selected,

            dtype=np.int64
        )

        rng.shuffle(selected)

        return selected

    # ========================================================
    # 8. RANDOM UNDERSAMPLING
    # ========================================================

    def random_undersample(
        self,
        y,
        strength=1.0
    ):

        if not 0 <= strength <= 1:

            raise ValueError(
                "Strength must be between 0 and 1."
            )

        rng = np.random.default_rng(
            self.random_state
        )

        classes, counts = np.unique(

            y,

            return_counts=True
        )

        minority_count = int(
            counts.min()
        )

        selected = []

        for label, count in zip(
            classes,
            counts
        ):

            indices = np.flatnonzero(
                y == label
            )

            target_count = int(

                np.ceil(

                    count

                    - strength * (
                        count - minority_count
                    )
                )
            )

            target_count = max(
                1,
                target_count
            )

            chosen = rng.choice(

                indices,

                size=target_count,

                replace=False
            )

            selected.extend(
                chosen.tolist()
            )

        selected = np.asarray(

            selected,

            dtype=np.int64
        )

        rng.shuffle(selected)

        return selected

    # ========================================================
    # 9. EFFECTIVE SAMPLE SIZE
    # ========================================================

    @staticmethod
    def effective_sample_size(weights):

        weights = np.asarray(

            weights,

            dtype=np.float64
        )

        return float(

            weights.sum() ** 2

            / np.square(weights).sum()
        )

    # ========================================================
    # 10. APPLY CANDIDATE STRATEGY
    # ========================================================

    def apply_strategy(
        self,
        y,
        groups,
        strategy_id
    ):

        y, groups = self.validate_inputs(
            y,
            groups
        )

        if strategy_id not in self.STRATEGIES:

            raise ValueError(
                f"Unknown strategy: {strategy_id}"
            )

        indices = np.arange(

            len(y),

            dtype=np.int64
        )

        weights = np.ones(

            len(y),

            dtype=np.float64
        )

        if strategy_id == "B02":

            _, weights = (
                self.calculate_class_weights(
                    y,
                    exponent=1.0
                )
            )

        elif strategy_id == "B03":

            _, weights = (
                self.calculate_class_weights(
                    y,
                    exponent=0.5
                )
            )

        elif strategy_id == "B04":

            weights = (
                self.calculate_group_weights(
                    groups
                )
            )

        elif strategy_id == "B05":

            weights = (
                self.calculate_group_class_weights(
                    y,
                    groups
                )
            )

        elif strategy_id == "B06":

            indices = self.random_oversample(

                y,

                strength=0.5
            )

        elif strategy_id == "B07":

            indices = self.random_oversample(

                y,

                strength=1.0
            )

        elif strategy_id == "B08":

            indices = self.random_undersample(

                y,

                strength=0.5
            )

        elif strategy_id == "B09":

            indices = self.random_undersample(

                y,

                strength=1.0
            )

        if strategy_id in {

            "B06", "B07", "B08", "B09"
        }:

            weights = np.ones(

                len(indices),

                dtype=np.float64
            )

        selected_y = y[indices]

        selected_groups = groups[indices]

        if set(selected_y) != set(y):

            raise RuntimeError(
                "A target class was lost."
            )

        if not set(selected_groups).issubset(
            set(groups)
        ):

            raise RuntimeError(
                "Unexpected similarity group."
            )

        if len(indices) != len(weights):

            raise RuntimeError(
                "Weight-index alignment failure."
            )

        weights = self.normalize_weights(
            weights
        )

        class_weight_mass = {

            str(label): float(

                weights[
                    selected_y == label
                ].sum()
            )

            for label in np.unique(selected_y)
        }

        masses = list(
            class_weight_mass.values()
        )

        unique_indices, multiplicities = np.unique(

            indices,

            return_counts=True
        )

        # Aggregate duplicate weights to source records.
        source_weights = np.bincount(

            indices,

            weights=weights,

            minlength=len(y)
        )

        original_group_count = len(
            np.unique(groups)
        )

        selected_group_count = len(
            np.unique(selected_groups)
        )

        return {

            "strategy_id": strategy_id,

            "strategy_name":
                self.STRATEGIES[strategy_id],

            "selected_indices": indices,

            "sample_weights": weights,

            "original_records": len(y),

            "resulting_records": len(indices),

            "unique_source_records":
                len(unique_indices),

            "duplicate_records":

                len(indices) - len(unique_indices),

            "excluded_source_records":

                len(y) - len(unique_indices),

            "maximum_source_multiplicity":

                int(multiplicities.max()),

            "original_class_distribution":

                self.class_distribution(y),

            "resulting_class_distribution":

                self.class_distribution(selected_y),

            "original_imbalance_ratio":

                self.imbalance_ratio(y),

            "resulting_imbalance_ratio":

                self.imbalance_ratio(selected_y),

            "class_weight_mass":
                class_weight_mass,

            "weighted_imbalance_ratio":

                float(max(masses) / min(masses)),

            "minimum_sample_weight":

                float(weights.min()),

            "maximum_sample_weight":

                float(weights.max()),

            "mean_sample_weight":

                float(weights.mean()),

            "effective_sample_size":

                self.effective_sample_size(
                    weights
                ),

            "source_effective_sample_size":

                self.effective_sample_size(
                    source_weights
                ),

            "original_similarity_groups":

                original_group_count,

            "resulting_similarity_groups":

                selected_group_count,

            "similarity_group_retention_percentage":

                100 * selected_group_count
                / original_group_count
        }

    # ========================================================
    # 11. MATERIALIZE RESAMPLED FITTING DATA
    # ========================================================

    @staticmethod
    def materialize(
        X,
        y,
        groups,
        result
    ):

        X = np.asarray(X)

        y = np.asarray(y)

        groups = np.asarray(groups)

        if not len(X) == len(y) == len(groups):

            raise ValueError(
                "Input alignment mismatch."
            )

        indices = result[
            "selected_indices"
        ]

        if (
            (indices < 0).any()
            or (indices >= len(X)).any()
        ):

            raise ValueError(
                "Invalid source indices."
            )

        return {

            "X": X[indices].copy(),

            "y": y[indices].copy(),

            "groups": groups[indices].copy(),

            "sample_weights":

                result[
                    "sample_weights"
                ].copy(),

            "source_indices":

                indices.copy()
        }
