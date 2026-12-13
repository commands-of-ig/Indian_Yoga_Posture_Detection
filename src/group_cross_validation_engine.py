
"""
Phase 9.9 - Group-Aware Cross-Validation Engine

Provides:
    1. Stratified group-aware splitting
    2. Class coverage validation
    3. Group leakage detection
    4. Fold balance analysis
    5. Deterministic configuration selection
    6. Reusable fitting/evaluation indices
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold


class GroupCrossValidationEngine:

    def __init__(
        self,
        random_state=42,
        candidate_folds=(3, 4, 5),
        maximum_class_deviation=0.20,
        maximum_size_deviation=0.10
    ):

        self.random_state = random_state
        self.candidate_folds = candidate_folds

        self.maximum_class_deviation = (
            maximum_class_deviation
        )

        self.maximum_size_deviation = (
            maximum_size_deviation
        )

    # ========================================================
    # 1. VALIDATE INPUTS
    # ========================================================

    @staticmethod
    def validate_inputs(y, groups):

        y = np.asarray(y)
        groups = np.asarray(groups)

        if y.ndim != 1 or groups.ndim != 1:
            raise ValueError(
                "Targets and groups must be one-dimensional."
            )

        if len(y) == 0 or len(y) != len(groups):
            raise ValueError(
                "Invalid target-group alignment."
            )

        if pd.isna(y).any():
            raise ValueError("Missing targets.")

        if pd.isna(groups).any():
            raise ValueError("Missing groups.")

        y = y.astype(str)
        groups = groups.astype(str)

        if len(np.unique(y)) < 2:
            raise ValueError(
                "At least two classes are required."
            )

        return y, groups

    # ========================================================
    # 2. CLASS GROUP AVAILABILITY
    # ========================================================

    def class_group_availability(self, y, groups):

        y, groups = self.validate_inputs(y, groups)

        rows = []

        for label in np.unique(y):

            mask = y == label

            rows.append({

                "class_label": str(label),

                "records": int(mask.sum()),

                "unique_groups": len(
                    np.unique(groups[mask])
                )
            })

        return pd.DataFrame(rows)

    # ========================================================
    # 3. FOLD FEASIBILITY
    # ========================================================

    def check_feasibility(
        self,
        y,
        groups,
        n_splits
    ):

        y, groups = self.validate_inputs(y, groups)

        if n_splits < 2:
            raise ValueError(
                "At least two folds are required."
            )

        availability = self.class_group_availability(
            y,
            groups
        )

        insufficient = availability[
            availability["unique_groups"] < n_splits
        ]

        return {

            "n_splits": n_splits,

            "total_records": len(y),

            "total_groups": len(np.unique(groups)),

            "minimum_class_groups": int(
                availability["unique_groups"].min()
            ),

            "insufficient_classes": (
                insufficient["class_label"].tolist()
            ),

            "theoretically_feasible": bool(

                len(np.unique(groups)) >= n_splits

                and insufficient.empty
            )
        }

    # ========================================================
    # 4. GENERATE FOLD ASSIGNMENTS
    # ========================================================

    def generate_assignments(
        self,
        y,
        groups,
        n_splits,
        seed=None
    ):

        y, groups = self.validate_inputs(y, groups)

        feasibility = self.check_feasibility(
            y,
            groups,
            n_splits
        )

        if not feasibility["theoretically_feasible"]:

            raise ValueError(
                f"{n_splits} folds are not feasible: "
                f"{feasibility['insufficient_classes']}"
            )

        if seed is None:
            seed = self.random_state

        splitter = StratifiedGroupKFold(

            n_splits=n_splits,

            shuffle=True,

            random_state=seed
        )

        # No geometric measurements are used.
        dummy_X = np.zeros(
            (len(y), 1),
            dtype=np.uint8
        )

        assignments = np.full(
            len(y),
            -1,
            dtype=np.int64
        )

        for fold, (fit_idx, eval_idx) in enumerate(

            splitter.split(
                dummy_X,
                y,
                groups
            ),

            start=1
        ):

            if (assignments[eval_idx] != -1).any():

                raise RuntimeError(
                    "Repeated evaluation assignment."
                )

            if set(groups[fit_idx]).intersection(
                groups[eval_idx]
            ):

                raise RuntimeError(
                    "Similarity-group leakage."
                )

            assignments[eval_idx] = fold

        if (assignments == -1).any():

            raise RuntimeError(
                "Unassigned records detected."
            )

        return assignments

    # ========================================================
    # 5. REUSABLE FOLD INDICES
    # ========================================================

    @staticmethod
    def get_fold_indices(assignments, fold):

        assignments = np.asarray(assignments)

        if assignments.ndim != 1:

            raise ValueError(
                "Assignments must be one-dimensional."
            )

        if fold not in np.unique(assignments):

            raise ValueError(
                f"Unknown fold: {fold}"
            )

        fit_indices = np.flatnonzero(
            assignments != fold
        )

        evaluation_indices = np.flatnonzero(
            assignments == fold
        )

        if not len(fit_indices) or not len(evaluation_indices):

            raise ValueError("Empty fitting/evaluation fold.")

        return fit_indices, evaluation_indices

    # ========================================================
    # 6. ANALYZE FOLD QUALITY
    # ========================================================

    def evaluate_assignments(
        self,
        y,
        groups,
        assignments,
        n_splits
    ):

        y, groups = self.validate_inputs(y, groups)

        assignments = np.asarray(assignments)

        if assignments.shape != y.shape:

            raise ValueError(
                "Fold assignment alignment mismatch."
            )

        if set(assignments) != set(
            range(1, n_splits + 1)
        ):

            raise ValueError(
                "Incorrect fold identifiers."
            )

        classes = np.unique(y)

        global_counts = {

            label: int((y == label).sum())

            for label in classes
        }

        group_frame = pd.DataFrame({

            "group": groups,

            "fold": assignments
        })

        group_assignment_valid = bool(

            group_frame.groupby("group")["fold"]

            .nunique()

            .eq(1)

            .all()
        )

        fold_rows = []
        class_rows = []

        all_classes_present = True
        maximum_class_deviation = 0.0
        maximum_size_deviation = 0.0
        total_group_leakage = 0

        for fold in range(1, n_splits + 1):

            fit_idx, eval_idx = self.get_fold_indices(
                assignments,
                fold
            )

            fit_y = y[fit_idx]
            eval_y = y[eval_idx]

            fit_groups = groups[fit_idx]
            eval_groups = groups[eval_idx]

            group_leakage = len(

                set(fit_groups).intersection(
                    eval_groups
                )
            )

            total_group_leakage += group_leakage

            fitting_coverage = (
                set(fit_y) == set(classes)
            )

            evaluation_coverage = (
                set(eval_y) == set(classes)
            )

            all_classes_present &= (

                fitting_coverage

                and evaluation_coverage
            )

            evaluation_fraction = (
                len(eval_idx) / len(y)
            )

            size_deviation = abs(

                evaluation_fraction

                - 1 / n_splits
            )

            maximum_size_deviation = max(

                maximum_size_deviation,

                size_deviation
            )

            fold_rows.append({

                "fold": fold,

                "fitting_records": len(fit_idx),

                "evaluation_records": len(eval_idx),

                "fitting_groups": len(
                    np.unique(fit_groups)
                ),

                "evaluation_groups": len(
                    np.unique(eval_groups)
                ),

                "evaluation_fraction":
                    evaluation_fraction,

                "size_deviation": size_deviation,

                "fitting_class_coverage":
                    fitting_coverage,

                "evaluation_class_coverage":
                    evaluation_coverage,

                "group_leakage": group_leakage
            })

            for label in classes:

                fit_count = int(
                    (fit_y == label).sum()
                )

                eval_count = int(
                    (eval_y == label).sum()
                )

                class_fraction = (

                    eval_count

                    / global_counts[label]
                )

                class_deviation = abs(

                    class_fraction

                    - 1 / n_splits
                )

                maximum_class_deviation = max(

                    maximum_class_deviation,

                    class_deviation
                )

                class_rows.append({

                    "fold": fold,

                    "class_label": str(label),

                    "total_class_records":
                        global_counts[label],

                    "fitting_records": fit_count,

                    "evaluation_records": eval_count,

                    "fitting_groups": len(

                        np.unique(
                            fit_groups[fit_y == label]
                        )
                    ),

                    "evaluation_groups": len(

                        np.unique(
                            eval_groups[eval_y == label]
                        )
                    ),

                    "class_evaluation_fraction":
                        class_fraction,

                    "class_deviation":
                        class_deviation
                })

        structurally_valid = bool(

            group_assignment_valid

            and total_group_leakage == 0

            and all_classes_present
        )

        balance_acceptable = bool(

            maximum_class_deviation

            <= self.maximum_class_deviation

            and maximum_size_deviation

            <= self.maximum_size_deviation
        )

        return {

            "n_splits": n_splits,

            "records": len(y),

            "classes": len(classes),

            "similarity_groups": len(
                np.unique(groups)
            ),

            "group_leakage": total_group_leakage,

            "group_assignment_valid":
                group_assignment_valid,

            "all_classes_present":
                bool(all_classes_present),

            "maximum_class_deviation":
                maximum_class_deviation,

            "maximum_size_deviation":
                maximum_size_deviation,

            "structurally_valid":
                structurally_valid,

            "balance_acceptable":
                balance_acceptable,

            "configuration_acceptable": bool(

                structurally_valid

                and balance_acceptable
            ),

            "fold_distribution":
                pd.DataFrame(fold_rows),

            "class_distribution":
                pd.DataFrame(class_rows)
        }

    # ========================================================
    # 7. DETERMINISTIC CANDIDATE SEARCH
    # ========================================================

    def evaluate_candidate(
        self,
        y,
        groups,
        n_splits,
        scopes=None,
        seed_trials=20
    ):

        y, groups = self.validate_inputs(y, groups)

        if scopes is None:

            scopes = {

                "overall": np.ones(
                    len(y),
                    dtype=bool
                )
            }

        feasibility = self.check_feasibility(
            y,
            groups,
            n_splits
        )

        if not feasibility["theoretically_feasible"]:

            return {

                "n_splits": n_splits,

                "theoretically_feasible": False,

                "configuration_acceptable": False,

                "structurally_valid": False,

                "seed_trials_executed": 0,

                "failure_reason":
                    "Insufficient class-specific groups"
            }

        best = None
        best_key = None

        for offset in range(seed_trials):

            seed = self.random_state + offset

            assignments = self.generate_assignments(

                y,

                groups,

                n_splits,

                seed=seed
            )

            scope_results = {}

            valid_scope_configuration = True

            for name, mask in scopes.items():

                mask = np.asarray(
                    mask,
                    dtype=bool
                )

                if mask.shape != y.shape:

                    raise ValueError(
                        f"Invalid scope mask: {name}"
                    )

                if set(assignments[mask]) != set(
                    range(1, n_splits + 1)
                ):

                    valid_scope_configuration = False
                    break

                scope_results[name] = (

                    self.evaluate_assignments(

                        y[mask],

                        groups[mask],

                        assignments[mask],

                        n_splits
                    )
                )

            if not valid_scope_configuration:
                continue

            structural = all(

                result["structurally_valid"]

                for result in scope_results.values()
            )

            acceptable = all(

                result["configuration_acceptable"]

                for result in scope_results.values()
            )

            class_deviation = max(

                result["maximum_class_deviation"]

                for result in scope_results.values()
            )

            size_deviation = max(

                result["maximum_size_deviation"]

                for result in scope_results.values()
            )

            # Prefer acceptable configurations, then valid
            # configurations, then lower distribution deviation.
            key = (

                not acceptable,

                not structural,

                max(

                    class_deviation
                    / self.maximum_class_deviation,

                    size_deviation
                    / self.maximum_size_deviation
                ),

                class_deviation + size_deviation,

                seed
            )

            if best_key is None or key < best_key:

                best_key = key

                best = {

                    "n_splits": n_splits,

                    "seed": seed,

                    "assignments": assignments,

                    "scope_results": scope_results,

                    "theoretically_feasible": True,

                    "structurally_valid": structural,

                    "configuration_acceptable":
                        acceptable,

                    "maximum_class_deviation":
                        class_deviation,

                    "maximum_size_deviation":
                        size_deviation,

                    "failure_reason": ""
                }

        if best is None:

            return {

                "n_splits": n_splits,

                "theoretically_feasible": True,

                "structurally_valid": False,

                "configuration_acceptable": False,

                "seed_trials_executed": seed_trials,

                "failure_reason":
                    "No candidate covered every scope"
            }

        best["seed_trials_executed"] = seed_trials

        return best

    # ========================================================
    # 8. SELECT FINAL CV CONFIGURATION
    # ========================================================

    @staticmethod
    def select_configuration(candidates):

        acceptable = [

            candidate

            for candidate in candidates

            if candidate["configuration_acceptable"]
        ]

        if not acceptable:

            raise RuntimeError(

                "No acceptable CV configuration found. "

                "Inspect the candidate report before "

                "changing fold counts or thresholds."
            )

        # Prefer the largest acceptable fold count.
        return max(

            acceptable,

            key=lambda candidate:
                candidate["n_splits"]
        )
