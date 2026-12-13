
"""
Phase 10.11: Asana cross-validation comparison engine.

No classifier training.
No preprocessing fitting.
No validation or test partition usage.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef
)


RANKING_COLUMNS = [
    "cv_macro_f1_mean",
    "cv_balanced_accuracy_mean",
    "cv_macro_f1_std",
    "experiment_id"
]

RANKING_ORDER = [
    False,
    False,
    True,
    True
]

DIAGNOSTIC_EXPERIMENTS = {
    "E001",
    "E002"
}


# ============================================================
# 1. GENERIC VALIDATION
# ============================================================

def require(condition, message):

    if not bool(condition):

        raise RuntimeError(message)


def verify_metric(actual, expected, name):

    require(
        np.isclose(
            float(actual),
            float(expected),
            rtol=1e-7,
            atol=1e-9
        ),
        f"Metric mismatch: {name}. "
        f"Actual={actual}, Expected={expected}"
    )


# ============================================================
# 2. RANKING
# ============================================================

def rank_experiments(frame):

    require(
        frame["experiment_id"].is_unique,
        "Duplicate experiment IDs."
    )

    require(
        np.isfinite(
            frame[RANKING_COLUMNS[:-1]]
            .to_numpy(dtype=float)
        ).all(),
        "Non-finite ranking metrics."
    )

    ranked = frame.sort_values(
        RANKING_COLUMNS,
        ascending=RANKING_ORDER
    ).reset_index(drop=True)

    return ranked


# ============================================================
# 3. CV COMPARISON ENGINE
# ============================================================

class AsanaCVComparisonEngine:

    def __init__(
        self,
        dataset,
        class_names
    ):

        self.dataset = dataset

        self.class_names = list(
            class_names
        )

        self.labels = np.arange(
            len(self.class_names)
        )

        self.records = len(
            dataset["y"]
        )

        self.validate_dataset()


    # --------------------------------------------------------
    # Frozen training dataset validation
    # --------------------------------------------------------

    def validate_dataset(self):

        dataset = self.dataset

        require(
            dataset["split"] == "train",
            "Only training data is allowed."
        )

        require(
            dataset["X"].shape == (4515, 250),
            "Unexpected frozen training dimensions."
        )

        require(
            len(self.class_names) == 10,
            "Unexpected class count."
        )

        require(
            np.array_equal(
                np.unique(dataset["y"]),
                self.labels
            ),
            "Invalid target encoding."
        )

        require(
            np.array_equal(
                np.unique(dataset["folds"]),
                np.arange(1, 6)
            ),
            "Invalid frozen CV fold IDs."
        )

        require(
            np.sum(
                dataset["available_features"] == 0
            ) == 3,
            "Unexpected zero-feature count."
        )

        groups = pd.DataFrame({

            "group": dataset["groups"],

            "fold": dataset["folds"]
        })

        require(
            groups.groupby("group")[
                "fold"
            ].nunique().max() == 1,
            "Frozen group leakage detected."
        )


    # --------------------------------------------------------
    # Independent metrics
    # --------------------------------------------------------

    def calculate_metrics(
        self,
        y_true,
        y_pred
    ):

        y_true = np.asarray(
            y_true,
            dtype=np.int64
        )

        y_pred = np.asarray(
            y_pred,
            dtype=np.int64
        )

        return {

            "full_accuracy":
                float(
                    accuracy_score(
                        y_true,
                        y_pred
                    )
                ),

            "full_macro_f1":
                float(
                    f1_score(
                        y_true,
                        y_pred,
                        labels=self.labels,
                        average="macro",
                        zero_division=0
                    )
                ),

            "full_balanced_accuracy":
                float(
                    recall_score(
                        y_true,
                        y_pred,
                        labels=np.unique(y_true),
                        average="macro",
                        zero_division=0
                    )
                ),

            "full_macro_precision":
                float(
                    precision_score(
                        y_true,
                        y_pred,
                        labels=self.labels,
                        average="macro",
                        zero_division=0
                    )
                ),

            "full_weighted_f1":
                float(
                    f1_score(
                        y_true,
                        y_pred,
                        labels=self.labels,
                        average="weighted",
                        zero_division=0
                    )
                ),

            "full_mcc":
                float(
                    matthews_corrcoef(
                        y_true,
                        y_pred
                    )
                ),

            "prediction_coverage":
                float(
                    np.mean(y_pred != -1)
                ),

            "abstained_records":
                int(
                    np.sum(y_pred == -1)
                )
        }


    # --------------------------------------------------------
    # Validate existing OOF predictions
    # --------------------------------------------------------

    def validate_oof(
        self,
        experiment_id,
        frame
    ):

        frame = frame.sort_values(
            "row_index"
        ).reset_index(drop=True)

        dataset = self.dataset

        require(
            len(frame) == self.records,
            f"{experiment_id}: OOF count mismatch."
        )

        require(
            frame["experiment_id"].eq(
                experiment_id
            ).all(),
            "Experiment identity mismatch."
        )

        require(
            np.array_equal(
                frame["row_index"].to_numpy(),
                np.arange(self.records)
            ),
            f"{experiment_id}: row index mismatch."
        )

        require(
            frame["assignment_count"].eq(1).all(),
            f"{experiment_id}: duplicate OOF assignments."
        )

        expected = {

            "sha256":
                dataset["metadata"][
                    "sha256"
                ].to_numpy(),

            "similarity_group_id":
                dataset["groups"],

            "fold":
                dataset["folds"],

            "actual_id":
                dataset["y"],

            "actual_asana":
                dataset["labels"],

            "available_features":
                dataset["available_features"]
        }

        for column, values in expected.items():

            require(
                np.array_equal(
                    frame[column].astype(str).to_numpy(),
                    np.asarray(values).astype(str)
                ),
                f"{experiment_id}: frozen {column} mismatch."
            )

        raw_predictions = pd.to_numeric(
            frame["predicted_id"],
            errors="raise"
        ).to_numpy()

        require(
            np.isin(
                raw_predictions,
                np.arange(-1, len(self.labels))
            ).all(),
            f"{experiment_id}: invalid prediction labels."
        )

        predictions = raw_predictions.astype(
            np.int64
        )

        require(
            np.array_equal(
                predictions == -1,
                dataset["available_features"] == 0
            ),
            f"{experiment_id}: abstention policy mismatch."
        )

        require(
            np.array_equal(
                frame["correct"].to_numpy(),
                predictions == dataset["y"]
            ),
            f"{experiment_id}: correctness flag mismatch."
        )

        return frame


    # --------------------------------------------------------
    # Per-class metrics
    # --------------------------------------------------------

    def calculate_per_class(
        self,
        experiment_id,
        y_true,
        y_pred
    ):

        precision = precision_score(
            y_true,
            y_pred,
            labels=self.labels,
            average=None,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            labels=self.labels,
            average=None,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            labels=self.labels,
            average=None,
            zero_division=0
        )

        rows = []

        for class_id, class_name in enumerate(
            self.class_names
        ):

            mask = y_true == class_id

            support = int(mask.sum())

            covered = int(
                np.sum(
                    mask & (y_pred != -1)
                )
            )

            rows.append({

                "experiment_id":
                    experiment_id,

                "class_id":
                    class_id,

                "class_name":
                    class_name,

                "precision":
                    float(precision[class_id]),

                "recall":
                    float(recall[class_id]),

                "f1":
                    float(f1[class_id]),

                "support":
                    support,

                "covered_records":
                    covered,

                "abstained_records":
                    support - covered,

                "coverage":
                    covered / support
                    if support else None
            })

        return pd.DataFrame(rows)


    # --------------------------------------------------------
    # Independently evaluate one existing experiment
    # --------------------------------------------------------

    def evaluate_experiment(
        self,
        experiment_id,
        oof_frame,
        historical_row
    ):

        frame = self.validate_oof(
            experiment_id,
            oof_frame
        )

        y_true = frame[
            "actual_id"
        ].to_numpy(dtype=np.int64)

        y_pred = frame[
            "predicted_id"
        ].to_numpy(dtype=np.int64)

        fold_ids = frame[
            "fold"
        ].to_numpy(dtype=np.int64)

        pooled = self.calculate_metrics(
            y_true,
            y_pred
        )

        fold_rows = []

        fold_class_rows = []

        for fold in np.unique(fold_ids):

            mask = fold_ids == fold

            metrics = self.calculate_metrics(
                y_true[mask],
                y_pred[mask]
            )

            fold_rows.append({

                "experiment_id":
                    experiment_id,

                "fold":
                    int(fold),

                "evaluation_records":
                    int(mask.sum()),

                **metrics
            })

            per_class = self.calculate_per_class(
                experiment_id,
                y_true[mask],
                y_pred[mask]
            )

            per_class.insert(
                1,
                "fold",
                int(fold)
            )

            fold_class_rows.append(
                per_class
            )

        fold_metrics = pd.DataFrame(
            fold_rows
        )

        pooled_per_class = (
            self.calculate_per_class(
                experiment_id,
                y_true,
                y_pred
            )
        )

        result = {

            "experiment_id":
                experiment_id,

            **pooled,

            "cv_macro_f1_mean":
                float(
                    fold_metrics[
                        "full_macro_f1"
                    ].mean()
                ),

            "cv_macro_f1_std":
                float(
                    fold_metrics[
                        "full_macro_f1"
                    ].std(ddof=1)
                ),

            "cv_balanced_accuracy_mean":
                float(
                    fold_metrics[
                        "full_balanced_accuracy"
                    ].mean()
                ),

            "cv_balanced_accuracy_std":
                float(
                    fold_metrics[
                        "full_balanced_accuracy"
                    ].std(ddof=1)
                ),

            "cv_accuracy_mean":
                float(
                    fold_metrics[
                        "full_accuracy"
                    ].mean()
                ),

            "cv_accuracy_std":
                float(
                    fold_metrics[
                        "full_accuracy"
                    ].std(ddof=1)
                ),

            "cv_macro_f1_min":
                float(
                    fold_metrics[
                        "full_macro_f1"
                    ].min()
                ),

            "cv_macro_f1_max":
                float(
                    fold_metrics[
                        "full_macro_f1"
                    ].max()
                ),

            "minimum_class_f1":
                float(
                    pooled_per_class[
                        "f1"
                    ].min()
                ),

            "minimum_class_recall":
                float(
                    pooled_per_class[
                        "recall"
                    ].min()
                ),

            "diagnostic_only":
                experiment_id
                in DIAGNOSTIC_EXPERIMENTS
        }

        result["cv_macro_f1_range"] = (

            result["cv_macro_f1_max"]

            - result["cv_macro_f1_min"]
        )

        result["cv_macro_f1_cv_percentage"] = (

            100
            * result["cv_macro_f1_std"]
            / result["cv_macro_f1_mean"]

            if result["cv_macro_f1_mean"] > 0

            else None
        )

        # Verify against previously recorded metrics.

        required_metrics = [

            "full_accuracy",

            "full_macro_f1",

            "full_balanced_accuracy",

            "prediction_coverage",

            "cv_macro_f1_mean",

            "cv_macro_f1_std"
        ]

        for metric in required_metrics:

            require(
                metric in historical_row,
                f"{experiment_id}: missing historical {metric}."
            )

            verify_metric(
                result[metric],
                historical_row[metric],
                f"{experiment_id}: {metric}"
            )

        if "cv_balanced_accuracy_mean" in historical_row:

            value = historical_row[
                "cv_balanced_accuracy_mean"
            ]

            if pd.notna(value):

                verify_metric(
                    result[
                        "cv_balanced_accuracy_mean"
                    ],
                    value,
                    f"{experiment_id}: CV balanced accuracy"
                )

        print(

            f"[VERIFIED] {experiment_id} | "

            f"Macro F1: "
            f"{result['cv_macro_f1_mean']:.6f} | "

            f"Std: "
            f"{result['cv_macro_f1_std']:.6f}",

            flush=True
        )

        return {

            "summary":
                result,

            "fold_metrics":
                fold_metrics,

            "fold_per_class":
                pd.concat(
                    fold_class_rows,
                    ignore_index=True
                ),

            "pooled_per_class":
                pooled_per_class
        }


# ============================================================
# 4. PAIRED FOLD COMPARISON
# ============================================================

def build_paired_comparison(
    fold_metrics,
    ranked,
    reference_experiment_id
):

    reference = fold_metrics.loc[

        fold_metrics["experiment_id"]
        == reference_experiment_id,

        ["fold", "full_macro_f1"]
    ].rename(columns={

        "full_macro_f1":
            "reference_macro_f1"
    })

    rows = []

    for experiment_id in ranked[
        "experiment_id"
    ]:

        current = fold_metrics.loc[

            fold_metrics["experiment_id"]
            == experiment_id,

            ["fold", "full_macro_f1"]
        ]

        paired = current.merge(

            reference,

            on="fold",

            validate="one_to_one"
        )

        require(
            len(paired) == 5,
            "Paired fold count mismatch."
        )

        differences = (

            paired["full_macro_f1"]

            - paired["reference_macro_f1"]
        )

        rows.append({

            "experiment_id":
                experiment_id,

            "reference_experiment_id":
                reference_experiment_id,

            "paired_folds":
                len(paired),

            "mean_macro_f1_difference":
                float(differences.mean()),

            "std_macro_f1_difference":
                float(differences.std(ddof=1)),

            "minimum_difference":
                float(differences.min()),

            "maximum_difference":
                float(differences.max()),

            "folds_won":
                int(
                    np.sum(differences > 1e-10)
                ),

            "folds_tied":
                int(
                    np.sum(
                        np.abs(differences) <= 1e-10
                    )
                ),

            "folds_lost":
                int(
                    np.sum(differences < -1e-10)
                )
        })

    return pd.DataFrame(rows)
