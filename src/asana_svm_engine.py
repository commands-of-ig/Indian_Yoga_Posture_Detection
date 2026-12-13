"""
Phase 10.7: Computationally optimized SVM engine.

Four controlled RBF experiments.
Frozen group-aware cross-validation.
Fold-level checkpointing.
Reusable fold preprocessing.
"""

import time
import pickle
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from classification_evaluation_engine import (
    ClassificationEvaluationEngine,
    OutOfFoldPredictionCollector
)

from asana_random_forest_engine import (
    require,
    save_checkpoint
)


RANDOM_STATE = 42
N_JOBS = 2


# ============================================================
# 1. OPTIMIZED EXPERIMENT REGISTRY
# ============================================================

def experiment(
    experiment_id,
    C,
    imbalance_strategy="none"
):

    return {

        "experiment_id": experiment_id,

        "model_name": "Support Vector Machine",

        "pipeline_id": "P05",

        "kernel": "rbf",

        "C": C,

        "gamma": "scale",

        "imbalance_strategy": imbalance_strategy,

        "probability": False,

        "cache_size": 128,

        "tol": 0.001,

        "max_iter": -1,

        "shrinking": True,

        "random_state": RANDOM_STATE
    }


SVM_EXPERIMENTS = {

    "SVM001": experiment(
        "SVM001",
        C=1.0
    ),

    "SVM002": experiment(
        "SVM002",
        C=10.0
    ),

    "SVM003": experiment(
        "SVM003",
        C=1.0,
        imbalance_strategy="balanced_weights"
    ),

    "SVM004": experiment(
        "SVM004",
        C=0.1
    )
}


# ============================================================
# 2. CLASSIFIER CONSTRUCTION
# ============================================================

def build_svm(specification):

    return SVC(

        C=specification["C"],

        kernel=specification["kernel"],

        gamma=specification["gamma"],

        probability=False,

        cache_size=128,

        tol=0.001,

        max_iter=-1,

        shrinking=True,

        class_weight=None,

        decision_function_shape="ovr",

        break_ties=False,

        random_state=RANDOM_STATE
    )


# ============================================================
# 3. SVM TRAINING ENGINE
# ============================================================

class AsanaSVMEngine:

    def __init__(
        self,
        loader,
        class_names,
        checkpoint_dir,
        checkpoint_signature
    ):

        self.loader = loader

        self.class_names = list(class_names)

        self.checkpoint_dir = Path(
            checkpoint_dir
        )

        self.checkpoint_signature = (
            checkpoint_signature
        )

        self.preprocessing_cache = {}

        self.evaluator = (
            ClassificationEvaluationEngine(

                class_names=self.class_names,

                minimum_available_features=1,

                maximum_available_features=125
            )
        )

    # --------------------------------------------------------
    # Dataset validation
    # --------------------------------------------------------

    def validate_dataset(self, dataset):

        require(
            dataset["task"] == "asana",
            "Incorrect classification task."
        )

        require(
            dataset["split"] == "train",
            "Only training data is permitted."
        )

        require(
            dataset["X"].shape == (4515, 250),
            "Unexpected training matrix dimensions."
        )

        require(
            len(dataset["y"]) == 4515,
            "Unexpected target count."
        )

        require(
            len(np.unique(dataset["y"])) == 10,
            "Unexpected class count."
        )

        require(
            len(np.unique(dataset["folds"])) == 5,
            "Unexpected frozen CV fold count."
        )

        require(
            int(
                np.sum(
                    dataset["available_features"] == 0
                )
            ) == 3,
            "Zero-feature record count changed."
        )

    # --------------------------------------------------------
    # Reusable fold-specific preprocessing
    # --------------------------------------------------------

    def prepare_fold(
        self,
        dataset,
        specification,
        fold_info
    ):

        fold = int(fold_info["fold"])

        cache_key = (
            fold,
            specification["pipeline_id"]
        )

        start = time.perf_counter()

        cache_hit = (
            cache_key in self.preprocessing_cache
        )

        if not cache_hit:

            prepared = self.loader.prepare_fold(

                dataset=dataset,

                fold=fold,

                pipeline_id=specification[
                    "pipeline_id"
                ],

                imbalance_strategy="none",

                random_state=RANDOM_STATE
            )

            self.preprocessing_cache[
                cache_key
            ] = prepared

        prepared = self.preprocessing_cache[
            cache_key
        ]

        y_fit = prepared["y_fit"]

        sample_weight = None

        if specification["imbalance_strategy"] == (
            "balanced_weights"
        ):

            class_counts = np.bincount(
                y_fit,
                minlength=10
            )

            require(
                np.all(class_counts > 0),
                "A training fold lost a class."
            )

            class_weights = (

                len(y_fit)

                / (10 * class_counts)
            )

            sample_weight = class_weights[
                y_fit
            ]

            totals = np.bincount(

                y_fit,

                weights=sample_weight,

                minlength=10
            )

            require(
                np.allclose(
                    totals,
                    totals[0]
                ),
                "Balanced sample weights are invalid."
            )

        else:

            require(
                specification["imbalance_strategy"]
                == "none",
                "Unsupported imbalance strategy."
            )

        elapsed = time.perf_counter() - start

        return (
            prepared,
            sample_weight,
            elapsed,
            cache_hit
        )

    # --------------------------------------------------------
    # Train a single frozen CV fold
    # --------------------------------------------------------

    def train_fold(
        self,
        dataset,
        specification,
        fold_info
    ):

        fold = int(fold_info["fold"])

        (
            prepared,
            sample_weight,
            preprocessing_time,
            cache_hit

        ) = self.prepare_fold(

            dataset,

            specification,

            fold_info
        )

        X_fit = prepared["X_fit"]
        y_fit = prepared["y_fit"]

        X_eval = prepared["X_eval"]
        y_eval = prepared["y_eval"]

        eval_indices = np.asarray(

            prepared["eval_indices"],

            dtype=int
        )

        available_features = np.asarray(

            prepared[
                "evaluation_available_features"
            ]
        )

        require(
            np.isfinite(X_fit).all(),
            "Nonfinite fitting predictors."
        )

        require(
            np.isfinite(X_eval).all(),
            "Nonfinite evaluation predictors."
        )

        require(
            X_fit.shape[1] == 250,
            "Unexpected predictor count."
        )

        require(
            len(y_fit)
            == len(fold_info["fit_indices"]),
            "Unexpected fitting record count."
        )

        require(
            len(np.unique(y_fit)) == 10,
            "Fitting fold lost a class."
        )

        require(
            np.array_equal(

                np.sort(eval_indices),

                np.sort(
                    fold_info["eval_indices"]
                )
            ),
            "Evaluation fold changed."
        )

        require(
            np.array_equal(

                y_eval,

                dataset["y"][eval_indices]
            ),
            "Evaluation targets changed."
        )

        require(
            np.array_equal(

                available_features,

                dataset["available_features"][
                    eval_indices
                ]
            ),
            "Feature availability changed."
        )

        require(
            not np.intersect1d(

                prepared["fit_groups"],

                prepared["eval_groups"]

            ).size,
            "Group leakage detected."
        )

        estimator = build_svm(
            specification
        )

        # ----------------------------------------------------
        # Fit classifier
        # ----------------------------------------------------

        start = time.perf_counter()

        with warnings.catch_warnings(
            record=True
        ) as caught_warnings:

            warnings.simplefilter(
                "always",
                ConvergenceWarning
            )

            with threadpool_limits(
                limits=2
            ):

                estimator.fit(

                    X_fit,

                    y_fit,

                    sample_weight=sample_weight
                )

        fit_time = time.perf_counter() - start

        convergence_warnings = sum(

            issubclass(

                warning.category,

                ConvergenceWarning
            )

            for warning in caught_warnings
        )

        require(
            convergence_warnings == 0,
            "SVM convergence warning detected."
        )

        require(
            estimator.fit_status_ == 0,
            "SVM optimization did not converge."
        )

        # ----------------------------------------------------
        # Predict using frozen abstention policy
        # ----------------------------------------------------

        with threadpool_limits(
            limits=2
        ):

            prediction_result = (
                self.evaluator.predict_with_abstention(

                    estimator,

                    X_eval,

                    available_features
                )
            )

        evaluation = self.evaluator.evaluate(

            y_eval,

            prediction_result["predictions"],

            available_features,

            fit_time_seconds=fit_time,

            prediction_time_seconds=(
                prediction_result[
                    "prediction_time_seconds"
                ]
            )
        )

        # ----------------------------------------------------
        # Support vector complexity
        # ----------------------------------------------------

        support_count = int(
            len(estimator.support_)
        )

        require(
            support_count > 0,
            "No support vectors generated."
        )

        require(
            support_count <= len(y_fit),
            "Invalid support vector count."
        )

        require(
            int(estimator.n_support_.sum())
            == support_count,
            "Support vector class counts mismatch."
        )

        support_ratio = (
            support_count / len(y_fit)
        )

        iterations = np.asarray(
            estimator.n_iter_
        )

        require(
            len(iterations) == 45,
            "Unexpected one-vs-one classifier count."
        )

        metadata = {

            "experiment_id":
                specification["experiment_id"],

            "fold":
                fold,

            "pipeline_id":
                specification["pipeline_id"],

            "fit_records":
                len(y_fit),

            "predictor_count":
                X_fit.shape[1],

            "preprocessing_time_seconds":
                preprocessing_time,

            "preprocessing_cache_hit":
                cache_hit,

            "support_vectors":
                support_count,

            "support_vector_ratio":
                support_ratio,

            "total_solver_iterations":
                int(iterations.sum()),

            "maximum_solver_iterations":
                int(iterations.max()),

            "convergence_warnings":
                convergence_warnings
        }

        fold_metrics = (
            self.evaluator.flatten_result(

                evaluation,

                metadata=metadata
            )
        )

        per_class = evaluation[
            "per_class_metrics"
        ].copy()

        per_class.insert(
            0,
            "fold",
            fold
        )

        per_class.insert(

            0,

            "experiment_id",

            specification["experiment_id"]
        )

        support_statistics = pd.DataFrame([

            {

                "experiment_id":
                    specification["experiment_id"],

                "fold":
                    fold,

                "class_id":
                    int(class_id),

                "class_name":
                    self.class_names[int(class_id)],

                "support_vectors":
                    int(count),

                "class_fit_records":
                    int(
                        np.sum(y_fit == class_id)
                    ),

                "support_vector_ratio":
                    float(

                        count

                        / np.sum(y_fit == class_id)
                    )
            }

            for class_id, count in zip(

                estimator.classes_,

                estimator.n_support_
            )
        ])

        print(

            f"Fold {fold} | "

            f"Macro F1: "
            f"{fold_metrics['full_macro_f1']:.4f} | "

            f"Support vectors: {support_count} | "

            f"Fit: {fit_time:.2f}s | "

            f"Cache hit: {cache_hit}",

            flush=True
        )

        return {

            "fold":
                fold,

            "eval_indices":
                eval_indices,

            "predictions":
                evaluation["gated_predictions"],

            "fold_metrics":
                fold_metrics,

            "fold_per_class":
                per_class,

            "support_statistics":
                support_statistics
        }

    # --------------------------------------------------------
    # Execute or resume an experiment
    # --------------------------------------------------------

    def run_experiment(
        self,
        experiment_id,
        dataset
    ):

        specification = SVM_EXPERIMENTS[
            experiment_id
        ]

        print("\n" + "=" * 70)

        print("Experiment:", experiment_id)

        print("C:", specification["C"])

        print(
            "Imbalance:",
            specification["imbalance_strategy"]
        )

        print("=" * 70)

        collector = OutOfFoldPredictionCollector(

            n_records=len(dataset["y"]),

            n_classes=10
        )

        fold_results = []

        for fold_info in self.loader.iter_cv_folds(
            dataset
        ):

            fold = int(fold_info["fold"])

            checkpoint_path = (

                self.checkpoint_dir

                / f"{experiment_id}_fold_{fold}.pkl"
            )

            if checkpoint_path.exists():

                # Load trusted local checkpoints only.

                with checkpoint_path.open("rb") as file:

                    checkpoint = pickle.load(file)

                require(
                    checkpoint["signature"]
                    == self.checkpoint_signature,
                    "Checkpoint signature mismatch."
                )

                require(
                    checkpoint["experiment_id"]
                    == experiment_id,
                    "Checkpoint experiment mismatch."
                )

                result = checkpoint["result"]

                require(
                    result["fold"] == fold,
                    "Checkpoint fold mismatch."
                )

                print(

                    f"[RESUME] {experiment_id} "

                    f"Fold {fold}",

                    flush=True
                )

            else:

                result = self.train_fold(

                    dataset,

                    specification,

                    fold_info
                )

                save_checkpoint(

                    checkpoint_path,

                    {

                        "signature":
                            self.checkpoint_signature,

                        "experiment_id":
                            experiment_id,

                        "result":
                            result
                    }
                )

                print(

                    f"[CHECKPOINT SAVED] "

                    f"{experiment_id} Fold {fold}",

                    flush=True
                )

            require(
                np.array_equal(

                    np.sort(result["eval_indices"]),

                    np.sort(
                        fold_info["eval_indices"]
                    )
                ),
                "Checkpoint evaluation indices changed."
            )

            collector.add_fold(

                fold,

                result["eval_indices"],

                result["predictions"]
            )

            fold_results.append(result)

        collected = collector.finalize()

        predictions = collected["predictions"]

        pooled = self.evaluator.evaluate(

            dataset["y"],

            predictions,

            dataset["available_features"]
        )

        fold_metrics = pd.DataFrame([

            result["fold_metrics"]

            for result in fold_results
        ])

        pooled_per_class = pooled[
            "per_class_metrics"
        ].copy()

        pooled_per_class.insert(

            0,

            "experiment_id",

            experiment_id
        )

        def combine(key):

            return pd.concat(

                [result[key] for result in fold_results],

                ignore_index=True
            )

        support_statistics = combine(
            "support_statistics"
        )

        oof = pd.DataFrame({

            "experiment_id":
                experiment_id,

            "row_index":
                np.arange(len(dataset["y"])),

            "sha256":
                dataset["metadata"]["sha256"].to_numpy(),

            "similarity_group_id":
                dataset["groups"],

            "fold":
                collected["fold_ids"],

            "actual_id":
                dataset["y"],

            "actual_asana":
                dataset["labels"],

            "predicted_id":
                predictions,

            "predicted_asana": [

                self.class_names[int(value)]

                if value >= 0

                else "Abstained"

                for value in predictions
            ],

            "available_features":
                dataset["available_features"],

            "abstained":
                predictions == -1,

            "correct":
                predictions == dataset["y"],

            "assignment_count":
                collected["assignment_counts"]
        })

        summary = self.evaluator.flatten_result(

            pooled,

            metadata=specification.copy()
        )

        summary.update({

            "cv_folds":
                len(fold_results),

            "classifier_fits":
                len(fold_results),

            "predictor_count":
                250,

            "cv_macro_f1_mean":
                float(
                    fold_metrics["full_macro_f1"].mean()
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

            "cv_accuracy_mean":
                float(
                    fold_metrics["full_accuracy"].mean()
                ),

            "fit_time_seconds":
                float(
                    fold_metrics["fit_time_seconds"].sum()
                ),

            "preprocessing_time_seconds":
                float(
                    fold_metrics[
                        "preprocessing_time_seconds"
                    ].sum()
                ),

            "prediction_time_seconds":
                float(
                    fold_metrics[
                        "prediction_time_seconds"
                    ].sum()
                ),

            "preprocessing_cache_hits":
                int(
                    fold_metrics[
                        "preprocessing_cache_hit"
                    ].sum()
                ),

            "mean_support_vectors":
                float(
                    fold_metrics["support_vectors"].mean()
                ),

            "mean_support_vector_ratio":
                float(
                    fold_metrics[
                        "support_vector_ratio"
                    ].mean()
                ),

            "total_solver_iterations":
                int(
                    fold_metrics[
                        "total_solver_iterations"
                    ].sum()
                ),

            "convergence_warnings":
                int(
                    fold_metrics[
                        "convergence_warnings"
                    ].sum()
                ),

            "group_leakage":
                0,

            "diagnostic_only":
                False
        })

        return {

            "summary":
                summary,

            "fold_metrics":
                fold_metrics,

            "fold_per_class":
                combine("fold_per_class"),

            "pooled_per_class":
                pooled_per_class,

            "oof_predictions":
                oof,

            "support_statistics":
                support_statistics,

            "confusion_matrix":
                pooled["confusion_matrix"],

            "normalized_confusion_matrix":
                pooled["normalized_confusion_matrix"]
        }