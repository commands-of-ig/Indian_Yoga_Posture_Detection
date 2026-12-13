"""
Phase 10.10: Optimized preprocessing and imbalance comparison.

Maximum two classifier families.
Maximum four new experiments.
Maximum twenty additional CV classifier fits.
Fold-level checkpointing.
Fold-specific preprocessing cache.
"""

import os
import json
import time
import pickle

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from threadpoolctl import threadpool_limits

from classification_evaluation_engine import (
    ClassificationEvaluationEngine,
    OutOfFoldPredictionCollector
)


RANDOM_STATE = 42
N_JOBS = 2
MAX_FAMILIES = 2
MAX_EXPERIMENTS = 4


# ============================================================
# 1. GENERIC UTILITIES
# ============================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def save_checkpoint(path, payload):

    path = Path(path)

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("wb") as file:

        pickle.dump(
            payload,
            file,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    os.replace(
        temporary_path,
        path
    )


# ============================================================
# 2. CLASSIFIER FAMILY REGISTRY
# ============================================================

FAMILY_REGISTRY = {

    "LR": {
        "candidate_key":
            "best_logistic_regression_candidate",

        "model_name":
            "Logistic Regression",

        "alternative_pipelines":
            ["P11", "P09", "P06"]
    },

    "RF": {
        "candidate_key":
            "best_random_forest_candidate",

        "model_name":
            "Random Forest",

        "alternative_pipelines":
            ["P09", "P11"]
    },

    "ET": {
        "candidate_key":
            "best_extra_trees_candidate",

        "model_name":
            "Extra Trees",

        "alternative_pipelines":
            ["P09", "P11"]
    },

    "SVM": {
        "candidate_key":
            "best_svm_candidate",

        "model_name":
            "Support Vector Machine",

        "alternative_pipelines":
            ["P11", "P09", "P06"]
    },

    "HGB": {
        "candidate_key":
            "best_hgb_candidate",

        "model_name":
            "Histogram Gradient Boosting",

        "alternative_pipelines":
            ["P02", "P04"]
    },

    "XGB": {
        "candidate_key":
            "best_xgboost_candidate",

        "model_name":
            "XGBoost",

        "alternative_pipelines":
            ["P02", "P04"]
    }
}


# ============================================================
# 3. RECONSTRUCT ORIGINAL CLASSIFIERS
# ============================================================

def build_classifier(family, specification):

    if family == "LR":

        estimator = LogisticRegression(
            C=float(specification["C"]),
            solver="lbfgs",
            max_iter=500,
            tol=1e-3,
            random_state=RANDOM_STATE,
            fit_intercept=True,
            class_weight=None
        )

    elif family in ("RF", "ET"):

        classifier = (
            RandomForestClassifier
            if family == "RF"
            else ExtraTreesClassifier
        )

        depth = specification.get(
            "max_depth"
        )

        if depth is not None:

            depth = int(depth)

        estimator = classifier(
            n_estimators=int(
                specification["n_estimators"]
            ),

            max_depth=depth,

            min_samples_split=int(
                specification.get(
                    "min_samples_split", 2
                )
            ),

            min_samples_leaf=int(
                specification.get(
                    "min_samples_leaf", 1
                )
            ),

            max_features=specification.get(
                "max_features", "sqrt"
            ),

            criterion=specification.get(
                "criterion", "gini"
            ),

            bootstrap=bool(
                specification.get(
                    "bootstrap",
                    family == "RF"
                )
            ),

            class_weight=None,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS
        )

    elif family == "SVM":

        estimator = SVC(
            C=float(specification["C"]),

            kernel=specification.get(
                "kernel", "rbf"
            ),

            gamma=specification.get(
                "gamma", "scale"
            ),

            degree=int(
                specification.get(
                    "degree", 3
                )
            ),

            coef0=float(
                specification.get(
                    "coef0", 0.0
                )
            ),

            tol=float(
                specification.get(
                    "tol", 1e-3
                )
            ),

            max_iter=int(
                specification.get(
                    "max_iter", -1
                )
            ),

            cache_size=256,
            probability=False,
            class_weight=None,
            random_state=RANDOM_STATE
        )

    elif family == "HGB":

        estimator = HistGradientBoostingClassifier(
            learning_rate=float(
                specification["learning_rate"]
            ),

            max_iter=int(
                specification["max_iter"]
            ),

            max_leaf_nodes=specification[
                "max_leaf_nodes"
            ],

            max_depth=specification.get(
                "max_depth"
            ),

            min_samples_leaf=int(
                specification["min_samples_leaf"]
            ),

            l2_regularization=float(
                specification["l2_regularization"]
            ),

            max_bins=int(
                specification["max_bins"]
            ),

            early_stopping=False,
            random_state=RANDOM_STATE
        )

    elif family == "XGB":

        from asana_xgboost_engine import (
            build_xgboost,
            XGB_EXPERIMENTS
        )

        original_id = specification[
            "parent_experiment_id"
        ]

        require(
            original_id in XGB_EXPERIMENTS,
            "Unknown original XGBoost configuration."
        )

        estimator = build_xgboost(
            XGB_EXPERIMENTS[original_id]
        )

    else:

        raise ValueError(
            f"Unsupported family: {family}"
        )

    return estimator


# ============================================================
# 4. SELECT PROMISING CLASSIFIER FAMILIES
# ============================================================

def select_families(previous_summary):

    candidates = []

    for family, configuration in (
        FAMILY_REGISTRY.items()
    ):

        key = configuration[
            "candidate_key"
        ]

        require(
            key in previous_summary,
            f"Missing candidate: {key}"
        )

        candidate = dict(
            previous_summary[key]
        )

        candidate["family"] = family

        require(
            np.isfinite(
                candidate["cv_macro_f1_mean"]
            ),
            "Invalid candidate Macro F1."
        )

        require(
            "cv_balanced_accuracy_mean"
            in candidate,
            "Missing CV balanced accuracy."
        )

        candidates.append(candidate)

    candidates.sort(
        key=lambda item: (
            -item["cv_macro_f1_mean"],
            -item["cv_balanced_accuracy_mean"],
            item["cv_macro_f1_std"],
            item["experiment_id"]
        )
    )

    return candidates[:MAX_FAMILIES]


# ============================================================
# 5. GENERATE UNIQUE STRATEGY EXPERIMENTS
# ============================================================

def generate_experiments(
    selected_families,
    historical_configurations
):

    registry = {}

    # Configuration identity includes classifier parameters,
    # preprocessing pipeline and imbalance strategy.

    def configuration_signature(family, specification):

        estimator = build_classifier(
            family,
            specification
        )

        return json.dumps(
            {
                "family": family,

                "parameters":
                    estimator.get_params(deep=False),

                "pipeline_id":
                    specification["pipeline_id"],

                "imbalance_strategy":
                    specification["imbalance_strategy"]
            },

            sort_keys=True,
            default=str
        )

    existing = set()

    for specification in historical_configurations:

        family = specification["family"]

        if family not in {
            item["family"]
            for item in selected_families
        }:

            continue

        existing.add(
            configuration_signature(
                family,
                specification
            )
        )

    for parent in selected_families:

        family = parent["family"]

        original_pipeline = parent[
            "pipeline_id"
        ]

        original_imbalance = parent[
            "imbalance_strategy"
        ]

        alternatives = FAMILY_REGISTRY[
            family
        ]["alternative_pipelines"]

        alternative_imbalance = (
            "balanced_weights"
            if original_imbalance == "none"
            else "none"
        )

        proposed = [

            (
                original_pipeline,
                alternative_imbalance,
                "imbalance_comparison"
            )
        ]

        proposed.extend([

            (
                pipeline,
                original_imbalance,
                "preprocessing_comparison"
            )

            for pipeline in alternatives

            if pipeline != original_pipeline
        ])

        proposed.extend([

            (
                pipeline,
                alternative_imbalance,
                "combined_strategy_comparison"
            )

            for pipeline in alternatives

            if pipeline != original_pipeline
        ])

        family_experiments = 0

        for pipeline, imbalance, purpose in proposed:

            if family_experiments >= 2:

                break

            if len(registry) >= MAX_EXPERIMENTS:

                break

            specification = dict(parent)

            specification.update({

                "parent_experiment_id":
                    parent["experiment_id"],

                "pipeline_id":
                    pipeline,

                "imbalance_strategy":
                    imbalance,

                "comparison_purpose":
                    purpose,

                "parent_cv_macro_f1":
                    parent["cv_macro_f1_mean"],

                "parent_pipeline_id":
                    original_pipeline,

                "parent_imbalance_strategy":
                    original_imbalance
            })

            signature = configuration_signature(
                family,
                specification
            )

            if signature in existing:

                print(
                    "[REUSE] Existing configuration:",
                    family,
                    pipeline,
                    imbalance
                )

                continue

            experiment_id = (
                f"SC{len(registry) + 1:03d}"
            )

            specification["experiment_id"] = (
                experiment_id
            )

            registry[experiment_id] = (
                specification
            )

            existing.add(signature)

            family_experiments += 1

    return registry


# ============================================================
# 6. STRATEGY COMPARISON ENGINE
# ============================================================

class AsanaStrategyComparisonEngine:

    def __init__(
        self,
        loader,
        class_names,
        checkpoint_dir,
        checkpoint_signature
    ):

        self.loader = loader

        self.class_names = list(
            class_names
        )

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

        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # --------------------------------------------------------
    # Validate frozen training dataset
    # --------------------------------------------------------

    def validate_dataset(self, dataset):

        require(
            dataset["split"] == "train",
            "Only training partition is allowed."
        )

        require(
            dataset["X"].shape == (4515, 250),
            "Unexpected training matrix dimensions."
        )

        require(
            len(self.class_names) == 10,
            "Unexpected class count."
        )

        require(
            np.array_equal(
                np.unique(dataset["y"]),
                np.arange(10)
            ),
            "Unexpected target encoding."
        )

        require(
            len(np.unique(dataset["folds"])) == 5,
            "Unexpected CV fold count."
        )

        require(
            int(
                np.sum(
                    dataset["available_features"] == 0
                )
            ) == 3,
            "Unexpected zero-feature records."
        )

        group_frame = pd.DataFrame({

            "group":
                dataset["groups"],

            "fold":
                dataset["folds"]
        })

        require(
            group_frame.groupby(
                "group"
            )["fold"].nunique().max() == 1,
            "Frozen CV group leakage detected."
        )

    # --------------------------------------------------------
    # Cache fold-specific preprocessing
    # --------------------------------------------------------

    def prepare_fold(
        self,
        dataset,
        specification,
        fold_info
    ):

        fold = int(
            fold_info["fold"]
        )

        pipeline_id = specification[
            "pipeline_id"
        ]

        cache_key = (
            fold,
            pipeline_id
        )

        cache_hit = (
            cache_key
            in self.preprocessing_cache
        )

        start = time.perf_counter()

        if not cache_hit:

            prepared = self.loader.prepare_fold(
                dataset,
                fold=fold,
                pipeline_id=pipeline_id,
                imbalance_strategy="none",
                random_state=RANDOM_STATE
            )

            self.preprocessing_cache[
                cache_key
            ] = prepared

        prepared = self.preprocessing_cache[
            cache_key
        ]

        strategy = specification[
            "imbalance_strategy"
        ]

        if strategy == "balanced_weights":

            sample_weight = compute_sample_weight(
                class_weight="balanced",
                y=prepared["y_fit"]
            )

        elif strategy == "none":

            sample_weight = None

        else:

            raise ValueError(
                f"Unsupported strategy: {strategy}"
            )

        elapsed = (
            time.perf_counter() - start
        )

        return (
            prepared,
            sample_weight,
            elapsed,
            cache_hit
        )

    # --------------------------------------------------------
    # Validate prepared fold
    # --------------------------------------------------------

    def validate_fold(
        self,
        dataset,
        prepared,
        fold_info,
        specification
    ):

        fit_indices = np.asarray(
            fold_info["fit_indices"]
        )

        eval_indices = np.asarray(
            fold_info["eval_indices"]
        )

        require(
            np.array_equal(
                prepared["eval_indices"],
                eval_indices
            ),
            "Evaluation indices changed."
        )

        require(
            np.array_equal(
                prepared["original_fit_indices"],
                fit_indices
            ),
            "Fitting indices changed."
        )

        require(
            np.array_equal(
                prepared["y_fit"],
                dataset["y"][fit_indices]
            ),
            "Fitting targets changed."
        )

        require(
            np.array_equal(
                prepared["y_eval"],
                dataset["y"][eval_indices]
            ),
            "Evaluation targets changed."
        )

        require(
            not (
                set(dataset["groups"][fit_indices])
                & set(dataset["groups"][eval_indices])
            ),
            "Group leakage detected."
        )

        require(
            np.array_equal(
                prepared[
                    "evaluation_available_features"
                ],
                dataset[
                    "available_features"
                ][eval_indices]
            ),
            "Availability gate changed."
        )

        require(
            len(prepared["X_fit"])
            == len(fit_indices),
            "Unexpected resampling."
        )

        require(
            np.array_equal(
                np.unique(prepared["y_fit"]),
                np.arange(10)
            ),
            "Training fold missing a class."
        )

        for matrix in (
            prepared["X_fit"],
            prepared["X_eval"]
        ):

            require(
                not np.isinf(matrix).any(),
                "Infinite predictors detected."
            )

            if specification["pipeline_id"] not in (
                "P01", "P02", "P03"
            ):

                require(
                    np.isfinite(matrix).all(),
                    "Imputation pipeline contains NaN."
                )

    # --------------------------------------------------------
    # Fit and evaluate one fold
    # --------------------------------------------------------

    def train_fold(
        self,
        dataset,
        specification,
        fold_info
    ):

        fold = int(
            fold_info["fold"]
        )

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

        self.validate_fold(
            dataset,
            prepared,
            fold_info,
            specification
        )

        estimator = build_classifier(
            specification["family"],
            specification
        )

        X_fit = prepared["X_fit"]
        y_fit = prepared["y_fit"]

        X_eval = prepared["X_eval"]
        y_eval = prepared["y_eval"]

        if sample_weight is not None:

            require(
                len(sample_weight) == len(y_fit),
                "Invalid sample weights."
            )

            require(
                np.isfinite(sample_weight).all()
                and np.all(sample_weight > 0),
                "Invalid sample weight values."
            )

        start = time.perf_counter()

        with threadpool_limits(
            limits=N_JOBS
        ):

            estimator.fit(
                X_fit,
                y_fit,
                sample_weight=sample_weight
            )

        fit_time = (
            time.perf_counter() - start
        )

        require(
            np.array_equal(
                estimator.classes_,
                np.arange(10)
            ),
            "Classifier target encoding changed."
        )

        # Reject explicitly nonconverged estimators.

        if hasattr(estimator, "fit_status_"):

            require(
                estimator.fit_status_ == 0,
                "Classifier failed to converge."
            )

        if specification["family"] == "LR":

            require(
                np.max(estimator.n_iter_)
                < estimator.max_iter,
                "Logistic Regression iteration limit reached."
            )

        availability = prepared[
            "evaluation_available_features"
        ]

        with threadpool_limits(
            limits=N_JOBS
        ):

            prediction = (
                self.evaluator.predict_with_abstention(
                    estimator,
                    X_eval,
                    availability
                )
            )

        evaluation = self.evaluator.evaluate(
            y_eval,
            prediction["predictions"],
            availability,

            fit_time_seconds=fit_time,

            prediction_time_seconds=prediction[
                "prediction_time_seconds"
            ]
        )

        metadata = {

            "experiment_id":
                specification["experiment_id"],

            "family":
                specification["family"],

            "fold":
                fold,

            "pipeline_id":
                specification["pipeline_id"],

            "imbalance_strategy":
                specification["imbalance_strategy"],

            "predictor_count":
                X_fit.shape[1],

            "fit_records":
                len(y_fit),

            "preprocessing_time_seconds":
                preprocessing_time,

            "preprocessing_cache_hit":
                cache_hit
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
            0, "fold", fold
        )

        per_class.insert(
            0,
            "experiment_id",
            specification["experiment_id"]
        )

        selected_features = pd.DataFrame({

            "experiment_id":
                specification["experiment_id"],

            "fold":
                fold,

            "feature_name":
                prepared["feature_names"]
        })

        print(
            f"Fold {fold} | "
            f"Macro F1: "
            f"{fold_metrics['full_macro_f1']:.4f} | "
            f"Predictors: {X_fit.shape[1]} | "
            f"Fit: {fit_time:.2f}s | "
            f"Cache hit: {cache_hit}",
            flush=True
        )

        return {

            "fold":
                fold,

            "eval_indices":
                np.asarray(
                    prepared["eval_indices"]
                ),

            "predictions":
                evaluation["gated_predictions"],

            "fold_metrics":
                fold_metrics,

            "fold_per_class":
                per_class,

            "selected_features":
                selected_features
        }

    # --------------------------------------------------------
    # Run or resume experiment
    # --------------------------------------------------------

    def run_experiment(
        self,
        dataset,
        specification
    ):

        experiment_id = specification[
            "experiment_id"
        ]

        print("\n" + "=" * 70)

        print("Experiment:", experiment_id)

        print("Classifier:", specification["family"])

        print("Pipeline:", specification["pipeline_id"])

        print(
            "Imbalance:",
            specification["imbalance_strategy"]
        )

        collector = OutOfFoldPredictionCollector(
            n_records=len(dataset["y"]),
            n_classes=10
        )

        fold_results = []

        for fold_info in self.loader.iter_cv_folds(
            dataset
        ):

            fold = int(
                fold_info["fold"]
            )

            path = (
                self.checkpoint_dir
                / f"{experiment_id}_fold_{fold}.pkl"
            )

            if path.exists():

                # Only load trusted local checkpoint files.

                with path.open("rb") as file:

                    checkpoint = pickle.load(file)

                require(
                    checkpoint["signature"]
                    == self.checkpoint_signature,
                    "Incompatible checkpoint signature."
                )

                require(
                    checkpoint["experiment_id"]
                    == experiment_id,
                    "Checkpoint experiment mismatch."
                )

                result = checkpoint["result"]

                print(
                    f"[RESUME] {experiment_id} Fold {fold}"
                )

            else:

                result = self.train_fold(
                    dataset,
                    specification,
                    fold_info
                )

                save_checkpoint(
                    path,
                    {
                        "signature":
                            self.checkpoint_signature,

                        "experiment_id":
                            experiment_id,

                        "result":
                            result
                    }
                )

            require(
                result["fold"] == fold,
                "Checkpoint fold mismatch."
            )

            require(
                np.array_equal(
                    result["eval_indices"],
                    fold_info["eval_indices"]
                ),
                "Frozen evaluation indices changed."
            )

            collector.add_fold(
                fold,
                result["eval_indices"],
                result["predictions"]
            )

            fold_results.append(result)

        collected = collector.finalize()

        predictions = collected[
            "predictions"
        ]

        pooled = self.evaluator.evaluate(
            dataset["y"],
            predictions,
            dataset["available_features"]
        )

        fold_metrics = pd.DataFrame([
            result["fold_metrics"]
            for result in fold_results
        ])

        fold_per_class = pd.concat(
            [
                result["fold_per_class"]
                for result in fold_results
            ],
            ignore_index=True
        )

        selected_features = pd.concat(
            [
                result["selected_features"]
                for result in fold_results
            ],
            ignore_index=True
        )

        pooled_per_class = pooled[
            "per_class_metrics"
        ].copy()

        pooled_per_class.insert(
            0,
            "experiment_id",
            experiment_id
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
            metadata={

                "experiment_id":
                    experiment_id,

                "model_name":
                    specification["model_name"],

                "family":
                    specification["family"],

                "pipeline_id":
                    specification["pipeline_id"],

                "imbalance_strategy":
                    specification["imbalance_strategy"],

                "parent_experiment_id":
                    specification["parent_experiment_id"],

                "comparison_purpose":
                    specification["comparison_purpose"]
            }
        )

        summary.update({

            "cv_folds":
                len(fold_results),

            "classifier_fits":
                len(fold_results),

            "predictor_count":
                int(
                    fold_metrics["predictor_count"].iloc[0]
                ),

            "cv_macro_f1_mean":
                float(
                    fold_metrics["full_macro_f1"].mean()
                ),

            "cv_macro_f1_std":
                float(
                    fold_metrics["full_macro_f1"].std(ddof=1)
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

            "prediction_time_seconds":
                float(
                    fold_metrics[
                        "prediction_time_seconds"
                    ].sum()
                ),

            "preprocessing_time_seconds":
                float(
                    fold_metrics[
                        "preprocessing_time_seconds"
                    ].sum()
                ),

            "preprocessing_cache_hits":
                int(
                    fold_metrics[
                        "preprocessing_cache_hit"
                    ].sum()
                ),

            "group_leakage":
                0,

            "diagnostic_only":
                False
        })

        summary["macro_f1_gain_over_parent"] = (

            summary["cv_macro_f1_mean"]

            - specification["parent_cv_macro_f1"]
        )

        return {

            "summary":
                summary,

            "fold_metrics":
                fold_metrics,

            "fold_per_class":
                fold_per_class,

            "pooled_per_class":
                pooled_per_class,

            "oof_predictions":
                oof,

            "selected_features":
                selected_features,

            "confusion_matrix":
                pooled["confusion_matrix"],

            "normalized_confusion_matrix":
                pooled["normalized_confusion_matrix"]
        }