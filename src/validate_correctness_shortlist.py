
"""
Phase 11.6: Correctness Holdout Validation.

Two classifier fits.
Three deployment/diagnostic evaluation scenarios.
One additional standalone global diagnostic scenario.

Training: 4416 records.
Validation: 955 records.
Test: not loaded.

Fitted candidates are checkpointed for reuse in Phase 11.7.
"""

# ============================================================
# COMPUTATIONAL LIMITS
# ============================================================

import os

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import time
import platform

from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from threadpoolctl import threadpool_limits

from model_ready_dataset import (
    ModelReadyDatasetLoader
)

from model_preprocessing_pipeline import (
    build_preprocessing_pipeline
)

from asana_inference_engine import (
    AsanaInferenceEngine
)

from train_correctness_classifiers import (
    build_classifier
)

from correctness_conditioning_engine import (
    SUPPORTED_ASANAS,
    REFERENCE_ONLY_ASANAS,
    CONDITIONING_FEATURE_NAMES,
    append_asana_conditioning,
    binary_metrics,
    fingerprint,
    sha256_file,
    require
)

from correctness_cv_engine import (
    read_json,
    write_json,
    save_csv,
    merge_registry,
    verify_hash_registry
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RANDOM_STATE = 42
N_JOBS = 2

PREVIOUS_DIR = PROJECT_ROOT / (
    "results/reports/correctness/conditioning"
)

REPORT_DIR = PROJECT_ROOT / (
    "results/reports/correctness/validation"
)

CHECKPOINT_DIR = PROJECT_ROOT / (
    "results/checkpoints/correctness/validation"
)

PREVIOUS_SUMMARY = PREVIOUS_DIR / (
    "correctness_conditioning_summary.json"
)

PREVIOUS_HANDOVER = PREVIOUS_DIR / (
    "correctness_conditioning_handover.json"
)

SUMMARY_PATH = REPORT_DIR / (
    "correctness_validation_summary.json"
)

HANDOVER_PATH = REPORT_DIR / (
    "correctness_validation_handover.json"
)

ASANA_HANDOVER_PATH = PROJECT_ROOT / (
    "results/reports/asana/completion/"
    "correctness_training_handover.json"
)

CHECKS = []


# ============================================================
# UTILITIES
# ============================================================

def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check_name": name,
        "status": "PASS" if passed else "FAIL"
    })

    print(
        "[PASS]" if passed else "[FAIL]",
        name,
        flush=True
    )

    require(passed, name)


def atomic_joblib_dump(payload, path):

    temporary = path.with_suffix(
        ".tmp.joblib"
    )

    joblib.dump(
        payload,
        temporary,
        compress=3
    )

    temporary.replace(path)


# ============================================================
# VERIFY PREVIOUS PHASE
# ============================================================

def verify_previous_phase():

    require(
        PREVIOUS_SUMMARY.is_file(),
        "Complete Phase 11.5 before Phase 11.6."
    )

    require(
        PREVIOUS_HANDOVER.is_file(),
        "Phase 11.5 handover is missing."
    )

    summary = read_json(PREVIOUS_SUMMARY)

    handover = read_json(PREVIOUS_HANDOVER)

    conditions = {
        "Correct previous phase":
            str(summary["phase"]) == "11.5",

        "Conditioning comparison completed":
            summary["conditioning_comparison_completed"],

        "Ready for Phase 11.6":
            summary["ready_for_phase_11_6"],

        "Correct handover destination":
            handover["destination_phase"] == "11.6",

        "Optimized roadmap preserved":
            summary["roadmap_version"]
            == "optimized_8_subphases",

        "Correct training records":
            summary["training_records"] == 4416,

        "Correct training groups":
            summary["training_similarity_groups"] == 3438,

        "Thirty-three historical classifier fits":
            summary["cumulative_classifier_fits"] == 33,

        "Nine eligible CV candidates":
            summary["cumulative_eligible_experiments"] == 9,

        "Previous integrity checks passed":
            summary["integrity_checks_total"]
            == summary["integrity_checks_passed"],

        "Previous protected artifacts unchanged":
            summary["protected_artifacts_unchanged"],

        "Frozen CV assignments preserved":
            summary["frozen_cv_assignments_preserved"],

        "No previous validation analysis":
            summary["validation_records_analyzed"] == 0,

        "No previous test analysis":
            summary["test_records_analyzed"] == 0,

        "Correct target encoding":
            handover["target_encoding"]
            == {"Wrong": 0, "Right": 1},

        "Supported asanas preserved":
            set(handover["supported_asanas"])
            == set(SUPPORTED_ASANAS),

        "Reference-only asanas preserved":
            set(handover["reference_only_asanas"])
            == set(REFERENCE_ONLY_ASANAS),

        "Predicted-asana validation required":
            handover["predicted_asana_validation_required"]
    }

    for name, condition in conditions.items():

        check(name, condition)

    protected = {}

    for payload in [summary, handover]:

        for key in [
            "protected_artifact_sha256",
            "source_code_sha256",
            "output_report_sha256",
            "conditioning_report_sha256",
            "checkpoint_sha256"
        ]:

            merge_registry(
                protected,
                payload.get(key, {})
            )

    merge_registry(
        protected,
        {
            relative_path(PREVIOUS_SUMMARY):
                sha256_file(PREVIOUS_SUMMARY),

            relative_path(PREVIOUS_HANDOVER):
                sha256_file(PREVIOUS_HANDOVER)
        }
    )

    check(
        "Historical artifact hashes verified",
        verify_hash_registry(protected)
        == len(protected)
    )

    shortlist = handover["validation_shortlist"]

    check(
        "Two shortlisted candidates",
        len(shortlist) == 2
    )

    check(
        "Both architectures represented",
        {
            item["conditioning_mode"]
            for item in shortlist
        } == {"pooled", "one_hot_asana"}
    )

    return summary, handover, protected


# ============================================================
# LOAD FROZEN TRAINING AND VALIDATION DATA
# ============================================================

def load_datasets():

    loader = ModelReadyDatasetLoader(
        verify_integrity=True,
        require_registry=True
    )

    train = loader.load(
        task="supervised_correctness",
        split="train"
    )

    validation = loader.load(
        task="supervised_correctness",
        split="validation"
    )

    conditions = {
        "Training dimensions verified":
            train["X"].shape == (4416, 250),

        "Validation dimensions verified":
            validation["X"].shape == (955, 250),

        "Training target distribution verified":
            np.bincount(train["y"]).tolist()
            == [2178, 2238],

        "Both validation target classes present":
            set(validation["y"].tolist()) == {0, 1},

        "Training groups verified":
            len(np.unique(train["groups"])) == 3438,

        "No train-validation group overlap":
            not (
                set(train["groups"])
                & set(validation["groups"])
            ),

        "No train-validation image overlap":
            not (
                set(train["metadata"]["sha256"])
                & set(validation["metadata"]["sha256"])
            ),

        "Training split identity preserved":
            train["metadata"]["split"].eq("train").all(),

        "Validation split identity preserved":
            validation["metadata"]["split"]
            .eq("validation").all(),

        "Unique training image identifiers":
            train["metadata"]["sha256"].is_unique,

        "Unique validation image identifiers":
            validation["metadata"]["sha256"].is_unique,

        "Identical predictor schemas":
            list(train["predictor_names"])
            == list(validation["predictor_names"]),

        "Supported training asanas":
            set(train["metadata"]["asana_name"])
            == set(SUPPORTED_ASANAS),

        "Supported validation asanas":
            set(validation["metadata"]["asana_name"])
            == set(SUPPORTED_ASANAS),

        "Training availability masks verified":
            np.array_equal(
                train["X"][:, 125:].sum(axis=1),
                train["available_features"]
            ),

        "Validation availability masks verified":
            np.array_equal(
                validation["X"][:, 125:].sum(axis=1),
                validation["available_features"]
            )
    }

    for name, condition in conditions.items():

        check(name, condition)

    return train, validation


# ============================================================
# LOAD EXISTING ASANA MODEL
# ============================================================

def load_asana_model(protected):

    require(
        ASANA_HANDOVER_PATH.is_file(),
        "Phase 10 correctness handover is missing."
    )

    handover = read_json(
        ASANA_HANDOVER_PATH
    )

    model_path = PROJECT_ROOT / (
        handover["asana_model_path"]
    )

    expected_hash = handover[
        "asana_model_sha256"
    ]

    check(
        "Existing asana model available",
        model_path.is_file()
    )

    check(
        "Existing asana model hash verified",
        sha256_file(model_path) == expected_hash
    )

    merge_registry(
        protected,
        {
            relative_path(model_path):
                expected_hash,

            relative_path(ASANA_HANDOVER_PATH):
                sha256_file(ASANA_HANDOVER_PATH)
        }
    )

    engine = AsanaInferenceEngine.load(
        model_path,
        expected_sha256=expected_hash
    )

    information = engine.get_model_information()

    check(
        "SC001 asana candidate loaded",
        information["experiment_id"] == "SC001"
    )

    check(
        "Ten asana recognition classes",
        len(information["class_names"]) == 10
    )

    return engine, model_path, expected_hash


# ============================================================
# GENERATE PREDICTED ASANA LABELS
# ============================================================

def predict_asanas(engine, validation):

    start = time.perf_counter()

    result = engine.predict_batch(
        validation["X"],
        include_probabilities=True
    )

    elapsed = time.perf_counter() - start

    actual = validation["metadata"][
        "asana_name"
    ].to_numpy(dtype=object)

    predicted = np.asarray(
        result["predicted_asanas"],
        dtype=object
    )

    predicted_ids = np.asarray(
        result["predicted_ids"]
    )

    available = np.asarray(
        validation["available_features"]
    )

    confidence = np.asarray(
        result["confidence"],
        dtype=float
    )

    supported_prediction = np.isin(
        predicted,
        list(SUPPORTED_ASANAS)
    )

    eligible = (
        (available >= 1)
        & (predicted_ids != -1)
        & supported_prediction
    )

    check(
        "Complete asana validation predictions",
        len(predicted) == 955
    )

    check(
        "Asana zero-feature abstention preserved",
        np.array_equal(
            predicted_ids == -1,
            available == 0
        )
    )

    frame = pd.DataFrame({
        "sha256":
            validation["metadata"]["sha256"],

        "similarity_group_id":
            validation["groups"],

        "actual_asana":
            actual,

        "predicted_asana":
            predicted,

        "predicted_asana_id":
            predicted_ids,

        "asana_confidence":
            confidence,

        "asana_correct":
            (predicted == actual)
            & (predicted_ids != -1),

        "supported_asana_prediction":
            supported_prediction,

        "correctness_eligible":
            eligible,

        "available_features":
            available
    })

    metrics = {
        "records": len(frame),

        "asana_accuracy_on_correctness_validation":
            float(frame["asana_correct"].mean()),

        "asana_abstentions":
            int(np.sum(predicted_ids == -1)),

        "unsupported_asana_predictions":
            int(np.sum(
                (predicted_ids != -1)
                & ~supported_prediction
            )),

        "correctness_eligible_records":
            int(eligible.sum()),

        "correctness_eligibility_coverage":
            float(eligible.mean()),

        "asana_inference_seconds":
            elapsed
    }

    return frame, metrics


# ============================================================
# TRAIN OR RESUME FITTED CANDIDATE
# ============================================================

class ValidationTrainer:

    def __init__(
        self,
        train,
        validation,
        execution_signature
    ):

        self.train = train

        self.validation = validation

        self.execution_signature = (
            execution_signature
        )

        self.cache = {}

        self.classifier_fits = 0

        self.preprocessing_fits = 0

        self.preprocessing_cache_hits = 0

        self.checkpoints_reused = 0

    def prepare(self, pipeline_id):

        if pipeline_id in self.cache:

            self.preprocessing_cache_hits += 1

            return self.cache[pipeline_id]

        pipeline = build_preprocessing_pipeline(
            pipeline_id
        )

        start = time.perf_counter()

        with threadpool_limits(limits=N_JOBS):

            pipeline.fit(
                self.train["X"],
                self.train["y"]
            )

            X_train = pipeline.transform(
                self.train["X"]
            )

            X_validation = pipeline.transform(
                self.validation["X"]
            )

        elapsed = time.perf_counter() - start

        feature_names = list(
            pipeline.get_feature_names_out()
        )

        require(
            X_train.shape[1] == len(feature_names),
            "Unexpected transformed feature width."
        )

        require(
            X_validation.shape[1]
            == X_train.shape[1],
            "Validation feature width differs."
        )

        result = {
            "pipeline": pipeline,
            "X_train": X_train,
            "X_validation": X_validation,
            "feature_names": feature_names,
            "preprocessing_seconds": elapsed
        }

        self.cache[pipeline_id] = result

        self.preprocessing_fits += 1

        return result

    def fit_candidate(self, candidate):

        specification = candidate["configuration"]

        experiment_id = candidate["experiment_id"]

        mode = candidate["conditioning_mode"]

        pipeline_id = specification["pipeline_id"]

        require(
            specification["experiment_id"]
            == experiment_id,
            "Candidate configuration ID differs."
        )

        require(
            specification["imbalance_strategy"]
            == "none",
            "Unexpected imbalance strategy."
        )

        signature = fingerprint({
            "execution": self.execution_signature,
            "candidate": candidate
        })

        path = CHECKPOINT_DIR / (
            f"{experiment_id}_validation_candidate.joblib"
        )

        metadata_path = CHECKPOINT_DIR / (
            f"{experiment_id}_validation_candidate.json"
        )

        # ----------------------------------------------------
        # RESUME TRUSTED LOCAL CHECKPOINT
        # ----------------------------------------------------

        if path.exists() and metadata_path.exists():

            metadata = read_json(metadata_path)

            require(
                metadata["signature"] == signature,
                "Incompatible candidate checkpoint."
            )

            require(
                sha256_file(path)
                == metadata["artifact_sha256"],
                "Candidate checkpoint hash mismatch."
            )

            # Only load locally generated trusted artifacts.

            bundle = joblib.load(path)

            require(
                bundle["signature"] == signature,
                "Candidate bundle signature mismatch."
            )

            self.checkpoints_reused += 1

            print(
                f"[RESUMED] {experiment_id}"
            )

        else:

            # ------------------------------------------------
            # FIT PREPROCESSING USING TRAINING RECORDS ONLY
            # ------------------------------------------------

            prepared = self.prepare(
                pipeline_id
            )

            X_train = prepared["X_train"]

            feature_names = list(
                prepared["feature_names"]
            )

            if mode == "one_hot_asana":

                X_train = append_asana_conditioning(
                    X_train,
                    self.train["metadata"][
                        "asana_name"
                    ].to_numpy()
                )

                feature_names += (
                    CONDITIONING_FEATURE_NAMES
                )

            else:

                require(
                    mode == "pooled",
                    f"Unknown conditioning mode: {mode}"
                )

            classifier = build_classifier(
                specification
            )

            start = time.perf_counter()

            with threadpool_limits(limits=N_JOBS):

                classifier.fit(
                    X_train,
                    self.train["y"]
                )

            fit_seconds = (
                time.perf_counter() - start
            )

            self.classifier_fits += 1

            require(
                np.array_equal(
                    classifier.classes_,
                    [0, 1]
                ),
                "Unexpected classifier target classes."
            )

            bundle = {
                "artifact_version": "1.0",

                "artifact_status":
                    "holdout_validation_checkpoint",

                "signature": signature,

                "experiment_id": experiment_id,

                "task": "supervised_correctness",

                "classifier_family":
                    specification["classifier_family"],

                "pipeline_id": pipeline_id,

                "conditioning_mode": mode,

                "classifier": classifier,

                "preprocessing_pipeline":
                    prepared["pipeline"],

                "configuration": specification,

                "class_names": ["Wrong", "Right"],

                "target_encoding":
                    {"Wrong": 0, "Right": 1},

                "raw_predictor_names":
                    list(self.train["predictor_names"]),

                "transformed_feature_names":
                    feature_names,

                "supported_asanas":
                    list(SUPPORTED_ASANAS),

                "reference_only_asanas":
                    list(REFERENCE_ONLY_ASANAS),

                "conditioning_feature_names":
                    CONDITIONING_FEATURE_NAMES
                    if mode == "one_hot_asana"
                    else [],

                "minimum_available_features": 1,

                "training_records": 4416,

                "validation_records": 955,

                "fit_time_seconds": fit_seconds,

                "preprocessing_time_seconds":
                    prepared["preprocessing_seconds"],

                "random_state": RANDOM_STATE,

                "maximum_threads": N_JOBS,

                "software_environment": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "scikit_learn": sklearn.__version__,
                    "xgboost": xgboost.__version__,
                    "joblib": joblib.__version__
                },

                "test_records_analyzed": 0,

                "final_model_frozen": False
            }

            atomic_joblib_dump(
                bundle,
                path
            )

            write_json(
                metadata_path,
                {
                    "signature": signature,
                    "experiment_id": experiment_id,
                    "artifact_sha256":
                        sha256_file(path)
                }
            )

            print(
                f"[TRAINED] {experiment_id}: "
                f"{fit_seconds:.3f}s"
            )

        require(
            bundle["training_records"] == 4416,
            "Checkpoint training cohort differs."
        )

        require(
            bundle["conditioning_mode"] == mode,
            "Checkpoint conditioning mode differs."
        )

        require(
            list(bundle["raw_predictor_names"])
            == list(self.train["predictor_names"]),
            "Checkpoint predictor schema differs."
        )

        require(
            bundle["classifier"].n_features_in_
            == len(bundle["transformed_feature_names"]),
            "Checkpoint transformed width differs."
        )

        return bundle, path, metadata_path


# ============================================================
# EVALUATE A VALIDATION SCENARIO
# ============================================================

def evaluate_scenario(
    bundle,
    X_transformed,
    validation,
    asana_frame,
    scenario_id,
    conditioning_source,
    deployment_eligible
):

    y = np.asarray(
        validation["y"]
    )

    available = np.asarray(
        validation["available_features"]
    )

    actual_asanas = asana_frame[
        "actual_asana"
    ].to_numpy(dtype=object)

    predicted_asanas = asana_frame[
        "predicted_asana"
    ].to_numpy(dtype=object)

    mode = bundle["conditioning_mode"]

    eligible = available >= 1

    if conditioning_source == "predicted":

        eligible &= asana_frame[
            "correctness_eligible"
        ].to_numpy(dtype=bool)

    predictions = np.full(
        len(y),
        -1,
        dtype=np.int64
    )

    scores = np.full(
        len(y),
        np.nan,
        dtype=float
    )

    reasons = np.full(
        len(y),
        "prediction_available",
        dtype=object
    )

    reasons[available == 0] = (
        "insufficient_features"
    )

    reasons[
        (available >= 1) & ~eligible
    ] = "unsupported_or_unavailable_asana"

    classifier = bundle["classifier"]

    start = time.perf_counter()

    if eligible.any():

        X_eval = X_transformed[eligible]

        if mode == "one_hot_asana":

            if conditioning_source == "actual":

                names = actual_asanas[eligible]

            elif conditioning_source == "predicted":

                names = predicted_asanas[eligible]

            else:

                raise RuntimeError(
                    "Conditioned model requires asana identity."
                )

            X_eval = append_asana_conditioning(
                X_eval,
                names
            )

        require(
            X_eval.shape[1]
            == classifier.n_features_in_,
            "Inference feature width differs."
        )

        with threadpool_limits(limits=N_JOBS):

            if hasattr(classifier, "predict_proba"):

                probabilities = classifier.predict_proba(
                    X_eval
                )

                require(
                    probabilities.shape
                    == (int(eligible.sum()), 2),
                    "Unexpected probability dimensions."
                )

                require(
                    np.isfinite(probabilities).all(),
                    "Nonfinite classifier probabilities."
                )

                scores[eligible] = probabilities[:, 1]

                predictions[eligible] = (
                    classifier.classes_[
                        np.argmax(
                            probabilities,
                            axis=1
                        )
                    ]
                )

            else:

                predictions[eligible] = (
                    classifier.predict(X_eval)
                )

    prediction_seconds = (
        time.perf_counter() - start
    )

    require(
        np.array_equal(
            predictions == -1,
            ~eligible
        ),
        "Validation abstention policy violated."
    )

    metrics = binary_metrics(
        y,
        predictions,
        scores
    )

    # Joint success requires correct asana recognition
    # and correct Right/Wrong classification.

    joint_correct = (
        asana_frame["asana_correct"]
        .to_numpy(dtype=bool)
        & (predictions == y)
    )

    comparison = {
        "scenario_id": scenario_id,

        "experiment_id":
            bundle["experiment_id"],

        "classifier_family":
            bundle["classifier_family"],

        "pipeline_id":
            bundle["pipeline_id"],

        "conditioning_mode": mode,

        "conditioning_source":
            conditioning_source,

        "eligible_for_deployment_selection":
            deployment_eligible,

        "predictor_count":
            len(bundle["transformed_feature_names"]),

        "fit_time_seconds":
            bundle["fit_time_seconds"],

        "prediction_time_seconds":
            prediction_seconds,

        "joint_asana_correctness_accuracy":
            float(joint_correct.mean()),

        **{
            f"validation_{key}": value
            for key, value in metrics.items()
        }
    }

    frame = pd.DataFrame({
        "scenario_id": scenario_id,

        "experiment_id":
            bundle["experiment_id"],

        "row_index":
            np.arange(len(y)),

        "sha256":
            validation["metadata"]["sha256"],

        "similarity_group_id":
            validation["groups"],

        "actual_asana":
            actual_asanas,

        "predicted_asana":
            predicted_asanas,

        "asana_correct":
            asana_frame["asana_correct"],

        "actual_id": y,

        "predicted_id":
            predictions,

        "actual_correctness":
            np.where(y == 1, "Right", "Wrong"),

        "predicted_correctness":
            np.select(
                [predictions == 0, predictions == 1],
                ["Wrong", "Right"],
                default="Abstained"
            ),

        "right_score":
            scores,

        "available_features":
            available,

        "abstained":
            predictions == -1,

        "status":
            reasons,

        "correct":
            predictions == y,

        "joint_correct":
            joint_correct
    })

    per_asana = []

    for asana in SUPPORTED_ASANAS:

        mask = actual_asanas == asana

        local = binary_metrics(
            y[mask],
            predictions[mask],
            scores[mask]
        )

        per_asana.append({
            "scenario_id": scenario_id,
            "experiment_id":
                bundle["experiment_id"],
            "asana_name": asana,
            **local
        })

    matrix_rows = []

    for actual in [0, 1]:

        for predicted in [0, 1, -1]:

            count = int(np.sum(
                (y == actual)
                & (predictions == predicted)
            ))

            matrix_rows.append({
                "scenario_id": scenario_id,
                "actual_id": actual,
                "predicted_id": predicted,
                "count": count
            })

    return {
        "comparison": comparison,
        "predictions": frame,
        "per_asana": pd.DataFrame(per_asana),
        "confusion_matrix":
            pd.DataFrame(matrix_rows)
    }


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 75)
    print("PHASE 11.6: CORRECTNESS HOLDOUT VALIDATION")
    print("=" * 75)

    require(
        not SUMMARY_PATH.exists(),
        "Phase 11.6 already completed."
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    previous, handover, protected = (
        verify_previous_phase()
    )

    train, validation = load_datasets()

    asana_engine, asana_model_path, asana_hash = (
        load_asana_model(protected)
    )

    source_paths = [
        PROJECT_ROOT
        / "src/validate_correctness_shortlist.py",

        PROJECT_ROOT
        / "src/correctness_conditioning_engine.py",

        PROJECT_ROOT
        / "src/train_correctness_classifiers.py",

        PROJECT_ROOT
        / "src/model_preprocessing_pipeline.py",

        PROJECT_ROOT
        / "src/model_ready_dataset.py",

        PROJECT_ROOT
        / "src/asana_inference_engine.py"
    ]

    source_registry = {
        relative_path(path): sha256_file(path)
        for path in source_paths
    }

    merge_registry(
        protected,
        source_registry
    )

    shortlist = handover["validation_shortlist"]

    execution_policy = {
        "phase": "11.6",

        "roadmap_version":
            "optimized_8_subphases",

        "shortlist": shortlist,

        "training_records": 4416,

        "validation_records": 955,

        "planned_classifier_fits": 2,

        "maximum_parallel_workers": 2,

        "asana_model_sha256": asana_hash,

        "selection_metric":
            "validation_macro_f1",

        "selection_tie_breakers": [
            "validation_balanced_accuracy_desc",
            "predictor_count_asc",
            "cv_macro_f1_mean_desc",
            "experiment_id_asc"
        ],

        "diagnostic_scenarios_eligible": False,

        "test_evaluation_allowed": False,

        "software_environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "joblib": joblib.__version__
        }
    }

    policy_path = REPORT_DIR / (
        "validation_execution_policy.json"
    )

    if policy_path.exists():

        check(
            "Existing execution policy compatible",
            read_json(policy_path) == execution_policy
        )

    else:

        write_json(
            policy_path,
            execution_policy
        )

    merge_registry(
        protected,
        {
            relative_path(policy_path):
                sha256_file(policy_path)
        }
    )

    execution_signature = fingerprint({
        "policy": execution_policy,
        "protected_artifacts": protected
    })

    # --------------------------------------------------------
    # RUN ASANA INFERENCE ONCE
    # --------------------------------------------------------

    asana_frame, asana_metrics = predict_asanas(
        asana_engine,
        validation
    )

    print("\nASANA RECOGNITION VALIDATION")

    for key, value in asana_metrics.items():

        print(f"{key}: {value}")

    # --------------------------------------------------------
    # FIT TWO CANDIDATES
    # --------------------------------------------------------

    trainer = ValidationTrainer(
        train,
        validation,
        execution_signature
    )

    results = []

    candidate_registry = {}

    checkpoint_registry = {}

    for candidate in shortlist:

        experiment_id = candidate["experiment_id"]

        mode = candidate["conditioning_mode"]

        print("\n" + "-" * 75)

        print(
            "VALIDATING:",
            experiment_id,
            mode
        )

        bundle, model_path, metadata_path = (
            trainer.fit_candidate(candidate)
        )

        candidate_registry[experiment_id] = {
            "configuration":
                candidate["configuration"],

            "conditioning_mode": mode,

            "checkpoint_path":
                relative_path(model_path),

            "checkpoint_sha256":
                sha256_file(model_path),

            "checkpoint_metadata_path":
                relative_path(metadata_path),

            "checkpoint_metadata_sha256":
                sha256_file(metadata_path)
        }

        for path in [model_path, metadata_path]:

            checkpoint_registry[
                relative_path(path)
            ] = sha256_file(path)

        # Reuse the cached validation transformation
        # whenever this candidate was freshly fitted.

        pipeline_id = bundle["pipeline_id"]

        if pipeline_id in trainer.cache:

            X_validation = trainer.cache[
                pipeline_id
            ]["X_validation"]

        else:

            with threadpool_limits(limits=N_JOBS):

                X_validation = bundle[
                    "preprocessing_pipeline"
                ].transform(validation["X"])

        if mode == "pooled":

            # Diagnostic: global model without
            # predicted-asana gating.

            results.append(
                evaluate_scenario(
                    bundle,
                    X_validation,
                    validation,
                    asana_frame,
                    scenario_id="GLOBAL_STANDALONE",
                    conditioning_source="none",
                    deployment_eligible=False
                )
            )

            # Deployment: apply the same asana gate
            # used by the conditioned architecture.

            results.append(
                evaluate_scenario(
                    bundle,
                    X_validation,
                    validation,
                    asana_frame,
                    scenario_id="GLOBAL_DEPLOYMENT",
                    conditioning_source="predicted",
                    deployment_eligible=True
                )
            )

        elif mode == "one_hot_asana":

            # Oracle diagnostic: known asana labels.

            results.append(
                evaluate_scenario(
                    bundle,
                    X_validation,
                    validation,
                    asana_frame,
                    scenario_id="CONDITIONED_ORACLE",
                    conditioning_source="actual",
                    deployment_eligible=False
                )
            )

            # Deployment: predicted asana labels.

            results.append(
                evaluate_scenario(
                    bundle,
                    X_validation,
                    validation,
                    asana_frame,
                    scenario_id="CONDITIONED_DEPLOYMENT",
                    conditioning_source="predicted",
                    deployment_eligible=True
                )
            )

    trainer.cache.clear()

    # --------------------------------------------------------
    # CONSOLIDATE VALIDATION RESULTS
    # --------------------------------------------------------

    comparison = pd.DataFrame([
        result["comparison"]
        for result in results
    ])

    predictions = pd.concat(
        [r["predictions"] for r in results],
        ignore_index=True
    )

    per_asana = pd.concat(
        [r["per_asana"] for r in results],
        ignore_index=True
    )

    matrices = pd.concat(
        [r["confusion_matrix"] for r in results],
        ignore_index=True
    )

    cv_lookup = {
        item["experiment_id"]:
            item["cv_macro_f1_mean"]
        for item in shortlist
    }

    comparison["cv_macro_f1_mean"] = (
        comparison["experiment_id"]
        .map(cv_lookup)
    )

    # --------------------------------------------------------
    # DEPLOYMENT CANDIDATE SELECTION
    # --------------------------------------------------------

    ranking = comparison.loc[
        comparison[
            "eligible_for_deployment_selection"
        ]
    ].copy()

    ranking = ranking.sort_values(
        [
            "validation_macro_f1",
            "validation_balanced_accuracy",
            "predictor_count",
            "cv_macro_f1_mean",
            "experiment_id"
        ],
        ascending=[
            False,
            False,
            True,
            False,
            True
        ]
    ).reset_index(drop=True)

    ranking.insert(
        0,
        "deployment_rank",
        np.arange(1, len(ranking) + 1)
    )

    winner = ranking.iloc[0].to_dict()

    winner_id = winner["experiment_id"]

    winner_artifact = candidate_registry[
        winner_id
    ]

    # --------------------------------------------------------
    # COMPARE ORACLE VS PREDICTED CONDITIONING
    # --------------------------------------------------------

    indexed = comparison.set_index(
        "scenario_id"
    )

    oracle = indexed.loc[
        "CONDITIONED_ORACLE"
    ]

    deployed = indexed.loc[
        "CONDITIONED_DEPLOYMENT"
    ]

    global_deployed = indexed.loc[
        "GLOBAL_DEPLOYMENT"
    ]

    conditioning_impact = pd.DataFrame([{
        "conditioned_experiment_id":
            deployed["experiment_id"],

        "oracle_macro_f1":
            oracle["validation_macro_f1"],

        "predicted_asana_macro_f1":
            deployed["validation_macro_f1"],

        "predicted_minus_oracle_macro_f1":
            deployed["validation_macro_f1"]
            - oracle["validation_macro_f1"],

        "oracle_false_acceptance_rate":
            oracle["validation_false_acceptance_rate"],

        "predicted_false_acceptance_rate":
            deployed["validation_false_acceptance_rate"],

        "conditioned_deployment_macro_f1":
            deployed["validation_macro_f1"],

        "global_deployment_macro_f1":
            global_deployed["validation_macro_f1"],

        "conditioned_minus_global_macro_f1":
            deployed["validation_macro_f1"]
            - global_deployed["validation_macro_f1"]
    }])

    # --------------------------------------------------------
    # ANALYZE ERROR PROPAGATION
    # --------------------------------------------------------

    propagation_rows = []

    for scenario_id in [
        "GLOBAL_DEPLOYMENT",
        "CONDITIONED_DEPLOYMENT"
    ]:

        frame = predictions.loc[
            predictions["scenario_id"]
            == scenario_id
        ]

        for correct_asana in [True, False]:

            subset = frame.loc[
                frame["asana_correct"]
                == correct_asana
            ]

            if subset.empty:

                continue

            metrics = binary_metrics(
                subset["actual_id"],
                subset["predicted_id"],
                subset["right_score"]
            )

            propagation_rows.append({
                "scenario_id": scenario_id,

                "asana_recognition_correct":
                    correct_asana,

                **metrics
            })

    propagation = pd.DataFrame(
        propagation_rows
    )

    # --------------------------------------------------------
    # COMPUTATIONAL ACCOUNTING
    # --------------------------------------------------------

    computational = {
        "classifier_fits_this_run":
            trainer.classifier_fits,

        "preprocessing_fits_this_run":
            trainer.preprocessing_fits,

        "preprocessing_cache_hits":
            trainer.preprocessing_cache_hits,

        "checkpoints_reused":
            trainer.checkpoints_reused,

        "asana_model_retrained": False,

        "asana_prediction_batches": 1,

        "maximum_parallel_workers": 2
    }

    # --------------------------------------------------------
    # FINAL INTEGRITY CHECKS
    # --------------------------------------------------------

    conditions = {
        "Two fitted candidate artifacts":
            len(candidate_registry) == 2,

        "Two completed or resumed classifier fits":
            trainer.classifier_fits
            + trainer.checkpoints_reused == 2,

        "Preprocessing fit budget respected":
            trainer.preprocessing_fits <= 2,

        "Four evaluation scenarios":
            len(comparison) == 4,

        "Two eligible deployment scenarios":
            len(ranking) == 2,

        "Complete validation prediction records":
            len(predictions) == 955 * 4,

        "Unique scenario-image predictions":
            not predictions.duplicated(
                ["scenario_id", "sha256"]
            ).any(),

        "Thirty-two per-asana metric rows":
            len(per_asana) == 32,

        "Twenty-four confusion matrix cells":
            len(matrices) == 24,

        "Only valid prediction labels":
            predictions["predicted_id"]
            .isin([-1, 0, 1]).all(),

        "No oracle model selected":
            winner["scenario_id"] in {
                "GLOBAL_DEPLOYMENT",
                "CONDITIONED_DEPLOYMENT"
            },

        "Deployment model checkpoint available":
            (
                PROJECT_ROOT
                / winner_artifact["checkpoint_path"]
            ).is_file()
    }

    for name, condition in conditions.items():

        check(name, condition)

    # Verify identical deployment gating.

    deployment_predictions = predictions.loc[
        predictions["scenario_id"].isin([
            "GLOBAL_DEPLOYMENT",
            "CONDITIONED_DEPLOYMENT"
        ])
    ]

    gating = deployment_predictions.pivot(
        index="sha256",
        columns="scenario_id",
        values="abstained"
    )

    check(
        "Identical deployment eligibility gates",
        gating.nunique(axis=1).eq(1).all()
    )

    for scenario_id, frame in predictions.groupby(
        "scenario_id"
    ):

        check(
            f"{scenario_id}: complete cohort",
            len(frame) == 955
        )

        check(
            f"{scenario_id}: zero-feature abstention",
            frame.loc[
                frame["available_features"] == 0,
                "abstained"
            ].all()
        )

        local_matrix = matrices.loc[
            matrices["scenario_id"] == scenario_id
        ]

        check(
            f"{scenario_id}: confusion matrix accounting",
            local_matrix["count"].sum() == 955
        )

        independent = binary_metrics(
            frame["actual_id"],
            frame["predicted_id"],
            frame["right_score"]
        )

        expected = indexed.loc[
            scenario_id
        ]

        for metric in [
            "accuracy",
            "macro_f1",
            "balanced_accuracy",
            "wrong_recall",
            "false_acceptance_rate",
            "prediction_coverage"
        ]:

            check(
                f"{scenario_id}: verified {metric}",
                np.isclose(
                    independent[metric],
                    expected[f"validation_{metric}"]
                )
            )

    check(
        "Protected artifacts remain unchanged",
        verify_hash_registry(protected)
        == len(protected)
    )

    check(
        "Fitted candidate checkpoints verified",
        verify_hash_registry(checkpoint_registry)
        == len(checkpoint_registry)
    )

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    reports = {
        "correctness_validation_comparison.csv":
            comparison,

        "correctness_deployment_ranking.csv":
            ranking,

        "correctness_validation_predictions.csv":
            predictions,

        "correctness_validation_per_asana.csv":
            per_asana,

        "correctness_validation_confusion_matrices.csv":
            matrices,

        "correctness_asana_validation_predictions.csv":
            asana_frame,

        "correctness_conditioning_validation_impact.csv":
            conditioning_impact,

        "correctness_error_propagation.csv":
            propagation,

        "correctness_validation_computational_cost.csv":
            pd.DataFrame([computational]),

        "correctness_validation_integrity_checks.csv":
            pd.DataFrame(CHECKS)
    }

    output_registry = {
        relative_path(policy_path):
            sha256_file(policy_path)
    }

    for filename, frame in reports.items():

        path = REPORT_DIR / filename

        save_csv(path, frame)

        output_registry[
            relative_path(path)
        ] = sha256_file(path)

        print("[SAVED]", filename)

    registry_path = REPORT_DIR / (
        "correctness_validation_candidate_registry.json"
    )

    write_json(
        registry_path,
        {
            "phase": "11.6",

            "candidates": candidate_registry,

            "selected_candidate_id":
                winner_id,

            "selected_scenario_id":
                winner["scenario_id"],

            "checkpoint_sha256":
                checkpoint_registry,

            "final_model_frozen": False
        }
    )

    output_registry[
        relative_path(registry_path)
    ] = sha256_file(registry_path)

    # --------------------------------------------------------
    # PHASE 11.7 HANDOVER
    # --------------------------------------------------------

    next_handover = {
        "source_phase": "11.6",

        "destination_phase": "11.7",

        "destination_task":
            "correctness_model_serialization_and_integration",

        "roadmap_version":
            "optimized_8_subphases",

        "task": "supervised_correctness",

        "training_records": 4416,

        "validation_records": 955,

        "test_records_reserved": 915,

        "target_encoding":
            {"Wrong": 0, "Right": 1},

        "supported_asanas":
            list(SUPPORTED_ASANAS),

        "reference_only_asanas":
            list(REFERENCE_ONLY_ASANAS),

        "conditioning_feature_names":
            CONDITIONING_FEATURE_NAMES,

        "selected_candidate_id":
            winner_id,

        "selected_scenario_id":
            winner["scenario_id"],

        "selected_conditioning_mode":
            winner["conditioning_mode"],

        "selected_candidate_configuration":
            winner_artifact["configuration"],

        "selected_candidate_metrics":
            winner,

        "selected_checkpoint_path":
            winner_artifact["checkpoint_path"],

        "selected_checkpoint_sha256":
            winner_artifact["checkpoint_sha256"],

        "selected_checkpoint_metadata_path":
            winner_artifact["checkpoint_metadata_path"],

        "selected_checkpoint_metadata_sha256":
            winner_artifact["checkpoint_metadata_sha256"],

        "reuse_fitted_candidate": True,

        "planned_additional_classifier_fits": 0,

        "asana_candidate_id": "SC001",

        "asana_model_path":
            relative_path(asana_model_path),

        "asana_model_sha256":
            asana_hash,

        "asana_validation_metrics":
            asana_metrics,

        "minimum_available_features": 1,

        "unsupported_asana_prediction_abstention":
            True,

        "probabilities_are_calibrated": False,

        "clinical_safety_validated": False,

        "evaluation_policy":
            handover["evaluation_policy"],

        "computational_policy":
            handover["computational_policy"],

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_registry,

        "validation_report_sha256":
            dict(output_registry),

        "checkpoint_sha256":
            checkpoint_registry,

        "cumulative_classifier_fits": 35,

        "validation_records_analyzed": 955,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "final_model_frozen": False,

        "holdout_validation_completed": True,

        "ready_for_phase_11_7": True
    }

    write_json(
        HANDOVER_PATH,
        next_handover
    )

    output_registry[
        relative_path(HANDOVER_PATH)
    ] = sha256_file(HANDOVER_PATH)

    # --------------------------------------------------------
    # COMPLETION SUMMARY
    # --------------------------------------------------------

    summary = {
        "phase": "11.6",

        "phase_name":
            "Correctness CV Comparison and Holdout Validation",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "roadmap_version":
            "optimized_8_subphases",

        "training_records": 4416,

        "training_similarity_groups": 3438,

        "validation_records": 955,

        "validation_wrong_records":
            int(np.sum(validation["y"] == 0)),

        "validation_right_records":
            int(np.sum(validation["y"] == 1)),

        "validation_zero_feature_records":
            int(np.sum(
                validation["available_features"] == 0
            )),

        "validation_similarity_groups":
            len(np.unique(validation["groups"])),

        "train_validation_group_overlap": 0,

        "train_validation_image_overlap": 0,

        "shortlisted_candidates": 2,

        "classifier_fits": 2,

        "cumulative_classifier_fits": 35,

        **computational,

        "evaluation_scenarios": 4,

        "eligible_deployment_scenarios": 2,

        "diagnostic_scenarios": 2,

        "validation_predictions":
            len(predictions),

        "fitted_candidate_checkpoints": 2,

        "selected_candidate_id":
            winner_id,

        "selected_classifier_family":
            winner["classifier_family"],

        "selected_pipeline_id":
            winner["pipeline_id"],

        "selected_conditioning_mode":
            winner["conditioning_mode"],

        "selected_scenario_id":
            winner["scenario_id"],

        "selected_predictor_count":
            winner["predictor_count"],

        "selected_validation_accuracy":
            winner["validation_accuracy"],

        "selected_validation_macro_f1":
            winner["validation_macro_f1"],

        "selected_validation_balanced_accuracy":
            winner["validation_balanced_accuracy"],

        "selected_validation_wrong_recall":
            winner["validation_wrong_recall"],

        "selected_validation_right_recall":
            winner["validation_right_recall"],

        "selected_validation_false_acceptance_rate":
            winner["validation_false_acceptance_rate"],

        "selected_validation_coverage":
            winner["validation_prediction_coverage"],

        "selected_validation_covered_roc_auc":
            winner["validation_covered_roc_auc"],

        "selected_joint_asana_correctness_accuracy":
            winner["joint_asana_correctness_accuracy"],

        "global_deployment_macro_f1":
            global_deployed["validation_macro_f1"],

        "conditioned_deployment_macro_f1":
            deployed["validation_macro_f1"],

        "conditioned_oracle_macro_f1":
            oracle["validation_macro_f1"],

        "conditioning_error_propagation_macro_f1_change":
            deployed["validation_macro_f1"]
            - oracle["validation_macro_f1"],

        **asana_metrics,

        "end_to_end_conditioning_validated": True,

        "selected_checkpoint_path":
            winner_artifact["checkpoint_path"],

        "selected_checkpoint_sha256":
            winner_artifact["checkpoint_sha256"],

        "additional_serialization_fits_planned": 0,

        "integrity_checks_total":
            len(CHECKS),

        "integrity_checks_passed":
            sum(
                item["status"] == "PASS"
                for item in CHECKS
            ),

        "protected_artifacts_verified":
            len(protected),

        "protected_artifacts_unchanged": True,

        "validation_records_analyzed": 955,

        "test_records_analyzed": 0,

        "test_used_for_model_selection": False,

        "final_model_frozen": False,

        "csv_reports_generated":
            len(reports),

        "json_reports_generated": 4,

        "source_code_sha256":
            source_registry,

        "output_report_sha256":
            output_registry,

        "checkpoint_sha256":
            checkpoint_registry,

        "wall_time_seconds_this_run":
            time.perf_counter() - start,

        "holdout_validation_completed": True,

        "ready_for_phase_11_7": True
    }

    # Completion marker written last.

    write_json(
        SUMMARY_PATH,
        summary
    )

    print("\nVALIDATION COMPARISON")

    print(
        comparison[[
            "scenario_id",
            "experiment_id",
            "validation_accuracy",
            "validation_macro_f1",
            "validation_balanced_accuracy",
            "validation_wrong_recall",
            "validation_false_acceptance_rate",
            "validation_prediction_coverage"
        ]].round(5).to_string(index=False)
    )

    print("\nDEPLOYMENT RANKING")

    print(
        ranking[[
            "deployment_rank",
            "experiment_id",
            "conditioning_mode",
            "validation_macro_f1",
            "validation_balanced_accuracy",
            "joint_asana_correctness_accuracy"
        ]].round(5).to_string(index=False)
    )

    print("\n" + "=" * 75)

    print(
        "PHASE 11.6 COMPLETED SUCCESSFULLY"
    )

    print("=" * 75)

    for key, value in summary.items():

        if not isinstance(value, dict):

            print(f"{key}: {value}")

    print("\nREADY FOR PHASE 11.7")


if __name__ == "__main__":

    main()
