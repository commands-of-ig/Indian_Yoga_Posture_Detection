
"""
Phase 12.1: Model Optimization Baseline Verification.

Operations:
1. Verify Phase 11 completion.
2. Verify historical artifact hashes.
3. Reload existing models.
4. Reproduce validation predictions.
5. Cache validation probabilities.
6. Analyze feature availability.
7. Generate Phase 12.2 handover.

No classifier fitting.
No preprocessing fitting.
No test dataset loading.
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import time
import json
import hashlib

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    log_loss
)

from threadpoolctl import threadpool_limits

from model_optimization_config import (
    PROJECT_ROOT,
    BASELINE_REPORT_DIR,
    VALIDATION_CACHE_DIR,
    CONFIG_PATH,
    PHASE11_COMPLETION_PATH,
    PHASE11_HANDOVER_PATH,
    WEBCAM_SUMMARY_PATH,
    ASANA_CLASSES,
    CORRECTNESS_CLASSES,
    SUPPORTED_ASANAS,
    REFERENCE_ONLY_ASANAS,
    DATASET_COUNTS,
    HISTORICAL_BASELINE,
    FEATURE_AVAILABILITY_BINS,
    RANDOM_STATE,
    MAXIMUM_THREADS,
    CALIBRATION_POLICY,
    THRESHOLD_POLICY,
    initialize_directories,
    generate_threshold_candidates,
    get_optimization_configuration
)

from integrated_yoga_inference_engine import (
    IntegratedYogaInferenceEngine
)

from model_ready_dataset import (
    ModelReadyDatasetLoader
)


CHECKS = []

START_TIME = time.perf_counter()


# ============================================================
# UTILITIES
# ============================================================

def check(name, condition):

    passed = bool(condition)

    CHECKS.append({
        "check_name": name,

        "status":
            "PASS" if passed else "FAIL"
    })

    print(
        "[PASS]" if passed else "[FAIL]",
        name,
        flush=True
    )

    if not passed:

        raise RuntimeError(name)


def read_json(path):

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def write_json(path, payload):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            payload,
            file,
            indent=4,
            allow_nan=False
        )

    temporary.replace(path)


def sha256_file(path):

    with path.open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256"
        ).hexdigest()


def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def merge_registry(target, source):

    for filename, expected in source.items():

        if (
            filename in target
            and target[filename] != expected
        ):

            raise RuntimeError(
                f"Conflicting artifact hashes: {filename}"
            )

        target[filename] = expected


def verify_registry(registry):

    for filename, expected in registry.items():

        path = PROJECT_ROOT / filename

        if not path.is_file():

            raise FileNotFoundError(path)

        if sha256_file(path) != expected:

            raise RuntimeError(
                f"Artifact hash mismatch: {filename}"
            )

    return len(registry)


def save_csv(path, frame):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False
    )

    temporary.replace(path)


def safe_ratio(numerator, denominator):

    return (
        float(numerator / denominator)
        if denominator
        else None
    )


def feature_bin(value):

    for lower, upper in FEATURE_AVAILABILITY_BINS:

        if lower <= value <= upper:

            return (
                str(lower)
                if lower == upper
                else f"{lower}-{upper}"
            )

    raise ValueError(
        f"Invalid feature count: {value}"
    )


# ============================================================
# PHASE 11 VERIFICATION
# ============================================================

def verify_previous_phase():

    completion = read_json(
        PHASE11_COMPLETION_PATH
    )

    handover = read_json(
        PHASE11_HANDOVER_PATH
    )

    webcam = read_json(
        WEBCAM_SUMMARY_PATH
    )

    conditions = {
        "Correct previous phase":
            completion["phase"] == "11.8",

        "Phase 11 completed":
            completion["phase11_completed"],

        "Eight completed subphases":
            completion["subphases_completed"] == 8,

        "Ready for Phase 12.1":
            completion["ready_for_phase_12_1"],

        "Correct handover destination":
            handover["destination_phase"] == "12.1",

        "All historical integrity checks passed":
            completion["integrity_checks_total"]
            == completion["integrity_checks_passed"],

        "Protected artifacts unchanged":
            completion["protected_artifacts_unchanged"],

        "SC001 preserved":
            completion["asana_candidate_id"] == "SC001",

        "CH001 preserved":
            completion["correctness_candidate_id"]
            == "CH001",

        "Global correctness model preserved":
            completion[
                "correctness_conditioning_mode"
            ] == "pooled",

        "Webcam smoke test passed":
            webcam["webcam_smoke_test_passed"],

        "No webcam accuracy claim":
            not webcam["webcam_accuracy_measured"],

        "Test records remain untouched":
            completion["test_records_analyzed"] == 0,

        "Final models not yet frozen":
            not completion["final_models_frozen"],

        "No test-based model selection":
            not completion[
                "test_used_for_model_selection"
            ],

        "Probability calibration pending":
            not completion[
                "probabilities_are_calibrated"
            ]
    }

    for name, condition in conditions.items():

        check(name, condition)

    protected = {}

    for registry in [
        handover["protected_artifact_sha256"],
        handover["source_code_sha256"],
        handover["completion_report_sha256"],
        completion["source_code_sha256"],
        completion["output_report_sha256"],
        webcam["output_report_sha256"]
    ]:

        merge_registry(
            protected,
            registry
        )

    for path in [
        PHASE11_COMPLETION_PATH,
        PHASE11_HANDOVER_PATH,
        WEBCAM_SUMMARY_PATH
    ]:

        merge_registry(
            protected,
            {
                relative_path(path):
                    sha256_file(path)
            }
        )

    check(
        "Historical artifact registry verified",
        verify_registry(protected)
        == len(protected)
    )

    print(
        "Protected artifacts:",
        len(protected)
    )

    return (
        completion,
        handover,
        webcam,
        protected
    )


# ============================================================
# VALIDATION DATASET VERIFICATION
# ============================================================

def verify_dataset(dataset, task):

    expected = DATASET_COUNTS[task][
        "validation"
    ]

    X = np.asarray(
        dataset["X"]
    )

    y = np.asarray(
        dataset["y"]
    ).reshape(-1)

    metadata = dataset["metadata"]

    groups = np.asarray(
        dataset["groups"]
    ).reshape(-1)

    check(
        f"{task}: correct validation size",
        len(X) == expected
    )

    check(
        f"{task}: frozen predictor dimensions",
        X.shape == (expected, 250)
    )

    check(
        f"{task}: aligned target records",
        len(y) == expected
    )

    check(
        f"{task}: aligned metadata",
        len(metadata) == expected
    )

    check(
        f"{task}: aligned similarity groups",
        len(groups) == expected
    )

    check(
        f"{task}: validation records only",
        metadata["split"]
        .eq("validation").all()
    )

    check(
        f"{task}: unique image identities",
        metadata["sha256"].is_unique
    )

    check(
        f"{task}: binary availability masks",
        np.isin(
            X[:, 125:],
            [0, 1]
        ).all()
    )

    check(
        f"{task}: no infinite predictors",
        not np.isinf(X).any()
    )

    check(
        f"{task}: feature-mask consistency",
        np.array_equal(
            np.isfinite(X[:, :125]),
            X[:, 125:].astype(bool)
        )
    )

    available = X[:, 125:].sum(
        axis=1
    ).astype(int)

    check(
        f"{task}: available feature counts reproduced",
        np.array_equal(
            available,
            np.asarray(
                dataset["available_features"]
            ).reshape(-1)
        )
    )


# ============================================================
# PROBABILITY VALIDATION
# ============================================================

def verify_probabilities(
    name,
    probabilities,
    predictions,
    class_count
):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    predictions = np.asarray(
        predictions
    ).reshape(-1)

    eligible = predictions != -1

    check(
        f"{name}: probability matrix dimensions",
        probabilities.shape
        == (len(predictions), class_count)
    )

    check(
        f"{name}: eligible probabilities finite",
        np.isfinite(
            probabilities[eligible]
        ).all()
    )

    check(
        f"{name}: eligible probabilities bounded",
        (
            probabilities[eligible] >= 0
        ).all()

        and

        (
            probabilities[eligible] <= 1
        ).all()
    )

    check(
        f"{name}: probability normalization",
        np.allclose(
            probabilities[eligible].sum(axis=1),
            1.0,
            atol=1e-6
        )
    )

    check(
        f"{name}: abstention probabilities unavailable",
        np.isnan(
            probabilities[~eligible]
        ).all()
    )

    check(
        f"{name}: argmax predictions reproduced",
        np.array_equal(
            probabilities[eligible].argmax(axis=1),
            predictions[eligible]
        )
    )


# ============================================================
# BUILD VALIDATION CACHE
# ============================================================

def build_identity_frame(dataset):

    metadata = dataset["metadata"]

    return pd.DataFrame({
        "row_index":
            metadata["row_index"].to_numpy(),

        "sha256":
            metadata["sha256"].astype(str).to_numpy(),

        "similarity_group_id":
            metadata[
                "similarity_group_id"
            ].astype(str).to_numpy(),

        "split":
            metadata["split"].to_numpy(),

        "actual_asana":
            metadata["asana_name"].to_numpy(),

        "available_features":
            np.asarray(
                dataset["available_features"]
            ).reshape(-1).astype(int)
    })


def build_asana_cache(dataset, result):

    frame = build_identity_frame(
        dataset
    )

    frame["actual_asana_id"] = (
        np.asarray(dataset["y"])
        .reshape(-1)
        .astype(int)
    )

    frame["predicted_asana_id"] = (
        result["predicted_ids"]
    )

    frame["predicted_asana"] = (
        result["predicted_asanas"]
    )

    frame["asana_confidence"] = (
        result["confidence"]
    )

    frame["asana_abstained"] = (
        result["abstained"]
    )

    frame["asana_correct"] = (
        frame["actual_asana_id"]
        == frame["predicted_asana_id"]
    )

    probabilities = result["probabilities"]

    for index in range(len(ASANA_CLASSES)):

        frame[f"asana_probability_{index}"] = (
            probabilities[:, index]
        )

    frame["feature_bin"] = (
        frame["available_features"]
        .map(feature_bin)
    )

    return frame


def build_integrated_cache(dataset, result):

    frame = build_identity_frame(
        dataset
    )

    asana = result["asana"]

    correctness = result["correctness"]

    actual_asana_ids = {
        name: index

        for index, name in enumerate(
            ASANA_CLASSES
        )
    }

    frame["actual_asana_id"] = (
        frame["actual_asana"]
        .map(actual_asana_ids)
        .astype(int)
    )

    frame["predicted_asana_id"] = (
        asana["predicted_ids"]
    )

    frame["predicted_asana"] = (
        asana["predicted_asanas"]
    )

    frame["asana_confidence"] = (
        asana["confidence"]
    )

    frame["asana_abstained"] = (
        asana["abstained"]
    )

    frame["actual_correctness_id"] = (
        np.asarray(dataset["y"])
        .reshape(-1)
        .astype(int)
    )

    frame["predicted_correctness_id"] = (
        correctness["predicted_ids"]
    )

    frame["predicted_correctness"] = (
        correctness["predicted_correctness"]
    )

    frame["correctness_confidence"] = (
        correctness["confidence"]
    )

    frame["correctness_abstained"] = (
        correctness["abstained"]
    )

    frame["status"] = (
        correctness["statuses"]
    )

    frame["wrong_probability"] = (
        correctness["probabilities"][:, 0]
    )

    frame["right_probability"] = (
        correctness["probabilities"][:, 1]
    )

    for index in range(len(ASANA_CLASSES)):

        frame[f"asana_probability_{index}"] = (
            asana["probabilities"][:, index]
        )

    frame["asana_correct"] = (
        frame["actual_asana_id"]
        == frame["predicted_asana_id"]
    )

    frame["correctness_correct"] = (
        frame["actual_correctness_id"]
        == frame["predicted_correctness_id"]
    )

    frame["joint_correct"] = (
        frame["asana_correct"]
        & frame["correctness_correct"]
    )

    frame["feature_bin"] = (
        frame["available_features"]
        .map(feature_bin)
    )

    return frame


# ============================================================
# CLASSIFICATION METRICS
# ============================================================

def classification_metrics(
    actual,
    predicted,
    classes
):

    actual = np.asarray(
        actual,
        dtype=int
    )

    predicted = np.asarray(
        predicted,
        dtype=int
    )

    covered = predicted != -1

    result = {
        "records":
            len(actual),

        "covered_records":
            int(covered.sum()),

        "abstained_records":
            int((~covered).sum()),

        "prediction_coverage":
            float(covered.mean()),

        "accuracy":
            float(
                accuracy_score(
                    actual,
                    predicted
                )
            ),

        "macro_f1":
            float(
                f1_score(
                    actual,
                    predicted,
                    labels=classes,
                    average="macro",
                    zero_division=0
                )
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    actual,
                    predicted
                )
            ),

        "covered_accuracy":
            float(
                accuracy_score(
                    actual[covered],
                    predicted[covered]
                )
            )
            if covered.any()
            else None
    }

    return result


def correctness_metrics(frame):

    actual = frame[
        "actual_correctness_id"
    ].to_numpy()

    predicted = frame[
        "predicted_correctness_id"
    ].to_numpy()

    metrics = classification_metrics(
        actual,
        predicted,
        [0, 1]
    )

    wrong = actual == 0

    right = actual == 1

    covered_wrong = (
        wrong & (predicted != -1)
    )

    metrics.update({
        "wrong_records":
            int(wrong.sum()),

        "right_records":
            int(right.sum()),

        "false_acceptance_rate":
            safe_ratio(
                np.sum(
                    wrong & (predicted == 1)
                ),
                wrong.sum()
            ),

        "covered_false_acceptance_rate":
            safe_ratio(
                np.sum(
                    wrong & (predicted == 1)
                ),
                covered_wrong.sum()
            ),

        "wrong_recall":
            safe_ratio(
                np.sum(
                    wrong & (predicted == 0)
                ),
                wrong.sum()
            ),

        "right_recall":
            safe_ratio(
                np.sum(
                    right & (predicted == 1)
                ),
                right.sum()
            ),

        "wrong_abstention_rate":
            safe_ratio(
                np.sum(
                    wrong & (predicted == -1)
                ),
                wrong.sum()
            ),

        "right_abstention_rate":
            safe_ratio(
                np.sum(
                    right & (predicted == -1)
                ),
                right.sum()
            ),

        "joint_accuracy":
            float(
                frame["joint_correct"].mean()
            )
    })

    return metrics


# ============================================================
# PROBABILITY RELIABILITY METRICS
# ============================================================

def probability_metrics(
    actual,
    probabilities
):

    actual = np.asarray(
        actual,
        dtype=int
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    eligible = np.isfinite(
        probabilities
    ).all(axis=1)

    actual = actual[eligible]

    probabilities = probabilities[
        eligible
    ]

    if len(actual) == 0:

        raise RuntimeError(
            "No available probabilities."
        )

    classes = probabilities.shape[1]

    confidence = probabilities.max(
        axis=1
    )

    predicted = probabilities.argmax(
        axis=1
    )

    correct = (
        predicted == actual
    ).astype(float)

    targets = np.eye(classes)[actual]

    # Multiclass Brier score:
    # mean sum of squared class errors.

    brier = np.mean(
        np.sum(
            (probabilities - targets) ** 2,
            axis=1
        )
    )

    edges = np.linspace(
        0,
        1,
        11
    )

    ece = 0.0

    mce = 0.0

    reliability_rows = []

    for index in range(10):

        lower = edges[index]

        upper = edges[index + 1]

        selected = (
            (confidence >= lower)
            & (confidence < upper)
        )

        if index == 9:

            selected = (
                (confidence >= lower)
                & (confidence <= upper)
            )

        count = int(selected.sum())

        if count == 0:

            continue

        mean_confidence = float(
            confidence[selected].mean()
        )

        empirical_accuracy = float(
            correct[selected].mean()
        )

        gap = abs(
            mean_confidence
            - empirical_accuracy
        )

        ece += (
            count / len(actual)
        ) * gap

        mce = max(
            mce,
            gap
        )

        reliability_rows.append({
            "bin_lower":
                float(lower),

            "bin_upper":
                float(upper),

            "records":
                count,

            "mean_confidence":
                mean_confidence,

            "empirical_accuracy":
                empirical_accuracy,

            "absolute_calibration_gap":
                gap
        })

    metrics = {
        "covered_records":
            len(actual),

        "negative_log_likelihood":
            float(
                log_loss(
                    actual,
                    probabilities,
                    labels=list(
                        range(classes)
                    )
                )
            ),

        "brier_score":
            float(brier),

        "expected_calibration_error":
            float(ece),

        "maximum_calibration_error":
            float(mce),

        "mean_confidence":
            float(confidence.mean()),

        "covered_accuracy":
            float(correct.mean())
    }

    return (
        metrics,
        reliability_rows
    )


# ============================================================
# FEATURE AVAILABILITY ANALYSIS
# ============================================================

def analyze_feature_bins(
    asana_frame,
    integrated_frame
):

    rows = []

    for task, frame in [
        ("asana", asana_frame),
        (
            "supervised_correctness",
            integrated_frame
        )
    ]:

        for lower, upper in (
            FEATURE_AVAILABILITY_BINS
        ):

            selected = frame.loc[
                frame["available_features"]
                .between(lower, upper)
            ]

            if selected.empty:

                continue

            if task == "asana":

                metrics = classification_metrics(
                    selected[
                        "actual_asana_id"
                    ],

                    selected[
                        "predicted_asana_id"
                    ],

                    list(range(10))
                )

            else:

                metrics = correctness_metrics(
                    selected
                )

            rows.append({
                "task":
                    task,

                "feature_bin":
                    feature_bin(lower),

                "minimum_features":
                    lower,

                "maximum_features":
                    upper,

                "mean_available_features":
                    float(
                        selected[
                            "available_features"
                        ].mean()
                    ),

                **metrics
            })

    return pd.DataFrame(rows)


def analyze_per_asana(
    asana_frame,
    integrated_frame
):

    rows = []

    for name in ASANA_CLASSES:

        selected = asana_frame.loc[
            asana_frame["actual_asana"]
            .eq(name)
        ]

        if not selected.empty:

            rows.append({
                "task":
                    "asana",

                "asana_name":
                    name,

                "records":
                    len(selected),

                "accuracy":
                    float(
                        selected[
                            "asana_correct"
                        ].mean()
                    ),

                "prediction_coverage":
                    float(
                        (~selected[
                            "asana_abstained"
                        ]).mean()
                    ),

                "mean_available_features":
                    float(
                        selected[
                            "available_features"
                        ].mean()
                    )
            })

        selected = integrated_frame.loc[
            integrated_frame["actual_asana"]
            .eq(name)
        ]

        if not selected.empty:

            rows.append({
                "task":
                    "supervised_correctness",

                "asana_name":
                    name,

                "mean_available_features":
                    float(
                        selected[
                            "available_features"
                        ].mean()
                    ),

                **correctness_metrics(
                    selected
                )
            })

    return pd.DataFrame(rows)


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 75)

    print("PHASE 12.1: MODEL OPTIMIZATION BASELINE")

    print("=" * 75)

    initialize_directories()

    summary_path = (
        BASELINE_REPORT_DIR
        / "optimization_baseline_summary.json"
    )

    handover_path = (
        BASELINE_REPORT_DIR
        / "optimization_baseline_handover.json"
    )

    # Reuse verified completed results on rerun.

    if summary_path.exists():

        previous = read_json(
            summary_path
        )

        if previous.get(
            "ready_for_phase_12_2"
        ):

            previous_handover = read_json(
                handover_path
            )

            verify_registry(
                previous_handover[
                    "protected_artifact_sha256"
                ]
            )

            verify_registry(
                previous["output_artifact_sha256"]
            )

            verify_registry(
                previous["source_code_sha256"]
            )

            print(
                "[PASS] Existing Phase 12.1 "
                "artifacts verified."
            )

            print(
                "No additional inference required."
            )

            print("READY FOR PHASE 12.2")

            return

    # --------------------------------------------------------
    # VERIFY PREVIOUS PHASE
    # --------------------------------------------------------

    (
        completion,
        handover,
        webcam,
        protected
    ) = verify_previous_phase()

    configuration = (
        get_optimization_configuration()
    )

    candidates = (
        generate_threshold_candidates()
    )

    check(
        "Expected threshold grid size",
        len(candidates) == 720
    )

    check(
        "Unique threshold candidate identities",
        len({
            item["candidate_id"]
            for item in candidates
        }) == 720
    )

    write_json(
        CONFIG_PATH,
        configuration
    )

    # --------------------------------------------------------
    # LOAD EXISTING MODELS
    # --------------------------------------------------------

    engine = (
        IntegratedYogaInferenceEngine.load()
    )

    information = (
        engine.get_model_information()
    )

    check(
        "Asana candidate SC001 loaded",
        information["asana_model"][
            "experiment_id"
        ] == "SC001"
    )

    check(
        "Correctness candidate CH001 loaded",
        information["correctness_model"][
            "experiment_id"
        ] == "CH001"
    )

    check(
        "Pooled correctness model preserved",
        information["correctness_model"][
            "conditioning_mode"
        ] == "pooled"
    )

    check(
        "Frozen predictor schema preserved",
        information["raw_predictors"] == 250
    )

    check(
        "Asana target ordering preserved",
        information["asana_model"][
            "class_names"
        ] == ASANA_CLASSES
    )

    check(
        "Correctness target ordering preserved",
        information["correctness_model"][
            "class_names"
        ] == CORRECTNESS_CLASSES
    )

    check(
        "Reference-only policy preserved",
        set(
            information["correctness_model"][
                "reference_only_asanas"
            ]
        ) == set(REFERENCE_ONLY_ASANAS)
    )

    # --------------------------------------------------------
    # LOAD VALIDATION DATA ONLY
    # --------------------------------------------------------

    loader = ModelReadyDatasetLoader(
        verify_integrity=True,
        require_registry=True
    )

    asana_dataset = loader.load(
        task="asana",
        split="validation"
    )

    correctness_dataset = loader.load(
        task="supervised_correctness",
        split="validation"
    )

    verify_dataset(
        asana_dataset,
        "asana"
    )

    verify_dataset(
        correctness_dataset,
        "supervised_correctness"
    )

    # --------------------------------------------------------
    # REPRODUCE VALIDATION PREDICTIONS
    # --------------------------------------------------------

    inference_start = time.perf_counter()

    with threadpool_limits(
        limits=MAXIMUM_THREADS
    ):

        asana_result = (
            engine.asana_engine.predict_batch(
                asana_dataset["X"],
                include_probabilities=True
            )
        )

        integrated_result = (
            engine.predict_batch(
                correctness_dataset["X"],
                include_probabilities=True
            )
        )

    inference_seconds = (
        time.perf_counter()
        - inference_start
    )

    verify_probabilities(
        "Asana validation",
        asana_result["probabilities"],
        asana_result["predicted_ids"],
        10
    )

    verify_probabilities(
        "Integrated asana validation",
        integrated_result["asana"][
            "probabilities"
        ],
        integrated_result["asana"][
            "predicted_ids"
        ],
        10
    )

    verify_probabilities(
        "Correctness validation",
        integrated_result["correctness"][
            "probabilities"
        ],
        integrated_result["correctness"][
            "predicted_ids"
        ],
        2
    )

    asana_frame = build_asana_cache(
        asana_dataset,
        asana_result
    )

    integrated_frame = build_integrated_cache(
        correctness_dataset,
        integrated_result
    )

    # --------------------------------------------------------
    # VERIFY SHARED VALIDATION RECORDS
    # --------------------------------------------------------

    probability_columns = [
        f"asana_probability_{index}"
        for index in range(10)
    ]

    shared = integrated_frame.merge(
        asana_frame[
            [
                "sha256",
                "similarity_group_id",
                "actual_asana_id",
                "predicted_asana_id"
            ]
            + probability_columns
        ],

        on="sha256",

        suffixes=(
            "_integrated",
            "_asana"
        ),

        validate="one_to_one"
    )

    check(
        "All correctness validation records "
        "aligned with asana validation",
        len(shared) == 955
    )

    check(
        "Shared similarity group identities preserved",
        shared[
            "similarity_group_id_integrated"
        ].eq(
            shared[
                "similarity_group_id_asana"
            ]
        ).all()
    )

    check(
        "Shared actual asana labels reproduced",
        shared[
            "actual_asana_id_integrated"
        ].eq(
            shared[
                "actual_asana_id_asana"
            ]
        ).all()
    )

    check(
        "Shared asana predictions reproduced",
        shared[
            "predicted_asana_id_integrated"
        ].eq(
            shared[
                "predicted_asana_id_asana"
            ]
        ).all()
    )

    check(
        "Shared asana probabilities reproduced",
        np.allclose(
            shared[
                [
                    f"{name}_integrated"
                    for name in probability_columns
                ]
            ].to_numpy(),

            shared[
                [
                    f"{name}_asana"
                    for name in probability_columns
                ]
            ].to_numpy(),

            atol=1e-10,
            equal_nan=True
        )
    )

    # --------------------------------------------------------
    # VERIFY HISTORICAL METRICS
    # --------------------------------------------------------

    asana_metrics = classification_metrics(
        asana_frame["actual_asana_id"],
        asana_frame["predicted_asana_id"],
        list(range(10))
    )

    integrated_asana_metrics = (
        classification_metrics(
            integrated_frame["actual_asana_id"],
            integrated_frame["predicted_asana_id"],
            list(range(10))
        )
    )

    binary_metrics = correctness_metrics(
        integrated_frame
    )

    reproduced = {
        "asana_validation_accuracy":
            asana_metrics["accuracy"],

        "asana_validation_macro_f1":
            asana_metrics["macro_f1"],

        "asana_validation_balanced_accuracy":
            asana_metrics["balanced_accuracy"],

        "correctness_validation_accuracy":
            binary_metrics["accuracy"],

        "correctness_validation_macro_f1":
            binary_metrics["macro_f1"],

        "correctness_validation_balanced_accuracy":
            binary_metrics["balanced_accuracy"],

        "correctness_validation_false_acceptance_rate":
            binary_metrics["false_acceptance_rate"],

        "joint_validation_accuracy":
            binary_metrics["joint_accuracy"]
    }

    reproduction_rows = []

    for name, historical in (
        HISTORICAL_BASELINE.items()
    ):

        current = reproduced[name]

        passed = np.isclose(
            historical,
            current,
            atol=1e-10,
            rtol=0
        )

        check(
            f"Historical metric reproduced: {name}",
            passed
        )

        reproduction_rows.append({
            "metric":
                name,

            "historical_value":
                historical,

            "reproduced_value":
                current,

            "absolute_difference":
                abs(
                    historical - current
                ),

            "status":
                "PASS" if passed else "FAIL"
        })

    # --------------------------------------------------------
    # VERIFY RECORD-LEVEL HISTORICAL PREDICTIONS
    # --------------------------------------------------------

    historical_path = (
        PROJECT_ROOT
        / "results/reports/correctness/serialization"
        / "correctness_serialization_predictions.csv"
    )

    historical = pd.read_csv(
        historical_path
    )

    comparison = integrated_frame.merge(
        historical[
            [
                "sha256",
                "predicted_asana_id",
                "reloaded_correctness_id",
                "right_probability"
            ]
        ],

        on="sha256",

        suffixes=(
            "_current",
            "_historical"
        ),

        validate="one_to_one"
    )

    check(
        "Historical correctness records aligned",
        len(comparison) == 955
    )

    check(
        "Historical asana predictions reproduced",
        comparison[
            "predicted_asana_id_current"
        ].eq(
            comparison[
                "predicted_asana_id_historical"
            ]
        ).all()
    )

    check(
        "Historical correctness predictions reproduced",
        comparison[
            "predicted_correctness_id"
        ].eq(
            comparison[
                "reloaded_correctness_id"
            ]
        ).all()
    )

    check(
        "Historical correctness scores reproduced",
        np.allclose(
            comparison[
                "right_probability_current"
            ],

            comparison[
                "right_probability_historical"
            ],

            atol=1e-10,
            equal_nan=True
        )
    )

    # --------------------------------------------------------
    # BASELINE PROBABILITY RELIABILITY
    # --------------------------------------------------------

    calibration_rows = []

    reliability_rows = []

    probability_tasks = [
        (
            "asana",
            asana_frame["actual_asana_id"],
            asana_frame[
                probability_columns
            ].to_numpy()
        ),

        (
            "integrated_asana",
            integrated_frame[
                "actual_asana_id"
            ],
            integrated_frame[
                probability_columns
            ].to_numpy()
        ),

        (
            "supervised_correctness",
            integrated_frame[
                "actual_correctness_id"
            ],
            integrated_frame[
                [
                    "wrong_probability",
                    "right_probability"
                ]
            ].to_numpy()
        )
    ]

    for task, actual, probabilities in (
        probability_tasks
    ):

        metrics, bins = probability_metrics(
            actual,
            probabilities
        )

        calibration_rows.append({
            "task":
                task,

            "calibration_method":
                "uncalibrated",

            **metrics
        })

        for item in bins:

            reliability_rows.append({
                "task": task,
                **item
            })

    calibration_frame = pd.DataFrame(
        calibration_rows
    )

    reliability_frame = pd.DataFrame(
        reliability_rows
    )

    # --------------------------------------------------------
    # FEATURE AVAILABILITY ANALYSIS
    # --------------------------------------------------------

    feature_analysis = analyze_feature_bins(
        asana_frame,
        integrated_frame
    )

    per_asana = analyze_per_asana(
        asana_frame,
        integrated_frame
    )

    webcam_frames = pd.read_csv(
        PROJECT_ROOT
        / "results/reports/correctness/webcam"
        / "webcam_frame_metrics.csv"
    )

    detected_webcam = webcam_frames.loc[
        webcam_frames["pose_detected"]
        .eq(True)
    ]

    check(
        "Webcam feature mean reproduced",
        np.isclose(
            detected_webcam[
                "available_features"
            ].mean(),

            webcam["mean_available_features"]
        )
    )

    availability_rows = []

    availability_distributions = []

    for name, frame in [
        (
            "asana_validation",
            asana_frame
        ),

        (
            "correctness_validation",
            integrated_frame
        ),

        (
            "webcam_pose_detected",
            detected_webcam
        )
    ]:

        counts = frame[
            "available_features"
        ].to_numpy()

        availability_rows.append({
            "source":
                name,

            "records":
                len(counts),

            "mean_available_features":
                float(counts.mean()),

            "median_available_features":
                float(np.median(counts)),

            "mean_availability_percentage":
                float(
                    counts.mean()
                    / 125
                    * 100
                ),

            "zero_feature_records":
                int(
                    np.sum(counts == 0)
                ),

            "records_below_20_features":
                int(
                    np.sum(counts < 20)
                ),

            "records_below_30_features":
                int(
                    np.sum(counts < 30)
                )
        })

        for lower, upper in (
            FEATURE_AVAILABILITY_BINS
        ):

            count = int(
                np.sum(
                    (counts >= lower)
                    & (counts <= upper)
                )
            )

            availability_distributions.append({
                "source":
                    name,

                "feature_bin":
                    feature_bin(lower),

                "records":
                    count,

                "percentage":
                    count / len(counts) * 100
            })

    availability_frame = pd.DataFrame(
        availability_rows
    )

    distribution_frame = pd.DataFrame(
        availability_distributions
    )

    # --------------------------------------------------------
    # VERIFY PROTECTED ARTIFACTS AGAIN
    # --------------------------------------------------------

    check(
        "Historical artifacts remain unchanged",
        verify_registry(protected)
        == len(protected)
    )

    # --------------------------------------------------------
    # SAVE VALIDATION PROBABILITY CACHES
    # --------------------------------------------------------

    output_registry = {}

    asana_cache_path = (
        VALIDATION_CACHE_DIR
        / "asana_validation_probability_cache.csv"
    )

    correctness_cache_path = (
        VALIDATION_CACHE_DIR
        / "integrated_validation_probability_cache.csv"
    )

    save_csv(
        asana_cache_path,
        asana_frame
    )

    save_csv(
        correctness_cache_path,
        integrated_frame
    )

    for path in [
        asana_cache_path,
        correctness_cache_path,
        CONFIG_PATH
    ]:

        output_registry[
            relative_path(path)
        ] = sha256_file(path)

    # --------------------------------------------------------
    # SAVE BASELINE REPORTS
    # --------------------------------------------------------

    reports = {
        "baseline_metric_reproduction.csv":
            pd.DataFrame(
                reproduction_rows
            ),

        "baseline_classification_metrics.csv":
            pd.DataFrame([
                {
                    "task": "asana",
                    **asana_metrics
                },

                {
                    "task": "integrated_asana",
                    **integrated_asana_metrics
                },

                {
                    "task": "supervised_correctness",
                    **binary_metrics
                }
            ]),

        "baseline_probability_metrics.csv":
            calibration_frame,

        "baseline_reliability_bins.csv":
            reliability_frame,

        "baseline_feature_availability_metrics.csv":
            feature_analysis,

        "baseline_per_asana_metrics.csv":
            per_asana,

        "validation_webcam_feature_comparison.csv":
            availability_frame,

        "validation_webcam_feature_distribution.csv":
            distribution_frame,

        "optimization_threshold_candidates.csv":
            pd.DataFrame(candidates),

        "optimization_baseline_integrity_checks.csv":
            pd.DataFrame(CHECKS)
    }

    for filename, frame in reports.items():

        path = (
            BASELINE_REPORT_DIR
            / filename
        )

        save_csv(
            path,
            frame
        )

        output_registry[
            relative_path(path)
        ] = sha256_file(path)

    source_registry = {
        filename:
            sha256_file(
                PROJECT_ROOT / filename
            )

        for filename in [
            "src/model_optimization_config.py",
            "src/verify_optimization_baseline.py"
        ]
    }

    # --------------------------------------------------------
    # PHASE 12.2 HANDOVER
    # --------------------------------------------------------

    next_handover = {
        "source_phase":
            "12.1",

        "destination_phase":
            "12.2",

        "destination_task":
            "probability_calibration",

        "asana_candidate_id":
            "SC001",

        "correctness_candidate_id":
            "CH001",

        "asana_model_path":
            handover["asana_model_path"],

        "asana_model_sha256":
            handover["asana_model_sha256"],

        "correctness_model_path":
            handover["correctness_model_path"],

        "correctness_model_sha256":
            handover["correctness_model_sha256"],

        "integration_manifest_path":
            handover["integration_manifest_path"],

        "integration_manifest_sha256":
            handover["integration_manifest_sha256"],

        "configuration_path":
            relative_path(CONFIG_PATH),

        "configuration_sha256":
            sha256_file(CONFIG_PATH),

        "asana_validation_cache_path":
            relative_path(asana_cache_path),

        "asana_validation_cache_sha256":
            sha256_file(asana_cache_path),

        "integrated_validation_cache_path":
            relative_path(correctness_cache_path),

        "integrated_validation_cache_sha256":
            sha256_file(correctness_cache_path),

        "asana_validation_records":
            len(asana_frame),

        "correctness_validation_records":
            len(integrated_frame),

        "shared_validation_records":
            len(shared),

        "asana_test_records_reserved":
            939,

        "correctness_test_records_reserved":
            915,

        "asana_classes":
            ASANA_CLASSES,

        "correctness_classes":
            CORRECTNESS_CLASSES,

        "supported_asanas":
            SUPPORTED_ASANAS,

        "reference_only_asanas":
            REFERENCE_ONLY_ASANAS,

        "baseline_metrics":
            reproduced,

        "baseline_probability_metrics":
            calibration_rows,

        "calibration_policy":
            CALIBRATION_POLICY,

        "threshold_policy":
            THRESHOLD_POLICY,

        "threshold_candidates":
            len(candidates),

        "random_state":
            RANDOM_STATE,

        "maximum_threads":
            MAXIMUM_THREADS,

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_registry,

        "baseline_artifact_sha256":
            dict(output_registry),

        "additional_classifier_fits":
            0,

        "additional_preprocessing_fits":
            0,

        "calibration_fits":
            0,

        "test_records_analyzed":
            0,

        "test_used_for_model_selection":
            False,

        "final_models_frozen":
            False,

        "probabilities_are_calibrated":
            False,

        "baseline_verification_completed":
            True,

        "validation_probability_cache_ready":
            True,

        "ready_for_phase_12_2":
            True
    }

    write_json(
        handover_path,
        next_handover
    )

    output_registry[
        relative_path(handover_path)
    ] = sha256_file(handover_path)

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    summary = {
        "phase":
            "12.1",

        "phase_name":
            "Model Optimization Baseline Verification",

        "created_at_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "asana_candidate_id":
            "SC001",

        "correctness_candidate_id":
            "CH001",

        "correctness_conditioning_mode":
            "pooled",

        "asana_validation_records":
            len(asana_frame),

        "correctness_validation_records":
            len(integrated_frame),

        "shared_validation_records":
            len(shared),

        "unique_validation_images":
            len(asana_frame),

        "asana_test_records_reserved":
            939,

        "correctness_test_records_reserved":
            915,

        "raw_predictors":
            250,

        "geometric_features":
            125,

        "integrated_models_reloaded":
            2,

        "asana_classifier_batches":
            2,

        "correctness_classifier_batches":
            1,

        "additional_classifier_fits":
            0,

        "additional_preprocessing_fits":
            0,

        "calibration_fits":
            0,

        "threshold_candidates":
            len(candidates),

        "threshold_candidates_evaluated":
            0,

        "historical_metrics_reproduced":
            len(reproduced),

        "historical_correctness_predictions_reproduced":
            len(comparison),

        "baseline_metrics":
            reproduced,

        "asana_metrics":
            asana_metrics,

        "integrated_asana_metrics":
            integrated_asana_metrics,

        "correctness_metrics":
            binary_metrics,

        "baseline_probability_metrics":
            calibration_rows,

        "asana_validation_mean_available_features":
            float(
                asana_frame[
                    "available_features"
                ].mean()
            ),

        "correctness_validation_mean_available_features":
            float(
                integrated_frame[
                    "available_features"
                ].mean()
            ),

        "webcam_mean_available_features":
            float(
                webcam["mean_available_features"]
            ),

        "webcam_feature_availability_percentage":
            float(
                webcam["mean_available_features"]
                / 125
                * 100
            ),

        "validation_inference_seconds":
            inference_seconds,

        "maximum_threads":
            MAXIMUM_THREADS,

        "integrity_checks_total":
            len(CHECKS),

        "integrity_checks_passed":
            sum(
                item["status"] == "PASS"
                for item in CHECKS
            ),

        "protected_artifacts_verified":
            len(protected),

        "protected_artifacts_unchanged":
            True,

        "test_records_analyzed":
            0,

        "test_used_for_model_selection":
            False,

        "probabilities_are_calibrated":
            False,

        "final_models_frozen":
            False,

        "clinical_safety_validated":
            False,

        "csv_reports_generated":
            len(reports),

        "validation_cache_files_generated":
            2,

        "json_files_generated":
            3,

        "source_code_sha256":
            source_registry,

        "output_artifact_sha256":
            output_registry,

        "wall_time_seconds":
            time.perf_counter()
            - START_TIME,

        "optimization_configuration_completed":
            True,

        "baseline_verification_completed":
            True,

        "validation_probability_cache_ready":
            True,

        "ready_for_phase_12_2":
            True
    }

    write_json(
        summary_path,
        summary
    )

    print("\n" + "=" * 75)

    print("PHASE 12.1 BASELINE SUMMARY")

    print("=" * 75)

    for key, value in summary.items():

        if not isinstance(
            value,
            (dict, list)
        ):

            print(f"{key}: {value}")

    print("\nBASELINE CLASSIFICATION METRICS")

    print(
        pd.DataFrame([
            {
                "task": "asana",
                **asana_metrics
            },

            {
                "task": "correctness",
                **binary_metrics
            }
        ]).to_string(index=False)
    )

    print("\nBASELINE PROBABILITY METRICS")

    print(
        calibration_frame.to_string(
            index=False
        )
    )

    print("\nFEATURE AVAILABILITY COMPARISON")

    print(
        availability_frame.to_string(
            index=False
        )
    )

    print("\nPHASE 12.1 COMPLETED SUCCESSFULLY")

    print("READY FOR PHASE 12.2")

    print("=" * 75)


if __name__ == "__main__":

    main()
