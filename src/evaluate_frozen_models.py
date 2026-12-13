
"""
Phase 12.5: Held-out Test Evaluation.

Rules:
    No classifier retraining.
    No preprocessing refitting.
    No calibration refitting.
    No threshold optimization.
    Maximum two CPU threads.
    Preserve frozen model artifacts.
"""

import os

for variable in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[variable] = "2"

import json
import time
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    log_loss
)

from final_yoga_inference_engine import (
    FinalYogaInferenceEngine
)

from model_ready_dataset import (
    ModelReadyDatasetLoader
)


ROOT = Path(__file__).resolve().parents[1]

PREVIOUS = (
    ROOT / "results/reports/optimization/freezing"
)

REPORT = (
    ROOT / "results/reports/optimization/test"
)

MANIFEST = (
    ROOT / "models/final/final_yoga_model_manifest.json"
)

SUMMARY = REPORT / "heldout_test_summary.json"

HANDOVER = (
    REPORT / "error_analysis_handover.json"
)

CACHE = REPORT / "frozen_test_predictions.npz"

CACHE_METADATA = (
    REPORT / "frozen_test_predictions_metadata.json"
)

CHECKS = []

START = time.perf_counter()


# ============================================================
# UTILITIES
# ============================================================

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

    if not passed:
        raise RuntimeError(name)


def read_json(path):

    with Path(path).open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


def sha256_file(path):

    with Path(path).open("rb") as file:

        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def relative(path):

    return Path(path).relative_to(
        ROOT
    ).as_posix()


def json_safe(value):

    if isinstance(value, dict):

        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, float):

        return (
            value
            if np.isfinite(value)
            else None
        )

    return value


def write_json(path, payload):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            json_safe(payload),
            file,
            indent=4,
            allow_nan=False
        )

    temporary.replace(path)


def save_csv(path, frame):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary,
        index=False
    )

    temporary.replace(path)


def verify_registry(registry):

    for filename, expected in registry.items():

        path = ROOT / filename

        if not path.is_file():

            raise RuntimeError(
                f"Missing artifact: {filename}"
            )

        if sha256_file(path) != expected:

            raise RuntimeError(
                f"Hash mismatch: {filename}"
            )

    return len(registry)


def safe_divide(numerator, denominator):

    return (
        float(numerator / denominator)
        if denominator > 0
        else np.nan
    )


# ============================================================
# PHASE 12.4 PREREQUISITES
# ============================================================

def verify_prerequisites():

    previous_path = (
        PREVIOUS / "final_model_freezing_summary.json"
    )

    handover_path = (
        PREVIOUS / "heldout_test_evaluation_handover.json"
    )

    check(
        "Phase 12.4 completion summary exists",
        previous_path.is_file()
    )

    check(
        "Phase 12.4 handover exists",
        handover_path.is_file()
    )

    check(
        "Frozen manifest exists",
        MANIFEST.is_file()
    )

    previous = read_json(previous_path)
    handover = read_json(handover_path)
    manifest = read_json(MANIFEST)

    conditions = {

        "Correct previous phase":
            previous["phase"] == "12.4",

        "Final model freezing completed":
            previous["final_model_freezing_completed"],

        "Ready for Phase 12.5":
            previous["ready_for_phase_12_5"],

        "Correct handover destination":
            handover["destination_phase"] == "12.5",

        "Previous integrity checks passed":
            previous["integrity_checks_total"]
            == previous["integrity_checks_passed"],

        "Final models frozen":
            manifest["final_models_frozen"],

        "SC001 preserved":
            manifest["asana_candidate_id"] == "SC001",

        "CH001 preserved":
            manifest["correctness_candidate_id"] == "CH001",

        "Test records untouched before freezing":
            previous["test_records_analyzed"] == 0
            and manifest["test_records_analyzed"] == 0,

        "No test-based model selection":
            not previous["test_used_for_model_selection"],

        "No previous final test evaluation":
            not previous["final_test_evaluation_completed"],

        "Provisional policy acknowledged if necessary":
            not manifest["provisional_policy"]
            or manifest["provisional_policy_acknowledged"],

        "Frozen manifest hash verified":
            sha256_file(MANIFEST)
            == previous["final_manifest_sha256"]
            == handover["final_manifest_sha256"]
    }

    for name, condition in conditions.items():
        check(name, condition)

    protected = dict(
        manifest["frozen_artifact_sha256"]
    )

    for registry in [

        previous["source_code_sha256"],

        previous["output_artifact_sha256"]
    ]:

        for filename, digest in registry.items():

            if (
                filename in protected
                and protected[filename] != digest
            ):

                raise RuntimeError(
                    f"Conflicting hashes: {filename}"
                )

            protected[filename] = digest

    protected[relative(previous_path)] = (
        sha256_file(previous_path)
    )

    protected[relative(handover_path)] = (
        sha256_file(handover_path)
    )

    protected[relative(MANIFEST)] = (
        sha256_file(MANIFEST)
    )

    check(
        "Historical and frozen artifacts verified",
        verify_registry(protected) == len(protected)
    )

    return previous, handover, manifest, protected


# ============================================================
# GROUP ISOLATION
# ============================================================

def verify_split_isolation():

    master = pd.read_csv(

        ROOT
        / "data/splits/master_split_assignment.csv",

        dtype={
            "sha256": str,
            "similarity_group_id": str
        }
    )

    check(
        "Master image identities unique",
        master["sha256"].is_unique
    )

    check(
        "Master split identities complete",
        master[
            ["sha256", "similarity_group_id", "split"]
        ].notna().all().all()
    )

    check(
        "Master split labels valid",
        set(master["split"])
        == {"train", "validation", "test"}
    )

    group_split_counts = (
        master.groupby("similarity_group_id")[
            "split"
        ].nunique()
    )

    check(
        "No similarity group crosses dataset splits",
        group_split_counts.max() == 1
    )

    development_groups = set(

        master.loc[
            master["split"].isin(
                ["train", "validation"]
            ),
            "similarity_group_id"
        ]
    )

    test_groups = set(

        master.loc[
            master["split"].eq("test"),
            "similarity_group_id"
        ]
    )

    check(
        "Test and development groups disjoint",
        development_groups.isdisjoint(test_groups)
    )

    return master.set_index("sha256")


# ============================================================
# LOAD RESERVED TEST DATA
# ============================================================

def load_test_data(master):

    loader = ModelReadyDatasetLoader(

        verify_integrity=True,

        require_registry=True
    )

    asana = loader.load(
        task="asana",
        split="test"
    )

    correctness = loader.load(
        task="supervised_correctness",
        split="test"
    )

    check(
        "939 asana test records",
        len(asana["X"]) == 939
    )

    check(
        "915 correctness test records",
        len(correctness["X"]) == 915
    )

    for name, dataset in [

        ("asana", asana),

        ("correctness", correctness)
    ]:

        identities = (
            dataset["metadata"]["sha256"]
            .astype(str)
        )

        check(
            f"{name}: 250 raw predictors",
            dataset["X"].shape[1] == 250
        )

        check(
            f"{name}: unique test identities",
            identities.is_unique
        )

        aligned = master.loc[
            identities.to_numpy()
        ]

        check(
            f"{name}: every record assigned to test",
            aligned["split"].eq("test").all()
        )

        check(
            f"{name}: similarity groups aligned",
            np.array_equal(

                aligned["similarity_group_id"]
                .astype(str).to_numpy(),

                np.asarray(
                    dataset["groups"]
                ).reshape(-1).astype(str)
            )
        )

    check(
        "Asana target encoding valid",
        np.isin(
            asana["y"],
            np.arange(10)
        ).all()
    )

    check(
        "Correctness target encoding valid",
        np.isin(
            correctness["y"],
            [0, 1]
        ).all()
    )

    return asana, correctness


# ============================================================
# PREDICTION CACHE
# ============================================================

def predict_or_resume(
    engine,
    asana,
    correctness
):

    asana_hashes = (
        asana["metadata"]["sha256"]
        .astype(str).to_numpy(dtype=str)
    )

    correctness_hashes = (
        correctness["metadata"]["sha256"]
        .astype(str).to_numpy(dtype=str)
    )

    manifest_hash = sha256_file(MANIFEST)

    if CACHE.exists() or CACHE_METADATA.exists():

        check(
            "Prediction cache complete",
            CACHE.exists()
            and CACHE_METADATA.exists()
        )

        metadata = read_json(CACHE_METADATA)

        check(
            "Cached predictions use frozen manifest",
            metadata["manifest_sha256"]
            == manifest_hash
        )

        check(
            "Cached predictions hash verified",
            metadata["cache_sha256"]
            == sha256_file(CACHE)
        )

        with np.load(
            CACHE,
            allow_pickle=False
        ) as archive:

            predictions = {

                key: archive[key]

                for key in archive.files
            }

        check(
            "Cached asana identities reproduced",
            np.array_equal(
                predictions["asana_hashes"],
                asana_hashes
            )
        )

        check(
            "Cached correctness identities reproduced",
            np.array_equal(
                predictions["correctness_hashes"],
                correctness_hashes
            )
        )

        return predictions, metadata, True

    # Only two primary inference batches.
    print("\nRunning frozen asana test inference...")

    ap = engine.predict_asana_batch(
        asana["X"]
    )

    print("Running frozen integrated test inference...")

    cp = engine.predict_batch(
        correctness["X"]
    )

    predictions = {

        "asana_hashes":
            asana_hashes,

        "correctness_hashes":
            correctness_hashes,

        "asana_raw_ids":
            ap["raw_predicted_ids"],

        "asana_final_ids":
            ap["predicted_ids"],

        "asana_confidence":
            ap["confidence"],

        "asana_probabilities":
            ap["probabilities"],

        "asana_raw_probabilities":
            ap["raw_probabilities"],

        "asana_available_features":
            ap["available_features"],

        "integrated_raw_asana_ids":
            cp["raw_asana_ids"],

        "integrated_final_asana_ids":
            cp["asana_ids"],

        "correctness_raw_ids":
            cp["raw_correctness_ids"],

        "correctness_final_ids":
            cp["correctness_ids"],

        "integrated_asana_confidence":
            cp["asana_confidence"],

        "correctness_confidence":
            cp["correctness_confidence"],

        "correctness_probabilities":
            cp["correctness_probabilities"],

        "correctness_available_features":
            cp["available_features"],

        "statuses":
            np.asarray(
                cp["statuses"],
                dtype=str
            )
    }

    temporary = CACHE.with_name(
        "frozen_test_predictions.tmp.npz"
    )

    np.savez_compressed(
        temporary,
        **predictions
    )

    temporary.replace(CACHE)

    metadata = {

        "phase": "12.5",

        "manifest_sha256":
            manifest_hash,

        "cache_sha256":
            sha256_file(CACHE),

        "asana_records": 939,

        "correctness_records": 915,

        "primary_inference_batches": 2,

        "asana_batch_ms":
            ap["inference_time_seconds"] * 1000,

        "integrated_batch_ms":
            cp["inference_time_seconds"] * 1000,

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_calibration_fits": 0
    }

    write_json(
        CACHE_METADATA,
        metadata
    )

    return predictions, metadata, False


# ============================================================
# GENERAL CLASSIFICATION METRICS
# ============================================================

def classification_metrics(
    actual,
    predicted,
    classes
):

    actual = np.asarray(
        actual, dtype=int
    )

    predicted = np.asarray(
        predicted, dtype=int
    )

    classes = list(classes)

    covered = predicted != -1

    correct = actual == predicted

    precision, recall, f1, support = (
        precision_recall_fscore_support(

            actual,

            predicted,

            labels=classes,

            zero_division=0
        )
    )

    represented = support > 0

    covered_count = int(
        covered.sum()
    )

    if covered_count:

        _, _, covered_f1, _ = (
            precision_recall_fscore_support(

                actual[covered],

                predicted[covered],

                labels=classes,

                zero_division=0
            )
        )

        covered_macro_f1 = float(
            covered_f1.mean()
        )

    else:

        covered_macro_f1 = np.nan

    return {

        "records":
            len(actual),

        "covered_records":
            covered_count,

        "abstained_records":
            int((~covered).sum()),

        "correct_predictions":
            int(correct.sum()),

        "incorrect_accepted_predictions":
            int((covered & ~correct).sum()),

        "accuracy":
            float(correct.mean()),

        "coverage":
            float(covered.mean()),

        "abstention_rate":
            float((~covered).mean()),

        "macro_precision":
            float(precision.mean()),

        "macro_recall":
            float(recall.mean()),

        "macro_f1":
            float(f1.mean()),

        "balanced_accuracy":
            float(recall[represented].mean())
            if represented.any() else np.nan,

        "covered_accuracy":
            safe_divide(
                correct.sum(),
                covered_count
            ),

        "covered_macro_f1":
            covered_macro_f1
    }


# ============================================================
# CORRECTNESS-SPECIFIC METRICS
# ============================================================

def correctness_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    metrics = classification_metrics(
        actual,
        predicted,
        classes=[0, 1]
    )

    wrong = actual == 0
    right = actual == 1

    wrong_accepted = wrong & (predicted != -1)

    false_acceptances = int(
        (wrong & (predicted == 1)).sum()
    )

    false_rejections = int(
        (right & (predicted == 0)).sum()
    )

    metrics.update({

        "wrong_records":
            int(wrong.sum()),

        "right_records":
            int(right.sum()),

        "false_acceptances":
            false_acceptances,

        "false_rejections":
            false_rejections,

        "wrong_recall":
            safe_divide(
                (wrong & (predicted == 0)).sum(),
                wrong.sum()
            ),

        "right_recall":
            safe_divide(
                (right & (predicted == 1)).sum(),
                right.sum()
            ),

        "wrong_precision":
            safe_divide(
                (wrong & (predicted == 0)).sum(),
                (predicted == 0).sum()
            ),

        "right_precision":
            safe_divide(
                (right & (predicted == 1)).sum(),
                (predicted == 1).sum()
            ),

        "false_acceptance_rate":
            safe_divide(
                false_acceptances,
                wrong.sum()
            ),

        "covered_false_acceptance_rate":
            safe_divide(
                false_acceptances,
                wrong_accepted.sum()
            ),

        "false_rejection_rate":
            safe_divide(
                false_rejections,
                right.sum()
            ),

        "wrong_abstention_rate":
            safe_divide(
                (wrong & (predicted == -1)).sum(),
                wrong.sum()
            ),

        "right_abstention_rate":
            safe_divide(
                (right & (predicted == -1)).sum(),
                right.sum()
            )
    })

    return metrics


# ============================================================
# PROBABILITY QUALITY
# ============================================================

def probability_metrics(
    actual,
    probabilities,
    classes
):

    actual = np.asarray(actual)

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    valid = np.isfinite(
        probabilities
    ).all(axis=1)

    p = probabilities[valid]
    y = actual[valid]

    result = {

        "records":
            len(actual),

        "probability_records":
            int(valid.sum()),

        "probability_coverage":
            float(valid.mean()),

        "negative_log_likelihood":
            np.nan,

        "brier_score":
            np.nan,

        "expected_calibration_error":
            np.nan,

        "roc_auc":
            np.nan
    }

    if not valid.any():
        return result

    check(
        "Probability rows normalized",
        np.allclose(
            p.sum(axis=1),
            1.0,
            atol=1e-6
        )
    )

    confidence = p.max(axis=1)

    predicted = np.asarray(
        classes
    )[p.argmax(axis=1)]

    correct = predicted == y

    one_hot = (
        y[:, None]
        == np.asarray(classes)[None, :]
    ).astype(float)

    # Multiclass Brier: sum over classes.
    # Binary Brier: conventional positive-class form.
    if len(classes) == 2:

        brier = np.mean(
            (p[:, 1] - one_hot[:, 1]) ** 2
        )

    else:

        brier = np.mean(
            np.sum(
                (p - one_hot) ** 2,
                axis=1
            )
        )

    ece = 0.0

    bins = np.linspace(
        0, 1, 11
    )

    for i in range(10):

        mask = (

            (confidence >= bins[i])

            & (
                confidence <= bins[i + 1]
                if i == 9
                else confidence < bins[i + 1]
            )
        )

        if mask.any():

            ece += (

                mask.mean()

                * abs(
                    correct[mask].mean()
                    - confidence[mask].mean()
                )
            )

    result.update({

        "negative_log_likelihood":
            float(
                log_loss(
                    y,
                    p,
                    labels=classes
                )
            ),

        "brier_score":
            float(brier),

        "expected_calibration_error":
            float(ece)
    })

    if (
        len(classes) == 2
        and len(np.unique(y)) == 2
    ):

        result["roc_auc"] = float(
            roc_auc_score(
                y,
                p[:, 1]
            )
        )

    return result


# ============================================================
# CONFUSION MATRIX WITH ABSTENTION COLUMN
# ============================================================

def confusion_frame(
    actual,
    predicted,
    class_names
):

    n = len(class_names)

    rows = []

    for actual_id in range(n):

        row = {
            "actual_class":
                class_names[actual_id]
        }

        for predicted_id in range(n):

            row[
                class_names[predicted_id]
            ] = int(

                (
                    (actual == actual_id)
                    & (predicted == predicted_id)
                ).sum()
            )

        row["Uncertain"] = int(

            (
                (actual == actual_id)
                & (predicted == -1)
            ).sum()
        )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    REPORT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("PHASE 12.5: HELD-OUT TEST EVALUATION")
    print("=" * 70)

    # Completed runs are immutable.
    if SUMMARY.exists():

        existing = read_json(SUMMARY)

        verify_registry(
            existing["output_artifact_sha256"]
        )

        verify_registry(
            existing["source_code_sha256"]
        )

        verify_registry(
            existing["protected_artifact_sha256"]
        )

        check(
            "Existing evaluation completed",
            existing["final_test_evaluation_completed"]
        )

        print(
            "Existing held-out evaluation verified."
        )

        print("No repeated test inference required.")
        print("READY FOR PHASE 12.6")

        return

    previous, handover, manifest, protected = (
        verify_prerequisites()
    )

    master = verify_split_isolation()

    engine = FinalYogaInferenceEngine.load(
        MANIFEST
    )

    information = engine.get_model_information()

    check(
        "Frozen engine loaded successfully",
        information["final_models_frozen"]
    )

    asana_names = list(
        information["asana_classes"]
    )

    supported = set(
        information["supported_asanas"]
    )

    reference_only = set(
        information["reference_only_asanas"]
    )

    check(
        "Ten asana classes available",
        len(asana_names) == 10
    )

    check(
        "Eight supervised correctness asanas",
        len(supported) == 8
    )

    check(
        "Two reference-only asanas",
        reference_only
        == {"Sarvangasana", "Viparita Karani"}
    )

    asana, correctness = load_test_data(
        master
    )

    p, latency, cache_reused = predict_or_resume(

        engine,

        asana,

        correctness
    )

    ay = np.asarray(
        asana["y"], dtype=int
    )

    cy = np.asarray(
        correctness["y"], dtype=int
    )

    # Resolve actual asana using shared image identities.
    asana_truth = pd.Series(

        ay,

        index=p["asana_hashes"]
    )

    check(
        "Correctness images have asana targets",
        set(p["correctness_hashes"])
        .issubset(asana_truth.index)
    )

    integrated_actual_asana = (
        asana_truth.loc[
            p["correctness_hashes"]
        ].to_numpy(dtype=int)
    )

    check(
        "Correctness cohort contains supported asanas",
        all(
            asana_names[index] in supported

            for index in integrated_actual_asana
        )
    )

    # --------------------------------------------------------
    # VERIFY FROZEN GATING
    # --------------------------------------------------------

    for name, raw, final, classes in [

        (
            "asana",
            p["asana_raw_ids"],
            p["asana_final_ids"],
            10
        ),

        (
            "integrated asana",
            p["integrated_raw_asana_ids"],
            p["integrated_final_asana_ids"],
            10
        ),

        (
            "correctness",
            p["correctness_raw_ids"],
            p["correctness_final_ids"],
            2
        )
    ]:

        accepted = final != -1

        check(
            f"{name}: prediction IDs valid",
            np.isin(
                final,
                np.arange(-1, classes)
            ).all()
        )

        check(
            f"{name}: accepted classes unchanged",
            np.array_equal(
                raw[accepted],
                final[accepted]
            )
        )

        check(
            f"{name}: original abstentions preserved",
            np.all(
                final[raw == -1] == -1
            )
        )

    ca = p["correctness_final_ids"] != -1

    check(
        "Accepted correctness requires accepted asana",
        np.all(
            p["integrated_final_asana_ids"][ca]
            >= 0
        )
    )

    check(
        "Accepted correctness only for supported asanas",
        all(

            asana_names[index] in supported

            for index in
            p["integrated_final_asana_ids"][ca]
        )
    )

    minimum_features = information[
        "selected_configuration"
    ]["minimum_available_features"]

    check(
        "Frozen feature threshold enforced",
        np.all(
            p["correctness_available_features"][ca]
            >= minimum_features
        )
    )

    # --------------------------------------------------------
    # OVERALL TEST METRICS
    # --------------------------------------------------------

    ar = classification_metrics(
        ay,
        p["asana_raw_ids"],
        range(10)
    )

    af = classification_metrics(
        ay,
        p["asana_final_ids"],
        range(10)
    )

    cr = correctness_metrics(
        cy,
        p["correctness_raw_ids"]
    )

    cf = correctness_metrics(
        cy,
        p["correctness_final_ids"]
    )

    raw_joint = (

        (
            p["integrated_raw_asana_ids"]
            == integrated_actual_asana
        )

        & (p["correctness_raw_ids"] == cy)
    )

    final_joint = (

        (
            p["integrated_final_asana_ids"]
            == integrated_actual_asana
        )

        & (p["correctness_final_ids"] == cy)
    )

    joint_metrics = {

        "records": len(cy),

        "raw_joint_accuracy":
            float(raw_joint.mean()),

        "final_joint_accuracy":
            float(final_joint.mean()),

        "final_joint_coverage":
            float(ca.mean()),

        "final_joint_covered_accuracy":
            safe_divide(
                final_joint.sum(),
                ca.sum()
            ),

        "final_joint_correct_predictions":
            int(final_joint.sum())
    }

    overall = pd.DataFrame([

        {
            "task": "asana",
            "policy": "raw",
            **ar
        },

        {
            "task": "asana",
            "policy": "frozen",
            **af
        },

        {
            "task": "correctness",
            "policy": "raw",
            **cr
        },

        {
            "task": "correctness",
            "policy": "frozen",
            **cf
        }
    ])

    # --------------------------------------------------------
    # PER-ASANA RECOGNITION PERFORMANCE
    # --------------------------------------------------------

    precision, recall, f1, support = (
        precision_recall_fscore_support(

            ay,

            p["asana_final_ids"],

            labels=list(range(10)),

            zero_division=0
        )
    )

    asana_rows = []

    for index, name in enumerate(asana_names):

        mask = ay == index

        predicted = p["asana_final_ids"][mask]

        covered = predicted != -1

        correct = predicted == index

        asana_rows.append({

            "asana_id": index,

            "asana_name": name,

            "test_records":
                int(mask.sum()),

            "correct_predictions":
                int(correct.sum()),

            "covered_records":
                int(covered.sum()),

            "abstained_records":
                int((~covered).sum()),

            "accuracy":
                safe_divide(
                    correct.sum(),
                    mask.sum()
                ),

            "precision":
                float(precision[index]),

            "recall":
                float(recall[index]),

            "f1_score":
                float(f1[index]),

            "coverage":
                safe_divide(
                    covered.sum(),
                    mask.sum()
                ),

            "covered_accuracy":
                safe_divide(
                    correct.sum(),
                    covered.sum()
                ),

            "correctness_supported":
                name in supported
        })

    asana_per_class = pd.DataFrame(
        asana_rows
    )

    # --------------------------------------------------------
    # PER-ASANA CORRECTNESS PERFORMANCE
    # --------------------------------------------------------

    correctness_rows = []

    for index, name in enumerate(asana_names):

        if name not in supported:
            continue

        mask = (
            integrated_actual_asana == index
        )

        if not mask.any():

            correctness_rows.append({

                "asana_name": name,

                "test_records": 0,

                "evaluation_status":
                    "no_test_records"
            })

            continue

        raw = correctness_metrics(
            cy[mask],
            p["correctness_raw_ids"][mask]
        )

        final = correctness_metrics(
            cy[mask],
            p["correctness_final_ids"][mask]
        )

        correctness_rows.append({

            "asana_name": name,

            "test_records":
                int(mask.sum()),

            "evaluation_status":
                "evaluated",

            "raw_accuracy":
                raw["accuracy"],

            "raw_false_acceptance_rate":
                raw["false_acceptance_rate"],

            **final,

            "joint_accuracy":
                float(
                    final_joint[mask].mean()
                ),

            "joint_covered_accuracy":
                safe_divide(

                    final_joint[mask].sum(),

                    (
                        p["correctness_final_ids"][mask]
                        != -1
                    ).sum()
                )
        })

    correctness_per_asana = pd.DataFrame(
        correctness_rows
    )

    # --------------------------------------------------------
    # PROBABILITY QUALITY REPORT
    # --------------------------------------------------------

    probability_report = pd.DataFrame([

        {
            "task": "asana",
            "probability_policy": "raw",

            **probability_metrics(

                ay,

                p["asana_raw_probabilities"],

                list(range(10))
            )
        },

        {
            "task": "asana",
            "probability_policy": "calibrated",

            **probability_metrics(

                ay,

                p["asana_probabilities"],

                list(range(10))
            )
        },

        {
            "task": "correctness",
            "probability_policy": "calibrated",

            **probability_metrics(

                cy,

                p["correctness_probabilities"],

                [0, 1]
            )
        }
    ])

    # --------------------------------------------------------
    # PREDICTION TABLES
    # --------------------------------------------------------

    def decode(ids, names):

        return [

            names[int(value)]

            if value >= 0

            else "Uncertain"

            for value in ids
        ]

    asana_predictions = pd.DataFrame({

        "sha256":
            p["asana_hashes"],

        "similarity_group_id":
            np.asarray(
                asana["groups"]
            ).reshape(-1),

        "split": "test",

        "actual_asana_id":
            ay,

        "actual_asana":
            decode(ay, asana_names),

        "raw_asana_id":
            p["asana_raw_ids"],

        "raw_asana":
            decode(
                p["asana_raw_ids"],
                asana_names
            ),

        "final_asana_id":
            p["asana_final_ids"],

        "final_asana":
            decode(
                p["asana_final_ids"],
                asana_names
            ),

        "asana_confidence":
            p["asana_confidence"],

        "available_features":
            p["asana_available_features"],

        "abstained":
            p["asana_final_ids"] == -1,

        "correct":
            p["asana_final_ids"] == ay
    })

    correctness_predictions = pd.DataFrame({

        "sha256":
            p["correctness_hashes"],

        "similarity_group_id":
            np.asarray(
                correctness["groups"]
            ).reshape(-1),

        "split": "test",

        "actual_asana_id":
            integrated_actual_asana,

        "actual_asana":
            decode(
                integrated_actual_asana,
                asana_names
            ),

        "raw_asana_id":
            p["integrated_raw_asana_ids"],

        "final_asana_id":
            p["integrated_final_asana_ids"],

        "final_asana":
            decode(
                p["integrated_final_asana_ids"],
                asana_names
            ),

        "actual_correctness_id":
            cy,

        "actual_correctness":
            decode(cy, ["Wrong", "Right"]),

        "raw_correctness_id":
            p["correctness_raw_ids"],

        "final_correctness_id":
            p["correctness_final_ids"],

        "final_correctness":
            decode(
                p["correctness_final_ids"],
                ["Wrong", "Right"]
            ),

        "asana_confidence":
            p["integrated_asana_confidence"],

        "correctness_confidence":
            p["correctness_confidence"],

        "wrong_probability":
            p["correctness_probabilities"][:, 0],

        "right_probability":
            p["correctness_probabilities"][:, 1],

        "available_features":
            p["correctness_available_features"],

        "status":
            p["statuses"],

        "abstained":
            ~ca,

        "asana_correct":
            p["integrated_final_asana_ids"]
            == integrated_actual_asana,

        "correctness_correct":
            p["correctness_final_ids"] == cy,

        "joint_correct":
            final_joint
    })

    # --------------------------------------------------------
    # CONFUSION MATRICES
    # --------------------------------------------------------

    asana_matrix = confusion_frame(

        ay,

        p["asana_final_ids"],

        asana_names
    )

    correctness_matrix = confusion_frame(

        cy,

        p["correctness_final_ids"],

        ["Wrong", "Right"]
    )

    raw_asana_matrix = confusion_frame(

        ay,

        p["asana_raw_ids"],

        asana_names
    )

    raw_correctness_matrix = confusion_frame(

        cy,

        p["correctness_raw_ids"],

        ["Wrong", "Right"]
    )

    for name, matrix, count in [

        ("Final asana", asana_matrix, 939),

        ("Final correctness", correctness_matrix, 915),

        ("Raw asana", raw_asana_matrix, 939),

        ("Raw correctness", raw_correctness_matrix, 915)
    ]:

        check(
            f"{name}: confusion matrix accounting",
            matrix.drop(
                columns="actual_class"
            ).to_numpy().sum() == count
        )

    # --------------------------------------------------------
    # VALIDATION VS HELD-OUT TEST
    # --------------------------------------------------------

    validation = previous[
        "deployment_validation_metrics"
    ]

    test_metrics = {

        **{
            f"asana_{k}": v
            for k, v in af.items()
        },

        **{
            f"correctness_{k}": v
            for k, v in cf.items()
        },

        "joint_accuracy":
            joint_metrics["final_joint_accuracy"],

        "joint_covered_accuracy":
            joint_metrics[
                "final_joint_covered_accuracy"
            ]
    }

    selected_metrics = [

        "asana_accuracy",

        "asana_coverage",

        "asana_macro_f1",

        "asana_covered_accuracy",

        "correctness_accuracy",

        "correctness_macro_f1",

        "correctness_coverage",

        "correctness_covered_accuracy",

        "correctness_false_acceptance_rate",

        "correctness_wrong_recall",

        "correctness_right_recall",

        "joint_accuracy",

        "joint_covered_accuracy"
    ]

    comparison_rows = []

    for name in selected_metrics:

        v = validation.get(name)
        t = test_metrics.get(name)

        difference = (

            100 * (t - v)

            if v is not None
            and t is not None

            else np.nan
        )

        comparison_rows.append({

            "metric": name,

            "validation":
                v,

            "heldout_test":
                t,

            "percentage_point_change":
                difference
        })

    comparison = pd.DataFrame(
        comparison_rows
    )

    # --------------------------------------------------------
    # STATUS AND COMPUTATIONAL REPORTS
    # --------------------------------------------------------

    status_report = (

        correctness_predictions["status"]

        .value_counts()

        .rename_axis("status")

        .reset_index(name="records")
    )

    latency_report = pd.DataFrame([{

        "asana_batch_records":
            939,

        "asana_batch_ms":
            latency["asana_batch_ms"],

        "asana_ms_per_record":
            latency["asana_batch_ms"] / 939,

        "integrated_batch_records":
            915,

        "integrated_batch_ms":
            latency["integrated_batch_ms"],

        "integrated_ms_per_record":
            latency["integrated_batch_ms"] / 915,

        "primary_inference_batches":
            2,

        "prediction_cache_reused":
            cache_reused,

        "maximum_threads":
            2,

        "includes_mediapipe":
            False,

        "includes_webcam_capture":
            False
    }])

    # --------------------------------------------------------
    # FINAL ACCOUNTING AND INTEGRITY
    # --------------------------------------------------------

    check(
        "Asana outcome accounting correct",
        af["correct_predictions"]
        + af["incorrect_accepted_predictions"]
        + af["abstained_records"]
        == 939
    )

    check(
        "Correctness outcome accounting correct",
        cf["correct_predictions"]
        + cf["incorrect_accepted_predictions"]
        + cf["abstained_records"]
        == 915
    )

    check(
        "Asana class records accounted for",
        asana_per_class["test_records"].sum()
        == 939
    )

    check(
        "Correctness per-asana records accounted for",
        correctness_per_asana["test_records"].sum()
        == 915
    )

    check(
        "Joint successes do not exceed correctness successes",
        final_joint.sum()
        <= cf["correct_predictions"]
    )

    check(
        "Frozen artifacts unchanged after test evaluation",
        verify_registry(protected)
        == len(protected)
    )

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    reports = {

        "heldout_test_overall_metrics.csv":
            overall,

        "heldout_test_asana_predictions.csv":
            asana_predictions,

        "heldout_test_correctness_predictions.csv":
            correctness_predictions,

        "heldout_test_asana_per_class.csv":
            asana_per_class,

        "heldout_test_correctness_per_asana.csv":
            correctness_per_asana,

        "heldout_test_asana_confusion_matrix.csv":
            asana_matrix,

        "heldout_test_correctness_confusion_matrix.csv":
            correctness_matrix,

        "heldout_test_raw_asana_confusion_matrix.csv":
            raw_asana_matrix,

        "heldout_test_raw_correctness_confusion_matrix.csv":
            raw_correctness_matrix,

        "heldout_test_joint_metrics.csv":
            pd.DataFrame([joint_metrics]),

        "heldout_test_probability_metrics.csv":
            probability_report,

        "validation_vs_heldout_test.csv":
            comparison,

        "heldout_test_status_distribution.csv":
            status_report,

        "heldout_test_computational_cost.csv":
            latency_report,

        "heldout_test_integrity_checks.csv":
            pd.DataFrame(CHECKS)
    }

    output_registry = {}

    for filename, frame in reports.items():

        path = REPORT / filename

        save_csv(path, frame)

        output_registry[relative(path)] = (
            sha256_file(path)
        )

    for path in [CACHE, CACHE_METADATA]:

        output_registry[relative(path)] = (
            sha256_file(path)
        )

    source_registry = {

        relative(Path(__file__)):

            sha256_file(Path(__file__))
    }

    # --------------------------------------------------------
    # PHASE 12.6 HANDOVER
    # --------------------------------------------------------

    next_handover = {

        "source_phase": "12.5",

        "destination_phase": "12.6",

        "destination_task":
            "error_and_generalization_analysis",

        "asana_candidate_id": "SC001",

        "correctness_candidate_id": "CH001",

        "final_manifest_path":
            relative(MANIFEST),

        "final_manifest_sha256":
            sha256_file(MANIFEST),

        "final_models_frozen": True,

        "asana_test_records": 939,

        "correctness_test_records": 915,

        "test_task_records_analyzed": 1854,

        "unique_test_images_analyzed":
            len(
                set(p["asana_hashes"])
                | set(p["correctness_hashes"])
            ),

        "asana_test_metrics": af,

        "correctness_test_metrics": cf,

        "joint_test_metrics": joint_metrics,

        "test_predictions_cache_path":
            relative(CACHE),

        "test_predictions_cache_sha256":
            sha256_file(CACHE),

        "supported_asanas":
            sorted(supported),

        "reference_only_asanas":
            sorted(reference_only),

        "provisional_policy":
            manifest["provisional_policy"],

        "test_used_for_model_selection": False,

        "test_used_for_threshold_optimization": False,

        "test_used_for_calibration": False,

        "test_used_for_retraining": False,

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_calibration_fits": 0,

        "independent_subject_evaluation_completed":
            False,

        "clinical_safety_validated": False,

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_registry,

        "test_report_sha256":
            dict(output_registry),

        "final_test_evaluation_completed": True,

        "ready_for_phase_12_6": True
    }

    write_json(
        HANDOVER,
        next_handover
    )

    output_registry[relative(HANDOVER)] = (
        sha256_file(HANDOVER)
    )

    # --------------------------------------------------------
    # COMPLETION SUMMARY
    # --------------------------------------------------------

    summary = {

        "phase": "12.5",

        "phase_name":
            "Held-out Test Evaluation",

        "created_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "asana_candidate_id": "SC001",

        "correctness_candidate_id": "CH001",

        "classifier_family": "HGB",

        "pipeline_id": "P02",

        "asana_test_records": 939,

        "correctness_test_records": 915,

        "test_records_analyzed": 1854,

        "unique_test_images_analyzed":
            next_handover[
                "unique_test_images_analyzed"
            ],

        "asana_classes": 10,

        "supported_correctness_asanas": 8,

        "reference_only_asanas": 2,

        "raw_asana_test_accuracy":
            ar["accuracy"],

        "final_asana_test_accuracy":
            af["accuracy"],

        "final_asana_test_macro_f1":
            af["macro_f1"],

        "final_asana_test_balanced_accuracy":
            af["balanced_accuracy"],

        "final_asana_test_coverage":
            af["coverage"],

        "final_asana_test_covered_accuracy":
            af["covered_accuracy"],

        "raw_correctness_test_accuracy":
            cr["accuracy"],

        "final_correctness_test_accuracy":
            cf["accuracy"],

        "final_correctness_test_macro_f1":
            cf["macro_f1"],

        "final_correctness_test_balanced_accuracy":
            cf["balanced_accuracy"],

        "final_correctness_test_coverage":
            cf["coverage"],

        "final_correctness_test_covered_accuracy":
            cf["covered_accuracy"],

        "raw_correctness_false_acceptance_rate":
            cr["false_acceptance_rate"],

        "final_correctness_false_acceptance_rate":
            cf["false_acceptance_rate"],

        "final_correctness_covered_false_acceptance_rate":
            cf["covered_false_acceptance_rate"],

        "final_correctness_wrong_recall":
            cf["wrong_recall"],

        "final_correctness_right_recall":
            cf["right_recall"],

        "final_joint_test_accuracy":
            joint_metrics["final_joint_accuracy"],

        "final_joint_test_covered_accuracy":
            joint_metrics[
                "final_joint_covered_accuracy"
            ],

        "raw_asana_metrics": ar,

        "final_asana_metrics": af,

        "raw_correctness_metrics": cr,

        "final_correctness_metrics": cf,

        "joint_metrics": joint_metrics,

        "primary_inference_batches": 2,

        "inference_batches_this_run":
            0 if cache_reused else 2,

        "prediction_cache_reused":
            cache_reused,

        "maximum_threads": 2,

        "additional_classifier_fits": 0,

        "additional_preprocessing_fits": 0,

        "additional_calibration_fits": 0,

        "test_used_for_model_selection": False,

        "test_used_for_threshold_optimization": False,

        "test_used_for_calibration": False,

        "test_used_for_retraining": False,

        "provisional_policy":
            manifest["provisional_policy"],

        "group_isolation_verified": True,

        "independent_subject_evaluation_completed":
            False,

        "clinical_safety_validated": False,

        "integrity_checks_total":
            len(CHECKS),

        "integrity_checks_passed":
            sum(
                row["status"] == "PASS"
                for row in CHECKS
            ),

        "protected_artifacts_verified":
            len(protected),

        "protected_artifacts_unchanged": True,

        "final_manifest_sha256":
            sha256_file(MANIFEST),

        "csv_reports_generated":
            len(reports),

        "json_reports_generated": 3,

        "prediction_cache_files_generated": 1,

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_registry,

        "output_artifact_sha256":
            output_registry,

        "wall_time_seconds":
            time.perf_counter() - START,

        "final_models_frozen": True,

        "final_test_evaluation_completed": True,

        "ready_for_phase_12_6": True
    }

    write_json(
        SUMMARY,
        summary
    )

    # --------------------------------------------------------
    # TERMINAL RESULTS
    # --------------------------------------------------------

    print("\nOVERALL HELD-OUT TEST PERFORMANCE")

    print(
        overall[[
            "task",
            "policy",
            "accuracy",
            "macro_f1",
            "coverage",
            "covered_accuracy"
        ]].round(6).to_string(index=False)
    )

    print("\nPER-ASANA RECOGNITION")

    print(

        asana_per_class[[
            "asana_name",
            "test_records",
            "accuracy",
            "f1_score",
            "coverage",
            "covered_accuracy"
        ]]

        .sort_values(
            "accuracy",
            ascending=False
        )

        .round(6)

        .to_string(index=False)
    )

    print("\nPER-ASANA CORRECTNESS")

    print(

        correctness_per_asana[[
            "asana_name",
            "test_records",
            "accuracy",
            "coverage",
            "covered_accuracy",
            "false_acceptance_rate"
        ]]

        .sort_values(
            "accuracy",
            ascending=False
        )

        .round(6)

        .to_string(index=False)
    )

    print("\nFINAL TEST EVALUATION SUMMARY")

    for key, value in summary.items():

        if not isinstance(value, (dict, list)):

            print(f"{key}: {value}")

    print("\nPHASE 12.5 COMPLETED SUCCESSFULLY")
    print("FROZEN MODELS REMAIN UNCHANGED")
    print("READY FOR PHASE 12.6")
    print("=" * 70)


if __name__ == "__main__":
    main()
