
"""
Phase 10.13: Candidate serialization and inference verification.

Maximum additional classifier fits: 1.
No additional cross-validation.
No test partition analysis.
"""

import os
import sys
import time
import platform

from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

from threadpoolctl import threadpool_limits

from model_ready_dataset import (
    ModelReadyDatasetLoader
)

from asana_validation_engine import (
    AsanaValidationEngine,
    independent_metrics
)

from asana_strategy_comparison_engine import (
    build_classifier
)

from model_preprocessing_pipeline import (
    prepare_training_data
)

from asana_inference_engine import (
    AsanaInferenceEngine,
    ARTIFACT_VERSION,
    require
)

from compare_asana_cv_performance import (
    relative_path,
    sha256_file,
    read_json,
    write_json,
    merge_registry,
    verify_hash_registry
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

PREVIOUS_DIR = (

    PROJECT_ROOT

    / "results/reports/asana/validation"
)

OUTPUT_DIR = (

    PROJECT_ROOT

    / "results/reports/asana/serialization"
)

MODEL_DIR = (

    PROJECT_ROOT

    / "models/asana"
)

MODEL_PATH = (

    MODEL_DIR

    / "asana_candidate_SC001.joblib"
)

SUMMARY_PATH = (

    OUTPUT_DIR

    / "asana_serialization_summary.json"
)

HANDOVER_PATH = (

    OUTPUT_DIR

    / "asana_serialization_handover.json"
)

RANDOM_STATE = 42

MAXIMUM_THREADS = 2


# ============================================================
# 2. OUTPUT UTILITIES
# ============================================================

def save_csv(filename, frame, registry):

    path = OUTPUT_DIR / filename

    temporary = path.with_suffix(".tmp")

    frame.to_csv(

        temporary,

        index=False
    )

    os.replace(temporary, path)

    registry[relative_path(path)] = sha256_file(path)

    print("[SAVED]", filename)


def software_environment():

    return {

        "python":
            platform.python_version(),

        "numpy":
            np.__version__,

        "pandas":
            pd.__version__,

        "scikit_learn":
            sklearn.__version__,

        "joblib":
            joblib.__version__
    }


# ============================================================
# 3. VERIFY PHASE 10.12
# ============================================================

def verify_previous_phase():

    summary_path = (

        PREVIOUS_DIR

        / "asana_validation_summary.json"
    )

    handover_path = (

        PREVIOUS_DIR

        / "asana_validation_handover.json"
    )

    candidate_path = (

        PREVIOUS_DIR

        / "asana_validation_candidate_registry.json"
    )

    previous = read_json(summary_path)

    handover = read_json(handover_path)

    candidate = read_json(candidate_path)

    checks = {

        "Correct previous phase":

            previous["phase"] == "10.12",

        "Validation completed":

            previous["shortlist_validation_completed"],

        "Ready for Phase 10.13":

            previous["ready_for_phase_10_13"],

        "Correct handover destination":

            handover["destination_phase"] == "10.13",

        "Handover ready":

            handover["ready_for_phase_10_13"],

        "Training records":

            previous["training_records"] == 4515,

        "Validation records":

            previous["validation_records"] == 975,

        "Three validated experiments":

            previous["validated_experiments"] == 3,

        "Three classifier fits":

            previous["classifier_fits_completed"] == 3,

        "Selected candidate":

            previous["selected_candidate_id"] == "SC001",

        "Consistent candidate identity":

            previous["selected_candidate_id"]

            == handover["selected_candidate_id"]

            == candidate["selected_candidate_id"],

        "Consistent candidate configuration":

            handover["selected_candidate_configuration"]

            == candidate["selected_candidate_configuration"],

        "Independent accuracy verified":

            previous["independent_accuracy_verified"],

        "Independent Macro F1 verified":

            previous["independent_macro_f1_verified"],

        "Independent balanced accuracy verified":

            previous["independent_balanced_accuracy_verified"],

        "Complete validation predictions":

            previous["validation_predictions_complete"],

        "Training-only preprocessing":

            previous["preprocessing_fitted_on_training_only"],

        "Training-only imbalance handling":

            previous["imbalance_handling_on_training_only"],

        "Zero group leakage":

            previous["group_leakage"] == 0,

        "Validation excluded from classifier fitting":

            not previous["validation_used_for_classifier_fitting"],

        "Validation excluded from preprocessing fitting":

            not previous[
                "validation_used_for_preprocessing_fitting"
            ],

        "No test analysis":

            previous["test_records_analyzed"] == 0,

        "No test selection":

            not previous["test_used_for_model_selection"],

        "No final model previously frozen":

            not previous["final_model_selected"],

        "No previous permanent models":

            previous["permanent_models_saved"] == 0,

        "Protected artifacts unchanged":

            previous["protected_artifacts_unchanged"]
    }

    print("\nPREVIOUS PHASE VERIFICATION")

    for name, condition in checks.items():

        require(

            condition,

            f"Previous phase check failed: {name}"
        )

        print("[PASS]", name)

    protected = {}

    for registry in [

        handover["protected_artifact_sha256"],

        handover["source_code_sha256"],

        handover["validation_report_sha256"],

        previous["source_code_sha256"],

        previous["output_report_sha256"]
    ]:

        merge_registry(protected, registry)

    merge_registry(

        protected,

        {

            relative_path(summary_path):

                sha256_file(summary_path),

            relative_path(handover_path):

                sha256_file(handover_path),

            relative_path(candidate_path):

                sha256_file(candidate_path)
        }
    )

    count = verify_hash_registry(protected)

    print("[PASS] Protected artifacts:", count)

    return (

        previous,

        handover,

        candidate,

        protected,

        len(checks)
    )


# ============================================================
# 4. REPRODUCE PREVIOUS VALIDATION PREDICTIONS
# ============================================================

def load_reference_predictions(validation):

    path = (

        PREVIOUS_DIR

        / "validation_predictions.csv"
    )

    reference = pd.read_csv(path)

    reference = reference.loc[

        reference["experiment_id"] == "SC001"

    ].sort_values(

        "row_index"

    ).reset_index(drop=True)

    require(
        len(reference) == 975,
        "Incomplete SC001 validation predictions."
    )

    require(
        reference["row_index"].is_unique,
        "Duplicate reference predictions."
    )

    require(

        reference["split"].eq("validation").all(),

        "Incorrect reference prediction partition."
    )

    metadata = validation["metadata"]

    expected = {

        "row_index":
            metadata["row_index"].to_numpy(),

        "sha256":
            metadata["sha256"].to_numpy(),

        "similarity_group_id":
            validation["groups"],

        "actual_id":
            validation["y"],

        "available_features":
            validation["available_features"]
    }

    for column, values in expected.items():

        require(

            np.array_equal(

                reference[column].astype(str).to_numpy(),

                np.asarray(values).astype(str)
            ),

            f"Reference identity mismatch: {column}"
        )

    return reference


# ============================================================
# 5. SYNTHETIC INFERENCE TESTS
# ============================================================

def run_inference_tests(engine, validation):

    rows = []

    def record(name, condition, description):

        require(
            condition,
            f"Inference test failed: {name}"
        )

        rows.append({

            "test_name":
                name,

            "status":
                "PASS",

            "description":
                description
        })

        print("[PASS]", name)

    X = validation["X"]

    available = validation["available_features"]

    eligible_index = int(

        np.flatnonzero(available > 0)[0]
    )

    valid = X[eligible_index].copy()

    # Test 1: Single-record inference.

    single = engine.predict_one(valid)

    record(

        "single_record_prediction",

        not single["abstained"]

        and 0 <= single["predicted_id"] < 10,

        "Valid record produces an asana prediction."
    )

    # Test 2: Class probability normalization.

    record(

        "probability_normalization",

        np.isclose(

            sum(single["class_probabilities"].values()),

            1.0,

            atol=1e-7
        ),

        "Ten class probabilities sum to one."
    )

    # Test 3: Zero-feature abstention.

    zero = np.concatenate([

        np.full(125, np.nan),

        np.zeros(125)
    ])

    result = engine.predict_one(zero)

    record(

        "zero_feature_abstention",

        result["abstained"]

        and result["predicted_id"] == -1

        and result["confidence"] is None

        and result["class_probabilities"] is None,

        "Completely missing geometry causes abstention."
    )

    # Test 4: No classifier invocation on zero features.

    zero_batch = engine.predict_batch(

        np.stack([zero, zero])
    )

    record(

        "zero_feature_classifier_bypass",

        zero_batch["classifier_prediction_calls"] == 0

        and zero_batch["abstained_records"] == 2,

        "Ineligible inputs bypass the classifier."
    )

    # Test 5: Mixed eligible and ineligible records.

    mixed = engine.predict_batch(

        np.stack([valid, zero])
    )

    record(

        "mixed_batch_abstention",

        mixed["covered_records"] == 1

        and mixed["abstained_records"] == 1

        and mixed["predicted_ids"][1] == -1,

        "Batch inference preserves individual eligibility."
    )

    # Test 6: Single versus batch equivalence.

    record(

        "single_batch_equivalence",

        mixed["predicted_ids"][0]

        == single["predicted_id"],

        "Single and batch predictions agree."
    )

    # Test 7: Minimum one available feature.

    partial = zero.copy()

    observed_index = int(

        np.flatnonzero(

            np.isfinite(valid[:125])
        )[0]
    )

    partial[observed_index] = valid[observed_index]

    partial[125 + observed_index] = 1

    partial_result = engine.predict_one(partial)

    record(

        "minimum_feature_eligibility",

        not partial_result["abstained"]

        and partial_result["available_features"] == 1,

        "Frozen minimum-feature gate is preserved."
    )

    # This test verifies software behavior only.
    # It does not establish reliable recognition from one feature.

    # Test 8: Probability-free inference.

    direct = engine.predict_batch(

        valid,

        include_probabilities=False
    )

    record(

        "probability_free_prediction",

        direct["probabilities"] is None

        and direct["predicted_ids"][0]

        == single["predicted_id"],

        "Direct classifier prediction matches probability argmax."
    )

    # Test 9: Correctly ordered DataFrame.

    frame = pd.DataFrame(

        valid.reshape(1, -1),

        columns=engine.predictor_names
    )

    frame_result = engine.predict_one(frame)

    record(

        "dataframe_inference",

        frame_result["predicted_id"]

        == single["predicted_id"],

        "Named input columns preserve feature ordering."
    )

    # Invalid input rejection tests.

    def expect_rejection(name, value):

        rejected = False

        try:

            engine.predict_batch(value)

        except (RuntimeError, ValueError, TypeError):

            rejected = True

        record(

            name,

            rejected,

            "Malformed inference input is rejected."
        )

    expect_rejection(

        "incorrect_input_dimension",

        np.zeros(249)
    )

    expect_rejection(

        "empty_input",

        np.empty((0, 250))
    )

    invalid_mask = valid.copy()

    invalid_mask[125] = 2

    expect_rejection(

        "nonbinary_availability_mask",

        invalid_mask
    )

    inconsistent = valid.copy()

    inconsistent[125 + observed_index] = 0

    expect_rejection(

        "inconsistent_geometry_mask",

        inconsistent
    )

    infinite = valid.copy()

    infinite[observed_index] = np.inf

    expect_rejection(

        "infinite_geometry_value",

        infinite
    )

    expect_rejection(

        "incorrect_dataframe_feature_order",

        frame.iloc[:, ::-1]
    )

    return pd.DataFrame(rows)


# ============================================================
# 6. LIGHTWEIGHT INFERENCE BENCHMARK
# ============================================================

def benchmark_inference(engine, validation):

    eligible_indices = np.flatnonzero(

        validation["available_features"] > 0
    )

    require(

        len(eligible_indices) > 0,

        "No eligible benchmark records."
    )

    sample = validation["X"][eligible_indices[:1]]

    batch = validation["X"][eligible_indices[:32]]

    # Warm-up calls.

    engine.predict_batch(sample)

    engine.predict_batch(batch)

    rows = []

    for name, X, repetitions in [

        ("single_record", sample, 20),

        ("batch_32", batch, 10)
    ]:

        for repetition in range(1, repetitions + 1):

            start = time.perf_counter()

            result = engine.predict_batch(X)

            elapsed_ms = (

                time.perf_counter() - start

            ) * 1000

            rows.append({

                "benchmark":
                    name,

                "repetition":
                    repetition,

                "records":
                    len(X),

                "elapsed_ms":
                    elapsed_ms,

                "milliseconds_per_record":
                    elapsed_ms / len(X),

                "covered_records":
                    result["covered_records"]
            })

    frame = pd.DataFrame(rows)

    summary = frame.groupby(

        "benchmark",

        as_index=False

    ).agg(

        repetitions=("repetition", "count"),

        records_per_call=("records", "first"),

        mean_elapsed_ms=("elapsed_ms", "mean"),

        median_elapsed_ms=("elapsed_ms", "median"),

        p95_elapsed_ms=(

            "elapsed_ms",

            lambda values: np.percentile(values, 95)
        ),

        mean_ms_per_record=(

            "milliseconds_per_record",

            "mean"
        )
    )

    return frame, summary


# ============================================================
# 7. MAIN IMPLEMENTATION
# ============================================================

def main():

    print("=" * 75)

    print("PHASE 10.13: CANDIDATE MODEL SERIALIZATION")

    print("=" * 75)

    require(

        not SUMMARY_PATH.exists(),

        "Phase 10.13 already completed. "
        "Existing completed artifacts will not be overwritten."
    )

    (

        previous,

        previous_handover,

        candidate,

        protected,

        previous_check_count

    ) = verify_previous_phase()

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    MODEL_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    class_names = previous_handover["class_names"]

    specification = dict(

        candidate["selected_candidate_configuration"]
    )

    require(

        specification["experiment_id"] == "SC001",

        "Unexpected candidate experiment."
    )

    require(

        specification["family"] == "HGB"

        and specification["pipeline_id"] == "P02"

        and specification["imbalance_strategy"]

        == "balanced_weights",

        "Unexpected selected candidate configuration."
    )

    # --------------------------------------------------------
    # Load training and validation partitions only
    # --------------------------------------------------------

    loader = ModelReadyDatasetLoader(

        verify_integrity=True,

        require_registry=True
    )

    training = loader.load(

        task="asana",

        split="train"
    )

    validation = loader.load(

        task="asana",

        split="validation"
    )

    validation_engine = AsanaValidationEngine(

        loader=loader,

        class_names=class_names
    )

    validation_engine.validate_datasets(

        training,

        validation
    )

    reference = load_reference_predictions(validation)

    reference_predictions = reference[

        "predicted_id"

    ].to_numpy(dtype=np.int64)

    source_hashes = {

        relative_path(path):

            sha256_file(path)

        for path in [

            PROJECT_ROOT

            / "src/asana_inference_engine.py",

            PROJECT_ROOT

            / "src/serialize_asana_candidate.py"
        ]
    }

    environment = software_environment()

    classifier_fits_this_run = 0

    preprocessing_fits_this_run = 0

    resumed_model = False

    # --------------------------------------------------------
    # Reuse a compatible interrupted-run artifact if available
    # --------------------------------------------------------

    if MODEL_PATH.is_file():

        engine = AsanaInferenceEngine.load(MODEL_PATH)

        bundle = engine.bundle

        require(

            bundle["source_code_sha256"] == source_hashes,

            "Existing candidate source signature mismatch."
        )

        require(

            bundle["protected_artifact_sha256"] == protected,

            "Existing candidate data signature mismatch."
        )

        require(

            bundle["candidate_configuration"] == specification,

            "Existing candidate configuration mismatch."
        )

        require(

            bundle["software_environment"] == environment,

            "Existing candidate software environment mismatch."
        )

        fit_time = bundle["fit_time_seconds"]

        preprocessing_time = bundle[

            "preprocessing_time_seconds"
        ]

        resumed_model = True

        print("[RESUMED] Existing compatible candidate artifact.")

    else:

        # ----------------------------------------------------
        # Fit preprocessing once using training data
        # ----------------------------------------------------

        prepared, cache_hit = (

            validation_engine.prepare_datasets(

                training,

                validation,

                "P02"
            )
        )

        preprocessing_fits_this_run = 1

        preprocessing_time = prepared[

            "preprocessing_time_seconds"
        ]

        balanced = prepare_training_data(

            prepared["X_train"],

            training["y"],

            strategy="balanced_weights",

            random_state=RANDOM_STATE
        )

        require(

            len(balanced["y"]) == 4515,

            "Unexpected training resampling."
        )

        require(

            np.array_equal(

                balanced["y"],

                training["y"]
            ),

            "Training target ordering changed."
        )

        weights = balanced["sample_weight"]

        require(

            weights is not None

            and len(weights) == 4515

            and np.isfinite(weights).all()

            and np.all(weights > 0),

            "Invalid balanced sample weights."
        )

        classifier = build_classifier(

            "HGB",

            specification
        )

        expected_parameters = specification[

            "resolved_classifier_parameters"
        ]

        actual_parameters = classifier.get_params(

            deep=False
        )

        require(

            actual_parameters == expected_parameters,

            "Resolved classifier parameters changed."
        )

        print("\nFITTING SELECTED SC001 CLASSIFIER")

        with threadpool_limits(

            limits=MAXIMUM_THREADS
        ):

            start = time.perf_counter()

            classifier.fit(

                balanced["X"],

                balanced["y"],

                sample_weight=weights
            )

            fit_time = time.perf_counter() - start

        classifier_fits_this_run = 1

        require(

            classifier.n_iter_ == specification["max_iter"],

            "Unexpected boosting iteration count."
        )

        # ----------------------------------------------------
        # Create reusable serialized bundle
        # ----------------------------------------------------

        bundle = {

            "artifact_version":
                ARTIFACT_VERSION,

            "artifact_status":
                "validation_selected_candidate",

            "created_at_utc":

                datetime.now(timezone.utc).isoformat(),

            "task":
                "asana",

            "experiment_id":
                "SC001",

            "family":
                "HGB",

            "pipeline_id":
                "P02",

            "imbalance_strategy":
                "balanced_weights",

            "classifier":
                classifier,

            "preprocessing_pipeline":
                prepared["pipeline"],

            "class_names":
                list(class_names),

            "raw_predictor_names":

                list(training["predictor_names"]),

            "transformed_feature_names":

                list(prepared["feature_names"]),

            "minimum_available_features":
                1,

            "training_records":
                4515,

            "validation_records":
                975,

            "random_state":
                RANDOM_STATE,

            "maximum_threads":
                MAXIMUM_THREADS,

            "candidate_configuration":
                specification,

            "validation_reference_metrics":

                candidate["selected_candidate"],

            "fit_time_seconds":
                fit_time,

            "preprocessing_time_seconds":
                preprocessing_time,

            "software_environment":
                environment,

            "source_code_sha256":
                source_hashes,

            "protected_artifact_sha256":
                protected,

            "test_records_analyzed":
                0,

            "final_model_frozen":
                False
        }

        engine = AsanaInferenceEngine(bundle)

    # --------------------------------------------------------
    # Verify inference before serialization
    # --------------------------------------------------------

    before = engine.predict_batch(

        validation["X"]
    )

    require(

        np.array_equal(

            before["predicted_ids"],

            reference_predictions
        ),

        "Refitted SC001 does not reproduce Phase 10.12 predictions."
    )

    print("[PASS] All 975 historical predictions reproduced.")

    # --------------------------------------------------------
    # Serialize once using atomic file replacement
    # --------------------------------------------------------

    serialization_time = 0.0

    if not resumed_model:

        temporary = MODEL_PATH.with_suffix(".tmp")

        start = time.perf_counter()

        joblib.dump(

            bundle,

            temporary,

            compress=3
        )

        os.replace(

            temporary,

            MODEL_PATH
        )

        serialization_time = (

            time.perf_counter() - start
        )

        print("[SAVED]", MODEL_PATH.name)

    model_hash = sha256_file(MODEL_PATH)

    model_size = MODEL_PATH.stat().st_size

    require(

        model_size > 0,

        "Serialized model is empty."
    )

    # --------------------------------------------------------
    # Reload model and verify exact predictions
    # --------------------------------------------------------

    start = time.perf_counter()

    reloaded = AsanaInferenceEngine.load(

        MODEL_PATH,

        expected_sha256=model_hash
    )

    model_loading_time = (

        time.perf_counter() - start
    )

    after = reloaded.predict_batch(

        validation["X"]
    )

    require(

        np.array_equal(

            before["predicted_ids"],

            after["predicted_ids"]
        ),

        "Predictions changed after serialization."
    )

    require(

        np.allclose(

            before["probabilities"],

            after["probabilities"],

            rtol=0,

            atol=0,

            equal_nan=True
        ),

        "Probabilities changed after serialization."
    )

    require(

        np.array_equal(

            after["predicted_ids"],

            reference_predictions
        ),

        "Reloaded model differs from historical validation."
    )

    require(

        np.array_equal(

            after["available_features"],

            validation["available_features"]
        ),

        "Inference availability count mismatch."
    )

    require(

        np.array_equal(

            after["abstained"],

            validation["available_features"] == 0
        ),

        "Inference abstention mismatch."
    )

    print("[PASS] Exact prediction reproducibility.")

    print("[PASS] Exact probability reproducibility.")

    # --------------------------------------------------------
    # Independent metric verification
    # --------------------------------------------------------

    metrics = independent_metrics(

        validation["y"],

        after["predicted_ids"],

        len(class_names)
    )

    historical_metrics = candidate["selected_candidate"]

    for name, value in metrics.items():

        require(

            np.isclose(

                value,

                historical_metrics[name],

                rtol=1e-7,

                atol=1e-9
            ),

            f"Reproduced metric mismatch: {name}"
        )

    print("[PASS] Historical validation metrics reproduced.")

    # --------------------------------------------------------
    # Synthetic inference tests
    # --------------------------------------------------------

    print("\nINFERENCE VERIFICATION TESTS")

    inference_tests = run_inference_tests(

        reloaded,

        validation
    )

    # --------------------------------------------------------
    # Lightweight benchmark
    # --------------------------------------------------------

    benchmark, benchmark_summary = benchmark_inference(

        reloaded,

        validation
    )

    # --------------------------------------------------------
    # Build validation reproducibility report
    # --------------------------------------------------------

    predictions = reference.copy()

    predictions = predictions.rename(columns={

        "predicted_id":

            "historical_predicted_id",

        "predicted_asana":

            "historical_predicted_asana"
    })

    predictions["before_serialization_id"] = (

        before["predicted_ids"]
    )

    predictions["after_serialization_id"] = (

        after["predicted_ids"]
    )

    predictions["predicted_asana"] = (

        after["predicted_asanas"]
    )

    predictions["confidence"] = after["confidence"]

    predictions["historical_prediction_match"] = (

        predictions["historical_predicted_id"]

        == predictions["after_serialization_id"]
    )

    predictions["serialization_prediction_match"] = (

        predictions["before_serialization_id"]

        == predictions["after_serialization_id"]
    )

    predictions["abstained"] = after["abstained"]

    probabilities = pd.DataFrame(

        after["probabilities"],

        columns=[

            f"probability_{class_name}"

            for class_name in class_names
        ]
    )

    probabilities.insert(

        0,

        "row_index",

        reference["row_index"].to_numpy()
    )

    probabilities.insert(

        1,

        "sha256",

        reference["sha256"].to_numpy()
    )

    probabilities.insert(

        2,

        "abstained",

        after["abstained"]
    )

    feature_names = bundle[

        "transformed_feature_names"
    ]

    features = pd.DataFrame({

        "feature_index":

            np.arange(len(feature_names)),

        "feature_name":

            feature_names
    })

    # --------------------------------------------------------
    # Artifact information
    # --------------------------------------------------------

    artifact_information = pd.DataFrame([{

        "experiment_id":
            "SC001",

        "model_path":
            relative_path(MODEL_PATH),

        "model_sha256":
            model_hash,

        "model_size_bytes":
            model_size,

        "model_size_kib":
            model_size / 1024,

        "raw_predictors":
            250,

        "transformed_predictors":
            125,

        "fit_time_seconds":
            fit_time,

        "preprocessing_time_seconds":
            preprocessing_time,

        "serialization_time_this_run_seconds":
            serialization_time,

        "model_loading_time_seconds":
            model_loading_time,

        "validation_inference_time_seconds":

            after["inference_time_seconds"],

        **metrics
    }])

    # --------------------------------------------------------
    # Final verification
    # --------------------------------------------------------

    checks = {

        "Classifier fit budget":

            classifier_fits_this_run <= 1,

        "Exactly one candidate fitted or resumed":

            classifier_fits_this_run + int(resumed_model) == 1,

        "Complete validation predictions":

            len(predictions) == 975,

        "Historical prediction agreement":

            predictions["historical_prediction_match"].all(),

        "Serialization prediction agreement":

            predictions["serialization_prediction_match"].all(),

        "Complete probability report":

            len(probabilities) == 975,

        "Correct transformed feature count":

            len(features) == 125,

        "All inference tests passed":

            inference_tests["status"].eq("PASS").all(),

        "Fifteen inference tests":

            len(inference_tests) == 15,

        "Thirty benchmark measurements":

            len(benchmark) == 30,

        "Two benchmark configurations":

            len(benchmark_summary) == 2,

        "Model file integrity":

            sha256_file(MODEL_PATH) == model_hash
    }

    print("\nFINAL VERIFICATION")

    for name, condition in checks.items():

        require(

            condition,

            f"Final verification failed: {name}"
        )

        print("[PASS]", name)

    protected_count = verify_hash_registry(

        protected
    )

    # --------------------------------------------------------
    # Save CSV reports
    # --------------------------------------------------------

    reports = {

        "serialization_prediction_verification.csv":
            predictions,

        "serialization_class_probabilities.csv":
            probabilities,

        "serialization_feature_schema.csv":
            features,

        "serialization_inference_tests.csv":
            inference_tests,

        "serialization_latency_measurements.csv":
            benchmark,

        "serialization_latency_summary.csv":
            benchmark_summary,

        "serialization_artifact_information.csv":
            artifact_information
    }

    output_hashes = {}

    for filename, frame in reports.items():

        save_csv(

            filename,

            frame,

            output_hashes
        )

    # --------------------------------------------------------
    # Save model metadata
    # --------------------------------------------------------

    metadata_path = (

        OUTPUT_DIR

        / "asana_candidate_metadata.json"
    )

    metadata = {

        "artifact_version":
            ARTIFACT_VERSION,

        "artifact_status":
            "validation_selected_candidate",

        "experiment_id":
            "SC001",

        "model_path":
            relative_path(MODEL_PATH),

        "model_sha256":
            model_hash,

        "model_size_bytes":
            model_size,

        "family":
            "HGB",

        "pipeline_id":
            "P02",

        "imbalance_strategy":
            "balanced_weights",

        "candidate_configuration":
            specification,

        "class_names":
            list(class_names),

        "raw_predictor_names":
            bundle["raw_predictor_names"],

        "transformed_feature_names":
            feature_names,

        "minimum_available_features":
            1,

        "validation_metrics":
            metrics,

        "software_environment":
            environment,

        "probabilities_calibrated":
            False,

        "test_evaluation_completed":
            False,

        "final_model_frozen":
            False
    }

    write_json(metadata_path, metadata)

    output_hashes[

        relative_path(metadata_path)

    ] = sha256_file(metadata_path)

    # --------------------------------------------------------
    # Phase 10.14 handover
    # --------------------------------------------------------

    handover = {

        "source_phase":
            "10.13",

        "destination_phase":
            "10.14",

        "task":
            "asana",

        "selected_candidate_id":
            "SC001",

        "selected_candidate_configuration":
            specification,

        "class_names":
            list(class_names),

        "class_count":
            10,

        "raw_predictors":
            250,

        "transformed_predictors":
            125,

        "minimum_available_features":
            1,

        "training_records":
            4515,

        "validation_records":
            975,

        "model_path":
            relative_path(MODEL_PATH),

        "model_sha256":
            model_hash,

        "model_size_bytes":
            model_size,

        "model_metadata_path":
            relative_path(metadata_path),

        "validation_metrics":
            metrics,

        "historical_predictions_reproduced":
            True,

        "serialization_predictions_reproduced":
            True,

        "serialization_probabilities_reproduced":
            True,

        "inference_tests_passed":
            len(inference_tests),

        "software_environment":
            environment,

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_hashes,

        "serialization_report_sha256":
            dict(output_hashes),

        "model_artifact_sha256": {

            relative_path(MODEL_PATH):
                model_hash
        },

        "test_model_selection_allowed":
            False,

        "final_model_frozen":
            False,

        "candidate_serialization_completed":
            True,

        "ready_for_phase_10_14":
            True
    }

    write_json(

        HANDOVER_PATH,

        handover
    )

    output_hashes[

        relative_path(HANDOVER_PATH)

    ] = sha256_file(HANDOVER_PATH)

    # --------------------------------------------------------
    # Completion summary
    # --------------------------------------------------------

    summary = {

        "phase":
            "10.13",

        "phase_name":
            "Candidate Model Serialization and Inference Verification",

        "created_at_utc":

            datetime.now(timezone.utc).isoformat(),

        "previous_phase_checks_total":
            previous_check_count,

        "previous_phase_checks_passed":
            previous_check_count,

        "report_checks_total":
            len(checks),

        "report_checks_passed":
            len(checks),

        "selected_candidate_id":
            "SC001",

        "classifier_family":
            "HGB",

        "pipeline_id":
            "P02",

        "imbalance_strategy":
            "balanced_weights",

        "training_records":
            4515,

        "validation_records":
            975,

        "asana_classes":
            10,

        "raw_predictors":
            250,

        "transformed_predictors":
            125,

        "predictor_reduction_percentage":
            50.0,

        "classifier_fits_expected":
            1,

        "classifier_fits_completed":
            1,

        "classifier_fits_this_run":
            classifier_fits_this_run,

        "preprocessing_fits_this_run":
            preprocessing_fits_this_run,

        "resumed_serialized_model":
            resumed_model,

        "additional_cv_fits":
            0,

        "maximum_parallel_workers":
            2,

        "models_serialized":
            1,

        "model_path":
            relative_path(MODEL_PATH),

        "model_sha256":
            model_hash,

        "model_size_bytes":
            model_size,

        "model_size_kib":
            model_size / 1024,

        "validation_predictions_verified":
            975,

        "historical_prediction_matches":

            int(

                predictions[

                    "historical_prediction_match"

                ].sum()
            ),

        "serialization_prediction_matches":

            int(

                predictions[

                    "serialization_prediction_match"

                ].sum()
            ),

        "historical_prediction_agreement":
            1.0,

        "serialization_prediction_agreement":
            1.0,

        "serialization_probabilities_identical":
            True,

        "validation_abstained_records":

            after["abstained_records"],

        "validation_metrics":
            metrics,

        "inference_tests_total":
            len(inference_tests),

        "inference_tests_passed":
            len(inference_tests),

        "benchmark_measurements":
            len(benchmark),

        "benchmark_summary":

            benchmark_summary.to_dict("records"),

        "fit_time_seconds":
            fit_time,

        "preprocessing_time_seconds":
            preprocessing_time,

        "serialization_time_this_run_seconds":
            serialization_time,

        "model_loading_time_seconds":
            model_loading_time,

        "group_leakage":
            0,

        "validation_used_for_fitting":
            False,

        "test_records_analyzed":
            0,

        "test_used_for_model_selection":
            False,

        "preprocessing_fitted_on_training_only":
            True,

        "imbalance_handling_on_training_only":
            True,

        "primary_records_removed":
            0,

        "probabilities_calibrated":
            False,

        "final_model_frozen":
            False,

        "protected_artifacts_verified":
            protected_count,

        "protected_artifacts_unchanged":
            True,

        "csv_reports_generated":
            len(reports),

        "json_reports_generated":
            3,

        "software_environment":
            environment,

        "source_code_sha256":
            source_hashes,

        "output_report_sha256":
            output_hashes,

        "model_artifact_sha256": {

            relative_path(MODEL_PATH):
                model_hash
        },

        "candidate_serialization_completed":
            True,

        "ready_for_phase_10_14":
            True
    }

    # Completion summary written last.

    write_json(

        SUMMARY_PATH,

        summary
    )

    print("\n" + "=" * 75)

    print("PHASE 10.13 COMPLETED SUCCESSFULLY")

    print("Serialized candidate: SC001")

    print("Model path:", MODEL_PATH)

    print("Model size (KiB):", round(model_size / 1024, 2))

    print("Historical prediction agreement: 975/975")

    print("Serialization prediction agreement: 975/975")

    print("Probability reproducibility: EXACT")

    print("Inference tests:", len(inference_tests))

    print("Classifier fits this run:", classifier_fits_this_run)

    print("Validation Macro F1:", metrics["full_macro_f1"])

    print("Test records analyzed: 0")

    print("\nINFERENCE BENCHMARK")

    print(benchmark_summary.to_string(index=False))

    print("\nREADY FOR PHASE 10.14")

    print("=" * 75)


if __name__ == "__main__":

    main()
