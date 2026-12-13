
"""
Phase 10.12: Shortlisted asana model validation.

Maximum classifier fits: 3.
Training partition: 4515 records.
Validation partition: 975 records.
Test partition: untouched.
"""

import os
import json
import pickle
import hashlib

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from model_ready_dataset import (
    ModelReadyDatasetLoader
)

from compare_asana_cv_performance import (

    relative_path,

    sha256_file,

    read_json,

    write_json,

    make_json_safe,

    merge_registry,

    verify_hash_registry
)

from asana_validation_engine import (

    require,

    independent_metrics,

    AsanaValidationEngine,

    rank_validation_candidates
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

ASANA_REPORTS = (

    PROJECT_ROOT

    / "results/reports/asana"
)

PREVIOUS_DIR = (

    ASANA_REPORTS

    / "cv_comparison"
)

OUTPUT_DIR = (

    ASANA_REPORTS

    / "validation"
)

CHECKPOINT_DIR = (

    OUTPUT_DIR

    / "checkpoints"
)

SUMMARY_PATH = (

    OUTPUT_DIR

    / "asana_validation_summary.json"
)

HANDOVER_PATH = (

    OUTPUT_DIR

    / "asana_validation_handover.json"
)


# ============================================================
# 2. OUTPUT UTILITIES
# ============================================================

def save_csv(filename, frame, registry, index=False):

    path = OUTPUT_DIR / filename

    temporary = path.with_suffix(".tmp")

    frame.to_csv(

        temporary,

        index=index
    )

    os.replace(
        temporary,
        path
    )

    registry[relative_path(path)] = sha256_file(
        path
    )

    print("[SAVED]", filename)


def save_checkpoint(path, payload):

    temporary = path.with_suffix(".tmp")

    with temporary.open("wb") as file:

        pickle.dump(

            payload,

            file,

            protocol=pickle.HIGHEST_PROTOCOL
        )

    os.replace(
        temporary,
        path
    )


def build_checkpoint_signature(

    protected,

    source_hashes,

    shortlist_registry
):

    payload = {

        "protected_artifacts":
            protected,

        "source_hashes":
            source_hashes,

        "shortlist_registry":
            shortlist_registry,

        "software": {

            "numpy":
                np.__version__,

            "pandas":
                pd.__version__,

            "scikit_learn":
                sklearn.__version__
        }
    }

    encoded = json.dumps(

        make_json_safe(payload),

        sort_keys=True,

        allow_nan=False

    ).encode("utf-8")

    return hashlib.sha256(
        encoded
    ).hexdigest()


# ============================================================
# 3. VERIFY PHASE 10.11
# ============================================================

def verify_previous_phase():

    summary_path = (

        PREVIOUS_DIR

        / "asana_cv_comparison_summary.json"
    )

    handover_path = (

        PREVIOUS_DIR

        / "asana_cv_comparison_handover.json"
    )

    shortlist_path = (

        PREVIOUS_DIR

        / "asana_cv_shortlist_registry.json"
    )

    previous = read_json(summary_path)

    handover = read_json(handover_path)

    shortlist = read_json(shortlist_path)

    checks = {

        "Correct previous phase":

            previous["phase"] == "10.11",

        "CV comparison completed":

            previous["cv_comparison_completed"],

        "Ready for Phase 10.12":

            previous["ready_for_phase_10_12"],

        "Correct handover destination":

            handover["destination_phase"] == "10.12",

        "Handover ready":

            handover["ready_for_phase_10_12"],

        "Training records":

            previous["training_records"] == 4515,

        "Asana classes":

            previous["asana_classes"] == 10,

        "Raw predictors":

            previous["raw_predictors"] == 250,

        "Frozen CV folds":

            previous["cv_folds"] == 5,

        "Independent CV verification":

            previous["independent_cv_metrics_verified"],

        "Frozen CV assignments verified":

            previous["frozen_cv_assignments_verified"],

        "No additional previous fits":

            previous["additional_classifier_fits"] == 0,

        "Three shortlisted models":

            previous["shortlist_size"] == 3,

        "Shortlist remains provisional":

            shortlist["selection_status"] == "provisional",

        "Shortlist identity":

            previous["shortlisted_experiment_ids"]

            == handover["shortlisted_experiment_ids"]

            == shortlist["shortlisted_experiment_ids"],

        "Zero group leakage":

            previous["group_leakage"] == 0,

        "Validation not previously analyzed":

            previous["validation_records_analyzed"] == 0,

        "Test not previously analyzed":

            previous["test_records_analyzed"] == 0,

        "No previous final model":

            not previous["final_model_selected"],

        "No previous final hyperparameters":

            not previous["final_hyperparameters_selected"],

        "No permanent models":

            previous["permanent_models_saved"] == 0,

        "Test selection disabled":

            not handover["test_model_selection_allowed"],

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

        handover["cv_comparison_report_sha256"],

        previous["source_code_sha256"],

        previous["output_report_sha256"]
    ]:

        merge_registry(
            protected,
            registry
        )

    merge_registry(

        protected,

        {

            relative_path(summary_path):

                sha256_file(summary_path),

            relative_path(handover_path):

                sha256_file(handover_path),

            relative_path(shortlist_path):

                sha256_file(shortlist_path)
        }
    )

    protected_count = verify_hash_registry(
        protected
    )

    print(
        "[PASS] Protected artifacts:",
        protected_count
    )

    return (

        previous,

        handover,

        shortlist,

        protected,

        len(checks)
    )


# ============================================================
# 4. VERIFY VALIDATION RESULT
# ============================================================

def validate_result(

    result,

    validation,

    class_names,

    specification
):

    summary = result["summary"]

    predictions = result["predictions"]

    experiment_id = specification[
        "experiment_id"
    ]

    require(
        summary["experiment_id"] == experiment_id,
        "Checkpoint experiment identity mismatch."
    )

    require(
        summary["pipeline_id"]
        == specification["pipeline_id"],
        "Checkpoint pipeline mismatch."
    )

    require(
        summary["imbalance_strategy"]
        == specification["imbalance_strategy"],
        "Checkpoint imbalance mismatch."
    )

    require(
        len(predictions) == 975,
        "Incomplete validation predictions."
    )

    require(
        predictions["experiment_id"]
        .eq(experiment_id).all(),
        "Invalid prediction experiment ID."
    )

    require(
        predictions["split"].eq("validation").all(),
        "Invalid prediction partition."
    )

    require(
        predictions["row_index"].is_unique,
        "Duplicate validation predictions."
    )

    expected = {

        "row_index":
            validation["metadata"][
                "row_index"
            ].to_numpy(),

        "sha256":
            validation["metadata"][
                "sha256"
            ].to_numpy(),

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

                predictions[column]
                .astype(str).to_numpy(),

                np.asarray(values).astype(str)
            ),

            f"Validation identity mismatch: {column}"
        )

    y_true = predictions[
        "actual_id"
    ].to_numpy(dtype=np.int64)

    y_pred = predictions[
        "predicted_id"
    ].to_numpy(dtype=np.int64)

    require(
        np.isin(
            y_pred,
            np.arange(-1, len(class_names))
        ).all(),
        "Invalid predicted labels."
    )

    require(

        np.array_equal(

            y_pred == -1,

            validation["available_features"] == 0
        ),

        "Invalid validation abstentions."
    )

    require(
        np.array_equal(

            predictions["correct"].to_numpy(),

            y_true == y_pred
        ),
        "Invalid correctness flags."
    )

    metrics = independent_metrics(

        y_true,

        y_pred,

        len(class_names)
    )

    for metric, value in metrics.items():

        require(
            np.isclose(

                summary[metric],

                value,

                rtol=1e-7,

                atol=1e-9
            ),

            f"Independent validation metric mismatch: {metric}"
        )

    require(
        len(result["per_class"]) == 10,
        "Incomplete validation per-class metrics."
    )

    require(

        len(result["selected_features"])

        == summary["predictor_count"],

        "Incomplete selected features."
    )

    require(

        result["confusion_matrix"].shape

        == (10, 11),

        "Invalid confusion matrix dimensions."
    )

    require(

        result["confusion_matrix"].sum()

        == 975,

        "Invalid confusion matrix count."
    )


# ============================================================
# 5. MAIN VALIDATION IMPLEMENTATION
# ============================================================

def main():

    print("=" * 75)

    print("PHASE 10.12: SHORTLISTED MODEL VALIDATION")

    print("=" * 75)

    require(

        not SUMMARY_PATH.exists(),

        "Phase 10.12 is already completed. "
        "Existing completed reports will not be overwritten."
    )

    (

        previous,

        previous_handover,

        shortlist,

        protected,

        previous_check_count

    ) = verify_previous_phase()

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    CHECKPOINT_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    class_names = previous_handover[
        "class_names"
    ]

    shortlist_ids = shortlist[
        "shortlisted_experiment_ids"
    ]

    registry = shortlist[
        "shortlisted_experiment_registry"
    ]

    require(
        len(shortlist_ids) == 3,
        "Expected three shortlisted candidates."
    )

    require(
        len(set(shortlist_ids)) == 3,
        "Duplicate shortlisted candidates."
    )

    require(
        set(shortlist_ids) == set(registry),
        "Shortlist registry mismatch."
    )

    cv_records = {

        row["experiment_id"]: row

        for row in shortlist[
            "shortlisted_candidates"
        ]
    }

    require(
        set(cv_records) == set(registry),
        "Incomplete CV shortlist records."
    )

    # --------------------------------------------------------
    # Load only training and validation partitions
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

    engine = AsanaValidationEngine(

        loader=loader,

        class_names=class_names
    )

    engine.validate_datasets(

        training,

        validation
    )

    validation_zero_features = int(

        np.sum(
            validation["available_features"] == 0
        )
    )

    # --------------------------------------------------------
    # Source integrity and checkpoint signature
    # --------------------------------------------------------

    source_hashes = {

        relative_path(path):

            sha256_file(path)

        for path in [

            PROJECT_ROOT

            / "src/asana_validation_engine.py",

            PROJECT_ROOT

            / "src/validate_asana_shortlist.py"
        ]
    }

    signature = build_checkpoint_signature(

        protected,

        source_hashes,

        registry
    )

    # --------------------------------------------------------
    # Validate three shortlisted configurations
    # --------------------------------------------------------

    results = {}

    resumed_experiments = 0

    validation_registry = {}

    for experiment_id in shortlist_ids:

        specification = dict(
            registry[experiment_id]
        )

        specification["experiment_id"] = experiment_id

        require(
            specification["family"] == "HGB",
            "This validation implementation expects "
            "the current three HGB shortlisted models."
        )

        checkpoint_path = (

            CHECKPOINT_DIR

            / f"{experiment_id}.pkl"
        )

        if checkpoint_path.is_file():

            # Load only trusted locally generated checkpoints.

            with checkpoint_path.open("rb") as file:

                checkpoint = pickle.load(file)

            require(
                checkpoint["signature"] == signature,
                "Stale or incompatible checkpoint: "
                f"{checkpoint_path}"
            )

            result = checkpoint["result"]

            validate_result(

                result,

                validation,

                class_names,

                specification
            )

            resumed_experiments += 1

            print("[RESUMED]", experiment_id)

        else:

            result = engine.run_experiment(

                training,

                validation,

                specification,

                cv_records[experiment_id]
            )

            validate_result(

                result,

                validation,

                class_names,

                specification
            )

            save_checkpoint(

                checkpoint_path,

                {

                    "signature":
                        signature,

                    "experiment_id":
                        experiment_id,

                    "result":
                        result
                }
            )

            print(
                "[CHECKPOINT SAVED]",
                checkpoint_path.name
            )

        results[experiment_id] = result

        validation_registry[experiment_id] = {

            **specification,

            "resolved_classifier_parameters":

                result[
                    "resolved_classifier_parameters"
                ]
        }

    # --------------------------------------------------------
    # Consolidate validation results
    # --------------------------------------------------------

    comparison = rank_validation_candidates(

        pd.DataFrame([

            result["summary"]

            for result in results.values()
        ])
    )

    predictions = pd.concat(

        [

            result["predictions"]

            for result in results.values()
        ],

        ignore_index=True
    )

    per_class = pd.concat(

        [

            result["per_class"]

            for result in results.values()
        ],

        ignore_index=True
    )

    selected_features = pd.concat(

        [

            result["selected_features"]

            for result in results.values()
        ],

        ignore_index=True
    )

    best_candidate = comparison.iloc[0].to_dict()

    best_id = best_candidate["experiment_id"]

    # --------------------------------------------------------
    # CV versus validation performance
    # --------------------------------------------------------

    cv_validation = comparison[[

        "experiment_id",

        "shortlist_rank",

        "validation_rank",

        "cv_macro_f1_mean",

        "cv_macro_f1_std",

        "full_macro_f1",

        "validation_cv_macro_f1_difference",

        "cv_balanced_accuracy_mean",

        "full_balanced_accuracy",

        "validation_cv_balanced_accuracy_difference"

    ]].copy()

    # --------------------------------------------------------
    # Prediction agreement analysis
    # --------------------------------------------------------

    prediction_agreement = []

    for i, first_id in enumerate(shortlist_ids):

        for second_id in shortlist_ids[i + 1:]:

            first = results[first_id][
                "predictions"
            ]

            second = results[second_id][
                "predictions"
            ]

            require(

                np.array_equal(

                    first["sha256"].to_numpy(),

                    second["sha256"].to_numpy()
                ),

                "Prediction agreement identity mismatch."
            )

            first_predictions = first[
                "predicted_id"
            ].to_numpy()

            second_predictions = second[
                "predicted_id"
            ].to_numpy()

            eligible = (

                validation["available_features"] > 0
            )

            agreement = (

                first_predictions

                == second_predictions
            )

            prediction_agreement.append({

                "first_experiment_id":
                    first_id,

                "second_experiment_id":
                    second_id,

                "validation_records":
                    len(agreement),

                "matching_predictions":
                    int(agreement.sum()),

                "different_predictions":
                    int((~agreement).sum()),

                "full_prediction_agreement":
                    float(agreement.mean()),

                "covered_prediction_agreement":

                    float(
                        agreement[eligible].mean()
                    )

                    if eligible.any()

                    else None,

                "identical_predictions":
                    bool(agreement.all())
            })

    agreement_frame = pd.DataFrame(
        prediction_agreement
    )

    # --------------------------------------------------------
    # Computational efficiency
    # --------------------------------------------------------

    cost = comparison[[

        "experiment_id",

        "pipeline_id",

        "predictor_count",

        "preprocessing_time_seconds",

        "fit_time_seconds",

        "prediction_time_seconds",

        "prediction_ms_per_covered_record",

        "full_macro_f1"

    ]].copy()

    cost["predictor_reduction_percentage"] = (

        100

        * (1 - cost["predictor_count"] / 250)
    )

    # --------------------------------------------------------
    # Class-wise F1 comparison
    # --------------------------------------------------------

    classwise = per_class.pivot(

        index="class_name",

        columns="experiment_id",

        values="f1"

    ).reindex(

        index=class_names,

        columns=shortlist_ids

    ).reset_index()

    # --------------------------------------------------------
    # Final report verification
    # --------------------------------------------------------

    checks = {

        "Three validation experiments":

            len(comparison) == 3,

        "Complete classifier fits":

            engine.classifier_fits

            + resumed_experiments == 3,

        "Fit budget":

            engine.classifier_fits <= 3,

        "Complete prediction rows":

            len(predictions) == 2925,

        "Complete per-class rows":

            len(per_class) == 30,

        "Complete selected features":

            len(selected_features)

            == comparison["predictor_count"].sum(),

        "Unique prediction assignments":

            not predictions.duplicated(

                ["experiment_id", "row_index"]

            ).any(),

        "Complete validation records":

            predictions.groupby(

                "experiment_id"

            ).size().eq(975).all(),

        "Correct validation abstentions":

            comparison["abstained_records"]

            .eq(validation_zero_features).all(),

        "Correct validation coverage":

            np.allclose(

                comparison["prediction_coverage"],

                (975 - validation_zero_features) / 975
            ),

        "Zero group leakage":

            comparison["group_leakage"].eq(0).all(),

        "Three paired prediction comparisons":

            len(agreement_frame) == 3,

        "Correct validation ranking":

            comparison["validation_rank"].tolist()

            == [1, 2, 3],

        "Complete candidate registry":

            set(validation_registry) == set(shortlist_ids)
    }

    print("\nFINAL REPORT VERIFICATION")

    for name, condition in checks.items():

        require(
            condition,
            f"Report check failed: {name}"
        )

        print("[PASS]", name)

    protected_count = verify_hash_registry(
        protected
    )

    # --------------------------------------------------------
    # Save CSV reports
    # --------------------------------------------------------

    reports = {

        "validation_model_comparison.csv":
            comparison,

        "validation_predictions.csv":
            predictions,

        "validation_per_class.csv":
            per_class,

        "validation_selected_features.csv":
            selected_features,

        "validation_cv_comparison.csv":
            cv_validation,

        "validation_prediction_agreement.csv":
            agreement_frame,

        "validation_computational_cost.csv":
            cost,

        "validation_classwise_f1.csv":
            classwise
    }

    output_hashes = {}

    for filename, frame in reports.items():

        save_csv(

            filename,

            frame,

            output_hashes
        )

    # Save confusion matrices.

    for experiment_id, result in results.items():

        for key in [

            "confusion_matrix",

            "normalized_confusion_matrix"
        ]:

            frame = pd.DataFrame(

                result[key],

                index=class_names,

                columns=class_names + ["Abstained"]
            )

            frame.index.name = "actual_asana"

            save_csv(

                f"{experiment_id}_{key}.csv",

                frame,

                output_hashes,

                index=True
            )

    # --------------------------------------------------------
    # Candidate selection registry
    # --------------------------------------------------------

    candidate_path = (

        OUTPUT_DIR

        / "asana_validation_candidate_registry.json"
    )

    selection_policy = [

        "full_macro_f1_descending",

        "full_balanced_accuracy_descending",

        "predictor_count_ascending",

        "shortlist_rank_ascending",

        "experiment_id_ascending"
    ]

    candidate_registry = {

        "source_phase":
            "10.12",

        "destination_phase":
            "10.13",

        "selection_status":
            "validation_selected_candidate",

        "selection_policy":
            selection_policy,

        "validated_experiment_ids":
            shortlist_ids,

        "validated_experiment_registry":
            validation_registry,

        "selected_candidate_id":
            best_id,

        "selected_candidate":
            best_candidate,

        "selected_candidate_configuration":
            validation_registry[best_id],

        "validation_ranking":
            comparison.to_dict("records"),

        "serialization_required":
            True,

        "final_model_selected":
            False,

        "test_model_selection_allowed":
            False
    }

    write_json(

        candidate_path,

        candidate_registry
    )

    output_hashes[

        relative_path(candidate_path)

    ] = sha256_file(candidate_path)

    # --------------------------------------------------------
    # Phase 10.13 handover
    # --------------------------------------------------------

    handover = {

        "source_phase":
            "10.12",

        "destination_phase":
            "10.13",

        "task":
            "asana",

        "class_names":
            class_names,

        "class_count":
            10,

        "training_records":
            4515,

        "validation_records":
            975,

        "minimum_available_features":
            1,

        "primary_metric":
            "full_macro_f1",

        "secondary_metric":
            "full_balanced_accuracy",

        "selection_policy":
            selection_policy,

        "validated_experiment_ids":
            shortlist_ids,

        "validated_experiment_registry":
            validation_registry,

        "best_validation_candidate":
            best_candidate,

        "selected_candidate_id":
            best_id,

        "selected_candidate_configuration":
            validation_registry[best_id],

        "validation_ranking":
            comparison.to_dict("records"),

        "validation_comparison_path":

            relative_path(

                OUTPUT_DIR

                / "validation_model_comparison.csv"
            ),

        "validation_predictions_path":

            relative_path(

                OUTPUT_DIR

                / "validation_predictions.csv"
            ),

        "candidate_registry_path":
            relative_path(candidate_path),

        "serialization_required":
            True,

        "recommended_serialization_candidates":
            [best_id],

        "fit_preprocessing_on_training_only":
            True,

        "test_model_selection_allowed":
            False,

        "final_model_selected":
            False,

        "protected_artifact_sha256":
            protected,

        "source_code_sha256":
            source_hashes,

        "validation_report_sha256":
            dict(output_hashes),

        "shortlist_validation_completed":
            True,

        "ready_for_phase_10_13":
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
    # Final completion summary
    # --------------------------------------------------------

    summary = {

        "phase":
            "10.12",

        "phase_name":
            "Shortlisted Asana Model Validation",

        "created_at_utc":

            datetime.now(
                timezone.utc
            ).isoformat(),

        "previous_phase_checks_total":
            previous_check_count,

        "previous_phase_checks_passed":
            previous_check_count,

        "report_checks_total":
            len(checks),

        "report_checks_passed":
            len(checks),

        "training_records":
            4515,

        "validation_records":
            975,

        "asana_classes":
            10,

        "raw_predictors":
            250,

        "geometric_features":
            125,

        "availability_masks":
            125,

        "shortlisted_experiments":
            3,

        "validated_experiments":
            len(comparison),

        "validated_experiment_ids":
            shortlist_ids,

        "classifier_fits_expected":
            3,

        "classifier_fits_completed":
            3,

        "classifier_fits_this_run":
            engine.classifier_fits,

        "resumed_experiments":
            resumed_experiments,

        "preprocessing_fits_this_run":
            engine.preprocessing_fits,

        "maximum_additional_classifier_fits":
            3,

        "maximum_parallel_workers":
            2,

        "experiment_checkpointing_enabled":
            True,

        "preprocessing_cache_enabled":
            True,

        "additional_cv_fits":
            0,

        "validation_prediction_rows":
            len(predictions),

        "validation_per_class_rows":
            len(per_class),

        "selected_feature_rows":
            len(selected_features),

        "prediction_agreement_rows":
            len(agreement_frame),

        "zero_feature_training_records":
            3,

        "zero_feature_validation_records":
            validation_zero_features,

        "validation_abstentions_per_experiment":
            validation_zero_features,

        "best_validation_candidate":
            best_candidate,

        "selected_candidate_id":
            best_id,

        "validation_ranking":
            comparison.to_dict("records"),

        "selection_policy":
            selection_policy,

        "group_leakage":
            0,

        "independent_accuracy_verified":
            True,

        "independent_macro_f1_verified":
            True,

        "independent_balanced_accuracy_verified":
            True,

        "independent_coverage_verified":
            True,

        "validation_predictions_complete":
            True,

        "preprocessing_fitted_on_training_only":
            True,

        "imbalance_handling_on_training_only":
            True,

        "permanent_resampling_applied":
            False,

        "validation_used_for_candidate_selection":
            True,

        "validation_used_for_classifier_fitting":
            False,

        "validation_used_for_preprocessing_fitting":
            False,

        "validation_records_analyzed":
            975,

        "test_records_analyzed":
            0,

        "test_used_for_model_selection":
            False,

        "validation_candidate_selected":
            True,

        "final_model_selected":
            False,

        "final_hyperparameters_frozen":
            False,

        "permanent_models_saved":
            0,

        "primary_records_removed":
            0,

        "protected_artifacts_verified":
            protected_count,

        "protected_artifacts_unchanged":
            True,

        "csv_reports_generated":
            14,

        "json_reports_generated":
            3,

        "source_code_sha256":
            source_hashes,

        "output_report_sha256":
            output_hashes,

        "shortlist_validation_completed":
            True,

        "ready_for_phase_10_13":
            True
    }

    # Write completion summary last.

    write_json(

        SUMMARY_PATH,

        summary
    )

    print("\nVALIDATION MODEL RANKING")

    print(

        comparison[[

            "validation_rank",

            "experiment_id",

            "pipeline_id",

            "predictor_count",

            "cv_macro_f1_mean",

            "full_macro_f1",

            "full_balanced_accuracy",

            "full_accuracy"

        ]].to_string(index=False)
    )

    print("\nPREDICTION AGREEMENT")

    print(
        agreement_frame.to_string(index=False)
    )

    print("\n" + "=" * 75)

    print("PHASE 10.12 COMPLETED SUCCESSFULLY")

    print("Selected candidate:", best_id)

    print(
        "Validation Macro F1:",
        best_candidate["full_macro_f1"]
    )

    print(
        "Validation accuracy:",
        best_candidate["full_accuracy"]
    )

    print(
        "Classifier fits this run:",
        engine.classifier_fits
    )

    print(
        "Resumed experiments:",
        resumed_experiments
    )

    print("Test records analyzed: 0")

    print("READY FOR PHASE 10.13")

    print("=" * 75)


if __name__ == "__main__":

    main()
