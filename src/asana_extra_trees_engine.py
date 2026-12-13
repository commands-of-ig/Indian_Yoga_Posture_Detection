"""
Phase 10.6: Computationally optimized Extra Trees engine.

Five controlled experiments.
Five frozen group-aware CV folds.
Fold-level checkpointing.
Maximum two CPU workers.
"""

import importlib.util
from pathlib import Path

from sklearn.ensemble import ExtraTreesClassifier


RANDOM_STATE = 42

N_JOBS = 2


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

def experiment(
    experiment_id,
    n_estimators=100,
    max_depth=None,
    min_samples_leaf=1,
    imbalance_strategy="none"
):

    return {

        "experiment_id":
            experiment_id,

        "model_name":
            "Extra Trees",

        "pipeline_id":
            "P04",

        "n_estimators":
            n_estimators,

        "max_depth":
            max_depth,

        "min_samples_leaf":
            min_samples_leaf,

        "imbalance_strategy":
            imbalance_strategy,

        "max_features":
            "sqrt",

        "criterion":
            "gini",

        "bootstrap":
            False,

        "random_state":
            RANDOM_STATE,

        "n_jobs":
            N_JOBS
    }


EXTRA_TREES_EXPERIMENTS = {

    "ET001": experiment(
        "ET001"
    ),

    "ET002": experiment(
        "ET002",
        n_estimators=200
    ),

    "ET003": experiment(
        "ET003",
        max_depth=15
    ),

    "ET004": experiment(
        "ET004",
        min_samples_leaf=3
    ),

    "ET005": experiment(
        "ET005",
        imbalance_strategy="balanced_weights"
    )
}


# ============================================================
# 2. BUILD EXTRA TREES CLASSIFIER
# ============================================================

def build_extra_trees(specification):

    return ExtraTreesClassifier(

        n_estimators=specification[
            "n_estimators"
        ],

        max_depth=specification[
            "max_depth"
        ],

        min_samples_leaf=specification[
            "min_samples_leaf"
        ],

        min_samples_split=2,

        max_features="sqrt",

        criterion="gini",

        bootstrap=False,

        oob_score=False,

        class_weight=None,

        random_state=RANDOM_STATE,

        n_jobs=N_JOBS
    )


# ============================================================
# 3. LOAD REUSABLE TREE EVALUATION INFRASTRUCTURE
# ============================================================

RF_ENGINE_PATH = (

    Path(__file__).resolve().parent

    / "asana_random_forest_engine.py"
)

if not RF_ENGINE_PATH.is_file():

    raise FileNotFoundError(
        "Phase 10.5 Random Forest engine not found."
    )


module_specification = (

    importlib.util.spec_from_file_location(

        "_extra_trees_isolated_backend",

        RF_ENGINE_PATH
    )
)

if (

    module_specification is None

    or module_specification.loader is None
):

    raise RuntimeError(
        "Could not initialize tree evaluation backend."
    )


backend = importlib.util.module_from_spec(
    module_specification
)

module_specification.loader.exec_module(
    backend
)


# Replace classifier-specific components only inside
# this isolated backend instance.

backend.RANDOM_FOREST_EXPERIMENTS = (
    EXTRA_TREES_EXPERIMENTS
)

backend.build_random_forest = (
    build_extra_trees
)


require = backend.require


# ============================================================
# 4. EXTRA TREES ENGINE
# ============================================================

class AsanaExtraTreesEngine(
    backend.AsanaRandomForestEngine
):

    def __init__(
        self,
        loader,
        class_names,
        checkpoint_dir,
        checkpoint_signature
    ):

        super().__init__(

            loader=loader,

            class_names=class_names,

            checkpoint_dir=checkpoint_dir,

            checkpoint_signature=checkpoint_signature
        )

    def run_experiment(
        self,
        experiment_id,
        dataset
    ):

        require(

            experiment_id in EXTRA_TREES_EXPERIMENTS,

            f"Unknown Extra Trees experiment: {experiment_id}"
        )

        result = super().run_experiment(

            experiment_id,

            dataset
        )

        require(

            result["summary"]["model_name"]
            == "Extra Trees",

            "Incorrect classifier family."
        )

        require(

            result["summary"]["classifier_fits"] == 5,

            "Incomplete cross-validation."
        )

        require(

            result["summary"]["trees_trained"]

            == EXTRA_TREES_EXPERIMENTS[
                experiment_id
            ]["n_estimators"] * 5,

            "Extra Trees ensemble size mismatch."
        )

        return result