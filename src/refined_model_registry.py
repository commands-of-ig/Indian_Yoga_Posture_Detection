"""
Phase 12.9.7
Refined model registry and integrity verification.
"""

import json
import hashlib

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models/refined"

ASANA_CLASSES = (
    "Anantasana",
    "Ardhakati Chakrasana",
    "Bhujangasana",
    "Kati Chakrasana",
    "Marjariasana",
    "Parvatasana",
    "Sarvangasana",
    "Tadasana",
    "Vajrasana",
    "Viparita Karani"
)

REFERENCE_ONLY_ASANAS = (
    "Sarvangasana",
    "Viparita Karani"
)

SUPPORTED_ASANAS = tuple(
    name for name in ASANA_CLASSES
    if name not in REFERENCE_ONLY_ASANAS
)

REQUIRED_FROZEN_ARTIFACTS = (
    "models/asana/asana_candidate_SC001.joblib",

    "models/correctness/correctness_candidate_CH001.joblib",

    "models/optimized/probability_calibration_parameters.json",

    "models/optimized/optimized_decision_policy.json"
)


# ==========================================================
# 1. FILE UTILITIES
# ==========================================================

def resolve_project_path(relative):

    path = (ROOT / relative).resolve()

    if not path.is_relative_to(ROOT.resolve()):

        raise ValueError(
            f"Path outside project: {relative}"
        )

    return path


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def read_json(path):

    with open(
        path,
        encoding="utf-8-sig"
    ) as file:

        content = json.load(file)

    if not isinstance(content, dict):

        raise ValueError(
            f"Expected JSON object: {path}"
        )

    return content


def write_json(path, content):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(
        temporary,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            content,
            file,
            indent=4,
            allow_nan=False
        )

    temporary.replace(path)

    return path


# ==========================================================
# 2. ARTIFACT VERIFICATION
# ==========================================================

def verify_registry(registry):

    if not isinstance(registry, dict):

        raise TypeError(
            "Artifact registry must be a dictionary"
        )

    results = []

    for relative, expected in registry.items():

        path = resolve_project_path(relative)

        if not path.is_file():

            raise FileNotFoundError(path)

        actual = sha256_file(path)

        if actual.lower() != str(expected).lower():

            raise RuntimeError(
                f"Artifact hash mismatch: {relative}"
            )

        results.append({
            "artifact": relative,

            "sha256": actual,

            "verified": True,

            "size_bytes": path.stat().st_size
        })

    return results


def merge_registries(*registries):

    merged = {}

    for registry in registries:

        for relative, digest in registry.items():

            normalized = str(digest).lower()

            if relative in merged:

                if merged[relative] != normalized:

                    raise RuntimeError(
                        "Conflicting registered hashes: "
                        f"{relative}"
                    )

            merged[relative] = normalized

    return merged


def verify_required_models(registry):

    for relative in REQUIRED_FROZEN_ARTIFACTS:

        if relative not in registry:

            raise RuntimeError(
                f"Missing frozen artifact: {relative}"
            )

    return verify_registry({
        relative: registry[relative]

        for relative in REQUIRED_FROZEN_ARTIFACTS
    })


# ==========================================================
# 3. REFINED CONFIGURATION LOADER
# ==========================================================

class RefinedModelRegistry:

    def __init__(
        self,
        manifest_path=None,
        verify_integrity=True
    ):

        self.manifest_path = (
            Path(manifest_path)

            if manifest_path is not None

            else MODEL_DIR
            / "refined_yoga_model_manifest.json"
        )

        self.manifest = read_json(
            self.manifest_path
        )

        self.validate_manifest()

        if verify_integrity:

            self.verify_integrity()

    def validate_manifest(self):

        manifest = self.manifest

        if manifest.get("artifact_version") != "2.0":

            raise ValueError(
                "Unsupported refined artifact version"
            )

        if manifest.get(
            "configuration_frozen"
        ) is not True:

            raise RuntimeError(
                "Refined configuration is not frozen"
            )

        if manifest.get(
            "asana_classifier_id"
        ) != "SC001":

            raise RuntimeError(
                "Unexpected asana classifier"
            )

        if manifest.get(
            "correctness_classifier_id"
        ) != "CH001":

            raise RuntimeError(
                "Unexpected correctness classifier"
            )

        if manifest.get(
            "test_records_used_for_refinement"
        ) != 0:

            raise RuntimeError(
                "Test isolation violation"
            )

        if manifest.get(
            "deployment_approved"
        ) is not False:

            raise RuntimeError(
                "Unexpected deployment approval"
            )

        if manifest.get(
            "raw_predictors"
        ) != 250:

            raise RuntimeError(
                "Unexpected feature schema"
            )

        if manifest.get(
            "geometric_features"
        ) != 125:

            raise RuntimeError(
                "Unexpected geometric feature count"
            )

        if set(
            manifest["supported_correctness_asanas"]
        ) != set(SUPPORTED_ASANAS):

            raise RuntimeError(
                "Correctness support mismatch"
            )

        if set(
            manifest["reference_only_asanas"]
        ) != set(REFERENCE_ONLY_ASANAS):

            raise RuntimeError(
                "Reference-only policy mismatch"
            )

        for name, component in (
            manifest["components"].items()
        ):

            if component.get(
                "enabled_for_final_deployment"
            ) is not False:

                raise RuntimeError(
                    f"Unexpected deployment: {name}"
                )

            if component.get(
                "enabled_by_default"
            ) is not False:

                raise RuntimeError(
                    f"Unexpected default activation: {name}"
                )

            if component.get(
                "eligible_for_experimental_testing"
            ):

                if not component.get("policy_path"):

                    raise RuntimeError(
                        f"Missing policy: {name}"
                    )

                if not component.get("policy_sha256"):

                    raise RuntimeError(
                        f"Missing policy hash: {name}"
                    )

    def verify_integrity(self):

        protected = self.manifest[
            "protected_artifact_sha256"
        ]

        evidence = self.manifest[
            "evidence_artifact_sha256"
        ]

        verify_required_models(protected)

        combined = merge_registries(
            protected,
            evidence
        )

        return verify_registry(combined)

    def component_status(self, component):

        if component not in self.manifest[
            "components"
        ]:

            raise KeyError(component)

        return dict(
            self.manifest["components"][component]
        )

    def load_component_policy(
        self,
        component,
        experimental=False
    ):

        if not experimental:

            raise RuntimeError(
                "Explicit experimental mode required"
            )

        status = self.component_status(
            component
        )

        if not status[
            "eligible_for_experimental_testing"
        ]:

            raise RuntimeError(
                f"Component not eligible: {component}"
            )

        path = resolve_project_path(
            status["policy_path"]
        )

        actual = sha256_file(path)

        if actual.lower() != (
            status["policy_sha256"].lower()
        ):

            raise RuntimeError(
                f"Policy integrity failed: {component}"
            )

        return read_json(path)

    def get_experimental_components(self):

        return [
            name

            for name, status in
            self.manifest["components"].items()

            if status[
                "eligible_for_experimental_testing"
            ]
        ]

    def describe(self):

        return {
            "artifact_version":
                self.manifest["artifact_version"],

            "configuration_frozen":
                self.manifest["configuration_frozen"],

            "deployment_approved":
                self.manifest["deployment_approved"],

            "asana_classifier": "SC001",

            "correctness_classifier": "CH001",

            "experimental_components":
                self.get_experimental_components(),

            "supported_correctness_asanas":
                len(SUPPORTED_ASANAS),

            "reference_only_asanas":
                len(REFERENCE_ONLY_ASANAS)
        }


if __name__ == "__main__":

    registry = RefinedModelRegistry()

    print(
        json.dumps(
            registry.describe(),
            indent=4
        )
    )

    print(
        "[PASS] Refined model registry verified"
    )