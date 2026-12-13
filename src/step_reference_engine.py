"""
Phase 12.9.4
Step-aware geometric reference engine.
"""

import numpy as np
import pandas as pd


MINIMUM_GROUP_SUPPORT = 5
MINIMUM_COMPARABLE_FEATURES = 10


# ==========================================================
# 1. MASKED FEATURE MATRIX
# ==========================================================

def masked_feature_matrix(
    frame,
    feature_names,
    mask_names
):

    values = frame[
        feature_names
    ].to_numpy(dtype=float)

    masks = frame[
        mask_names
    ].to_numpy(dtype=float)

    if values.shape != masks.shape:
        raise ValueError(
            "Feature and mask shapes differ."
        )

    if not np.isin(masks, [0, 1]).all():
        raise ValueError(
            "Availability masks must be binary."
        )

    if not np.isfinite(
        values[masks == 1]
    ).all():
        raise ValueError(
            "Available features contain invalid values."
        )

    values = np.where(
        masks == 1,
        values,
        np.nan
    )

    return pd.DataFrame(
        values,
        columns=feature_names,
        index=frame.index
    )


# ==========================================================
# 2. GROUP-BALANCED REFERENCE CONSTRUCTION
# ==========================================================

def build_reference_profile(
    frame,
    feature_names,
    mask_names,
    minimum_groups=MINIMUM_GROUP_SUPPORT
):

    if frame.empty:
        return pd.DataFrame()

    if not frame["split"].eq("train").all():
        raise ValueError(
            "Reference construction requires training only."
        )

    if not frame["correctness"].eq("Right").all():
        raise ValueError(
            "Reference construction requires Right labels."
        )

    values = masked_feature_matrix(
        frame,
        feature_names,
        mask_names
    )

    values["similarity_group_id"] = (
        frame["similarity_group_id"]
    )

    group_values = (
        values.groupby(
            "similarity_group_id"
        )[feature_names]
        .median()
    )

    records = []

    for feature in feature_names:

        observations = (
            group_values[feature]
            .dropna()
            .to_numpy(dtype=float)
        )

        support = len(observations)

        if support < minimum_groups:
            continue

        median = float(
            np.median(observations)
        )

        q05, q25, q75, q95 = np.quantile(
            observations,
            [0.05, 0.25, 0.75, 0.95]
        )

        iqr = float(q75 - q25)

        mad = float(
            np.median(
                np.abs(observations - median)
            )
        )

        # Numerical floor only.
        # Not a clinically validated tolerance.

        epsilon = max(
            1e-6,
            abs(median) * 1e-3
        )

        scale = max(
            1.4826 * mad,
            iqr / 1.349,
            epsilon
        )

        records.append({
            "feature": feature,
            "supporting_groups": int(support),
            "median": median,
            "q05": float(q05),
            "q25": float(q25),
            "q75": float(q75),
            "q95": float(q95),
            "iqr": iqr,
            "mad": mad,
            "robust_scale": float(scale),
            "scale_floor_used": bool(
                scale == epsilon
            )
        })

    return pd.DataFrame(records)


# ==========================================================
# 3. COMPILE REFERENCE PROFILES
# ==========================================================

def compile_profiles(
    profiles,
    feature_names
):

    feature_index = {
        name: index
        for index, name in enumerate(
            feature_names
        )
    }

    compiled = {}

    for reference_id, group in profiles.groupby(
        "reference_id"
    ):

        indices = np.array([
            feature_index[name]
            for name in group["feature"]
        ], dtype=int)

        compiled[reference_id] = {
            "indices": indices,
            "median": group[
                "median"
            ].to_numpy(dtype=float),
            "scale": group[
                "robust_scale"
            ].to_numpy(dtype=float),
            "q05": group[
                "q05"
            ].to_numpy(dtype=float),
            "q95": group[
                "q95"
            ].to_numpy(dtype=float),
            "asana": group["asana"].iloc[0],
            "step": group["step"].iloc[0],
            "reference_type": group[
                "reference_type"
            ].iloc[0]
        }

    return compiled


# ==========================================================
# 4. GEOMETRIC DEVIATION SCORING
# ==========================================================

def score_reference(
    values,
    masks,
    profile,
    minimum_features=MINIMUM_COMPARABLE_FEATURES
):

    values = np.asarray(
        values,
        dtype=float
    ).reshape(-1)

    masks = np.asarray(
        masks,
        dtype=float
    ).reshape(-1)

    if values.shape != masks.shape:
        raise ValueError(
            "Feature and mask shapes differ."
        )

    if not np.isin(masks, [0, 1]).all():
        raise ValueError(
            "Invalid availability masks."
        )

    indices = profile["indices"]

    selected = values[indices]

    available = (
        (masks[indices] == 1)
        & np.isfinite(selected)
    )

    comparable = int(
        available.sum()
    )

    output = {
        "score_available": False,
        "comparable_features": comparable,
        "reference_features": int(len(indices)),
        "median_deviation": np.nan,
        "mean_deviation": np.nan,
        "outside_reference_fraction": np.nan
    }

    if comparable < minimum_features:
        return output

    observed = selected[available]

    medians = profile["median"][available]

    scales = profile["scale"][available]

    deviations = (
        np.abs(observed - medians)
        / scales
    )

    outside = (
        (observed < profile["q05"][available])
        | (observed > profile["q95"][available])
    )

    output.update({
        "score_available": True,
        "median_deviation": float(
            np.median(deviations)
        ),
        "mean_deviation": float(
            np.mean(deviations)
        ),
        "outside_reference_fraction": float(
            outside.mean()
        )
    })

    return output


# ==========================================================
# 5. NEAREST STEP REFERENCE
# ==========================================================

def nearest_step_reference(
    values,
    masks,
    asana,
    profiles
):

    candidates = []

    for reference_id, profile in profiles.items():

        if profile["asana"] != asana:
            continue

        if profile["reference_type"] != "step":
            continue

        result = score_reference(
            values,
            masks,
            profile
        )

        if result["score_available"]:

            candidates.append({
                "reference_id": reference_id,
                "step": profile["step"],
                **result
            })

    if not candidates:
        return None

    candidates.sort(
        key=lambda row: (
            row["median_deviation"],
            -row["comparable_features"],
            str(row["step"])
        )
    )

    return candidates[0]


# ==========================================================
# 6. SYNTHETIC TESTS
# ==========================================================

def run_reference_tests():

    features = [
        f"feature_{i}"
        for i in range(12)
    ]

    masks = [
        f"mask_{i}"
        for i in range(12)
    ]

    rows = []

    for group in range(6):

        row = {
            "split": "train",
            "correctness": "Right",
            "similarity_group_id": group
        }

        for feature in features:
            row[feature] = 100 + group

        for mask in masks:
            row[mask] = 1

        rows.append(row)

    frame = pd.DataFrame(rows)

    profile = build_reference_profile(
        frame,
        features,
        masks
    )

    assert len(profile) == 12

    assert profile[
        "supporting_groups"
    ].eq(6).all()

    assert profile[
        "median"
    ].eq(102.5).all()

    profile["reference_id"] = "TEST"

    profile["asana"] = "Test"

    profile["step"] = "1"

    profile["reference_type"] = "step"

    compiled = compile_profiles(
        profile,
        features
    )["TEST"]

    exact = score_reference(
        np.full(12, 102.5),
        np.ones(12),
        compiled
    )

    assert exact["score_available"]

    assert exact["median_deviation"] == 0

    deviated = score_reference(
        np.full(12, 150.0),
        np.ones(12),
        compiled
    )

    assert deviated["median_deviation"] > 0

    missing = score_reference(
        np.full(12, np.nan),
        np.zeros(12),
        compiled
    )

    assert not missing["score_available"]

    insufficient = build_reference_profile(
        frame.iloc[:3],
        features,
        masks
    )

    assert insufficient.empty

    return 8


if __name__ == "__main__":

    print(
        f"[PASS] {run_reference_tests()} "
        "synthetic reference tests."
    )