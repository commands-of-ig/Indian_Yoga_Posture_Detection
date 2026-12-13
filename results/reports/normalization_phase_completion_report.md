# Phase 7: Landmark Normalization

## Indian Yoga Posture Detection to Improve Human Health Using Machine Learning and Data Science

Report version: 1.0

Generated: 2026-12-12T18:10:20.208795+00:00

## 1. Objective

The objective of this phase was to transform baseline MediaPipe pose landmarks into a position-centred and body-scale-normalized representation while preserving reliable skeletal geometry, confidence information and original dataset partitions.

## 2. Methodology

### 2.1 Image coordinate conversion

Image coordinates were converted into consistent image-width units:

$$P'_i=(x_i,y_iH/W,z_i)$$

### 2.2 Hip-centred translation

$$C_h=(P_{23}+P_{24})/2$$

$$T_i=P_i-C_h$$

### 2.3 Body-scale normalization

The shoulder midpoint was calculated using landmarks 11 and 12. Torso scale was defined as the shoulder-to-hip midpoint distance.

Image geometry used a two-dimensional distance, whereas world geometry used a three-dimensional distance.

$$N_i=(P_i-C_h)/S$$

### 2.4 Reliability masking

Landmarks were accepted only when their attributes were finite and their visibility and presence satisfied the frozen confidence thresholds.

Unreliable normalized coordinates were represented using NaN. Original confidence attributes and separate reliability and coordinate availability masks were preserved.

## 3. Frozen normalization configuration

| Parameter | Value |
|---|---|
| Visibility Threshold | 0.5 |
| Presence Threshold | 0.5 |
| Image Minimum Torso Scale | 0.02 |
| World Minimum Torso Scale | 0.1 |
| Numerical Tolerance | 1e-08 |
| Translation Origin | hip_center |
| Image Scale Geometry | 2D |
| World Scale Geometry | 3D |
| Rotation Alignment | False |
| Coordinate Clipping | False |
| Anchor Fallback | False |
| Missing Coordinate Value | NaN |

## 4. Final dataset distribution

| Partition | Images |
|---|---:|
| Train | 4,846 |
| Validation | 1,058 |
| Test | 1,016 |
| Total | 6,920 |

## 5. Normalization results

| Metric | Result |
|---|---:|
| Valid image normalization | 6,896 |
| Valid world normalization | 6,902 |
| Image normalization coverage | 99.6532% |
| World normalization coverage | 99.7399% |
| Both sources available | 6,893 |
| Image only | 3 |
| World only | 9 |
| Neither source | 15 |

These percentages are conditional on successful baseline pose detection and must not be interpreted as classification or anatomical accuracy.

## 6. Independent numerical validation

| Validation metric | Result |
|---|---:|
| Maximum Independent Coordinate Error | 0.00000000e+00 |
| Maximum Hip Center Error | 0.00000000e+00 |
| Maximum Unit Torso Error | 3.33066907e-16 |
| Maximum Reconstruction Error | 2.22044605e-16 |
| Maximum Distance Error | 8.88178420e-16 |
| Maximum Direction Error | 4.44089210e-16 |
| Reliability Mask Mismatches | 0 |
| Coordinate Mask Mismatches | 0 |
| Eligibility Mismatches | 0 |
| Passed | True |

## 7. Machine learning task coverage

| Task | Original | Baseline | Image | World | Classes |
|---|---:|---:|---:|---:|---:|
| Asana | 8,476 | 6,429 | 6,407 | 6,411 | 10 |
| Correctness | 8,984 | 6,832 | 6,809 | 6,814 | 2 |
| Conditioned Correctness | 8,476 | 6,429 | 6,407 | 6,411 | 18 |
| Supervised Correctness | 8,259 | 6,286 | 6,264 | 6,269 | 16 |
| Reference | 217 | 143 | 143 | 142 | 2 |
| Step | 7,430 | 5,689 | 5,670 | 5,674 | 49 |

Task datasets overlap and their image counts must not be added to calculate the unique primary dataset size.

## 8. Data integrity and leakage prevention

- Original dataset partitions were preserved.
- No exact-image leakage was detected.
- No similarity-group leakage was detected.
- Normalization parameters were selected using training data.
- Validation and test data were not used for normalization policy selection.
- No imputation was performed.
- No recovered landmarks were merged.
- No primary baseline records were removed.

## 9. Limitations

- MediaPipe landmarks are estimated coordinates rather than anatomical ground truth.
- Numerical correctness does not establish anatomical correctness.
- The source dataset has limited participant diversity.
- Missing landmarks can reduce joint-angle feature availability.
- Similarity-group isolation does not establish participant independence.
- Reference-based correctness assessment requires separate validation.
- Independent participant testing is required.
- Clinical effectiveness has not been established.

Manual visual review completed: False

## 10. Conclusion

The computational landmark normalization pipeline was completed successfully. Independent numerical validation and task-specific structural validation passed.

All required task classes were retained, and the frozen normalization policy remained unchanged.

The dataset is ready for reliability-aware joint-angle feature engineering, subject to the documented limitations.

Next phase: Phase 8 — Joint-angle Feature Engineering.
