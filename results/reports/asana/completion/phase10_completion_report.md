# Phase 10 Completion Report

## Project

Indian Yoga Posture Detection to Improve Human Health
Using Machine Learning and Data Science.

## Completion status

- Completed subphases: 14/14
- Compared experiments: 34
- Eligible experiments: 32
- Protected artifacts verified: 525
- Additional classifier fits: 0
- Test records analyzed: 0

## Selected candidate

- Experiment: SC001
- Classifier: Histogram Gradient Boosting
- Pipeline: P02
- Imbalance handling: Balanced sample weights
- Raw predictors: 250
- Classifier predictors: 125
- Training records: 4515
- Validation records: 975
- CV Macro F1: 0.715153
- Validation accuracy: 0.864615
- Validation Macro F1: 0.770884
- Validation balanced accuracy: 0.743934
- Validation coverage: 0.998974
- Model size: 858.75 KiB

## Reproducibility

The serialized candidate reproduced all 975 historical
validation predictions after independent reloading.
Saved probabilities were reproduced within CSV precision.

## Computational performance

- Single-record mean latency:
  23.6615 ms
- Batch mean latency per record:
  0.7256 ms

These measurements exclude MediaPipe and frontend processing.

## Phase 11 handover

- Supervised correctness asanas: 8
- Reference-only asanas: 2
- Correctness training records: 4416
- Correctness validation records: 955
- Correctness test records: 915
- Frozen correctness CV folds: 3
- Wrong training records: 2178
- Right training records: 2238

## Limitations

Final test performance and independent-person generalization
remain unverified. Reference-only correctness assessment
has not been validated. The model is a validation-selected
candidate rather than a clinically validated system.

## Status

Phase 10 completed.
Ready for Phase 11.1.
