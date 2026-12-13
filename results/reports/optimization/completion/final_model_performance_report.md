# Final Machine Learning Performance Report

## Indian Yoga Posture Detection

### 1. Executive Summary

The selected SC001 and CH001 classifiers were evaluated using frozen held-out model-ready data.

Asana recognition accuracy: 84.24%.

Correctness classification accuracy: 56.94%.

Joint recognition and correctness accuracy: 50.60%.

False acceptance rate: 9.51%.

These results include abstentions as unsuccessful predictions in full-cohort accuracy.

### 2. Final Model Performance

| Metric | Asana | Correctness |
| --- | --- | --- |
| Full-cohort accuracy | 84.24% | 56.94% |
| Macro F1 | 71.82% | 65.76% |
| Balanced accuracy | 69.48% | 57.05% |
| Coverage | 100.00% | 72.13% |
| Accepted accuracy | 84.24% | 78.94% |

### 3. Per-Class Performance

| task | class_id | support | true_positive | false_positive | false_negative | precision | recall | f1 | class_name |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| asana | 0 | 73 | 56 | 10 | 17 | 0.848485 | 0.767123 | 0.805755 | Anantasana |
| asana | 1 | 111 | 94 | 9 | 17 | 0.912621 | 0.846847 | 0.878505 | Ardhakati Chakrasana |
| asana | 2 | 83 | 68 | 13 | 15 | 0.839506 | 0.819277 | 0.829268 | Bhujangasana |
| asana | 3 | 64 | 54 | 7 | 10 | 0.885246 | 0.843750 | 0.864000 | Kati Chakrasana |
| asana | 4 | 170 | 153 | 23 | 17 | 0.869318 | 0.900000 | 0.884393 | Marjariasana |
| asana | 5 | 299 | 265 | 48 | 34 | 0.846645 | 0.886288 | 0.866013 | Parvatasana |
| asana | 6 | 7 | 4 | 1 | 3 | 0.800000 | 0.571429 | 0.666667 | Sarvangasana |
| asana | 7 | 106 | 90 | 29 | 16 | 0.756303 | 0.849057 | 0.800000 | Tadasana |
| asana | 8 | 9 | 1 | 4 | 8 | 0.200000 | 0.111111 | 0.142857 | Vajrasana |
| asana | 9 | 17 | 6 | 4 | 11 | 0.600000 | 0.352941 | 0.444444 | Viparita Karani |
| correctness | 0 | 452 | 301 | 96 | 151 | 0.758186 | 0.665929 | 0.709069 | Wrong |
| correctness | 1 | 463 | 220 | 43 | 243 | 0.836502 | 0.475162 | 0.606061 | Right |

### 4. Validation versus Held-out Test

| metric | validation | heldout_test | percentage_point_change | interpretation | independent_subject_comparison |
| --- | --- | --- | --- | --- | --- |
| asana_accuracy | 0.864615 | 0.842386 | -2.222987 | descriptive_validation_test_difference | False |
| asana_coverage | 0.998974 | 1.000000 | 0.102564 | descriptive_validation_test_difference | False |
| asana_macro_f1 | 0.770884 | 0.718190 | -5.269339 | descriptive_validation_test_difference | False |
| asana_covered_accuracy | 0.865503 | 0.842386 | -2.311756 | descriptive_validation_test_difference | False |
| correctness_accuracy | 0.563351 | 0.569399 | 0.604812 | descriptive_validation_test_difference | False |
| correctness_macro_f1 | 0.651630 | 0.657565 | 0.593503 | descriptive_validation_test_difference | False |
| correctness_coverage | 0.720419 | 0.721311 | 0.089263 | descriptive_validation_test_difference | False |
| correctness_covered_accuracy | 0.781977 | 0.789394 | 0.741720 | descriptive_validation_test_difference | False |
| correctness_false_acceptance_rate | 0.095032 | 0.095133 | 0.010035 | descriptive_validation_test_difference | False |
| correctness_wrong_recall | 0.663067 | 0.665929 | 0.286225 | descriptive_validation_test_difference | False |
| correctness_right_recall | 0.469512 | 0.475162 | 0.564979 | descriptive_validation_test_difference | False |
| joint_accuracy | 0.512042 | 0.506011 | -0.603096 | descriptive_validation_test_difference | False |
| joint_covered_accuracy | 0.710756 | 0.701515 | -0.924066 | descriptive_validation_test_difference | False |

### 5. Statistical Confidence Intervals

| task | metric | point_estimate | ci_lower_95 | ci_upper_95 | bootstrap_iterations | valid_bootstrap_iterations | similarity_groups | random_state | method | independent_subject_ci |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| asana | accuracy | 0.842386 | 0.818082 | 0.867306 | 500 | 500 | 905 | 42 | similarity_group_percentile_bootstrap | False |
| asana | coverage | 1.000000 | 1.000000 | 1.000000 | 500 | 500 | 905 | 42 | similarity_group_percentile_bootstrap | False |
| asana | covered_accuracy | 0.842386 | 0.818082 | 0.867306 | 500 | 500 | 905 | 42 | similarity_group_percentile_bootstrap | False |
| correctness | accuracy | 0.569399 | 0.536169 | 0.602055 | 500 | 500 | 881 | 42 | similarity_group_percentile_bootstrap | False |
| correctness | coverage | 0.721311 | 0.692979 | 0.752218 | 500 | 500 | 881 | 42 | similarity_group_percentile_bootstrap | False |
| correctness | covered_accuracy | 0.789394 | 0.756077 | 0.821517 | 500 | 500 | 881 | 42 | similarity_group_percentile_bootstrap | False |
| correctness | false_acceptance_rate | 0.095133 | 0.068467 | 0.126503 | 500 | 500 | 881 | 42 | similarity_group_percentile_bootstrap | False |
| correctness | joint_accuracy | 0.506011 | 0.475436 | 0.541921 | 500 | 500 | 881 | 42 | similarity_group_percentile_bootstrap | False |

The intervals use 500 similarity-group bootstrap samples per task. They do not establish independent participant uncertainty.

### 6. Per-Asana Error Analysis

| task | asana_name | records | accuracy | coverage | covered_accuracy |
| --- | --- | --- | --- | --- | --- |
| asana | Anantasana | 73 | 0.767123 | 1.000000 | 0.767123 |
| asana | Ardhakati Chakrasana | 111 | 0.846847 | 1.000000 | 0.846847 |
| asana | Bhujangasana | 83 | 0.819277 | 1.000000 | 0.819277 |
| asana | Kati Chakrasana | 64 | 0.843750 | 1.000000 | 0.843750 |
| asana | Marjariasana | 170 | 0.900000 | 1.000000 | 0.900000 |
| asana | Parvatasana | 299 | 0.886288 | 1.000000 | 0.886288 |
| asana | Sarvangasana | 7 | 0.571429 | 1.000000 | 0.571429 |
| asana | Tadasana | 106 | 0.849057 | 1.000000 | 0.849057 |
| asana | Vajrasana | 9 | 0.111111 | 1.000000 | 0.111111 |
| asana | Viparita Karani | 17 | 0.352941 | 1.000000 | 0.352941 |
| correctness | Anantasana | 73 | 0.520548 | 0.739726 | 0.703704 |
| correctness | Ardhakati Chakrasana | 111 | 0.531532 | 0.594595 | 0.893939 |
| correctness | Bhujangasana | 83 | 0.614458 | 0.722892 | 0.850000 |
| correctness | Kati Chakrasana | 64 | 0.500000 | 0.781250 | 0.640000 |
| correctness | Marjariasana | 170 | 0.688235 | 0.835294 | 0.823944 |
| correctness | Parvatasana | 299 | 0.518395 | 0.678930 | 0.763547 |
| correctness | Tadasana | 106 | 0.622642 | 0.754717 | 0.825000 |
| correctness | Vajrasana | 9 | 0.333333 | 0.555556 | 0.600000 |

### 7. Most Frequent Asana Confusions

| actual_asana | predicted_asana | error_records | mean_confidence | mean_available_features | actual_class_records | class_confusion_rate |
| --- | --- | --- | --- | --- | --- | --- |
| Anantasana | Parvatasana | 13 | 0.672354 | 50.923077 | 73 | 0.178082 |
| Ardhakati Chakrasana | Tadasana | 11 | 0.769418 | 35.000000 | 111 | 0.099099 |
| Parvatasana | Tadasana | 11 | 0.681030 | 32.909091 | 299 | 0.036789 |
| Parvatasana | Marjariasana | 10 | 0.713393 | 63.800000 | 299 | 0.033445 |
| Marjariasana | Bhujangasana | 7 | 0.679242 | 45.571429 | 170 | 0.041176 |
| Marjariasana | Parvatasana | 7 | 0.549284 | 63.571429 | 170 | 0.041176 |
| Vajrasana | Parvatasana | 6 | 0.680205 | 70.666667 | 9 | 0.666667 |
| Viparita Karani | Parvatasana | 6 | 0.645134 | 50.666667 | 17 | 0.352941 |
| Kati Chakrasana | Tadasana | 6 | 0.759243 | 66.000000 | 64 | 0.093750 |
| Bhujangasana | Parvatasana | 6 | 0.593971 | 51.666667 | 83 | 0.072289 |

### 8. Generalization Limitations

| dimension | status | limitation |
| --- | --- | --- |
| Exact image isolation | verified | Does not establish subject independence |
| Similarity group isolation | verified | Perceptual grouping is heuristic |
| Independent participant testing | not_evaluated | Source dataset has a single-performer limitation |
| Camera viewpoint robustness | not_evaluated | No controlled multi-view test protocol |
| Lighting and background robustness | not_evaluated | No independent environmental stress test |
| Body diversity | not_evaluated | No representative multi-participant evaluation |
| Pose detection failures | conditional_evaluation | Model-ready test data excludes failed pose extraction |
| Reference-only asana correctness | unsupported | Sarvangasana and Viparita Karani lack reliable supervised Wrong labels |
| Real-time generalization | preliminary_smoke_test_only | Webcam throughput is not webcam accuracy |
| Clinical safety | not_validated | Classifier outputs are not clinical assessments |

### 9. Computational Efficiency

Historical classifier fits: 209.

Additional classifier fits in Phase 12.7: 0.

Additional inference batches in Phase 12.7: 0.

### 10. Deployment Policy

Provisional policy: False.

The frozen calibration and abstention policy must remain unchanged during Phase 13 development.

Correctness assessment remains unsupported for Sarvangasana and Viparita Karani.

### 11. Phase Completion

| phase | phase_name | status |
| --- | --- | --- |
| 12.1 | Baseline Verification and Configuration | completed |
| 12.2 | Probability Calibration | completed |
| 12.3 | Confidence and Abstention Optimization | completed |
| 12.4 | Final Model Selection and Freezing | completed |
| 12.5 | Held-out Test Evaluation | completed |
| 12.6 | Error and Generalization Analysis | completed |
| 12.7 | Final Performance Reporting | completed |

### 12. Conclusion

The machine learning optimization and internal evaluation stage is complete. The next stage will develop a reference-based posture correction and feedback mechanism.

Independent participant evaluation and clinical safety validation remain incomplete.