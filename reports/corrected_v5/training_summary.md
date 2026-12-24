# Corrected Phase 3 Training and Evaluation

**Selected model:** `linear_svm`
**Selection criterion:** validation macro F1
**Label mapping:** Fake = 0, Real = 1
**Test set:** corrected group-held-out partition; evaluated once by this run

## Corrected partition sizes

- Train: 27,177
- Validation: 5,824
- Test: 5,824

## Validation model comparison

| Model | Accuracy | Macro F1 | Macro Precision | Macro Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| logistic_regression | 0.9875 | 0.9874 | 0.9880 | 0.9868 | 0.9989 |
| multinomial_nb | 0.9564 | 0.9562 | 0.9557 | 0.9568 | 0.9912 |
| linear_svm | 0.9909 | 0.9908 | 0.9911 | 0.9906 | 0.9991 |

## Corrected held-out test results

- Accuracy: 0.9899
- Macro F1: 0.9898
- Macro precision: 0.9898
- Macro recall: 0.9898
- ROC-AUC (Fake positive): 0.9994
- Confusion matrix (Fake, Real): `[[2654, 31], [28, 3111]]`

Per-class precision, recall, F1, and support are in `final_test_best_model_metrics.json`.
