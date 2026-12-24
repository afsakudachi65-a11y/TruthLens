# Corrected Phase 3 Training and Evaluation

**Selected model:** `linear_svm`
**Selection criterion:** validation macro F1
**Test set:** corrected group-held-out partition; evaluated once by this run

## Corrected partition sizes

- Train: 27,177
- Validation: 5,824
- Test: 5,824

## Validation model comparison

| Model | Accuracy | Macro F1 | Macro Precision | Macro Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| logistic_regression | 0.9861 | 0.9860 | 0.9865 | 0.9855 | 0.9988 |
| multinomial_nb | 0.9557 | 0.9555 | 0.9550 | 0.9561 | 0.9899 |
| linear_svm | 0.9902 | 0.9902 | 0.9902 | 0.9901 | 0.9992 |

## Corrected held-out test results

- Accuracy: 0.9888
- Macro F1: 0.9888
- Macro precision: 0.9887
- Macro recall: 0.9888
- ROC-AUC (Fake positive): 0.9992
- Confusion matrix (Real, Fake): `[[3105, 34], [31, 2654]]`

Per-class precision, recall, F1, and support are in `final_test_best_model_metrics.json`.
