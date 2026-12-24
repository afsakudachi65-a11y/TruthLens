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
| logistic_regression | 0.9870 | 0.9869 | 0.9874 | 0.9864 | 0.9989 |
| multinomial_nb | 0.9572 | 0.9570 | 0.9568 | 0.9573 | 0.9898 |
| linear_svm | 0.9899 | 0.9898 | 0.9900 | 0.9896 | 0.9994 |

## Corrected held-out test results

- Accuracy: 0.9890
- Macro F1: 0.9889
- Macro precision: 0.9890
- Macro recall: 0.9889
- ROC-AUC (Fake positive): 0.9992
- Confusion matrix (Real, Fake): `[[3109, 30], [34, 2651]]`

Per-class precision, recall, F1, and support are in `final_test_best_model_metrics.json`.
