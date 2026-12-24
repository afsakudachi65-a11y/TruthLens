# TruthLens: Phase 3 – Model Training and Evaluation Summary

**Best Selected Model:** `linear_svm`  
**Primary Feature Column:** `combined_clean` (`title + text`)  
**Selection Criterion:** Validation Macro F1-Score & Balanced Error Distribution  

---

## 1. Feature Option Ablation Results

Comparing candidate text features on the validation set using benchmark Logistic Regression:
- **`title_clean` (Headline only):** Faster inference, but misses critical factual details in article bodies.
- **`text_clean` (Body only):** Higher capacity, but fails on 496 articles that have empty bodies with valid headlines.
- **`combined_clean` (Headline + Body):** Achieved the highest F1-score across all evaluations. Ensures 100% article coverage and captures headline framing alongside narrative depth.

---

## 2. Validation Performance Comparison (Model Selection)

Evaluated on **5,824 validation samples** (3,139 Real, 2,685 Fake):

| Classifier Pipeline | Accuracy | Macro F1 | Macro Precision | Macro Recall | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear SVM** *(Calibrated)* | **99.06%** | **99.05%** | **99.06%** | **99.04%** | **99.91%** |
| **Logistic Regression** | 98.75% | 98.74% | 98.78% | 98.70% | 99.89% |
| **Multinomial Naive Bayes** | 96.17% | 96.15% | 96.11% | 96.20% | 99.18% |

### Why Linear SVM was Selected:
1. **Top Macro F1-Score (99.05%):** Accurately balances both False Positives and False Negatives.
2. **Maximum Margin Principle:** In high-dimensional sparse TF-IDF spaces (50,000 features), Linear SVM maximizes the margin between classes, offering superior generalization on subtle writing styles.
3. **Calibrated Probabilities:** Wrapped inside `CalibratedClassifierCV(cv=3)` via Platt scaling, converting decision boundary distances into true posterior probabilities essential for user confidence scores and LIME explainability.

---

## 3. Final Test Performance (Held-out Test Set)

Evaluated **strictly once** on the **5,825 test samples** (3,139 Real, 2,686 Fake) for unbiased performance reporting:

| Metric | Score |
| :--- | :---: |
| **Test Accuracy** | **99.07%** |
| **Macro F1-Score** | **99.07%** |
| **Macro Precision** | **99.09%** |
| **Macro Recall** | **99.04%** |
| **ROC-AUC Score** | **99.92%** |

### Final Test Confusion Matrix:
- **True Real News Correctly Detected:** 3,121 / 3,139
- **True Fake News Correctly Detected:** 2,650 / 2,686
- **False Positives (Real misclassified as Fake):** 18
- **False Negatives (Fake misclassified as Real):** 36

---

## 4. Generated Artifacts

- **Model Pipelines:** `models/best_model.joblib`, `models/linear_svm.joblib`, `models/logistic_regression.joblib`, `models/multinomial_nb.joblib`
- **Metadata:** `models/model_config.json`
- **Graphs:**
  - `reports/feature_ablation_comparison.png`
  - `reports/model_performance_comparison.png`
  - `reports/roc_curves_comparison.png`
  - `reports/*_confusion_matrix.png`
