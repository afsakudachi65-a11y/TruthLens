# TruthLens: Comprehensive Dataset Inspection & Analysis Report

**Project:** TruthLens – AI-Powered Fake News Detection with Explainable Results  
**Dataset Source:** University / ISOT Fake News Dataset  
**Inspection Date:** 2026-11-04  
**Author:** TruthLens Lead Engineering Agent  

---

## 1. Executive Summary

This report documents the findings from the comprehensive inspection of the college-provided Fake News Dataset located in `dataset/`. The dataset consists of two primary CSV files: `Fake.csv` and `True.csv`. The dataset is well-balanced (~52.3% Fake vs. ~47.7% Real) with a total of **44,898 articles**.

A critical finding of this inspection is a severe **Publisher Leakage / Shortcut Bias**: **99.82%** of articles in `True.csv` contain wire-service attributions such as `(Reuters)` or `WASHINGTON (Reuters) -`, whereas only **1.37%** of `Fake.csv` articles contain them. Without strict regex preprocessing to strip these watermarks, machine learning models will achieve deceptively high accuracy (~99%) simply by detecting the word "Reuters", causing the model to fail when tested on real-world news from any other media source.

---

## 2. Dataset Files & Schema

### 2.1 File Overview
| File | File Size | Record Count | Number of Columns | Primary Class |
| :--- | :--- | :--- | :--- | :--- |
| `dataset/Fake.csv` | 62,789,876 bytes (62.8 MB) | 23,481 | 4 | Fake News |
| `dataset/True.csv` | 53,582,940 bytes (53.6 MB) | 21,417 | 4 | Real News |
| **Combined** | **116,372,816 bytes (116.4 MB)** | **44,898** | **4** | **Binary (Fake / Real)** |

### 2.2 Column Names & Data Types
Both CSV files share an identical 4-column schema:

| Column Name | Inferred Data Type | Semantic Role | Sample Content |
| :--- | :--- | :--- | :--- |
| `title` | `object` (string) | Headline / Feature | *"Donald Trump Sends Out Embarrassing New Year's Eve Message..."* |
| `text` | `object` (string) | Article Body / Feature | *"WASHINGTON (Reuters) - The head of a conservative Republican..."* |
| `subject` | `object` (string) | Topic Category (Metadata) | `News`, `politics`, `worldnews`, `politicsNews` |
| `date` | `object` (string) | Publication Date (Metadata) | `December 31, 2017`, `January 15, 2016` |

---

## 3. Class Representation & Distribution

### 3.1 Binary Representation Mapping
In accordance with machine learning standards:
- **`1` = Fake News** (Positive detection target)
- **`0` = Real / Authentic News** (Negative class)

### 3.2 Distribution Breakdown
| Class | Label | Record Count | Percentage |
| :--- | :---: | :---: | :---: |
| Fake News | `1` | 23,481 | 52.30% |
| Real News | `0` | 21,417 | 47.70% |
| **Total** | — | **44,898** | **100.00%** |

> **Assessment:** The dataset is exceptionally balanced. No synthetic sampling (such as SMOTE) or class reweighting is required during training.

### 3.3 Subject Category Distribution
- **Fake News Subjects:** `News` (9,050), `politics` (6,841), `left-news` (4,459), `Government News` (1,570), `US_News` (783), `Middle-east` (778).
- **True News Subjects:** `politicsNews` (11,272), `worldnews` (10,145).
- **Important Note:** Because the subject categories are completely disjoint between Fake and Real sets, the `subject` column **must not** be used as an input feature for text classification, as doing so would introduce synthetic categorical leakage.

---

## 4. Data Quality, Missing Values & Inconsistencies

### 4.1 Missing Values
- **Pandas Nulls (`NaN` / `None`):** 0 null values across all 4 columns in both files.
- **Empty / Whitespace-Only Body Texts:**
  - `Fake.csv`: **630 records** contain empty or pure whitespace strings in `text`.
  - `True.csv`: **1 record** contains an empty string in `text`.
- **Headline Completeness:** `title` is 100% complete and contains non-empty text in all 44,898 records.
- **Mitigation Strategy:** Combine headline and body as `raw_content = title + " " + text`. This guarantees that all articles have rich textual features and prevents dropping 631 valuable articles.

### 4.2 Duplicates
- **Exact Row Duplicates (all 4 columns identical):** 209 rows.
- **Headline Duplicates (`title` only):** 6,169 rows.
- **Body Duplicates (`text` only):** 6,252 rows.
- **Combined Content Duplicates (`title` + `text`):** 5,793 rows.
- **Cross-Class Label Conflicts:**
  - Non-empty text conflicts: **0** (There are zero non-empty texts labeled as both Fake and Real).
  - The only duplicate text across both files was the empty string `""`, which is eliminated when combining `title` and `text`.
- **Mitigation Strategy:** Drop duplicates on `title + " " + text`, preserving **39,105 unique, high-quality records** for model training and validation.

### 4.3 Inconsistencies & Anomalies
- **Date Column Corruption:** 9 records in `Fake.csv` have URLs accidentally written into both the `date` and `title` fields (e.g., `https://100percentfedup.com/...`). These will be normalized during text preprocessing.

---

## 5. Critical Finding: Source Attribution Leakage & Bias Mitigation

Our quantitative audit revealed an overwhelming publisher watermark in the authentic news corpus:
- **`21,378` out of `21,417` (99.82%)** of `True.csv` articles contain the substring `(Reuters)` or `Reuters`.
- Only **`322` out of `23,481` (1.37%)** of `Fake.csv` articles contain `Reuters`.

### Impact on Model Integrity:
If raw text is tokenized without stripping publisher watermarks, any linear classifier (Logistic Regression, Linear SVM, Naive Bayes) will assign an enormous negative coefficient to the token `"reuters"`. The model will learn a superficial shortcut:
$$\text{If article contains 'reuters'} \rightarrow \text{Real News}$$
Such a model will produce misleading 99% test accuracy on this specific dataset, but will completely fail when evaluating real news from BBC, CNN, The Hindu, AP, or New York Times.

### Engineering Solution in `predictor.py` and `train.py`:
A targeted regex preprocessor is integrated into the TF-IDF pipeline:
```python
# Strip wire-service headers (e.g., "WASHINGTON (Reuters) - ")
text = re.sub(r"^.{0,80}\((?:reuters|ap|afp)\)\s*[-–—]?\s*", " ", text, flags=re.IGNORECASE)
# Strip standalone news agency tokens
text = re.sub(r"\b(reuters|associated press|afp)\b", " ", text, flags=re.IGNORECASE)
```
This forces the classifiers to learn genuine semantic patterns, linguistic tone, and sensationalist rhetoric rather than publisher watermarks.

---

## 6. Preprocessing & Text Cleaning Pipeline

The text preprocessing engine executes the following steps in sequence:
1. **Field Fusion:** `raw_content = title + " " + text`.
2. **Wire Service Sanitization:** Strips Reuters/AP wire banners and tags.
3. **URL & Email Removal:** Removes `http://`, `https://`, `www.`, and email patterns.
4. **Case Normalization:** Converts text to lowercase.
5. **Special Character Stripping:** Removes punctuation, numbers, and symbols while keeping English alphabetic word tokens.
6. **Whitespace Collapse:** Trims and collapses multiple whitespace characters.
7. **TF-IDF Vectorization:**
   - Unigrams and Bigrams: `ngram_range=(1, 2)`
   - Sublinear term frequency scaling: `sublinear_tf=True`
   - English stop words removal: `stop_words="english"`
   - Vocabulary cutoff: `max_features=50,000`, `min_df=3`

---

## 7. Machine Learning Architecture Plan

### 7.1 Classifiers Selected
1. **Logistic Regression:**
   - Benchmark linear probabilistic model with $L_2$ regularization ($C=4.0$, `max_iter=1000`).
   - Highly interpretable coefficients and well-calibrated posterior probabilities.
2. **Multinomial Naive Bayes:**
   - Classical probabilistic text classification baseline with Laplace smoothing ($\alpha=0.1$).
   - Ultra-fast training and robust with sparse TF-IDF matrices.
3. **Linear Support Vector Machine (Linear SVM):**
   - Maximum-margin linear classifier (`LinearSVC(C=1.0)`).
   - Wrapped inside `CalibratedClassifierCV(cv=3)` via Platt scaling to output well-calibrated class probabilities required for LIME explainability.
4. **Best Model Selection:**
   - Evaluated on a 20% stratified holdout test set (7,821 articles).
   - Selected automatically based on Macro F1-Score.

### 7.2 Explainability Framework (LIME)
- Implemented via `TruthLensExplainer` in `explainability.py`.
- Generates Local Interpretable Model-agnostic Explanations for individual articles.
- Returns top $K$ influential tokens with signed weights:
  - **Positive weight (+):** Pushes classification toward **Fake News** (rendered in Red).
  - **Negative weight (-):** Pushes classification toward **Real News** (rendered in Green).
- Renders interactive surrogate breakdown in the Streamlit UI.

---

## 8. Verification Status & Next Steps

- [x] Dataset files located and verified in `dataset/Fake.csv` and `dataset/True.csv`.
- [x] Schema, missing values, duplicates, and publisher bias thoroughly analyzed.
- [x] Modular Python project files created (`app.py`, `predictor.py`, `train.py`, `explainability.py`, `model_loader.py`, `evaluation.py`, `requirements.txt`, `pages/`).
- [x] Preprocessing and training scripts prepared without running training.
- [ ] **Awaiting user approval before initiating Phase 3 model training.**

