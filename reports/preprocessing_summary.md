# TruthLens: Phase 2 – Data Preprocessing & Preparation Report

**Generated:** 2026-11-09T19:41:32.349341  
**Random State:** 42  
**Original Files Modified:** No

---

## 1. Data Loading Summary

| Metric | Value |
| :--- | :--- |
| Fake.csv columns | `['title', 'text', 'subject', 'date']` |
| True.csv columns | `['title', 'text', 'subject', 'date']` |
| Fake.csv raw records | 23,481 |
| True.csv raw records | 21,417 |
| **Total raw records** | **44,898** |
| Label mapping | 0 = Real News, 1 = Fake News |

---

## 2. Data Cleaning Summary

| Metric | Value |
| :--- | :--- |
| Records before cleaning | 44,898 |
| Null values (any column) | 0 |
| Empty title records | 0 |
| Empty text records | 631 |
| Empty both title + text | 0 |
| Garbled characters (title) | 0 |
| Garbled characters (text) | 0 |
| URL-corrupted date rows | 9 |
| Records removed (cleaning) | 0 |
| **Records after cleaning** | **44,898** |

---

## 3. Deduplication Summary

| Metric | Value |
| :--- | :--- |
| Records before dedup | 44,898 |
| Exact row duplicates | 211 |
| Content duplicates (title+text) | 5,795 |
| Title-only duplicates | 6,170 |
| Text-only duplicates | 6,258 |
| Cross-class text conflicts | 0 |
| Near-duplicates on normalized text | 276 |
| Records removed by raw dedup | 5,795 |
| **Records after full dedup** | **38,827** |

---

## 4. Text Preprocessing Summary

### Field Comparison

| Field | Empty After Cleaning | Mean Words | Median Words | Min Words | Max Words |
| :--- | :---: | :---: | :---: | :---: | :---: |
| title_clean | 1 | 12.5 | 12 | 0 | 44 |
| text_clean | 496 | 401.4 | 369 | 0 | 8280 |
| combined_clean | 1 | 410.4 | 379 | 0 | 8294 |

### Reuters Leakage Check

| Metric | Value |
| :--- | :--- |
| Reuters mentions before cleaning | 21,108 |
| Reuters mentions after cleaning | 0 |
| Leakage eliminated | True |

### Recommendation
> RECOMMENDED: Use 'combined_clean' (title + text) as the primary feature. This maximizes textual information, especially for the 630+ articles that have empty body text but valid headlines. Title-only and text-only fields are preserved for ablation experiments.

---

## 5. Final Clean Dataset

| Metric | Value |
| :--- | :--- |
| Total clean records | 38,827 |
| Real News (label=0) | 20,926 (53.9%) |
| Fake News (label=1) | 17,901 (46.1%) |
| Class balance ratio | 0.8554 |
| Imbalance handling needed | False |

---

## 6. Data Splitting Summary (70 / 15 / 15)

| Split | Records | Percentage | Fake (1) % |
| :--- | :---: | :---: | :---: |
| Training | 27,178 | 70.0% | 46.1% |
| Validation | 5,824 | 15.0% | 46.1% |
| Test | 5,825 | 15.0% | 46.11% |

### Leakage Verification

| Check | Overlap Count |
| :--- | :---: |
| Train ↔ Validation | 0 |
| Train ↔ Test | 0 |
| Validation ↔ Test | 0 |
| **Verification Status** | **PASSED - Zero overlap across all splits** |

---

## 7. TF-IDF Configuration

| Parameter | Value | Rationale |
| :--- | :--- | :--- |
| `stop_words` | `"english"` | Removes common English words (the, is, at, etc.) that do not carry discriminative information for fake vs. real news classification. |
| `ngram_range` | `(1, 2)` | Unigrams capture individual word frequencies. Bigrams capture two-word phrases like 'breaking news', 'anonymous source', 'according to', which may be more discriminative than individual words. |
| `max_features` | `50,000` | Limits vocabulary to the 50,000 most informative terms. Balances model capacity against overfitting risk. With ~39,000 documents, 50K features provides rich representation. |
| `min_df` | `3` | Ignores terms appearing in fewer than 3 documents. Removes extremely rare words (typos, unique proper nouns) that would add noise without generalizing to unseen data. |
| `sublinear_tf` | `True` | Applies logarithmic dampening: tf -> 1 + log(tf). Prevents very long articles from dominating simply because they repeat the same words many times. |

> **Fitting Policy:** CRITICAL: The TF-IDF vectorizer MUST be fitted ONLY on the training set. Validation and test sets are transformed using the training vocabulary. This prevents information leakage from evaluation data into the feature space.

---

## 8. Generated Files

| File | Location | Description |
| :--- | :--- | :--- |
| `cleaned_dataset.csv` | `dataset/` | Full cleaned dataset with all preprocessed fields |
| `train.csv` | `dataset/` | Training split (70%) |
| `validation.csv` | `dataset/` | Validation split (15%) |
| `test.csv` | `dataset/` | Test split (15%) |
| `preprocessing_report.json` | `reports/` | Machine-readable preprocessing metrics |
| `preprocessing_summary.md` | `reports/` | This human-readable report |

---

## 9. Preprocessing Decisions Log

| Decision | Rationale |
| :--- | :--- |
| Combined `title + text` as primary feature | Prevents loss of 630+ articles with empty body text; maximizes information |
| Strip Reuters/AP/AFP watermarks | Prevents 99.82% publisher leakage shortcut in True news |
| Remove URLs and email addresses | No semantic value for authenticity classification |
| Lowercase normalization | Ensures consistent TF-IDF token matching |
| Remove non-alphabetic characters | Reduces noise; TF-IDF operates on word tokens |
| Keep articles with empty body text | Headline alone provides sufficient classification signal |
| Drop content duplicates (title+text) | Prevents data leakage across splits |
| Stratified 70/15/15 split | Preserves class distribution; enables separate validation and test evaluation |
| TF-IDF fitted only on training set | Prevents information leakage from val/test vocabulary |

---

## 10. Readiness Assessment

The dataset is **READY for model development (Phase 3)**:

- All original files preserved untouched
- Labels verified and correctly assigned (0=Real, 1=Fake)
- Duplicates removed with zero cross-split leakage
- Publisher watermark leakage eliminated via preprocessing
- Balanced class distribution (~52% Fake / ~48% Real) requires no resampling
- Three text representations available for ablation experiments
- TF-IDF pipeline configured but NOT fitted (awaiting Phase 3)
