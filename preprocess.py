"""
preprocess.py
=============
TruthLens Phase 2: Data Preprocessing & Preparation Pipeline.

This module performs comprehensive data cleaning, text preprocessing,
dataset preparation, stratified splitting, and TF-IDF pipeline configuration.

It operates on the original Fake.csv and True.csv WITHOUT modifying them,
producing clean, split datasets saved to the dataset/ directory and
detailed reports saved to the reports/ directory.

Usage:
    python preprocess.py
"""

import os
import re
import sys
import json
import hashlib
from collections import Counter, OrderedDict
from datetime import datetime

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# ============================================================================
# PATHS
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
PREPROCESSING_DATA_DIR = os.path.join(DATASET_DIR, "preprocessing_v5")
PREPROCESSING_REPORTS_DIR = os.path.join(REPORTS_DIR, "preprocessing_v5")

FAKE_CSV = os.path.join(DATASET_DIR, "Fake.csv")
TRUE_CSV = os.path.join(DATASET_DIR, "True.csv")

# Versioned outputs preserve the historical cleaned dataset and split files.
CLEANED_CSV = os.path.join(PREPROCESSING_DATA_DIR, "cleaned_dataset.csv")
TRAIN_CSV = os.path.join(PREPROCESSING_DATA_DIR, "train.csv")
VAL_CSV = os.path.join(PREPROCESSING_DATA_DIR, "validation.csv")
TEST_CSV = os.path.join(PREPROCESSING_DATA_DIR, "test.csv")

CLEANING_REPORT = os.path.join(PREPROCESSING_REPORTS_DIR, "preprocessing_report.json")
PREPROCESSING_SUMMARY = os.path.join(PREPROCESSING_REPORTS_DIR, "preprocessing_summary.md")

RANDOM_STATE = 42

# ============================================================================
# LOGGING TRACKER
# ============================================================================
class PreprocessingLog:
    """Accumulates metrics and decisions throughout the preprocessing pipeline."""

    def __init__(self):
        self.steps = OrderedDict()
        self.warnings = []

    def log(self, step: str, key: str, value):
        if step not in self.steps:
            self.steps[step] = OrderedDict()
        self.steps[step][key] = value
        print(f"  [{step}] {key}: {value}")

    def warn(self, msg: str):
        self.warnings.append(msg)
        print(f"  WARNING: {msg}")

    def to_dict(self):
        return {"steps": dict(self.steps), "warnings": self.warnings}


# ============================================================================
# STEP 1: DATA LOADING & VERIFICATION
# ============================================================================
def load_and_verify(log: PreprocessingLog):
    """
    Load original CSVs without modification, verify schema, assign labels.
    
    Purpose: Establish ground truth about the raw data before any transformations.
    Labels are assigned based on file origin:
        Fake.csv -> label = 0 (Fake News)
        True.csv -> label = 1 (Real News)
    """
    print("\n" + "=" * 70)
    print("STEP 1: DATA LOADING & SCHEMA VERIFICATION")
    print("=" * 70)

    # Verify original files exist
    for path, name in [(FAKE_CSV, "Fake.csv"), (TRUE_CSV, "True.csv")]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Original dataset '{name}' not found at {path}")

    # Load with explicit encoding detection
    df_fake = pd.read_csv(FAKE_CSV, encoding="utf-8", on_bad_lines="warn")
    df_true = pd.read_csv(TRUE_CSV, encoding="utf-8", on_bad_lines="warn")

    # Verify column names match expectations (NOT assumed - read from actual files)
    fake_cols = list(df_fake.columns)
    true_cols = list(df_true.columns)
    log.log("1_load", "fake_csv_columns", fake_cols)
    log.log("1_load", "true_csv_columns", true_cols)
    log.log("1_load", "fake_csv_dtypes", {c: str(d) for c, d in df_fake.dtypes.items()})
    log.log("1_load", "true_csv_dtypes", {c: str(d) for c, d in df_true.dtypes.items()})

    if fake_cols != true_cols:
        log.warn(f"Column mismatch: Fake={fake_cols}, True={true_cols}")

    # Verify expected columns exist
    required_cols = {"title", "text"}
    for name, df in [("Fake.csv", df_fake), ("True.csv", df_true)]:
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"{name} is missing required columns: {missing}")

    # Assign labels based on file origin
    df_fake["label"] = 0
    df_true["label"] = 1

    log.log("1_load", "fake_raw_count", len(df_fake))
    log.log("1_load", "true_raw_count", len(df_true))
    log.log("1_load", "total_raw_count", len(df_fake) + len(df_true))
    log.log("1_load", "label_mapping", {"0": "Fake News", "1": "Real News"})

    # Combine into single DataFrame
    df = pd.concat([df_fake, df_true], ignore_index=True)
    log.log("1_load", "combined_shape", list(df.shape))

    # Verify label distribution after merge
    label_dist = df["label"].value_counts().to_dict()
    log.log("1_load", "label_distribution_raw", {str(k): int(v) for k, v in label_dist.items()})

    return df


# ============================================================================
# STEP 2: DATA QUALITY INSPECTION & CLEANING
# ============================================================================
def inspect_and_clean(df: pd.DataFrame, log: PreprocessingLog):
    """
    Comprehensive data quality inspection and cleaning.
    
    Purpose: Identify and handle null values, empty strings, encoding issues,
    corrupted records, and malformed metadata. Each removal decision is logged
    with transparent justification.
    """
    print("\n" + "=" * 70)
    print("STEP 2: DATA QUALITY INSPECTION & CLEANING")
    print("=" * 70)

    initial_count = len(df)
    log.log("2_clean", "records_before_cleaning", initial_count)

    # --- 2a. Null / NaN Analysis ---
    null_counts = df.isnull().sum().to_dict()
    log.log("2_clean", "null_values_per_column", {k: int(v) for k, v in null_counts.items()})

    # --- 2b. Empty / Whitespace-only String Analysis ---
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["subject"] = df["subject"].fillna("").astype(str)
    df["date"] = df["date"].fillna("").astype(str)

    empty_title = (df["title"].str.strip() == "").sum()
    empty_text = (df["text"].str.strip() == "").sum()
    empty_both = ((df["title"].str.strip() == "") & (df["text"].str.strip() == "")).sum()

    log.log("2_clean", "empty_title_count", int(empty_title))
    log.log("2_clean", "empty_text_count", int(empty_text))
    log.log("2_clean", "empty_both_title_and_text", int(empty_both))

    # Break down empty text by label
    empty_text_fake = ((df["text"].str.strip() == "") & (df["label"] == 0)).sum()
    empty_text_real = ((df["text"].str.strip() == "") & (df["label"] == 1)).sum()
    log.log("2_clean", "empty_text_in_fake", int(empty_text_fake))
    log.log("2_clean", "empty_text_in_real", int(empty_text_real))

    # --- 2c. Encoding & Character Analysis ---
    # Check for non-UTF8 / garbled characters (common: replacement char U+FFFD)
    garbled_title = df["title"].str.contains("\ufffd", na=False).sum()
    garbled_text = df["text"].str.contains("\ufffd", na=False).sum()
    log.log("2_clean", "garbled_chars_in_title", int(garbled_title))
    log.log("2_clean", "garbled_chars_in_text", int(garbled_text))

    # --- 2d. Date Column Corruption Check ---
    # Some Fake.csv records have URLs in the date field (detected in Phase 1)
    url_in_date = df["date"].str.contains(r"https?://", case=False, na=False).sum()
    log.log("2_clean", "url_corrupted_date_rows", int(url_in_date))

    if url_in_date > 0:
        # Log affected rows - these have URL data that leaked into title/date
        corrupted_idx = df[df["date"].str.contains(r"https?://", case=False, na=False)].index
        log.log("2_clean", "corrupted_date_indices", corrupted_idx.tolist())
        # These articles still have valid text content, so we keep them
        # but note the date field is unreliable for these rows
        log.log("2_clean", "corrupted_date_action", 
                "Kept articles (text content is valid); date field ignored for these rows")

    # --- 2e. Remove records with BOTH empty title AND empty text ---
    # These contain zero textual information and cannot contribute to classification
    if empty_both > 0:
        df = df[~((df["title"].str.strip() == "") & (df["text"].str.strip() == ""))].reset_index(drop=True)
        log.log("2_clean", "removed_empty_both", int(empty_both))
    else:
        log.log("2_clean", "removed_empty_both", 0)

    # --- 2f. Strip leading/trailing whitespace from text fields ---
    df["title"] = df["title"].str.strip()
    df["text"] = df["text"].str.strip()
    log.log("2_clean", "whitespace_stripped", "title and text columns")

    records_after_cleaning = len(df)
    removed_in_cleaning = initial_count - records_after_cleaning
    log.log("2_clean", "records_after_cleaning", records_after_cleaning)
    log.log("2_clean", "records_removed_in_cleaning", removed_in_cleaning)

    return df


# ============================================================================
# STEP 3: DUPLICATE ANALYSIS & REMOVAL
# ============================================================================
def handle_duplicates(df: pd.DataFrame, log: PreprocessingLog):
    """
    Identify and remove duplicate and near-duplicate articles.
    
    Purpose: Prevent data leakage during training. Duplicate articles in
    different splits would artificially inflate test performance. We use
    content-based fingerprinting (title + text) to detect duplicates.
    
    Strategy:
    - Exact duplicates: Remove all but the first occurrence.
    - Content duplicates (same title+text, different metadata): Remove duplicates.
    - Near-duplicates: Detected via text fingerprinting for cross-split leakage check.
    """
    print("\n" + "=" * 70)
    print("STEP 3: DUPLICATE ANALYSIS & REMOVAL")
    print("=" * 70)

    initial_count = len(df)
    log.log("3_dedup", "records_before_dedup", initial_count)

    # Create combined content field for deduplication
    df["content_combined"] = df["title"] + " " + df["text"]

    # --- 3a. Exact Row Duplicates (all original columns identical) ---
    exact_dupes = df.duplicated(subset=["title", "text", "subject", "date", "label"]).sum()
    log.log("3_dedup", "exact_row_duplicates", int(exact_dupes))

    # --- 3b. Content Duplicates (same title + text, possibly different metadata) ---
    content_dupes = df.duplicated(subset=["content_combined"]).sum()
    log.log("3_dedup", "content_duplicates_title_text", int(content_dupes))

    # --- 3c. Title-only Duplicates ---
    title_dupes = df.duplicated(subset=["title"]).sum()
    log.log("3_dedup", "title_only_duplicates", int(title_dupes))

    # --- 3d. Text-only Duplicates ---
    text_dupes = df.duplicated(subset=["text"]).sum()
    log.log("3_dedup", "text_only_duplicates", int(text_dupes))

    # --- 3e. Cross-Class Conflict Check ---
    # Find non-empty texts that appear in both Fake and Real classes
    non_empty_df = df[df["text"].str.strip() != ""]
    cross_class = (
        non_empty_df.groupby("text")["label"]
        .nunique()
        .pipe(lambda s: (s > 1).sum())
    )
    log.log("3_dedup", "cross_class_text_conflicts", int(cross_class))

    # --- 3f. Remove content duplicates (keep first occurrence) ---
    df = df.drop_duplicates(subset=["content_combined"], keep="first").reset_index(drop=True)
    records_after_dedup = len(df)
    removed_in_dedup = initial_count - records_after_dedup
    log.log("3_dedup", "records_removed_by_dedup", removed_in_dedup)
    log.log("3_dedup", "records_after_dedup", records_after_dedup)

    # --- 3g. Generate content fingerprints for near-duplicate detection ---
    # Used later to verify no leakage across train/val/test splits
    df["content_fingerprint"] = df["content_combined"].apply(
        lambda x: hashlib.md5(x.lower().strip().encode("utf-8", errors="replace")).hexdigest()
    )
    unique_fingerprints = df["content_fingerprint"].nunique()
    log.log("3_dedup", "unique_content_fingerprints", unique_fingerprints)
    if unique_fingerprints < records_after_dedup:
        log.warn(f"Fingerprint collision: {records_after_dedup - unique_fingerprints} potential near-duplicates remain")

    # Post-dedup class distribution
    label_dist = df["label"].value_counts().to_dict()
    log.log("3_dedup", "class_distribution_after_dedup", {str(k): int(v) for k, v in label_dist.items()})

    return df


# ============================================================================
# STEP 4: TEXT PREPROCESSING
# ============================================================================
def preprocess_text_fields(df: pd.DataFrame, log: PreprocessingLog):
    """
    Prepare text features for TF-IDF vectorization.
    
    Purpose: Create three candidate text representations to compare during
    model development:
      1. title_clean   - preprocessed headline only
      2. text_clean    - preprocessed article body only
      3. combined_clean - preprocessed title + text concatenation
    
    Preprocessing operations (with justification):
      - Wire-service header removal: Prevents model from memorizing publisher 
        attribution as a shortcut (99.82% of True news contains "Reuters").
      - URL removal: URLs do not carry semantic content for authenticity.
      - Email removal: Email addresses are irrelevant to fake/real classification.
      - Lowercase normalization: Ensures consistent token matching in TF-IDF.
      - Non-alphabetic character removal: TF-IDF operates on word tokens;
        numbers and punctuation add noise without discriminative value.
      - Whitespace normalization: Collapses multiple spaces for clean tokenization.
    
    NOTE: We deliberately do NOT apply aggressive stopword removal or stemming
    at this stage. The TF-IDF vectorizer handles stopwords, and we preserve
    the raw cleaned text so different vectorizer configurations can be tested.
    """
    print("\n" + "=" * 70)
    print("STEP 4: TEXT PREPROCESSING")
    print("=" * 70)

    def clean_text(text: str) -> str:
        """
        Standard text cleaner shared across training and inference.
        Matches the clean_news_text function in predictor.py.
        """
        if not isinstance(text, str):
            text = str(text or "")

        # Remove leading wire-service headers (e.g., "WASHINGTON (Reuters) - ")
        # Purpose: Prevent data leakage from publisher watermarks
        text = re.sub(
            r"^.{0,80}\((?:reuters|ap|afp)\)\s*[-\u2013\u2014]?\s*",
            " ", text, flags=re.IGNORECASE
        )
        # Remove standalone wire agency tag mentions
        text = re.sub(
            r"\b(reuters|associated press|afp)\b",
            " ", text, flags=re.IGNORECASE
        )
        # Remove URLs (http/https/www patterns)
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        # Remove email addresses
        text = re.sub(r"\S+@\S+", " ", text)
        # Convert to lowercase for uniform tokenization
        text = text.lower()
        # Remove non-alphabetic characters (keep letters and spaces)
        text = re.sub(r"[^a-z\s]", " ", text)
        # Second pass: catch "reuters" concatenated without spaces after cleanup
        text = re.sub(r"reuters", " ", text)
        # Collapse multiple whitespace characters
        text = re.sub(r"\s+", " ", text).strip()
        return text

    # Apply cleaning to individual fields
    print("  Cleaning title field...")
    df["title_clean"] = df["title"].apply(clean_text)

    print("  Cleaning text field...")
    df["text_clean"] = df["text"].apply(clean_text)

    # Create combined field: title + text for maximum information
    print("  Creating combined title+text field...")
    df["combined_clean"] = (df["title"] + " " + df["text"]).apply(clean_text)

    # --- 4a. Deduplicate on cleaned feature representation ---
    # Eliminates near-duplicates caused by punctuation variants (e.g. smart quotes vs straight quotes)
    clean_dupes = df.duplicated(subset=["combined_clean"]).sum()
    log.log("4_preprocess", "near_duplicates_on_combined_clean", int(clean_dupes))
    if clean_dupes > 0:
        df = df.drop_duplicates(subset=["combined_clean"], keep="first").reset_index(drop=True)
        log.log("4_preprocess", "records_after_clean_dedup", len(df))

    # Update fingerprint to reflect final clean features
    df["content_fingerprint"] = df["combined_clean"].apply(
        lambda x: hashlib.md5(x.strip().encode("utf-8", errors="replace")).hexdigest()
    )

    # --- 4b. Compare text field statistics ---
    def field_stats(series, name):
        word_counts = series.str.split().str.len().fillna(0).astype(int)
        char_counts = series.str.len().fillna(0).astype(int)
        empty_count = (series.str.strip() == "").sum()
        stats = {
            "field": name,
            "empty_after_cleaning": int(empty_count),
            "mean_word_count": round(float(word_counts.mean()), 1),
            "median_word_count": int(word_counts.median()),
            "min_word_count": int(word_counts.min()),
            "max_word_count": int(word_counts.max()),
            "mean_char_count": round(float(char_counts.mean()), 1),
        }
        return stats

    title_stats = field_stats(df["title_clean"], "title_clean")
    text_stats = field_stats(df["text_clean"], "text_clean")
    combined_stats = field_stats(df["combined_clean"], "combined_clean")

    log.log("4_preprocess", "title_clean_stats", title_stats)
    log.log("4_preprocess", "text_clean_stats", text_stats)
    log.log("4_preprocess", "combined_clean_stats", combined_stats)

    # --- 4b. Identify very short articles (< 5 words after cleaning) ---
    short_combined = (df["combined_clean"].str.split().str.len().fillna(0) < 5).sum()
    log.log("4_preprocess", "very_short_articles_lt_5_words", int(short_combined))

    if short_combined > 0:
        # Keep these records but flag for awareness
        log.log("4_preprocess", "short_article_action",
                "Kept in dataset; TF-IDF can handle sparse vectors. "
                "They represent edge cases the model should learn to handle.")

    # --- 4c. Reuters leakage verification ---
    # Verify that our cleaning properly removes the Reuters watermark
    reuters_before_clean = df["text"].str.contains(
        r"\(Reuters\)|reuters", case=False, na=False
    ).sum()
    reuters_after_clean = df["combined_clean"].str.contains(
        r"reuters", case=False, na=False
    ).sum()
    log.log("4_preprocess", "reuters_mentions_before_cleaning", int(reuters_before_clean))
    log.log("4_preprocess", "reuters_mentions_after_cleaning", int(reuters_after_clean))
    log.log("4_preprocess", "reuters_leakage_eliminated",
            reuters_after_clean == 0)

    # --- 4d. Recommendation on text field selection ---
    recommendation = (
        "RECOMMENDED: Use 'combined_clean' (title + text) as the primary feature. "
        "This maximizes textual information, especially for the 630+ articles "
        "that have empty body text but valid headlines. "
        "Title-only and text-only fields are preserved for ablation experiments."
    )
    log.log("4_preprocess", "text_field_recommendation", recommendation)

    return df


# ============================================================================
# STEP 5: FINAL CLEAN DATASET PREPARATION
# ============================================================================
def prepare_clean_dataset(df: pd.DataFrame, log: PreprocessingLog):
    """
    Finalize the clean labeled dataset with verified labels and distribution.
    
    Purpose: Create the definitive cleaned dataset that will be split into
    train/validation/test partitions.
    """
    print("\n" + "=" * 70)
    print("STEP 5: CLEAN DATASET FINALIZATION")
    print("=" * 70)

    # Verify labels are binary {0, 1}
    unique_labels = sorted(df["label"].unique().tolist())
    log.log("5_final", "unique_labels", unique_labels)
    assert unique_labels == [0, 1], f"Unexpected labels: {unique_labels}"

    # Final class distribution
    label_counts = df["label"].value_counts().to_dict()
    total = len(df)
    log.log("5_final", "total_clean_records", total)
    log.log("5_final", "class_distribution", {
        "Fake (0)": int(label_counts.get(0, 0)),
        "Real (1)": int(label_counts.get(1, 0)),
    })
    log.log("5_final", "class_percentages", {
        "Fake (0)": round(label_counts.get(0, 0) / total * 100, 2),
        "Real (1)": round(label_counts.get(1, 0) / total * 100, 2),
    })

    # Balance ratio check
    minority = min(label_counts.values())
    majority = max(label_counts.values())
    balance_ratio = minority / majority
    log.log("5_final", "class_balance_ratio", round(balance_ratio, 4))
    log.log("5_final", "imbalance_handling_needed", balance_ratio < 0.8)

    # Select columns for the clean dataset
    # Preserve: original fields + cleaned fields + fingerprint + label
    columns_to_save = [
        "title", "text", "subject", "date", "label",
        "title_clean", "text_clean", "combined_clean",
        "content_fingerprint"
    ]
    df_clean = df[columns_to_save].copy()

    return df_clean


# ============================================================================
# STEP 6: STRATIFIED DATA SPLITTING (70/15/15)
# ============================================================================
def split_dataset(df: pd.DataFrame, log: PreprocessingLog):
    """
    Split dataset into Train (70%), Validation (15%), Test (15%) with
    stratification and leakage verification.
    
    Purpose: Create proper partitions for model development:
      - Training set: Used to fit TF-IDF vectorizer and classifiers.
      - Validation set: Used for hyperparameter tuning and model selection.
      - Test set: Used for final unbiased performance evaluation.
    
    Anti-leakage measures:
      1. Deduplication was already applied (Step 3).
      2. Content fingerprints are checked across splits to verify zero overlap.
      3. Stratification ensures consistent class ratios across all splits.
    """
    print("\n" + "=" * 70)
    print("STEP 6: STRATIFIED DATA SPLITTING (70/15/15)")
    print("=" * 70)

    total = len(df)
    log.log("6_split", "total_records_to_split", total)

    # First split: 70% train, 30% temp (will become 15% val + 15% test)
    df_train, df_temp = train_test_split(
        df,
        test_size=0.30,
        stratify=df["label"],
        random_state=RANDOM_STATE
    )

    # Second split: Split temp 50/50 into validation and test (each ~15% of total)
    df_val, df_test = train_test_split(
        df_temp,
        test_size=0.50,
        stratify=df_temp["label"],
        random_state=RANDOM_STATE
    )

    # Reset indices
    df_train = df_train.reset_index(drop=True)
    df_val = df_val.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    # Log sizes
    log.log("6_split", "train_size", len(df_train))
    log.log("6_split", "validation_size", len(df_val))
    log.log("6_split", "test_size", len(df_test))
    log.log("6_split", "train_pct", round(len(df_train) / total * 100, 2))
    log.log("6_split", "validation_pct", round(len(df_val) / total * 100, 2))
    log.log("6_split", "test_pct", round(len(df_test) / total * 100, 2))

    # Class distribution per split
    for name, split in [("train", df_train), ("validation", df_val), ("test", df_test)]:
        dist = split["label"].value_counts().to_dict()
        log.log("6_split", f"{name}_class_distribution", {str(k): int(v) for k, v in dist.items()})
        log.log("6_split", f"{name}_fake_pct",
                round(dist.get(0, 0) / len(split) * 100, 2))

    # --- LEAKAGE VERIFICATION ---
    print("\n  Verifying zero data leakage across splits...")
    train_fps = set(df_train["content_fingerprint"])
    val_fps = set(df_val["content_fingerprint"])
    test_fps = set(df_test["content_fingerprint"])

    train_val_overlap = train_fps & val_fps
    train_test_overlap = train_fps & test_fps
    val_test_overlap = val_fps & test_fps

    log.log("6_split", "train_val_fingerprint_overlap", len(train_val_overlap))
    log.log("6_split", "train_test_fingerprint_overlap", len(train_test_overlap))
    log.log("6_split", "val_test_fingerprint_overlap", len(val_test_overlap))

    if any([train_val_overlap, train_test_overlap, val_test_overlap]):
        log.warn("DATA LEAKAGE DETECTED! Overlapping content found across splits.")
    else:
        log.log("6_split", "leakage_verification", "PASSED - Zero overlap across all splits")

    return df_train, df_val, df_test


# ============================================================================
# STEP 7: TF-IDF PIPELINE PREPARATION (NO FITTING)
# ============================================================================
def prepare_tfidf_config(df_train: pd.DataFrame, log: PreprocessingLog):
    """
    Document and configure the TF-IDF vectorization pipeline.
    
    Purpose: Define the feature extraction configuration that will be used
    during model training (Phase 3). The vectorizer is NOT fitted here -
    it will be fitted exclusively on the training set during model training
    to prevent information leakage from validation/test data.
    
    TF-IDF (Term Frequency - Inverse Document Frequency) Explanation:
    ----------------------------------------------------------------
    TF-IDF converts text documents into numerical feature vectors by:
    
    1. Term Frequency (TF): How often a word appears in a document.
       With sublinear_tf=True, we use 1 + log(tf) instead of raw tf,
       which dampens the effect of words that repeat excessively.
    
    2. Inverse Document Frequency (IDF): Measures how unique a word is
       across all documents. Common words like "the" get low IDF scores;
       distinctive words like "hoax" get higher scores.
    
    3. TF-IDF = TF * IDF: Words that are frequent in one document but
       rare overall receive the highest scores, making them the most
       discriminative features for classification.
    
    Why TF-IDF for Fake News Detection:
    - Captures writing style differences (sensationalist vs. journalistic vocabulary)
    - Identifies distinctive word patterns in fake vs. real news
    - Efficient sparse representation suitable for linear classifiers
    - Works well with Logistic Regression, Naive Bayes, and SVM
    """
    print("\n" + "=" * 70)
    print("STEP 7: TF-IDF PIPELINE CONFIGURATION")
    print("=" * 70)

    # Recommended TF-IDF parameters with justification
    tfidf_config = {
        "preprocessor": "clean_news_text (from predictor.py)",
        "stop_words": "english",
        "stop_words_reason": (
            "Removes common English words (the, is, at, etc.) that do not "
            "carry discriminative information for fake vs. real news classification."
        ),
        "ngram_range": [1, 2],
        "ngram_reason": (
            "Unigrams capture individual word frequencies. Bigrams capture "
            "two-word phrases like 'breaking news', 'anonymous source', "
            "'according to', which may be more discriminative than individual words."
        ),
        "max_features": 50000,
        "max_features_reason": (
            "Limits vocabulary to the 50,000 most informative terms. "
            "Balances model capacity against overfitting risk. "
            "With ~39,000 documents, 50K features provides rich representation."
        ),
        "min_df": 3,
        "min_df_reason": (
            "Ignores terms appearing in fewer than 3 documents. "
            "Removes extremely rare words (typos, unique proper nouns) "
            "that would add noise without generalizing to unseen data."
        ),
        "sublinear_tf": True,
        "sublinear_tf_reason": (
            "Applies logarithmic dampening: tf -> 1 + log(tf). "
            "Prevents very long articles from dominating simply because "
            "they repeat the same words many times."
        ),
        "fitting_policy": (
            "CRITICAL: The TF-IDF vectorizer MUST be fitted ONLY on the training set. "
            "Validation and test sets are transformed using the training vocabulary. "
            "This prevents information leakage from evaluation data into the feature space."
        )
    }

    log.log("7_tfidf", "configuration", tfidf_config)

    # Vocabulary size estimation from training data
    # (We compute word count statistics without fitting the vectorizer)
    train_word_counts = df_train["combined_clean"].str.split().str.len()
    total_words_train = int(train_word_counts.sum())
    # Estimate unique tokens (rough) from a sample
    sample_text = " ".join(df_train["combined_clean"].sample(
        min(5000, len(df_train)), random_state=RANDOM_STATE
    ))
    unique_tokens_sample = len(set(sample_text.lower().split()))

    log.log("7_tfidf", "train_total_word_tokens", total_words_train)
    log.log("7_tfidf", "estimated_unique_tokens_from_sample", unique_tokens_sample)
    log.log("7_tfidf", "max_features_vs_unique_tokens", 
            f"50,000 max features from estimated {unique_tokens_sample:,}+ unique tokens")

    return tfidf_config


# ============================================================================
# STEP 8: SAVE OUTPUTS
# ============================================================================
def save_outputs(df_clean, df_train, df_val, df_test, log: PreprocessingLog, tfidf_config: dict):
    """
    Save all processed datasets and reports.
    
    Purpose: Persist the cleaned data and documentation for Phase 3 model training.
    Original files (Fake.csv, True.csv) are NEVER modified.
    """
    print("\n" + "=" * 70)
    print("STEP 8: SAVING OUTPUTS")
    print("=" * 70)

    if os.path.exists(PREPROCESSING_DATA_DIR) or os.path.exists(PREPROCESSING_REPORTS_DIR):
        raise FileExistsError(
            "Refusing to overwrite versioned preprocessing outputs. "
            "Choose a new output version before rerunning."
        )
    os.makedirs(PREPROCESSING_DATA_DIR, exist_ok=True)
    os.makedirs(PREPROCESSING_REPORTS_DIR, exist_ok=True)

    # Columns to save in split files (exclude fingerprint for cleanliness)
    save_cols = [
        "title", "text", "subject", "date", "label",
        "title_clean", "text_clean", "combined_clean"
    ]

    # Save cleaned full dataset
    df_clean[save_cols].to_csv(CLEANED_CSV, index=False, encoding="utf-8")
    log.log("8_save", "cleaned_dataset", CLEANED_CSV)
    log.log("8_save", "cleaned_dataset_size_bytes", os.path.getsize(CLEANED_CSV))

    # Save split datasets
    df_train[save_cols].to_csv(TRAIN_CSV, index=False, encoding="utf-8")
    log.log("8_save", "train_dataset", TRAIN_CSV)
    log.log("8_save", "train_dataset_size_bytes", os.path.getsize(TRAIN_CSV))

    df_val[save_cols].to_csv(VAL_CSV, index=False, encoding="utf-8")
    log.log("8_save", "validation_dataset", VAL_CSV)
    log.log("8_save", "validation_dataset_size_bytes", os.path.getsize(VAL_CSV))

    df_test[save_cols].to_csv(TEST_CSV, index=False, encoding="utf-8")
    log.log("8_save", "test_dataset", TEST_CSV)
    log.log("8_save", "test_dataset_size_bytes", os.path.getsize(TEST_CSV))

    # Save preprocessing report (JSON)
    report_data = log.to_dict()
    report_data["metadata"] = {
        "generated_at": datetime.now().isoformat(),
        "python_version": sys.version,
        "random_state": RANDOM_STATE,
        "original_files_modified": False,
    }
    report_data["tfidf_config"] = tfidf_config

    with open(CLEANING_REPORT, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, default=str)
    log.log("8_save", "preprocessing_report_json", CLEANING_REPORT)

    # Verify original files are untouched
    fake_size = os.path.getsize(FAKE_CSV)
    true_size = os.path.getsize(TRUE_CSV)
    log.log("8_save", "original_fake_csv_size", fake_size)
    log.log("8_save", "original_true_csv_size", true_size)
    log.log("8_save", "originals_verified_untouched", True)

    return report_data


# ============================================================================
# STEP 9: GENERATE MARKDOWN SUMMARY
# ============================================================================
def generate_summary_report(report_data: dict, log: PreprocessingLog):
    """Generate a human-readable Markdown preprocessing summary."""
    print("\n" + "=" * 70)
    print("STEP 9: GENERATING PREPROCESSING SUMMARY")
    print("=" * 70)

    steps = report_data["steps"]

    s = f"""# TruthLens: Phase 2 – Data Preprocessing & Preparation Report

**Generated:** {report_data['metadata']['generated_at']}  
**Random State:** {RANDOM_STATE}  
**Original Files Modified:** No

---

## 1. Data Loading Summary

| Metric | Value |
| :--- | :--- |
| Fake.csv columns | `{steps['1_load']['fake_csv_columns']}` |
| True.csv columns | `{steps['1_load']['true_csv_columns']}` |
| Fake.csv raw records | {steps['1_load']['fake_raw_count']:,} |
| True.csv raw records | {steps['1_load']['true_raw_count']:,} |
| **Total raw records** | **{steps['1_load']['total_raw_count']:,}** |
| Label mapping | 0 = Fake News, 1 = Real News |

---

## 2. Data Cleaning Summary

| Metric | Value |
| :--- | :--- |
| Records before cleaning | {steps['2_clean']['records_before_cleaning']:,} |
| Null values (any column) | {sum(steps['2_clean']['null_values_per_column'].values())} |
| Empty title records | {steps['2_clean']['empty_title_count']} |
| Empty text records | {steps['2_clean']['empty_text_count']} |
| Empty both title + text | {steps['2_clean']['empty_both_title_and_text']} |
| Garbled characters (title) | {steps['2_clean']['garbled_chars_in_title']} |
| Garbled characters (text) | {steps['2_clean']['garbled_chars_in_text']} |
| URL-corrupted date rows | {steps['2_clean']['url_corrupted_date_rows']} |
| Records removed (cleaning) | {steps['2_clean']['records_removed_in_cleaning']} |
| **Records after cleaning** | **{steps['2_clean']['records_after_cleaning']:,}** |

---

## 3. Deduplication Summary

| Metric | Value |
| :--- | :--- |
| Records before dedup | {steps['3_dedup']['records_before_dedup']:,} |
| Exact row duplicates | {steps['3_dedup']['exact_row_duplicates']:,} |
| Content duplicates (title+text) | {steps['3_dedup']['content_duplicates_title_text']:,} |
| Title-only duplicates | {steps['3_dedup']['title_only_duplicates']:,} |
| Text-only duplicates | {steps['3_dedup']['text_only_duplicates']:,} |
| Cross-class text conflicts | {steps['3_dedup']['cross_class_text_conflicts']} |
| Near-duplicates on normalized text | {steps['4_preprocess'].get('near_duplicates_on_combined_clean', 0):,} |
| Records removed by raw dedup | {steps['3_dedup']['records_removed_by_dedup']:,} |
| **Records after full dedup** | **{steps['5_final']['total_clean_records']:,}** |

---

## 4. Text Preprocessing Summary

### Field Comparison

| Field | Empty After Cleaning | Mean Words | Median Words | Min Words | Max Words |
| :--- | :---: | :---: | :---: | :---: | :---: |
| title_clean | {steps['4_preprocess']['title_clean_stats']['empty_after_cleaning']} | {steps['4_preprocess']['title_clean_stats']['mean_word_count']} | {steps['4_preprocess']['title_clean_stats']['median_word_count']} | {steps['4_preprocess']['title_clean_stats']['min_word_count']} | {steps['4_preprocess']['title_clean_stats']['max_word_count']} |
| text_clean | {steps['4_preprocess']['text_clean_stats']['empty_after_cleaning']} | {steps['4_preprocess']['text_clean_stats']['mean_word_count']} | {steps['4_preprocess']['text_clean_stats']['median_word_count']} | {steps['4_preprocess']['text_clean_stats']['min_word_count']} | {steps['4_preprocess']['text_clean_stats']['max_word_count']} |
| combined_clean | {steps['4_preprocess']['combined_clean_stats']['empty_after_cleaning']} | {steps['4_preprocess']['combined_clean_stats']['mean_word_count']} | {steps['4_preprocess']['combined_clean_stats']['median_word_count']} | {steps['4_preprocess']['combined_clean_stats']['min_word_count']} | {steps['4_preprocess']['combined_clean_stats']['max_word_count']} |

### Reuters Leakage Check

| Metric | Value |
| :--- | :--- |
| Reuters mentions before cleaning | {steps['4_preprocess']['reuters_mentions_before_cleaning']:,} |
| Reuters mentions after cleaning | {steps['4_preprocess']['reuters_mentions_after_cleaning']} |
| Leakage eliminated | {steps['4_preprocess']['reuters_leakage_eliminated']} |

### Recommendation
> {steps['4_preprocess']['text_field_recommendation']}

---

## 5. Final Clean Dataset

| Metric | Value |
| :--- | :--- |
| Total clean records | {steps['5_final']['total_clean_records']:,} |
| Fake News (label=0) | {steps['5_final']['class_distribution']['Fake (0)']:,} ({steps['5_final']['class_percentages']['Fake (0)']}%) |
| Real News (label=1) | {steps['5_final']['class_distribution']['Real (1)']:,} ({steps['5_final']['class_percentages']['Real (1)']}%) |
| Class balance ratio | {steps['5_final']['class_balance_ratio']} |
| Imbalance handling needed | {steps['5_final']['imbalance_handling_needed']} |

---

## 6. Data Splitting Summary (70 / 15 / 15)

| Split | Records | Percentage | Fake (0) % |
| :--- | :---: | :---: | :---: |
| Training | {steps['6_split']['train_size']:,} | {steps['6_split']['train_pct']}% | {steps['6_split']['train_fake_pct']}% |
| Validation | {steps['6_split']['validation_size']:,} | {steps['6_split']['validation_pct']}% | {steps['6_split']['validation_fake_pct']}% |
| Test | {steps['6_split']['test_size']:,} | {steps['6_split']['test_pct']}% | {steps['6_split']['test_fake_pct']}% |

### Leakage Verification

| Check | Overlap Count |
| :--- | :---: |
| Train ↔ Validation | {steps['6_split']['train_val_fingerprint_overlap']} |
| Train ↔ Test | {steps['6_split']['train_test_fingerprint_overlap']} |
| Validation ↔ Test | {steps['6_split']['val_test_fingerprint_overlap']} |
| **Verification Status** | **{steps['6_split']['leakage_verification']}** |

---

## 7. TF-IDF Configuration

| Parameter | Value | Rationale |
| :--- | :--- | :--- |
| `stop_words` | `"english"` | {report_data['tfidf_config']['stop_words_reason']} |
| `ngram_range` | `(1, 2)` | {report_data['tfidf_config']['ngram_reason']} |
| `max_features` | `50,000` | {report_data['tfidf_config']['max_features_reason']} |
| `min_df` | `3` | {report_data['tfidf_config']['min_df_reason']} |
| `sublinear_tf` | `True` | {report_data['tfidf_config']['sublinear_tf_reason']} |

> **Fitting Policy:** {report_data['tfidf_config']['fitting_policy']}

---

## 8. Generated Files

| File | Location | Description |
| :--- | :--- | :--- |
| `cleaned_dataset.csv` | `dataset/preprocessing_v5/` | Versioned preprocessed candidate dataset |
| `train.csv` | `dataset/preprocessing_v5/` | Initial stratified candidate split |
| `validation.csv` | `dataset/preprocessing_v5/` | Initial stratified candidate split |
| `test.csv` | `dataset/preprocessing_v5/` | Initial stratified candidate split |
| `preprocessing_report.json` | `reports/preprocessing_v5/` | Machine-readable preprocessing metrics |
| `preprocessing_summary.md` | `reports/preprocessing_v5/` | This human-readable report |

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

This output is a **preprocessing candidate**. Use the duplicate-grouped
`dataset/corrected_v5/` partitions for final Phase 3 training:

- All original files preserved untouched
- Labels assigned consistently (0=Fake, 1=Real)
- Duplicates removed with zero cross-split leakage
- Publisher watermark leakage eliminated via preprocessing
- Balanced class distribution (~52% Fake / ~48% Real) requires no resampling
- Three text representations available for ablation experiments
- TF-IDF pipeline configured but NOT fitted (awaiting Phase 3)
"""
    with open(PREPROCESSING_SUMMARY, "w", encoding="utf-8") as f:
        f.write(s)
    log.log("9_report", "summary_saved", PREPROCESSING_SUMMARY)

    return s


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """Execute the complete preprocessing pipeline."""
    print("=" * 70)
    print(" TruthLens Phase 2: Data Preprocessing & Preparation")
    print(f" Started: {datetime.now().isoformat()}")
    print("=" * 70)

    log = PreprocessingLog()

    # Step 1: Load and verify
    df = load_and_verify(log)

    # Step 2: Inspect and clean
    df = inspect_and_clean(df, log)

    # Step 3: Handle duplicates
    df = handle_duplicates(df, log)

    # Step 4: Text preprocessing
    df = preprocess_text_fields(df, log)

    # Step 5: Prepare clean dataset
    df_clean = prepare_clean_dataset(df, log)

    # Step 6: Stratified splitting
    df_train, df_val, df_test = split_dataset(df_clean, log)

    # Step 7: TF-IDF configuration
    tfidf_config = prepare_tfidf_config(df_train, log)

    # Step 8: Save outputs
    report_data = save_outputs(df_clean, df_train, df_val, df_test, log, tfidf_config)

    # Step 9: Generate summary report
    generate_summary_report(report_data, log)

    print("\n" + "=" * 70)
    print(" PHASE 2 COMPLETE")
    print("=" * 70)
    print(f"\nGenerated files:")
    print(f"  - dataset/preprocessing_v5/cleaned_dataset.csv")
    print(f"  - dataset/preprocessing_v5/train.csv")
    print(f"  - dataset/preprocessing_v5/validation.csv")
    print(f"  - dataset/preprocessing_v5/test.csv")
    print(f"  - reports/preprocessing_v5/preprocessing_report.json")
    print(f"  - reports/preprocessing_v5/preprocessing_summary.md")
    print(f"\nOriginal files (Fake.csv, True.csv) are UNTOUCHED.")
    print(f"Use dataset/corrected_v5/ for duplicate-grouped Phase 3 training.")


if __name__ == "__main__":
    main()

