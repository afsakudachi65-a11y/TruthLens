"""
pages/4_Methodology.py
======================
TruthLens Technical Methodology, Architecture, and Pipeline Workflow.
"""

import streamlit as st
from translations import get_current_ui_language, t
from ui_theme import apply_truthlens_styles

apply_truthlens_styles()

st.markdown(
    '<div class="tl-section-kicker">⚙️ ARCHITECTURE &amp; PIPELINE</div>',
    unsafe_allow_html=True,
)
st.title(t("method_title"))
st.markdown(
    f'<p class="tl-page-intro">{t("method_intro")}</p>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# WORKFLOW DIAGRAM
# ---------------------------------------------------------
st.header(t("workflow_header"))
st.markdown(t("workflow_desc"))

workflow_dot = """
digraph TruthLensWorkflow {
    graph [rankdir=TB, bgcolor="transparent", fontname="sans-serif", nodesep=0.35, ranksep=0.4]
    node [shape=box, style="filled,rounded", fontname="sans-serif", fontsize=10, penwidth=1.5, margin="0.25,0.12"]
    edge [color="#50C69A", penwidth=1.5, arrowsize=0.8]

    step1 [label="1. Dataset Collection\\n(Fake.csv & True.csv: 44,898 records)", fillcolor="#102820", fontcolor="#F0F7F2", color="#244438"]
    step2 [label="2. Dataset Inspection & Audit\\n(Detect label imbalance, duplicates & wire agency bias)", fillcolor="#102820", fontcolor="#F0F7F2", color="#244438"]
    step3 [label="3. Data Cleaning & Preprocessing\\n(Strip Reuters wire stamps, lowercase, title fallback)", fillcolor="#102820", fontcolor="#F0F7F2", color="#244438"]
    step4 [label="4. Deduplication & Stratified Group Split\\n(Duplicate grouping -> 70% Train / 15% Val / 15% Test)", fillcolor="#102820", fontcolor="#F0F7F2", color="#244438"]
    step5 [label="5. Text Vectorization (TF-IDF)\\n(max_features=10,000, n-grams=(1,2), sublinear tf)", fillcolor="#16352A", fontcolor="#F0F7F2", color="#10A879"]
    step6 [label="6. Model Training & Comparison\\n(Linear SVM, Logistic Reg, Multinomial Naive Bayes)", fillcolor="#16352A", fontcolor="#F0F7F2", color="#10A879"]
    step7 [label="7. Model Calibration & Selection\\n(Platt scaling CalibratedClassifierCV -> Top: Linear SVM)", fillcolor="#0B2D22", fontcolor="#D9F5E8", color="#50C69A"]
    step8 [label="8. Live Inference & News Classification\\n(Predicted Label, Confidence %, Fake Prob %)", fillcolor="#0B2D22", fontcolor="#D9F5E8", color="#50C69A"]
    step9 [label="9. Explainable AI (LIME Surrogate)\\n(500 perturbed samples -> Word-level local weights)", fillcolor="#281219", fontcolor="#FECDD3", color="#FB7185"]
    step10 [label="10. Result Display & Visualization\\n(Classification Card, Metrics, Horizontal Bar Chart, In-Context Text)", fillcolor="#102820", fontcolor="#F0F7F2", color="#50C69A"]

    step1 -> step2 -> step3 -> step4 -> step5 -> step6 -> step7 -> step8 -> step9 -> step10
}
"""

st.graphviz_chart(workflow_dot, width="stretch")

# ---------------------------------------------------------
# STEP-BY-STEP EXPLANATION
# ---------------------------------------------------------
st.markdown("---")
st.header("Step-by-Step Methodology")

steps = [
    {
        "num": "1",
        "title": t("method_step1"),
        "summary": "Acquisition and preservation of original corpus files.",
        "details": (
            "The system is built upon the academic political news corpus comprising two primary archives:\n"
            "- `dataset/Fake.csv`: 23,481 articles (62.8 MB).\n"
            "- `dataset/True.csv`: 21,417 articles (53.6 MB).\n"
            "Both files are preserved unmodified in their original format to guarantee scientific repeatability."
        ),
    },
    {
        "num": "2",
        "title": t("method_step2"),
        "summary": "Deep exploratory data analysis and bias identification.",
        "details": (
            "Initial verification identified key dataset characteristics:\n"
            "- **Class Balance:** 52.3% Fake vs 47.7% Real (a healthy balanced distribution).\n"
            "- **Missing Text:** 630 Fake articles and 1 True article had missing body text.\n"
            "- **Publisher Wire Bias:** 99.82% of True articles contained wire stamps like `(Reuters)` "
            "compared to only 1.37% of Fake articles. Leaving this in place would cause artificial leakage."
        ),
    },
    {
        "num": "3",
        "title": t("method_step3"),
        "summary": "Sanitization and feature normalization.",
        "details": (
            "The `clean_news_text` preprocessing pipeline executes the following:\n"
            "- **Wire Agency Tag Removal:** Strips `(Reuters)`, `WASHINGTON (Reuters) -`, and standard datelines.\n"
            "- **Case Normalization:** Converts text to lowercase.\n"
            "- **Missing Text Fallback:** Automatically substitutes the headline if the body text is empty.\n"
            "- **Text Fusion:** Concatenates `title` and `text` into `combined_clean = f'{title} {text}'`."
        ),
    },
    {
        "num": "4",
        "title": t("method_step4"),
        "summary": "Preventing test set contamination and data leakage.",
        "details": (
            "Identical articles syndicated across different dates or categories were clustered into duplicate groups.\n"
            "- **Grouped Splitting:** Duplicate groups were assigned as atomic blocks into **70% Train** (27,177 records), "
            "**15% Validation** (5,824 records), and **15% Test** (5,824 records).\n"
            "- **Cross-Label Conflict Quarantine:** One duplicate pair with conflicting labels was quarantined.\n"
            "- **Leakage Audit:** Exact cross-partition text overlaps were verified to be strictly **0**."
        ),
    },
    {
        "num": "5",
        "title": t("method_step5"),
        "summary": "Converting clean textual tokens into numerical feature vectors.",
        "details": (
            "Term Frequency-Inverse Document Frequency (TF-IDF) converts text into numerical sparse matrices:\n"
            "- `max_features=10,000`: Captures the most informative vocabulary without dimensional explosion.\n"
            "- `ngram_range=(1, 2)`: Captures both individual words and two-word phrases (e.g., 'white house').\n"
            "- `min_df=2, max_df=0.98`: Excludes rare typos while filtering corpus-wide boilerplate.\n"
            "- `sublinear_tf=True`: Dampens the effect of repetitive word usage.\n"
            "Crucially, the TF-IDF vectorizer is fitted **strictly on training data** to prevent leakage."
        ),
    },
    {
        "num": "6",
        "title": t("method_step6"),
        "summary": "Training three diverse linear classification architectures.",
        "details": (
            "Three supervised machine learning algorithms were trained on the identical training set:\n"
            "1. **Linear Support Vector Machine (Linear SVM):** Maximizes the margin separating Fake and Real hyperplanes.\n"
            "2. **Logistic Regression:** Models log-odds with L2 regularization to prevent overfitting.\n"
            "3. **Multinomial Naive Bayes:** Probabilistic classifier calculating prior and conditional word distributions."
        ),
    },
    {
        "num": "7",
        "title": t("method_step7"),
        "summary": "Empirical benchmarking and Platt scaling calibration.",
        "details": (
            "Validation set benchmarking selected **Linear SVM** as the top model:\n"
            "- **Validation Macro F1:** 99.09% (Linear SVM) vs 98.74% (Logistic Reg) vs 95.62% (Naive Bayes).\n"
            "- **Probability Calibration:** Because standard SVM outputs raw uncalibrated decision distances, "
            "`CalibratedClassifierCV` (Platt scaling with 5-fold cross-validation) was applied to produce "
            "true posterior probabilities (`predict_proba`).\n"
            "- **Frozen Held-Out Testing:** The final calibrated Linear SVM achieved **98.99% accuracy** and "
            "**98.98% F1-score** on the untouched test partition."
        ),
    },
    {
        "num": "8",
        "title": t("method_step8"),
        "summary": "Dual-metric inference for user inputs.",
        "details": (
            "When a user submits text on the Home page, TruthLens executes:\n"
            "- **Length & Quality Validation:** Verifies text contains at least 5 words after cleaning.\n"
            "- **Classification:** Predicts class label (`Fake = 0` or `Real = 1`).\n"
            "- **Metric Separation:** Displays **Predicted-class confidence** (e.g. 93.0% Real) and "
            "**Model-estimated Fake Probability** (e.g. 7.0% Fake) separately to prevent misinterpreting "
            "classification confidence as fake probability."
        ),
    },
    {
        "num": "9",
        "title": t("method_step9"),
        "summary": "Local word-level feature attributions.",
        "details": (
            "TruthLens integrates `LimeTextExplainer` (Local Interpretable Model-agnostic Explanations):\n"
            "- **Perturbation:** Generates 500 slightly modified variations of the submitted text by masking words.\n"
            "- **Surrogate Modeling:** Fits an interpretable sparse linear surrogate weighted by cosine similarity.\n"
            "- **Feature Attributions:** Identifies the top word features influencing the decision:\n"
            "  - **Red weights:** Pushed prediction toward Fake.\n"
            "  - **Green weights:** Pushed prediction toward Real."
        ),
    },
    {
        "num": "10",
        "title": t("method_step10"),
        "summary": "Transparent, beginner-friendly UI presentation.",
        "details": (
            "The final interface provides:\n"
            "- Distinct high-contrast **Result Cards** (`🚨 FAKE` or `✅ REAL`).\n"
            "- Individual metric indicators and progress bar.\n"
            "- Horizontal **Feature Contribution Chart** with exact numeric weights printed on each bar.\n"
            "- Interactive expandable **Highlighted Article Text** displaying color-coded attributions in context."
        ),
    },
]

for s in steps:
    st.markdown(
        f"""
        <div class="tl-step">
            <h3 style="margin:0 0 0.35rem 0; color:#50C69A;">
                {s['title']}
            </h3>
            <p style="color:#F0F7F2; font-weight:600; margin-bottom:0.5rem;">
                {s['summary']}
            </p>
            <div style="color:#A9BDB3; font-size:0.92rem; line-height:1.65; white-space:pre-line;">
                {s['details']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
