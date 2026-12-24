"""
pages/3_About.py
================
TruthLens Project Overview, Problem Statement, and Core Architecture.
"""

import streamlit as st
from translations import get_current_ui_language, t
from ui_theme import apply_truthlens_styles

apply_truthlens_styles()

st.markdown(
    '<div class="tl-section-kicker">ℹ️ SYSTEM OVERVIEW</div>',
    unsafe_allow_html=True,
)
st.title(t("about_title"))
st.markdown(
    f'<p class="tl-page-intro">{t("about_intro")}</p>',
    unsafe_allow_html=True,
)

# Hero Section
st.markdown(
    f"""
    <div class="tl-hero">
        <p class="tl-eyebrow">{t("about_hero_eyebrow")}</p>
        <h1>{t("about_hero_title")}</h1>
        <p class="tl-hero-title">
            {t("about_hero_subtitle")}
        </p>
        <p class="tl-hero-copy">
            {t("about_hero_copy")}
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 1. PROJECT INTRODUCTION & OBJECTIVE
# ---------------------------------------------------------
col_obj1, col_obj2 = st.columns([1, 1])

with col_obj1:
    st.markdown(
        f"""
        <div class="tl-card">
            <div class="tl-card-header">{t("card_mission_header")}</div>
            <h3 style="margin-top:0; color:#F0F7F2;">{t("mission_title")}</h3>
            <p style="color:#A9BDB3; line-height:1.6;">
                {t("mission_desc")}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_obj2:
    st.markdown(
        f"""
        <div class="tl-card">
            <div class="tl-card-header">{t("card_audience_header")}</div>
            <h3 style="margin-top:0; color:#F0F7F2;">{t("audience_title")}</h3>
            <ul style="color:#A9BDB3; line-height:1.75; padding-left:1.2rem;">
                <li><strong>Students & Researchers:</strong> Studying machine learning, text classification, and model explainability techniques.</li>
                <li><strong>Educators & Media Literacy Instructors:</strong> Demonstrating how language patterns differ between sensationalist propaganda and standard reporting.</li>
                <li><strong>Journalism Students:</strong> Exploring how machine models interpret stylistic cues, attribution verbs, and emotional headlines.</li>
                <li><strong>General Readers:</strong> Gaining a second, algorithmic perspective to accompany critical reading.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# 2. PROBLEM STATEMENT & PROPOSED SOLUTION
# ---------------------------------------------------------
st.markdown("---")
st.header(t("sec_challenge_solution"))

col_prob, col_sol = st.columns(2)

with col_prob:
    st.subheader(t("prob_title"))
    st.markdown(
        """
        The exponential growth of digital media and social networks has accelerated the spread of
        misleading, fabricated, and sensationalist news articles.
        
        * **Rapid Dissemination:** Sensationalist headlines frequently travel faster than verified reporting.
        * **Opacity of AI Classifiers:** Many automated fake news detectors output a simple "Fake" or "Real" label
          without giving reasons or evidence, leaving users unable to assess or trust the algorithm.
        * **Data Leakage in Research:** Many published academic models unknowingly memorize dataset artifacts
          (such as news agency wire tags like *Reuters* or duplicate articles across splits), leading to
          inflated laboratory accuracy that collapses in real-world testing.
        """
    )

with col_sol:
    st.subheader(t("sol_title"))
    st.markdown(
        """
        TruthLens addresses both detection accuracy and algorithmic transparency:
        
        1. **Leakage-Free NLP Pipeline:** Raw datasets are thoroughly sanitized to strip agency signatures,
           deduplicate shared content across partitions, and concatenate headlines with body text for maximum context.
        2. **Multi-Model Rigor:** Multiple algorithms (Linear SVM, Logistic Regression, Multinomial Naive Bayes)
           are empirically evaluated and calibrated using Platt scaling.
        3. **Explainable AI with LIME:** Every prediction is paired with Local Interpretable Model-agnostic
           Explanations that highlight the specific words that swayed the classification toward Fake (Red) or Real (Green).
        4. **Separation of Metrics:** Displays both predicted-class confidence and model-estimated Fake probability
           separately so users can distinguish classification from uncertainty.
        """
    )

# ---------------------------------------------------------
# 3. KEY FEATURES SUMMARY
# ---------------------------------------------------------
st.markdown("---")
st.header(t("sec_key_features"))

f1, f2, f3 = st.columns(3)

with f1:
    st.markdown(
        f"""
        <div class="tl-card">
            <h4 style="color:#50C69A; margin-top:0;">{t("feat1_title")}</h4>
            <p style="color:#A9BDB3; font-size:0.92rem; line-height:1.6;">
                {t("feat1_desc")}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with f2:
    st.markdown(
        f"""
        <div class="tl-card">
            <h4 style="color:#10A879; margin-top:0;">{t("feat2_title")}</h4>
            <p style="color:#A9BDB3; font-size:0.92rem; line-height:1.6;">
                {t("feat2_desc")}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with f3:
    st.markdown(
        f"""
        <div class="tl-card">
            <h4 style="color:#50C69A; margin-top:0;">{t("feat3_title")}</h4>
            <p style="color:#A9BDB3; font-size:0.92rem; line-height:1.6;">
                {t("feat3_desc")}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# 4. SYSTEM ARCHITECTURE & EXPLAINABLE AI
# ---------------------------------------------------------
st.markdown("---")
col_arch, col_xai = st.columns(2)

with col_arch:
    st.markdown(
        f"""
        <div class="tl-card">
            <div class="tl-card-header">{t("card_arch_header")}</div>
            <h3 style="margin-top:0; color:#F0F7F2;">{t("arch_title")}</h3>
            <p style="color:#A9BDB3; line-height:1.6;">
                {t("arch_desc")}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_xai:
    st.markdown(
        f"""
        <div class="tl-card">
            <div class="tl-card-header">{t("card_explain_header")}</div>
            <h3 style="margin-top:0; color:#F0F7F2;">{t("explain_title")}</h3>
            <p style="color:#A9BDB3; line-height:1.6;">
                {t("explain_desc")}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# 5. TECHNICAL STACK & DEMO GUIDE
# ---------------------------------------------------------
st.markdown("---")
st.subheader(t("tech_stack_header"))
st.markdown(t("tech_stack_desc"))

st.markdown("---")
st.header(t("sec_demo_guide"))
st.markdown(
    """
    TruthLens is constructed with a modular, maintainable Python architecture designed for clear demonstration:
    
    * **Step 1: Test with Pre-Loaded Samples:** Use the **Sample Real** and **Sample Fake** buttons on the Home page
      to demonstrate how legitimate reporting style (attribution verbs like *said*, *survey*, *reported*) contrasts
      with sensationalist language (*BREAKING*, *bombshell*, *unproven*).
    * **Step 2: Inspect the Explainability Chart:** Show the horizontal contribution bar chart and explain how
      LIME perturbs the text 500 times to compute local feature weights.
    * **Step 3: Review Dataset & Model Metrics:** Navigate to **Dataset Analytics** and **Model Evaluation** to review
      the empirical rigor behind the system (99.09% validation F1 on Linear SVM, leakage mitigation for 21,378 Reuters articles).
    * **Step 4: Discuss Limitations:** Review the **Limitations** page to emphasize that AI assists media evaluation
      rather than replacing human journalistic verification.
    """
)
