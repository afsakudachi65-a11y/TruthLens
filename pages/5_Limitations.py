"""
pages/5_Limitations.py
======================
TruthLens Scope, Methodological Boundaries, and Critical Limitations.
"""

import streamlit as st
from translations import get_current_ui_language, t
from ui_theme import apply_truthlens_styles

apply_truthlens_styles()

st.markdown(
    '<div class="tl-section-kicker">⚠️ SCOPE &amp; BOUNDARIES</div>',
    unsafe_allow_html=True,
)
st.title(t("limits_title"))
st.markdown(
    f'<p class="tl-page-intro">{t("limits_intro")}</p>',
    unsafe_allow_html=True,
)

# Prominent Notice Box
st.markdown(
    f"""
    <div class="tl-limitation">
        <h4 style="margin:0 0 0.4rem 0; color:#50C69A;">{t("limits_disclaimer_title")}</h4>
        <p style="margin:0; line-height:1.6; color:#F0F7F2;">
            {t("limits_disclaimer_text")}
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# DETAILED LIMITATIONS
# ---------------------------------------------------------
st.header(t("core_limits_header"))

limitations = [
    {
        "icon": "📚",
        "title": t("limit1_title"),
        "desc": t("limit1_desc"),
    },
    {
        "icon": "🌐",
        "title": t("limit2_title"),
        "desc": t("limit2_desc"),
    },
    {
        "icon": "⏳",
        "title": t("limit3_title"),
        "desc": t("limit3_desc"),
    },
    {
        "icon": "✍️",
        "title": t("limit4_title"),
        "desc": t("limit4_desc"),
    },
    {
        "icon": "🔍",
        "title": t("limit5_title"),
        "desc": t("limit5_desc"),
    },
    {
        "icon": "🎲",
        "title": t("limit6_title"),
        "desc": t("limit6_desc"),
    },
]

for lim in limitations:
    st.markdown(
        f"""
        <div class="tl-card">
            <h3 style="margin:0 0 0.5rem 0; color:#F0F7F2;">
                {lim['icon']} {lim['title']}
            </h3>
            <p style="color:#A9BDB3; line-height:1.65; margin:0;">
                {lim['desc']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# RECOMMENDATIONS & BEST PRACTICES
# ---------------------------------------------------------
st.markdown("---")
st.header(t("sec_rec_practices"))
st.markdown(t("checklist_desc"))
st.markdown(
    """
    1. **Check Primary Sources:** Look for direct quotes, official government transcripts, court records, or published scientific research.
    2. **Consult Certified Fact-Checkers:** Search verified International Fact-Checking Network (IFCN) signatories such as:
       - [AP Fact Check](https://apnews.com/hub/ap-fact-check)
       - [Reuters Fact Check](https://www.reuters.com/fact-check/)
       - [FactCheck.org](https://www.factcheck.org/)
       - [PolitiFact](https://www.politifact.com/)
       - [Snopes](https://www.snopes.com/)
    3. **Evaluate Author & Publisher:** Check the publisher's masthead, editorial standards, corrections policy, and whether the author has a verified journalistic history.
    4. **Perform Reverse Image Searches:** Verify whether associated images are authentic or repurposed from older events.
    5. **Consider Intent & Sensationalism:** Ask whether the headline is designed to elicit strong emotional reactions (outrage, fear) rather than convey factual information.
    """
)
