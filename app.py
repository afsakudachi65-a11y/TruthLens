"""TruthLens application entry point and explicit page navigation."""

import os
import streamlit as st
from translations import (
    DEFAULT_LANGUAGE,
    UI_LANGUAGES,
    get_current_ui_language,
    set_current_ui_language,
    t,
)

if "ui_language" not in st.session_state:
    st.session_state["ui_language"] = DEFAULT_LANGUAGE

st.set_page_config(
    page_title=t("app_title"),
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="auto",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGO_PATH = os.path.join(BASE_DIR, ".streamlit", "truthlens_logo.svg")
ICON_PATH = os.path.join(BASE_DIR, ".streamlit", "truthlens_icon.svg")
if os.path.exists(LOGO_PATH):
    st.logo(
        LOGO_PATH,
        size="large",
        icon_image=ICON_PATH if os.path.exists(ICON_PATH) else None,
    )

# Global Language Selector in Sidebar
with st.sidebar:
    st.markdown(
        f"<div style='font-size:0.72rem; font-weight:700; text-transform:uppercase; "
        f"letter-spacing:0.1em; color:#A9BDB3; margin-bottom:0.4rem;'>"
        f"🌐 {t('sidebar_interface_language')}</div>",
        unsafe_allow_html=True,
    )
    current_lang = get_current_ui_language()
    lang_keys = list(UI_LANGUAGES.keys())
    current_idx = lang_keys.index(current_lang) if current_lang in lang_keys else 0
    selected_ui_lang = st.selectbox(
        t("sidebar_interface_language"),
        options=lang_keys,
        format_func=lambda code: UI_LANGUAGES.get(code, code),
        index=current_idx,
        key="global_ui_language_selector",
        label_visibility="collapsed",
    )
    if selected_ui_lang != current_lang:
        set_current_ui_language(selected_ui_lang)
        st.rerun()
    st.markdown("---")

navigation = st.navigation(
    {
        t("nav_group_truthlens"): [
            st.Page(
                "pages/home.py",
                title=t("nav_home"),
                icon=":material/home:",
                default=True,
            ),
            st.Page(
                "pages/6_Latest_News.py",
                title=t("nav_latest_news"),
                icon=":material/newspaper:",
            ),
        ],
        t("nav_group_insights"): [
            st.Page(
                "pages/1_Dataset_Analytics.py",
                title=t("nav_dataset_analytics"),
                icon=":material/analytics:",
            ),
            st.Page(
                "pages/2_Model_Evaluation.py",
                title=t("nav_model_evaluation"),
                icon=":material/query_stats:",
            ),
        ],
        t("nav_group_documentation"): [
            st.Page(
                "pages/3_About.py",
                title=t("nav_about"),
                icon=":material/info:",
            ),
            st.Page(
                "pages/4_Methodology.py",
                title=t("nav_methodology"),
                icon=":material/account_tree:",
            ),
            st.Page(
                "pages/5_Limitations.py",
                title=t("nav_limitations"),
                icon=":material/warning:",
            ),
        ],
    },
    position="sidebar",
)
navigation.run()
