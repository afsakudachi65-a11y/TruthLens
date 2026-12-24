"""
TruthLens news analysis homepage.
AI-Powered Fake News Detection with Explainable Results.
"""

import hashlib
import html
import math

import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Patch

from evidence_checker import extract_claim_profile, run_evidence_verification

from language_processor import (
    LANGUAGE_NAMES,
    SUPPORTED_LANGUAGES,
    detect_language,
    resolve_language_selection,
)
from model_loader import list_available_models
from ocr_processor import extract_text_from_image
from predictor import TruthLensPredictor, clean_news_text, get_cached_predictor
from translation_service import (
    TRANSLATION_TRANSPARENCY_NOTICE,
    translate_text,
    translate_to_english,
)
from translations import get_current_ui_language, t
from ui_theme import MIDNIGHT_EMERALD_PALETTE, apply_truthlens_styles, style_emerald_chart
from url_extractor import extract_news_from_url

apply_truthlens_styles()

# -----------------------------------------------------------------------------
# SAMPLE ARTICLES (Curated verified samples)
# -----------------------------------------------------------------------------
SAMPLE_REAL = (
    "U.S. consumer sentiment rose in early December to its highest level since January 2015, "
    "driven by a surge in optimism following the presidential election, according to a survey "
    "released on Friday. The University of Michigan said its preliminary consumer sentiment index "
    "for December was 98.0, compared with 93.8 in November and higher than the median forecast of 94.5 "
    "among economists polled by Reuters. The survey's current conditions index rose to 112.1 from 107.3, "
    "while the expectations index rose to 88.9 from 85.2."
)

SAMPLE_FAKE = (
    "BREAKING: Secret documents leaked from an anonymous insider prove that the entire election "
    "database was compromised by covert foreign operatives working from an underground bunker. "
    "Mainstream media is refusing to cover this catastrophic bombshell revelation! Multiple high-ranking "
    "officials have allegedly fled the country after whistleblower testimony exposed the coordinated scheme. "
    "Share this report everywhere before it gets banned from the internet!"
)

SAMPLE_HI_REAL = (
    "नई दिल्ली (रॉयटर्स) - भारतीय रिजर्व बैंक ने अपनी द्विमासिक मौद्रिक नीति समीक्षा में "
    "नीतिगत ब्याज दरों को अपरिवर्तित रखने का निर्णय लिया है। केंद्रीय बैंक के गवर्नर ने "
    "कहा कि देश की आर्थिक वृद्धि दर मजबूत बनी हुई है और मुद्रास्फीति नियंत्रण में आ रही है। "
    "विश्लेषकों का मानना है कि यह निर्णय वित्तीय बाजारों में स्थिरता बनाए रखने में मदद करेगा।"
)

SAMPLE_HI_FAKE = (
    "सनसनीखेज खुलासा! गुप्त दस्तावेजों से पता चला है कि सभी बैंकों के केंद्रीय सर्वर विदेशी "
    "हैकरों द्वारा पूरी तरह से हैक कर लिए गए हैं और गुप्त सुरंग के माध्यम से पूरा पैसा गायब "
    "कर दिया गया है। मुख्यधारा का मीडिया इस महाविस्फोटक सच को छुपा रहा है। तुरंत इस संदेश को "
    "हर जगह शेयर करें इससे पहले कि यह इंटरनेट से पूरी तरह हटा दिया जाए!"
)

SAMPLE_KN_REAL = (
    "ಬೆಂಗಳೂರು (ರಾಯಿಟರ್ಸ್) - ಭಾರತೀಯ ರಿಸರ್ವ್ ಬ್ಯಾಂಕ್ ತನ್ನ ಹಣಕಾಸು ನೀತಿ ಪರಾಮರ್ಶೆಯಲ್ಲಿ ಪ್ರಮುಖ "
    "ಬಡ್ಡಿದರಗಳನ್ನು ಯಥಾಸ್ಥಿತಿಯಲ್ಲಿ ಮುಂದುವರಿಸಲು ನಿರ್ಧರಿಸಿದೆ. ಆರ್ಥಿಕ ಬೆಳವಣಿಗೆಯು ಸ್ಥಿರವಾಗಿದ್ದು "
    "ಹಣದುಬ್ಬರ ನಿಯಂತ್ರಣದಲ್ಲಿದೆ ಎಂದು ಬ್ಯಾಂಕ್ ತಿಳಿಸಿದೆ. ಈ ಕ್ರಮವು ಆರ್ಥಿಕ ಸ್ಥಿರತೆಯನ್ನು ಬಲಪಡಿಸಲಿದೆ "
    "ಎಂದು ಆರ್ಥಿಕ ತಜ್ಞರು ಅಭಿಪ್ರಾಯಪಟ್ಟಿದ್ದಾರೆ."
)

SAMPLE_MR_REAL = (
    "नवी दिल्ली (रॉयटर्स) - भारतीय रिझर्व्ह बँकेने आपल्या द्वैमासिक पतधोरण आढाव्यात प्रमुख "
    "व्याजदर स्थिर ठेवण्याचा निर्णय घेतला आहे. देशाचा आर्थिक विकास दर समाधानकारक असून "
    "महागाई नियंत्रणात असल्याचे गव्हर्नर यांनी सांगितले आहे. या निर्णयामुळे बाजारात "
    "स्थिरता राहण्यास मोठी मदत होईल असे तज्ज्ञांचे मत आहे."
)

# -----------------------------------------------------------------------------
# SIDEBAR CONFIGURATION
# -----------------------------------------------------------------------------
available_models = list_available_models()
has_any_model = any(available_models.values())

model_options = {
    t("model_best_auto"): "best_model",
    t("model_lr"): "logistic_regression",
    t("model_mnb"): "multinomial_nb",
    t("model_svm"): "linear_svm",
}

with st.sidebar.expander(t("sidebar_analysis_settings"), expanded=True):
    selected_label = st.selectbox(
        t("sidebar_select_model"),
        options=list(model_options.keys()),
        index=0,
    )
    num_features = st.slider(
        t("sidebar_lime_words"),
        min_value=5,
        max_value=20,
        value=10,
    )
    lang_labels = list(SUPPORTED_LANGUAGES.values())
    lang_keys = list(SUPPORTED_LANGUAGES.keys())
    selected_lang_label = st.selectbox(
        t("sidebar_source_language"),
        options=lang_labels,
        index=0,
        help=t("sidebar_source_lang_help"),
    )
    selected_language_code = lang_keys[lang_labels.index(selected_lang_label)]

with st.sidebar.expander(t("sidebar_model_status")):
    for key, exists in available_models.items():
        icon = "✅" if exists else "⏳"
        status_str = t("status_trained") if exists else t("status_pending")
        st.markdown(f"- **{key}**: {icon} *{status_str}*")

selected_model_key = model_options[selected_label]

# -----------------------------------------------------------------------------
# 1. HERO HEADING & EDITORIAL OVERVIEW
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="tl-hero">
        <span class="tl-eyebrow">{t("hero_eyebrow")}</span>
        <h1>{t("hero_headline")}</h1>
        <p class="tl-hero-title">{t("hero_subtitle")}</p>
        <p class="tl-hero-copy">{t("hero_description")}</p>
        <div class="tl-hero-meta">
            <div class="tl-hero-meta-item">
                <span class="tl-hero-meta-label">{t("hero_meta_engine")}</span>
                <span class="tl-hero-meta-val" style="color: #50C69A;">{t("hero_badge_model")}</span>
            </div>
            <div class="tl-hero-meta-item">
                <span class="tl-hero-meta-label">{t("hero_meta_explainability")}</span>
                <span class="tl-hero-meta-val" style="color: #10A879;">{t("hero_badge_xai")}</span>
            </div>
            <div class="tl-hero-meta-item">
                <span class="tl-hero-meta-label">{t("hero_meta_languages")}</span>
                <span class="tl-hero-meta-val" style="color: #F0F7F2;">{t("hero_badge_multilingual")}</span>
            </div>
        </div>
    </div>
    <div class="tl-feature-grid">
        <div class="tl-feature-card">
            <div class="tl-feature-title">{t("feat1_title")}</div>
            <p class="tl-feature-desc">{t("feat1_desc")}</p>
        </div>
        <div class="tl-feature-card">
            <div class="tl-feature-title">{t("feat2_title")}</div>
            <p class="tl-feature-desc">{t("feat2_desc")}</p>
        </div>
        <div class="tl-feature-card">
            <div class="tl-feature-title">{t("feat3_title")}</div>
            <p class="tl-feature-desc">{t("feat3_desc")}</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="tl-limitation">
        <strong>⚠️ {t("limitation_banner_strong")}</strong> {t("limitation_banner_text")}
    </div>
    """,
    unsafe_allow_html=True,
)

if not has_any_model:
    st.info(t("models_pending_banner"))

# -----------------------------------------------------------------------------
# 3. SESSION STATE INITIALIZATION
# -----------------------------------------------------------------------------
if "analysis_result" not in st.session_state:
    st.session_state["analysis_result"] = None
if "analysis_text" not in st.session_state:
    st.session_state["analysis_text"] = None
if "analysis_message" not in st.session_state:
    st.session_state["analysis_message"] = None
if "active_input_source" not in st.session_state:
    st.session_state["active_input_source"] = "text"
if "url_extraction_data" not in st.session_state:
    st.session_state["url_extraction_data"] = None
if "url_extracted_text" not in st.session_state:
    st.session_state["url_extracted_text"] = ""
if "image_ocr_data" not in st.session_state:
    st.session_state["image_ocr_data"] = None
if "image_extracted_text" not in st.session_state:
    st.session_state["image_extracted_text"] = ""
if "translation_data" not in st.session_state:
    st.session_state["translation_data"] = None
if "translation_review_text" not in st.session_state:
    st.session_state["translation_review_text"] = ""
if "submitted_model_text" not in st.session_state:
    st.session_state["submitted_model_text"] = ""
if "pending_news_analysis" not in st.session_state:
    st.session_state["pending_news_analysis"] = None
if "analysis_status" not in st.session_state:
    st.session_state["analysis_status"] = "idle"
if "last_processed_request_id" not in st.session_state:
    st.session_state["last_processed_request_id"] = None
if "feed_article_meta" not in st.session_state:
    st.session_state["feed_article_meta"] = None
if "evidence_verification" not in st.session_state:
    st.session_state["evidence_verification"] = None
if "feed_extraction_error" not in st.session_state:
    st.session_state["feed_extraction_error"] = None

# -----------------------------------------------------------------------------
# 3B. AUTOMATIC PROCESSING OF PENDING LATEST NEWS ARTICLE (Handoff from Feed)
# -----------------------------------------------------------------------------
if st.session_state.get("pending_news_analysis"):
    pending_art = st.session_state.pop("pending_news_analysis")
    req_id = pending_art.get("request_id") or f"{pending_art.get('id', '')}:{pending_art.get('url', '')}"
    p_title = pending_art.get("title", "News Article")
    p_url = pending_art.get("url", "").strip()
    p_pub = pending_art.get("publisher", "Unknown Publisher")
    p_published = pending_art.get("published", "")
    p_region = pending_art.get("region", "General")

    # Reset previous analysis state cleanly
    st.session_state["analysis_result"] = None
    st.session_state["analysis_text"] = None
    st.session_state["analysis_message"] = None
    st.session_state["feed_extraction_error"] = None
    st.session_state["translation_data"] = None
    st.session_state["evidence_verification"] = None
    st.session_state["active_input_source"] = "feed"
    p_lang = pending_art.get("language", "en")
    st.session_state["feed_article_meta"] = {
        "request_id": req_id,
        "title": p_title,
        "url": p_url,
        "publisher": p_pub,
        "published": p_published,
        "region": p_region,
        "language": p_lang,
    }

    with st.status(f"🔎 {p_title}", expanded=True) as handoff_status:
        # Step A: Secure URL extraction
        st.session_state["analysis_status"] = "extracting"
        handoff_status.write(f"⏳ {t('status_label_extracting')}")
        ext_res = extract_news_from_url(p_url)

        if not ext_res.get("success"):
            err_text = ext_res.get("error", "Failed to retrieve article content.")
            st.session_state["feed_extraction_error"] = err_text
            st.session_state["analysis_result"] = None
            st.session_state["analysis_text"] = None
            st.session_state["analysis_status"] = "failed"
            handoff_status.update(label=f"⚠️ {t('status_label_failed')}", state="error", expanded=False)
        else:
            extracted_body = ext_res.get("combined_text", "").strip()
            cleaned_sample = clean_news_text(extracted_body)

            if not cleaned_sample or len(cleaned_sample.split()) < 5:
                err_text = "Extracted article text contains fewer than 5 readable words. Cannot run fake news classification on insufficient content."
                st.session_state["feed_extraction_error"] = err_text
                st.session_state["analysis_result"] = None
                st.session_state["analysis_text"] = None
                st.session_state["analysis_status"] = "failed"
                handoff_status.update(label=f"⚠️ {t('status_label_failed')}", state="error", expanded=False)
            else:
                # Step B: Multilingual language resolution & translation if non-English
                effective_lang = p_lang if selected_language_code == "auto" and p_lang in ["hi", "kn", "mr"] else selected_language_code
                lang_check = resolve_language_selection(effective_lang, extracted_body)
                st.session_state["detected_lang_info"] = lang_check

                if lang_check["needs_translation"]:
                    handoff_status.write(f"🌐 {t('msg_translating', lang=lang_check['language_name'])}")
                    trans_res = translate_to_english(extracted_body, source_language=lang_check["language"])
                    if not trans_res["success"]:
                        st.session_state["feed_extraction_error"] = f"Translation error: {trans_res['error']}"
                        st.session_state["analysis_result"] = None
                        st.session_state["analysis_status"] = "failed"
                        english_text_to_model = None
                        handoff_status.update(label=f"⚠️ {t('status_label_failed')}", state="error", expanded=False)
                    else:
                        st.session_state["translation_data"] = trans_res
                        st.session_state["translation_review_text"] = trans_res["translated_text"]
                        english_text_to_model = trans_res["translated_text"]
                else:
                    st.session_state["translation_data"] = {
                        "success": True,
                        "original_text": extracted_body,
                        "translated_text": extracted_body,
                        "source_language": "en",
                        "source_language_name": "English",
                        "target_language": "en",
                        "translated": False,
                        "provider": "bypass (English source text)",
                    }
                    st.session_state["translation_review_text"] = extracted_body
                    english_text_to_model = extracted_body

                # Step C: Model Inference & LIME on English text
                if english_text_to_model:
                    try:
                        st.session_state["analysis_status"] = "predicting"
                        handoff_status.write(f"🧠 {t('status_label_predicting')}")
                        predictor = get_cached_predictor(model_name=selected_model_key)
                        st.session_state["analysis_status"] = "explaining"
                        handoff_status.write(f"💡 {t('status_label_explaining')}")
                        pred_result = predictor.predict(
                            english_text_to_model,
                            explain=True,
                            num_features=num_features,
                        )
                        st.session_state["analysis_result"] = pred_result
                        st.session_state["analysis_text"] = extracted_body
                        st.session_state["submitted_model_text"] = english_text_to_model
                        st.session_state["analysis_status"] = "completed"
                        handoff_status.update(label=f"✅ {t('status_label_completed')}", state="complete", expanded=False)

                        # Step D: Log into SQLite Analysis History strictly once per request_id
                        if st.session_state.get("last_processed_request_id") != req_id:
                            st.session_state["last_processed_request_id"] = req_id
                            try:
                                from news_storage import add_analysis_history
                                add_analysis_history(
                                    article_title=p_title,
                                    article_url=p_url,
                                    publisher=p_pub,
                                    predicted_label=pred_result.get("label", "Unknown"),
                                    confidence=float(pred_result.get("confidence", 0.0)),
                                    prob_fake=float(pred_result.get("prob_fake", 0.0)),
                                    prob_real=float(pred_result.get("prob_real", 0.0)),
                                    input_method="Live News Feed",
                                )
                            except Exception:
                                pass
                    except Exception as pred_err:
                        st.session_state["feed_extraction_error"] = f"Model inference error: {pred_err}"
                        st.session_state["analysis_result"] = None
                        st.session_state["analysis_text"] = None
                        st.session_state["analysis_status"] = "failed"
                        handoff_status.update(label=f"⚠️ {t('status_label_failed')}", state="error", expanded=False)

# -----------------------------------------------------------------------------
# 4. PREDICTION & EXPLAINABILITY RENDERING HELPER
# -----------------------------------------------------------------------------
def render_prediction_display(result: dict, analysed_text: str):
    """Render high-impact prediction result cards, probability breakdown, and LIME explainability."""
    if not result or not result.get("success"):
        if result and result.get("error"):
            st.error(result["error"])
        return

    label = result.get("label", "Unknown")
    conf = float(result.get("confidence", 0.0))
    p_fake = result.get("prob_fake")
    p_real = result.get("prob_real")
    probability_supported = (
        isinstance(p_fake, (int, float))
        and isinstance(p_real, (int, float))
        and math.isfinite(p_fake)
        and math.isfinite(p_real)
        and 0 <= p_fake <= 100
        and 0 <= p_real <= 100
        and math.isclose(p_fake + p_real, 100.0, abs_tol=0.02)
    )

    st.header(t("header_analysis_result"))

    if st.session_state.get("translation_data") and st.session_state["translation_data"].get("translated"):
        t_data = st.session_state["translation_data"]
        st.markdown(
            f"""
            <div style="background-color: #102820; border: 1px solid #244438; border-left: 4px solid #10A879; padding: 12px 16px; border-radius: 8px; margin: 10px 0 15px 0;">
                <strong style="color: #50C69A;">{t("trans_details_title")}</strong>
                <span style="color: #A9BDB3; font-size: 0.92rem;">
                    {t("trans_details_body", lang=t_data.get('source_language_name', 'Non-English'), provider=t_data.get('provider', 'Translation API'))}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(t("expander_view_submitted_en"), expanded=False):
            st.write(st.session_state.get("submitted_model_text", t_data.get("translated_text", "")))

    # High-Impact Modern FAKE / REAL Result Cards
    if label == "Real":
        st.markdown(
            f"""
            <div class="real-card" role="status" aria-label="Model classification: Real">
                <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem;">
                    <h2 style="color: #50C69A; margin: 0; font-size: 1.85rem; font-weight: 700;">
                        {t("real_title")}
                    </h2>
                    <span style="background: rgba(16, 168, 121, 0.18); color: #A7F3D0; font-weight: 700; padding: 4px 12px; border-radius: 6px; font-size: 0.9rem; border: 1px solid rgba(80, 198, 154, 0.4);">
                        {conf:.1f}% · {t("metric_confidence")}
                    </span>
                </div>
                <p style="margin: 8px 0 0 0; color: #D9F5E8; line-height: 1.55; font-size: 1.02rem;">
                    {t("real_desc")}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="fake-card" role="status" aria-label="Model classification: Fake">
                <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem;">
                    <h2 style="color: #FB7185; margin: 0; font-size: 1.85rem; font-weight: 700;">
                        {t("fake_title")}
                    </h2>
                    <span style="background: rgba(251, 113, 133, 0.16); color: #FECDD3; font-weight: 700; padding: 4px 12px; border-radius: 6px; font-size: 0.9rem; border: 1px solid rgba(251, 113, 133, 0.38);">
                        {conf:.1f}% · {t("metric_confidence")}
                    </span>
                </div>
                <p style="margin: 8px 0 0 0; color: #FFE4E6; line-height: 1.55; font-size: 1.02rem;">
                    {t("fake_desc")}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<p class="tl-result-note">{t("result_disclaimer_note")}</p>',
        unsafe_allow_html=True,
    )
    st.caption(t("result_label_mapping"))

    # Separate Metrics Row: Predicted Class, Confidence, Fake Probability
    result_columns = st.columns(3 if probability_supported else 2)
    result_columns[0].metric(t("metric_predicted_class"), label.upper())
    result_columns[1].metric(
        t("metric_confidence"),
        f"{conf:.1f}%",
        help=t("metric_conf_help"),
    )
    if probability_supported:
        result_columns[2].metric(
            t("metric_fake_prob"),
            f"{p_fake:.1f}%",
            help=t("metric_fake_prob_help"),
        )
        st.markdown(
            f"""
            <div class="tl-prob-container">
                <div class="tl-prob-header">
                    <span style="color:#FB7185; font-weight:700;">🚨 {t("metric_fake_prob")}: {p_fake:.1f}%</span>
                    <span style="color:#50C69A; font-weight:700;">✅ Real: {p_real:.1f}%</span>
                </div>
                <div class="tl-prob-bar-wrapper">
                    <div class="tl-prob-bar-fake" style="width: {p_fake}%;"></div>
                    <div class="tl-prob-bar-real" style="width: {p_real}%;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(t("caption_fake_prob"))
    else:
        st.info(t("msg_prob_unavailable"))

    # LIME Explanation
    explanation = result.get("explanation")
    if explanation and "features" in explanation:
        st.markdown("---")
        st.header(t("lime_header"))
        if st.session_state.get("translation_data") and st.session_state["translation_data"].get("translated"):
            st.caption(t("lime_multilingual_note"))
        st.markdown(t("lime_desc"))
        st.markdown(
            f"""
            <div class="tl-chart-legend">
                <strong>{t("lime_legend_title")}</strong>
                <span style="color:#FB7185; font-weight:600;">{t("lime_legend_red")}</span> &nbsp;·&nbsp;
                <span style="color:#50C69A; font-weight:600;">{t("lime_legend_green")}</span>
                <div style="font-size:0.85rem; color:#A9BDB3; margin-top:0.35rem;">
                    {t("lime_legend_detail")}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            t("lime_caption_samples", samples=explanation["parameters"]["num_samples"], features=explanation["parameters"]["num_features"])
        )
        with st.expander(t("lime_expander_how_to")):
            st.markdown(t("lime_how_to_body"))

        words = explanation["features"]
        fake_push = [word for word in words if word["influence"] == "Fake"]
        real_push = [word for word in words if word["influence"] == "Real"]

        ecol1, ecol2 = st.columns(2)
        with ecol1:
            st.markdown(f"#### {t('lime_words_fake')}")
            if fake_push:
                for item in fake_push:
                    st.markdown(
                        f"<span class='badge-fake'>{item['word']} "
                        f"<span class='badge-weight'>({item['weight']:+.4f})</span></span>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption(t("lime_none_detected"))

        with ecol2:
            st.markdown(f"#### {t('lime_words_real')}")
            if real_push:
                for item in real_push:
                    st.markdown(
                        f"<span class='badge-real'>{item['word']} "
                        f"<span class='badge-weight'>({item['weight']:+.4f})</span></span>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption(t("lime_none_detected"))

        if words:
            st.markdown(f"#### {t('lime_chart_header')}")
            p = MIDNIGHT_EMERALD_PALETTE
            chart_words = list(reversed(words))
            labels = [item["word"] for item in chart_words]
            weights = [item["weight"] for item in chart_words]
            colors = [
                p["fake"] if item["influence"] == "Fake" else p["emerald_bright"]
                for item in chart_words
            ]
            fig_height = max(3.6, len(chart_words) * 0.44)
            figure, axis = plt.subplots(
                figsize=(8.5, fig_height),
                dpi=150,
                facecolor=p["card"],
            )
            figure.subplots_adjust(left=0.22, right=0.88, top=0.88, bottom=0.14)
            bars = axis.barh(labels, weights, color=colors, height=0.60, edgecolor="none", alpha=0.94)
            axis.axvline(0, color=p["text_muted"], linewidth=1.0, linestyle="--", alpha=0.8)

            for bar, w in zip(bars, weights):
                width = bar.get_width()
                x_offset = 0.005 if width >= 0 else -0.005
                ha = "left" if width >= 0 else "right"
                axis.text(
                    width + x_offset,
                    bar.get_y() + bar.get_height() / 2,
                    f"{w:+.4f}",
                    va="center",
                    ha=ha,
                    color=p["text_primary"],
                    fontsize=9,
                    fontweight="600",
                )

            xmin, xmax = axis.get_xlim()
            span = max(abs(xmin), abs(xmax), 0.05)
            axis.set_xlim(-span * 1.25, span * 1.25)

            style_emerald_chart(
                figure,
                axis,
                xlabel=f"LIME Word Weight ({label})",
                ylabel="Word Feature",
                title="Local Word Influences (Red = Fake, Emerald = Real)",
                grid_axis="x",
                tick_size=9.2,
            )
            axis.legend(
                handles=[
                    Patch(facecolor=p["fake"], edgecolor=p["fake_deep"], label="Supports Fake"),
                    Patch(facecolor=p["emerald_bright"], edgecolor=p["emerald_primary"], label="Supports Real"),
                ],
                loc="best",
                facecolor=p["card"],
                edgecolor=p["border"],
                labelcolor=p["text_primary"],
                fontsize=9.5,
            )
            st.pyplot(figure, clear_figure=True, width="stretch")
            plt.close(figure)

        with st.expander(t("lime_view_highlighted_header")):
            st.markdown(t("lime_view_highlighted_caption"))
            st.text_area(
                t("lime_label_article_analysed"),
                value=analysed_text,
                height=180,
                disabled=True,
                key="analysed_article_snapshot_key",
            )
            st.markdown(
                explanation.get("highlighted_html", ""),
                unsafe_allow_html=True,
            )

    # Real News Discovery & Evidence-Based Verification (when ML predicts Fake)
    if label == "Fake":
        render_evidence_discovery_section(analysed_text)


def _localize_evidence_text(text_val: str, ui_lang: str, cache_tag: str) -> str:
    """Translate retrieved evidence summaries for non-English UI while keeping raw English intact."""
    if not text_val or ui_lang == "en":
        return text_val
    res = translate_text(text_val, target_language=ui_lang, source_language="en", article_id=cache_tag)
    if res.get("success") and res.get("translated"):
        return res.get("translated_text") or text_val
    return text_val


def render_evidence_discovery_section(analysed_text: str) -> None:
    """
    Render the Real News Discovery & Evidence-Based Verification workflow
    below Fake ML predictions without altering the primary ML pipeline.
    """
    english_text = (st.session_state.get("submitted_model_text") or analysed_text or "").strip()
    if not english_text:
        return

    f_meta = st.session_state.get("feed_article_meta") or {}
    u_meta = st.session_state.get("url_extraction_data") or {}
    art_title = f_meta.get("title") or u_meta.get("title") or ""
    art_url = f_meta.get("url") or u_meta.get("url") or ""

    text_hash = hashlib.sha256(english_text.encode("utf-8")).hexdigest()[:16]
    claim_profile = extract_claim_profile(english_text, title=art_title)
    ui_lang = get_current_ui_language()

    st.markdown("---")
    st.markdown(
        f'<div class="tl-section-kicker">🛡️ {t("ev_status_header")}</div>',
        unsafe_allow_html=True,
    )
    st.header(t("ev_section_title"))
    st.markdown(t("ev_section_subtitle"))
    st.markdown(
        f"""
        <div class="tl-limitation">
            <strong>ℹ️</strong> {html.escape(t("ev_ml_vs_fact_note"))}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Preview extracted event & factual claim profile immediately
    entities_str = ", ".join(claim_profile.get("entities") or []) or "—"
    queries_str = " · ".join(f"`{q}`" for q in (claim_profile.get("queries") or []))
    with st.container(border=True):
        st.markdown(f"#### {t('ev_claim_header')}")
        c_cp1, c_cp2 = st.columns([1.6, 1.4])
        with c_cp1:
            st.markdown(f"**{t('ev_claim_primary')}:** {html.escape(claim_profile.get('primary_claim', ''))}")
            if queries_str:
                st.markdown(f"**{t('ev_claim_queries')}:** {queries_str}")
        with c_cp2:
            st.markdown(f"**{t('ev_claim_entities')}:** `{entities_str}`")
            if claim_profile.get("dates_and_numbers"):
                st.markdown(f"**Dates / Numbers:** `{', '.join(claim_profile['dates_and_numbers'])}`")

    saved_ev = st.session_state.get("evidence_verification")
    has_saved = bool(saved_ev and saved_ev.get("text_hash") == text_hash and saved_ev.get("data"))

    col_ev_btn, col_ev_ref, _col_sp = st.columns([1.8, 1.2, 1.5])
    run_discover = col_ev_btn.button(
        t("ev_btn_discover"),
        key=f"btn_discover_ev_{text_hash}",
        type="primary",
        width="stretch",
    )
    rerun_discover = False
    if has_saved:
        rerun_discover = col_ev_ref.button(
            t("ev_btn_refresh"),
            key=f"btn_refresh_ev_{text_hash}",
            type="secondary",
            width="stretch",
        )

    if run_discover or rerun_discover:
        with st.spinner(t("ev_loading")):
            try:
                ev_result = run_evidence_verification(
                    english_text,
                    title=art_title,
                    original_url=art_url,
                    use_cache=(not rerun_discover),
                )
                st.session_state["evidence_verification"] = {
                    "text_hash": text_hash,
                    "data": ev_result,
                }
                saved_ev = st.session_state["evidence_verification"]
                has_saved = True
            except Exception as ev_err:
                st.error(f"Evidence retrieval encountered a network error: {ev_err}")

    if not has_saved:
        return

    ev_data = saved_ev["data"]
    retrieval = ev_data.get("retrieval", {})
    comparison = ev_data.get("comparison", {})
    articles = retrieval.get("articles", [])

    # D. Evidence Verification Status Banner
    raw_status = comparison.get("status", "Insufficient Evidence")
    status_display = t(f"ev_status_{raw_status}")
    tone = comparison.get("status_tone", "warning")
    if tone == "success":
        badge_css = "background:rgba(16, 168, 121, 0.16); border:1px solid rgba(80, 198, 154, 0.45); color:#50C69A;"
        icon_st = "✅"
    elif tone == "danger":
        badge_css = "background:rgba(251, 113, 133, 0.14); border:1px solid rgba(251, 113, 133, 0.45); color:#FB7185;"
        icon_st = "🚨"
    elif tone == "neutral":
        badge_css = "background:rgba(169, 189, 179, 0.10); border:1px solid #244438; color:#A9BDB3;"
        icon_st = "🔎"
    else:
        badge_css = "background:rgba(251, 191, 36, 0.14); border:1px solid rgba(251, 191, 36, 0.42); color:#FBBF24;"
        icon_st = "⚠️"

    st.markdown(
        f"""
        <div class="tl-card" style="border-left:4px solid #10A879; margin-top:0.75rem;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.75rem;">
                <div>
                    <div class="tl-card-header">{t("ev_status_header")}</div>
                    <h3 style="margin:0; color:#F0F7F2;">{icon_st} {html.escape(status_display)}</h3>
                </div>
                <span style="{badge_css} padding:6px 14px; border-radius:8px; font-weight:700; font-size:0.86rem;">
                    {html.escape(raw_status)}
                </span>
            </div>
            <div style="display:flex; gap:1.5rem; flex-wrap:wrap; margin-top:0.9rem; font-size:0.84rem; color:#A9BDB3; font-variant-numeric:tabular-nums;">
                <span>Independent / Reputable Clusters: <strong style="color:#F0F7F2;">{comparison.get("independent_source_count", 0)}</strong></span>
                <span>Official Primary Sources: <strong style="color:#50C69A;">{comparison.get("official_source_count", 0)}</strong></span>
                <span>Fact-Checkers: <strong style="color:#50C69A;">{comparison.get("fact_checker_count", 0)}</strong></span>
                <span>Full Articles Verified: <strong style="color:#F0F7F2;">{comparison.get("full_extracted_count", 0)} / {len(articles)}</strong></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # C. Evidence Comparison (Claim vs Evidence)
    st.subheader(t("ev_comparison_header"))
    comp_l, comp_r = st.columns(2)
    with comp_l:
        with st.container(border=True):
            st.markdown(f"##### {t('ev_comp_submitted')}")
            st.info(comparison.get("submitted_claim", english_text[:240]))

            st.markdown(f"##### {t('ev_comp_confirmed')}")
            conf_list = comparison.get("confirmed_details") or []
            if conf_list:
                for pt in conf_list:
                    loc_pt = _localize_evidence_text(pt, ui_lang, f"ev_conf:{text_hash}:{hash(pt) & 0xFFFF}")
                    st.markdown(f"- ✅ {loc_pt}")
            else:
                st.caption("—")

    with comp_r:
        with st.container(border=True):
            st.markdown(f"##### {t('ev_comp_contradictory')}")
            contra_list = comparison.get("contradictory_details") or []
            if contra_list:
                for pt in contra_list:
                    loc_pt = _localize_evidence_text(pt, ui_lang, f"ev_contra:{text_hash}:{hash(pt) & 0xFFFF}")
                    st.markdown(f"- 🚨 {loc_pt}")
            else:
                st.caption("—")

            st.markdown(f"##### {t('ev_comp_unknown')}")
            unk_list = comparison.get("unknown_details") or []
            if unk_list:
                for pt in unk_list:
                    loc_pt = _localize_evidence_text(pt, ui_lang, f"ev_unk:{text_hash}:{hash(pt) & 0xFFFF}")
                    st.markdown(f"- ❔ {loc_pt}")
            else:
                st.caption("—")

    # B. What Is Actually Reported? (Retrieved Source Cards)
    st.subheader(t("ev_reported_header"))
    if not articles:
        st.info(t("ev_none_found_msg"))
        return

    c_left, c_right = st.columns(2)
    for idx, art in enumerate(articles):
        target_col = c_left if idx % 2 == 0 else c_right
        with target_col:
            with st.container(border=True):
                pub = art.get("publisher", "Publisher")
                tier_lbl = art.get("source_tier_label", "Indexed Source")
                pub_dt = art.get("published", "Publication date unavailable")
                raw_hl = art.get("headline", "")
                raw_sum = art.get("evidence_summary") or art.get("snippet") or ""

                disp_hl = _localize_evidence_text(raw_hl, ui_lang, f"ev_hl:{art.get('canonical_url', idx)}")
                disp_sum = _localize_evidence_text(raw_sum, ui_lang, f"ev_sum:{art.get('canonical_url', idx)}")

                syn_pill = (
                    f"<span style='background:rgba(251,191,36,0.14); color:#FBBF24; border:1px solid rgba(251,191,36,0.35); "
                    f"font-size:0.72rem; padding:2px 7px; border-radius:6px; font-weight:600;'>{html.escape(t('ev_syndicated_badge'))}</span>"
                    if art.get("is_syndicated_duplicate")
                    else ""
                )
                ext_lbl = "Full Article Checked" if art.get("content_source") == "full_article" else "RSS Snippet"

                st.markdown(
                    f"""
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.35rem; margin-bottom:0.45rem;">
                        <span style="color:#50C69A; font-weight:700; font-size:0.9rem;">{html.escape(pub)}</span>
                        <div style="display:flex; gap:0.35rem; flex-wrap:wrap;">
                            <span class="tl-badge tl-badge-source">{html.escape(tier_lbl)}</span>
                            <span class="tl-badge tl-badge-time">{html.escape(ext_lbl)}</span>
                            {syn_pill}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(f"##### {disp_hl}")
                if disp_sum:
                    st.caption(disp_sum)
                st.markdown(
                    f"<div style='font-size:0.76rem; color:#71877C; margin-bottom:0.65rem;'>🕒 {html.escape(pub_dt)} · Relevance: {art.get('relevance_score', 0):.1f}</div>",
                    unsafe_allow_html=True,
                )
                if art.get("url"):
                    st.link_button(t("ev_read_source"), url=art["url"], width="stretch")


# -----------------------------------------------------------------------------
# 5. ACTIVE TRANSFERRED ARTICLE FROM LATEST NEWS (Prominently at the Top)
# -----------------------------------------------------------------------------
article_to_analyze = None
verify_clicked = False
has_feed_active = bool(st.session_state.get("feed_article_meta") or st.session_state.get("feed_extraction_error"))

if has_feed_active:
    if st.session_state.get("feed_extraction_error"):
        f_meta = st.session_state.get("feed_article_meta") or {}
        with st.container(border=True):
            c_err_hdr, c_err_clr = st.columns([4, 1.2])
            with c_err_hdr:
                st.subheader(f"⚠️ {t('sec_active_analysis_title')} – Extraction Failed")
            with c_err_clr:
                if st.button(t("btn_clear_analysis"), key="btn_clear_feed_extract_err", width="stretch"):
                    st.session_state["feed_extraction_error"] = None
                    st.session_state["feed_article_meta"] = None
                    st.session_state["analysis_status"] = "idle"
                    st.session_state["active_input_source"] = "text"
                    st.rerun()

            st.markdown(f"### {f_meta.get('title', 'News Article')}")
            st.markdown(
                f"**{t('badge_info_publisher')}:** `{f_meta.get('publisher', 'Unknown')}` | "
                f"**{t('news_filter_region')}:** `{f_meta.get('region', 'General')}`"
            )
            col_b1, col_b2, col_b3 = st.columns([1, 1, 1])
            if f_meta.get("url"):
                col_b1.link_button(t("news_read_original"), url=f_meta["url"], width="stretch")
            if col_b2.button("🔄 Retry Extraction", key="btn_retry_extract", width="stretch"):
                retry_meta = dict(f_meta)
                retry_meta["request_id"] = f"retry_{f_meta.get('url', '')}"
                st.session_state["pending_news_analysis"] = retry_meta
                st.session_state["analysis_status"] = "pending"
                st.session_state["feed_extraction_error"] = None
                st.rerun()
            if col_b3.button("← " + t("news_tab_live_feed"), key="btn_nav_feed_err", width="stretch"):
                st.switch_page("pages/6_Latest_News.py")

            st.error(t("msg_extraction_failed_guidance", error=st.session_state["feed_extraction_error"]))

            with st.expander("📝 Provide Article Text Manually for Analysis", expanded=False):
                st.caption("If this article is protected by anti-bot verification or paywall, you can open the original article in your browser, copy its text, and paste it below:")
                manual_fail_text = st.text_area("Article Content", height=160, key="manual_feed_fail_text")
                if st.button("🔎 Analyze Provided Text", key="btn_analyze_fail_feed", type="primary"):
                    if manual_fail_text.strip():
                        article_to_analyze = manual_fail_text
                        st.session_state["active_input_source"] = "text"
                        st.session_state["feed_article_meta"] = None
                        st.session_state["feed_extraction_error"] = None
                        verify_clicked = True

    elif st.session_state.get("analysis_result") is not None:
        f_meta = st.session_state["feed_article_meta"]
        with st.container(border=True):
            c_meta_hdr, c_meta_clr = st.columns([3.5, 1.5])
            with c_meta_hdr:
                st.subheader(t("sec_active_analysis_title"))
            with c_meta_clr:
                c_clr1, c_clr2 = st.columns(2)
                with c_clr1:
                    if st.button("← " + t("news_tab_live_feed"), key="btn_nav_feed_ok", width="stretch"):
                        st.switch_page("pages/6_Latest_News.py")
                with c_clr2:
                    if st.button(t("btn_clear_analysis"), key="btn_clear_feed_success", width="stretch"):
                        st.session_state["feed_article_meta"] = None
                        st.session_state["analysis_result"] = None
                        st.session_state["analysis_text"] = None
                        st.session_state["analysis_message"] = None
                        st.session_state["feed_extraction_error"] = None
                        st.session_state["evidence_verification"] = None
                        st.session_state["analysis_status"] = "idle"
                        st.session_state["active_input_source"] = "text"
                        st.rerun()

            orig_title_f = f_meta.get("title", "News Article")
            ui_lang_now = get_current_ui_language()
            art_lang_f = (f_meta.get("language") or "en").lower()
            disp_title_f = orig_title_f
            if ui_lang_now != "en" and ui_lang_now != art_lang_f:
                t_hdr_res = translate_text(
                    orig_title_f,
                    target_language=ui_lang_now,
                    source_language=art_lang_f,
                    article_id=f"{f_meta.get('request_id', f_meta.get('url', 'feed'))}:title",
                )
                if t_hdr_res.get("success") and t_hdr_res.get("translated"):
                    disp_title_f = t_hdr_res["translated_text"]

            st.markdown(f"### {disp_title_f}")
            if disp_title_f != orig_title_f:
                st.caption(f"🌐 {t('news_translated_badge', lang=t(f'lang_display_{ui_lang_now}'))} · Original: {orig_title_f}")
            st.markdown(
                f"**{t('badge_info_publisher')}:** `{f_meta.get('publisher', 'Unknown')}` | "
                f"**{t('news_filter_region')}:** `{f_meta.get('region', 'General')}` | "
                f"**Published:** `{f_meta.get('published', 'Recent')}`"
            )
            if f_meta.get("url"):
                st.link_button(t("news_read_original"), url=f_meta["url"])

            with st.expander(t("expander_view_extracted_text"), expanded=False):
                raw_extracted = st.session_state.get("analysis_text", "")
                if ui_lang_now != "en" and raw_extracted.strip():
                    tab_tr_ext, tab_orig_ext = st.tabs([
                        t("home_extracted_translated_tab", lang=t(f"lang_display_{ui_lang_now}")),
                        t("home_extracted_original_tab"),
                    ])
                    with tab_tr_ext:
                        src_for_disp = "en" if st.session_state.get("submitted_model_text") else art_lang_f
                        text_for_disp = st.session_state.get("submitted_model_text") or raw_extracted
                        ext_tr_res = translate_text(
                            text_for_disp[:2400],
                            target_language=ui_lang_now,
                            source_language=src_for_disp,
                            article_id=f"{f_meta.get('request_id', f_meta.get('url', 'feed'))}:body",
                        )
                        if ext_tr_res.get("success") and ext_tr_res.get("translated"):
                            st.caption(f"🌐 {t('news_translated_badge', lang=t(f'lang_display_{ui_lang_now}'))} · {t('home_ml_english_note')}")
                            st.text_area(
                                label="Translated Article Text",
                                value=ext_tr_res["translated_text"],
                                height=200,
                                disabled=True,
                                key="view_home_feed_extracted_text_tr",
                            )
                        else:
                            st.warning(t("news_translation_unavailable"))
                            st.text_area(
                                label="Extracted Text (Original)",
                                value=raw_extracted,
                                height=200,
                                disabled=True,
                                key="view_home_feed_extracted_text_fb",
                            )
                    with tab_orig_ext:
                        st.caption(t("home_ml_english_note"))
                        st.text_area(
                            label="Full Article Text Evaluated by Model",
                            value=raw_extracted,
                            height=200,
                            disabled=True,
                            key="view_home_feed_extracted_text",
                        )
                else:
                    st.text_area(
                        label="Full Article Text Evaluated by Model",
                        value=raw_extracted,
                        height=200,
                        disabled=True,
                        key="view_home_feed_extracted_text",
                    )

        # Multilingual Review Card if non-English
        if st.session_state.get("translation_data") and st.session_state["translation_data"].get("translated"):
            t_data = st.session_state["translation_data"]
            with st.container(border=True):
                st.subheader(t("trans_review_header"))
                st.info(
                    t("trans_review_notice", lang=t_data["source_language_name"], provider=t_data.get("provider", "MyMemory"))
                )
                col_t_orig, col_t_trans = st.columns([1, 1])
                with col_t_orig:
                    st.markdown(f"**{t('trans_orig_title', lang=t_data['source_language_name'])}**")
                    st.text_area(
                        "Original Text",
                        value=t_data["original_text"],
                        height=160,
                        disabled=True,
                        key="view_orig_multilingual_text",
                    )
                with col_t_trans:
                    st.markdown(f"**{t('trans_edit_title')}**")
                    edited_trans_val = st.text_area(
                        "Review & Edit English Translation",
                        value=st.session_state.get("translation_review_text", t_data["translated_text"]),
                        height=160,
                        key="edit_english_trans_area",
                    )
                if st.button(t("btn_reanalyze_trans"), key="btn_reanalyze_edited_trans", type="secondary"):
                    st.session_state["translation_review_text"] = edited_trans_val
                    st.session_state["translation_data"]["translated_text"] = edited_trans_val
                    st.session_state["pending_news_analysis"] = None
                    # Trigger rerun with edited text
                    try:
                        predictor = get_cached_predictor(model_name=selected_model_key)
                        pred_res = predictor.predict(edited_trans_val, explain=True, num_features=num_features)
                        st.session_state["analysis_result"] = pred_res
                        st.session_state["submitted_model_text"] = edited_trans_val
                        st.rerun()
                    except Exception as err:
                        st.error(f"Re-analysis error: {err}")

        # Render prediction results directly below active feed card
        render_prediction_display(st.session_state["analysis_result"], st.session_state.get("analysis_text", ""))


# -----------------------------------------------------------------------------
# 6. THREE CLEARLY DESIGNED ANALYSIS OPTIONS (TABS)
# -----------------------------------------------------------------------------
st.markdown("---")
st.header(t("header_analyse_news"))
st.markdown(t("desc_analyse_news"))

# Re-evaluate active feed flag in case fallback manual analysis cleared it above
has_feed_active = bool(st.session_state.get("feed_article_meta") or st.session_state.get("feed_extraction_error"))

# If a feed article is currently active, wrap manual options in a collapsible container
if has_feed_active:
    analysis_options_container = st.expander(
        "📝 " + t("card_paste_news") + " / " + t("card_extract_url") + " / " + t("card_extract_image") + " (" + t("tab_direct_text") + ")",
        expanded=False,
    )
else:
    analysis_options_container = st.container()

with analysis_options_container:
    input_tab_text, input_tab_url, input_tab_image = st.tabs([
        t("tab_direct_text"),
        t("tab_url"),
        t("tab_image"),
    ])

    # TAB 1: DIRECT TEXT INPUT
    with input_tab_text:
        with st.container(border=True):
            st.subheader(t("card_paste_news"))
            col_btn1, col_btn2, col_clear, _col_spacer = st.columns([1.45, 1.45, 1.0, 1.6])

            if col_btn1.button(t("btn_sample_real"), width="stretch"):
                st.session_state["article_input"] = SAMPLE_REAL
                st.session_state["translation_data"] = None
            if col_btn2.button(t("btn_sample_fake"), width="stretch"):
                st.session_state["article_input"] = SAMPLE_FAKE
                st.session_state["translation_data"] = None
            clear_clicked = col_clear.button(t("btn_clear_input"), key="btn_clear_text", width="stretch")
            if clear_clicked:
                st.session_state["article_input"] = ""
                st.session_state["analysis_result"] = None
                st.session_state["analysis_text"] = None
                st.session_state["analysis_message"] = None
                st.session_state["translation_data"] = None
                st.session_state["translation_review_text"] = ""
                st.session_state["submitted_model_text"] = ""
                st.session_state["feed_article_meta"] = None
                st.session_state["feed_extraction_error"] = None

            with st.expander(t("expander_multilingual_samples"), expanded=False):
                col_hi1, col_hi2, col_kn, col_mr = st.columns(4)
                if col_hi1.button(t("sample_btn_hi_real"), key="btn_sample_hi_real"):
                    st.session_state["article_input"] = SAMPLE_HI_REAL
                    st.session_state["translation_data"] = None
                if col_hi2.button(t("sample_btn_hi_fake"), key="btn_sample_hi_fake"):
                    st.session_state["article_input"] = SAMPLE_HI_FAKE
                    st.session_state["translation_data"] = None
                if col_kn.button(t("sample_btn_kn_real"), key="btn_sample_kn_real"):
                    st.session_state["article_input"] = SAMPLE_KN_REAL
                    st.session_state["translation_data"] = None
                if col_mr.button(t("sample_btn_mr_real"), key="btn_sample_mr_real"):
                    st.session_state["article_input"] = SAMPLE_MR_REAL
                    st.session_state["translation_data"] = None

            text_input_val = st.text_area(
                t("textarea_headline_body"),
                height=260,
                placeholder=t("textarea_placeholder"),
                help=t("textarea_help"),
                key="article_input",
            )

            if text_input_val.strip():
                live_lang = resolve_language_selection(selected_language_code, text_input_val)
                l_name = live_lang["language_name"]
                l_conf = live_lang["detection"]["confidence"]
                l_needs_trans = live_lang["needs_translation"]
                if l_needs_trans:
                    st.caption(
                        t("lang_badge_trans", name=l_name, conf=int(l_conf * 100))
                    )
                else:
                    st.caption(
                        t("lang_badge_direct", name=l_name, conf=int(l_conf * 100))
                    )
                if live_lang.get("warning"):
                    st.warning(live_lang["warning"])

            action_col1, action_col2 = st.columns([3, 1])
            if action_col1.button(t("btn_analyze_news"), type="primary", width="stretch", key="btn_analyze_text"):
                article_to_analyze = text_input_val
                st.session_state["active_input_source"] = "text"
                st.session_state["feed_article_meta"] = None
                st.session_state["feed_extraction_error"] = None
                verify_clicked = True
            action_col2.caption(t("caption_clear_anytime"))

    # TAB 2: NEWS ARTICLE URL
    with input_tab_url:
        with st.container(border=True):
            st.subheader(t("card_extract_url"))
            st.markdown(t("url_desc"))
            col_url_input, col_url_btn = st.columns([4, 1])
            url_input_val = col_url_input.text_input(
                t("input_url_label"),
                placeholder=t("input_url_placeholder"),
                help=t("input_url_help"),
                key="url_input_field",
            )
            fetch_clicked = col_url_btn.button(t("btn_fetch_article"), type="secondary", width="stretch", key="btn_fetch_url")
            col_url_clear = st.button(t("btn_reset_url"), key="btn_clear_url")
            if col_url_clear:
                st.session_state["url_extraction_data"] = None
                st.session_state["url_extracted_text"] = ""
                st.session_state["analysis_result"] = None
                st.session_state["analysis_text"] = None
                st.session_state["analysis_message"] = None
                st.session_state["feed_article_meta"] = None
                st.session_state["feed_extraction_error"] = None

            if fetch_clicked:
                if not url_input_val.strip():
                    st.warning(t("msg_url_empty"))
                else:
                    with st.spinner(t("msg_url_fetching")):
                        url_result = extract_news_from_url(url_input_val.strip())
                    st.session_state["url_extraction_data"] = url_result
                    if url_result["success"]:
                        st.session_state["url_extracted_text"] = url_result["combined_text"]
                    else:
                        st.session_state["url_extracted_text"] = ""
                        st.session_state["analysis_result"] = None
                        st.session_state["analysis_text"] = None
                        st.session_state["analysis_message"] = None

            if st.session_state.get("url_extraction_data"):
                url_data = st.session_state["url_extraction_data"]
                if not url_data["success"]:
                    st.error(t("msg_extraction_failed_guidance", error=url_data.get("error", "Unknown error")))
                else:
                    st.markdown("---")
                    st.markdown(f"#### {t('review_url_header')}")
                    st.caption(
                        t("review_url_caption", url=url_data.get("url", ""), count=url_data.get("word_count", 0))
                    )
                    edited_url_content = st.text_area(
                        t("textarea_url_content"),
                        value=st.session_state.get("url_extracted_text", ""),
                        height=240,
                        key="url_review_text_area",
                    )
                    if st.button(t("btn_analyze_url_article"), type="primary", width="stretch", key="btn_analyze_url"):
                        article_to_analyze = edited_url_content
                        st.session_state["active_input_source"] = "url"
                        st.session_state["feed_article_meta"] = None
                        st.session_state["feed_extraction_error"] = None
                        verify_clicked = True

    # TAB 3: NEWS SCREENSHOT / IMAGE
    with input_tab_image:
        with st.container(border=True):
            st.subheader(t("card_extract_image"))
            st.markdown(t("image_desc"))
            st.info(t("ocr_disclaimer"))

            col_img_up, col_img_reset = st.columns([4, 1])
            with col_img_up:
                uploaded_image = st.file_uploader(
                    t("file_uploader_label"),
                    type=["png", "jpg", "jpeg"],
                    help=t("file_uploader_help"),
                    key="image_ocr_uploader",
                )
            with col_img_reset:
                if st.button(t("btn_reset_image"), key="btn_clear_image"):
                    st.session_state["image_ocr_data"] = None
                    st.session_state["image_extracted_text"] = ""
                    st.session_state["analysis_result"] = None
                    st.session_state["analysis_text"] = None
                    st.session_state["analysis_message"] = None
                    st.session_state["feed_article_meta"] = None
                    st.session_state["feed_extraction_error"] = None

            if uploaded_image is not None:
                img_bytes = uploaded_image.getvalue()
                col_prev, col_act = st.columns([1, 1])
                with col_prev:
                    st.image(uploaded_image, caption="Uploaded News Image", width="stretch")
                with col_act:
                    st.markdown(f"#### {t('image_actions_header')}")
                    st.markdown(
                        t("image_actions_caption", name=uploaded_image.name, size=len(img_bytes) / 1024)
                    )
                    if st.button(t("btn_extract_image"), type="secondary", width="stretch", key="btn_ocr_extract"):
                        with st.spinner(t("msg_extracting_ocr")):
                            ocr_res = extract_text_from_image(img_bytes, uploaded_image.name)
                        st.session_state["image_ocr_data"] = ocr_res
                        if ocr_res["success"]:
                            st.session_state["image_extracted_text"] = ocr_res.get("text") or ocr_res.get("extracted_text", "")
                            if ocr_res.get("warning"):
                                st.warning(ocr_res["warning"])
                        else:
                            st.session_state["image_extracted_text"] = ""
                            st.session_state["analysis_result"] = None
                            st.session_state["analysis_text"] = None
                            st.session_state["analysis_message"] = None
                            st.error(ocr_res.get("error", "Failed to extract text from image."))
                            if ocr_res.get("warning"):
                                st.warning(ocr_res["warning"])

            if st.session_state.get("image_ocr_data"):
                ocr_data = st.session_state["image_ocr_data"]
                st.markdown("---")
                st.markdown(f"#### {t('review_image_header')}")
                st.caption(
                    t("review_image_caption", engine=ocr_data.get("engine", "N/A"), count=ocr_data.get("word_count", 0))
                )
                edited_image_content = st.text_area(
                    t("textarea_image_content"),
                    value=st.session_state.get("image_extracted_text", ""),
                    height=240,
                    key="image_review_text_area",
                )
                if st.button(t("btn_analyze_image_text"), type="primary", width="stretch", key="btn_analyze_image_text"):
                    article_to_analyze = edited_image_content
                    st.session_state["active_input_source"] = "image"
                    st.session_state["feed_article_meta"] = None
                    st.session_state["feed_extraction_error"] = None
                    verify_clicked = True


# -----------------------------------------------------------------------------
# 7. EXECUTE MANUAL ANALYSIS PIPELINE (ML Invariant)
# -----------------------------------------------------------------------------
active_source = st.session_state.get("active_input_source", "text")
if active_source == "feed":
    current_active_text = st.session_state.get("analysis_text", "")
elif active_source == "url":
    current_active_text = st.session_state.get("url_review_text_area", st.session_state.get("url_extracted_text", ""))
elif active_source == "image":
    current_active_text = st.session_state.get("image_review_text_area", st.session_state.get("image_extracted_text", ""))
else:
    current_active_text = st.session_state.get("article_input", "")

article_text = article_to_analyze if article_to_analyze is not None else current_active_text

if verify_clicked and article_to_analyze is not None:
    st.session_state["analysis_text"] = article_to_analyze
    st.session_state["analysis_result"] = None
    st.session_state["analysis_message"] = None

    if not article_to_analyze.strip():
        st.session_state["analysis_message"] = t("msg_empty_input")
    else:
        # Step A: Resolve language
        lang_res = resolve_language_selection(selected_language_code, article_to_analyze)
        st.session_state["detected_lang_info"] = lang_res

        # Step B: Translate if non-English
        if lang_res["needs_translation"]:
            with st.spinner(t("msg_translating", lang=lang_res["language_name"])):
                trans_res = translate_to_english(article_to_analyze, source_language=lang_res["language"])

            if not trans_res["success"]:
                st.session_state["analysis_message"] = f"Translation error: {trans_res['error']}"
                st.session_state["translation_data"] = None
                english_text_to_model = None
            else:
                st.session_state["translation_data"] = trans_res
                st.session_state["translation_review_text"] = trans_res["translated_text"]
                english_text_to_model = trans_res["translated_text"]
        else:
            st.session_state["translation_data"] = {
                "success": True,
                "original_text": article_to_analyze,
                "translated_text": article_to_analyze,
                "source_language": "en",
                "source_language_name": "English",
                "target_language": "en",
                "translated": False,
                "provider": "bypass (English source text)",
            }
            st.session_state["translation_review_text"] = article_to_analyze
            english_text_to_model = article_to_analyze

        # Step C: Model Inference on English text
        if english_text_to_model:
            cleaned_text = clean_news_text(english_text_to_model)
            if not cleaned_text:
                st.session_state["analysis_message"] = t("msg_no_readable_words")
            elif len(cleaned_text.split()) < 5:
                st.session_state["analysis_message"] = t("msg_text_too_short")
            elif not has_any_model:
                st.session_state["analysis_message"] = t("msg_no_model")
            else:
                try:
                    with st.spinner("Analyzing text and generating explainability report..."):
                        predictor = get_cached_predictor(model_name=selected_model_key)
                        result = predictor.predict(
                            english_text_to_model,
                            explain=True,
                            num_features=num_features,
                        )
                    st.session_state["analysis_result"] = result
                    st.session_state["submitted_model_text"] = english_text_to_model
                except (FileNotFoundError, ValueError, RuntimeError) as error:
                    st.session_state["analysis_message"] = t("msg_inference_error", error=error)

# If in manual mode (not feed mode), render prediction results below the input section
if not has_feed_active:
    if st.session_state["analysis_text"] is not None:
        if article_text != st.session_state["analysis_text"]:
            st.info(t("msg_article_changed"))
        elif st.session_state["analysis_message"]:
            st.warning(st.session_state["analysis_message"])
        elif st.session_state["analysis_result"] is not None:
            # Multilingual Review Card if non-English
            if st.session_state.get("translation_data") and st.session_state["translation_data"].get("translated"):
                t_data = st.session_state["translation_data"]
                with st.container(border=True):
                    st.subheader(t("trans_review_header"))
                    st.info(
                        t("trans_review_notice", lang=t_data["source_language_name"], provider=t_data.get("provider", "MyMemory"))
                    )
                    col_t_orig, col_t_trans = st.columns([1, 1])
                    with col_t_orig:
                        st.markdown(f"**{t('trans_orig_title', lang=t_data['source_language_name'])}**")
                        st.text_area(
                            "Original Text",
                            value=t_data["original_text"],
                            height=160,
                            disabled=True,
                            key="view_orig_multilingual_text_manual",
                        )
                    with col_t_trans:
                        st.markdown(f"**{t('trans_edit_title')}**")
                        edited_trans_val = st.text_area(
                            "Review & Edit English Translation",
                            value=st.session_state.get("translation_review_text", t_data["translated_text"]),
                            height=160,
                            key="edit_english_trans_area_manual",
                        )
                    if st.button(t("btn_reanalyze_trans"), key="btn_reanalyze_edited_trans_manual", type="secondary"):
                        st.session_state["translation_review_text"] = edited_trans_val
                        st.session_state["translation_data"]["translated_text"] = edited_trans_val
                        try:
                            predictor = get_cached_predictor(model_name=selected_model_key)
                            pred_res = predictor.predict(edited_trans_val, explain=True, num_features=num_features)
                            st.session_state["analysis_result"] = pred_res
                            st.session_state["submitted_model_text"] = edited_trans_val
                            st.rerun()
                        except Exception as err:
                            st.error(f"Re-analysis error: {err}")

            render_prediction_display(st.session_state["analysis_result"], st.session_state.get("analysis_text", ""))


# -----------------------------------------------------------------------------
# 8. COMPACT DASHBOARD FOOTER
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    f"""
    <div style="background: linear-gradient(180deg, #0B1F19 0%, #071713 100%); border: 1px solid #244438; border-top: 2px solid #087F5B; border-radius: 12px; padding: 1.35rem 1.6rem; margin-top: 2rem; text-align: center;">
        <div style="display: flex; align-items: center; justify-content: center; gap: 0.5rem; margin-bottom: 0.35rem;">
            <span style="font-size: 1.1rem;">🔍</span>
            <strong style="color: #F0F7F2; font-size: 0.98rem;">{t("footer_branding")}</strong>
        </div>
        <p style="color: #A9BDB3; font-size: 0.84rem; line-height: 1.55; margin: 0 auto; max-width: 820px;">
            {t("footer_note")}
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
