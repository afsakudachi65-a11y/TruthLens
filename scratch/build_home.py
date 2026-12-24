with open("pages/home.py", "r", encoding="utf-8") as f:
    orig_code = f.read()

# Split at line 340
split_anchor = "# 4. THREE CLEARLY DESIGNED ANALYSIS OPTIONS (TABS)"
anchor_idx = orig_code.find(split_anchor)
if anchor_idx == -1:
    raise ValueError("Split anchor not found")

# Find the start of the comment block for section 4
section4_start = orig_code.rfind("# ---", 0, anchor_idx)
part1 = orig_code[:section4_start].rstrip()

new_rest = '''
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
            <div style="background-color: #1e293b; border-left: 4px solid #38bdf8; padding: 12px 16px; border-radius: 8px; margin: 10px 0 15px 0;">
                <strong style="color: #38bdf8;">{t("trans_details_title")}</strong>
                <span style="color: #cbd5e1; font-size: 0.92rem;">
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
                    <h2 style="color: #34D399; margin: 0; font-size: 1.85rem; font-weight: 700;">
                        {t("real_title")}
                    </h2>
                    <span style="background: rgba(52, 211, 153, 0.2); color: #A7F3D0; font-weight: 700; padding: 4px 12px; border-radius: 20px; font-size: 0.95rem; border: 1px solid rgba(52, 211, 153, 0.4);">
                        {conf:.1f}% Confidence
                    </span>
                </div>
                <p style="margin: 8px 0 0 0; color: #D1FAE5; line-height: 1.55; font-size: 1.02rem;">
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
                    <span style="background: rgba(251, 113, 133, 0.2); color: #FECDD3; font-weight: 700; padding: 4px 12px; border-radius: 20px; font-size: 0.95rem; border: 1px solid rgba(251, 113, 133, 0.4);">
                        {conf:.1f}% Confidence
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
        st.progress(
            float(p_fake) / 100.0,
            text=t("progress_fake_prob_text", prob=p_fake),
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
                <span style="color:#34D399; font-weight:600;">{t("lime_legend_green")}</span>
                <div style="font-size:0.85rem; color:#94A3B8; margin-top:0.35rem;">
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
            chart_words = list(reversed(words))
            labels = [item["word"] for item in chart_words]
            weights = [item["weight"] for item in chart_words]
            colors = [
                "#FB7185" if item["influence"] == "Fake" else "#34D399"
                for item in chart_words
            ]
            fig_height = max(3.6, len(chart_words) * 0.44)
            figure, axis = plt.subplots(
                figsize=(8.5, fig_height),
                facecolor="#162743",
            )
            figure.subplots_adjust(left=0.22, right=0.86, top=0.90, bottom=0.12)
            axis.set_facecolor("#121F36")
            bars = axis.barh(labels, weights, color=colors, height=0.64)
            axis.axvline(0, color="#94A3B8", linewidth=0.9, linestyle="--", alpha=0.7)
            axis.set_axisbelow(True)
            axis.grid(axis="x", color="#293B56", alpha=0.6, linewidth=0.8)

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
                    color="#F8FAFC",
                    fontsize=9,
                    fontweight="500",
                )

            xmin, xmax = axis.get_xlim()
            span = max(abs(xmin), abs(xmax), 0.05)
            axis.set_xlim(-span * 1.25, span * 1.25)

            axis.set_xlabel(
                f"LIME Word Weight ({label})",
                color="#CBD5E1",
                fontsize=10,
                labelpad=10,
            )
            axis.set_ylabel("Word Feature", color="#CBD5E1", fontsize=10, labelpad=8)
            axis.set_title(
                "Local Word Influences (Red = Fake, Green = Real)",
                color="#F8FAFC",
                fontsize=11.5,
                fontweight="600",
                pad=14,
            )
            axis.tick_params(colors="#CBD5E1", labelsize=9.5)
            for spine in axis.spines.values():
                spine.set_color("#293B56")
            axis.legend(
                handles=[
                    Patch(facecolor="#FB7185", edgecolor="#F43F5E", label="Supports Fake"),
                    Patch(facecolor="#34D399", edgecolor="#10B981", label="Supports Real"),
                ],
                loc="best",
                facecolor="#162743",
                edgecolor="#293B56",
                labelcolor="#F8FAFC",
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


# -----------------------------------------------------------------------------
# 5. ACTIVE TRANSFERRED ARTICLE FROM LATEST NEWS (Prominently at the Top)
# -----------------------------------------------------------------------------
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
                    st.session_state["active_input_source"] = "text"
                    st.rerun()

            st.markdown(f"### {f_meta.get('title', 'News Article')}")
            st.markdown(
                f"**{t('badge_info_publisher')}:** `{f_meta.get('publisher', 'Unknown')}` | "
                f"**{t('news_filter_region')}:** `{f_meta.get('region', 'General')}`"
            )
            col_b1, col_b2 = st.columns(2)
            if f_meta.get("url"):
                col_b1.link_button(t("news_read_original"), url=f_meta["url"], width="stretch")
            col_b2.page_link("pages/6_Latest_News.py", label="← " + t("news_tab_live_feed"), icon="📰")

            st.error(t("msg_extraction_failed_guidance", error=st.session_state["feed_extraction_error"]))

    elif st.session_state.get("analysis_result") is not None:
        f_meta = st.session_state["feed_article_meta"]
        with st.container(border=True):
            c_meta_hdr, c_meta_clr = st.columns([3.5, 1.5])
            with c_meta_hdr:
                st.subheader(t("sec_active_analysis_title"))
            with c_meta_clr:
                c_clr1, c_clr2 = st.columns(2)
                with c_clr1:
                    st.page_link("pages/6_Latest_News.py", label="← " + t("news_tab_live_feed"), icon="📰")
                with c_clr2:
                    if st.button(t("btn_clear_analysis"), key="btn_clear_feed_success", width="stretch"):
                        st.session_state["feed_article_meta"] = None
                        st.session_state["analysis_result"] = None
                        st.session_state["analysis_text"] = None
                        st.session_state["analysis_message"] = None
                        st.session_state["feed_extraction_error"] = None
                        st.session_state["active_input_source"] = "text"
                        st.rerun()

            st.markdown(f"### {f_meta.get('title', 'News Article')}")
            st.markdown(
                f"**{t('badge_info_publisher')}:** `{f_meta.get('publisher', 'Unknown')}` | "
                f"**{t('news_filter_region')}:** `{f_meta.get('region', 'General')}` | "
                f"**Published:** `{f_meta.get('published', 'Recent')}`"
            )
            if f_meta.get("url"):
                st.link_button(t("news_read_original"), url=f_meta["url"])

            with st.expander(t("expander_view_extracted_text"), expanded=False):
                st.text_area(
                    label="Full Article Text Evaluated by Model",
                    value=st.session_state.get("analysis_text", ""),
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
                        predictor = TruthLensPredictor(model_name=selected_model_key)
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

article_to_analyze = None
verify_clicked = False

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
            col_btn1, col_btn2, col_clear = st.columns([1, 1, 3])

            if col_btn1.button(t("btn_sample_real")):
                st.session_state["article_input"] = SAMPLE_REAL
                st.session_state["translation_data"] = None
            if col_btn2.button(t("btn_sample_fake")):
                st.session_state["article_input"] = SAMPLE_FAKE
                st.session_state["translation_data"] = None
            clear_clicked = col_clear.button(t("btn_clear_input"), key="btn_clear_text")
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
                            st.session_state["image_extracted_text"] = ocr_res["extracted_text"]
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
                        predictor = TruthLensPredictor(model_name=selected_model_key)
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
                        article_to_analyze = edited_trans_val
                        verify_clicked = True

            render_prediction_display(st.session_state["analysis_result"], st.session_state.get("analysis_text", ""))


# -----------------------------------------------------------------------------
# 8. COMPACT DASHBOARD FOOTER
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    f"""
    <div style="background-color: #0A111E; border: 1px solid #1E2D42; border-radius: 12px; padding: 1.25rem 1.5rem; margin-top: 2rem; text-align: center;">
        <div style="display: flex; align-items: center; justify-content: center; gap: 0.5rem; margin-bottom: 0.35rem;">
            <span style="font-size: 1.1rem;">🔍</span>
            <strong style="color: #F8FAFC; font-size: 0.98rem;">{t("footer_branding")}</strong>
        </div>
        <p style="color: #94A3B8; font-size: 0.84rem; line-height: 1.55; margin: 0; max-width: 820px; margin: 0 auto;">
            {t("footer_note")}
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
'''

full_code = part1 + "\n\n" + new_rest.strip() + "\n"

with open("pages/home.py", "w", encoding="utf-8") as f:
    f.write(full_code)

print("pages/home.py successfully assembled and written!")
