"""
pages/6_Latest_News.py
======================
TruthLens Indian & International Live News Feed, Advanced Filtering & News Management.
Features:
1. Live RSS News Feed (Indian & International reputable publishers)
2. Interactive Metadata Badges (Region/Publisher Country vs Article Country, Category, Language)
3. Advanced Date and Day Filtering (Today, Yesterday, Week, Month, Specific Date, Day of Week, Custom Range)
4. Publisher Filter
5. Trending in Available News Feeds
6. Saved News / Bookmarks (Local SQLite persistence)
7. News Analysis History (Local SQLite persistence)
8. One-Click Article Analysis with v5 Linear SVM prediction and LIME Explainability
"""

import datetime
import html
import math
import time
import uuid
from typing import Any, Dict, List, Optional

import streamlit as st

from language_processor import resolve_language_selection
from model_loader import list_available_models
from news_feed import (
    DAYS_OF_WEEK,
    INDIA_TZ,
    extract_trending_topics,
    fetch_all_configured_feeds,
    filter_articles,
    get_unique_publishers,
)
from news_sources import CATEGORIES, FEED_LANGUAGES, NEWS_FEEDS, REGIONS
from news_storage import (
    add_bookmark,
    clear_analysis_history,
    get_all_bookmarks,
    get_analysis_history,
    get_bookmarked_ids,
    is_bookmarked,
    remove_bookmark,
)
from translations import get_current_ui_language, t
from translation_service import (
    translate_news_articles_batch,
    translate_text,
    translate_topics_batch,
)
from ui_theme import apply_truthlens_styles

apply_truthlens_styles()

# -----------------------------------------------------------------------------
# 1. SESSION STATE INITIALIZATION
# -----------------------------------------------------------------------------
if "feed_refresh_nonce" not in st.session_state:
    st.session_state["feed_refresh_nonce"] = 0
if "feed_last_updated" not in st.session_state:
    st.session_state["feed_last_updated"] = datetime.datetime.now(datetime.timezone.utc).strftime("%d %b %Y, %H:%M UTC")
if "pending_news_analysis" not in st.session_state:
    st.session_state["pending_news_analysis"] = None
if "analysis_status" not in st.session_state:
    st.session_state["analysis_status"] = "idle"
if "news_page_num" not in st.session_state:
    st.session_state["news_page_num"] = 1
if "news_filter_sig" not in st.session_state:
    st.session_state["news_filter_sig"] = None
if "active_trending_topic" not in st.session_state:
    st.session_state["active_trending_topic"] = ""
if "card_show_original" not in st.session_state:
    st.session_state["card_show_original"] = set()
if "news_search_query_input" not in st.session_state:
    st.session_state["news_search_query_input"] = ""
if "confirm_clear_history" not in st.session_state:
    st.session_state["confirm_clear_history"] = False


def _translate_category_label(cat_name: str) -> str:
    """Translate canonical category name via translations.py without changing filter keys."""
    mapping = {
        "All News": "news_cat_all_news",
        "National": "news_cat_national",
        "International": "news_cat_international",
        "Politics": "news_cat_politics",
        "Sports": "news_cat_sports",
        "Technology": "news_cat_technology",
        "Business": "news_cat_business",
        "Education": "news_cat_education",
        "Health": "news_cat_health",
        "Science": "news_cat_science",
        "Entertainment": "news_cat_entertainment",
        "Environment": "news_cat_environment",
        "World": "news_cat_world",
    }
    key = mapping.get(cat_name)
    return t(key) if key else cat_name


def _translate_region_label(reg_name: str) -> str:
    """Translate region badge label while keeping underlying filter key intact."""
    if reg_name == "India":
        return t("news_reg_india")
    if reg_name == "International":
        return t("news_reg_international")
    return reg_name


def _clear_all_filters() -> None:
    """Callback executed before rerun so all filter widgets reset cleanly."""
    st.session_state["active_trending_topic"] = ""
    st.session_state["news_search_query_input"] = ""
    st.session_state["filter_region_select"] = "All"
    st.session_state["filter_category_select"] = "All News"
    st.session_state["filter_publisher_select"] = "All"
    st.session_state["filter_language_select"] = "all"
    st.session_state["filter_date_mode_select"] = "all"
    st.session_state["news_page_num"] = 1


def _queue_article_for_analysis(article: Dict[str, Any]) -> None:
    """Callback executed before rerun to enqueue a news article for automatic Home analysis."""
    st.session_state["pending_news_analysis"] = {
        "request_id": uuid.uuid4().hex[:12],
        "id": article.get("id") or article.get("url", ""),
        "title": article.get("original_title") or article.get("title", ""),
        "translated_title": article.get("translated_title") or article.get("display_title") or "",
        "url": article.get("url", ""),
        "publisher": article.get("source") or article.get("publisher", ""),
        "published": article.get("published", ""),
        "region": article.get("region", "General"),
        "language": article.get("language", "en"),
    }
    st.session_state["analysis_status"] = "pending"
    st.session_state["feed_extraction_error"] = None


# Immediate navigation before fetching/rendering feeds when an article was just queued
if st.session_state.get("analysis_status") == "pending" and st.session_state.get("pending_news_analysis"):
    st.switch_page("pages/home.py")


# -----------------------------------------------------------------------------
# 3. CACHED FEED RETRIEVAL (15 minute TTL)
# -----------------------------------------------------------------------------
@st.cache_resource
def _get_feed_cache_store() -> Dict[str, Any]:
    """Persist adaptive RSS cache across Streamlit page reruns."""
    return {}


def get_cached_news_feed(refresh_nonce: int = 0) -> List[Dict[str, Any]]:
    """
    Fetch all configured feeds securely in parallel with adaptive caching:
    15 minutes for healthy feeds (>=120 articles), 45s if degraded by a transient network/DNS outage.
    """
    store = _get_feed_cache_store()
    now = time.time()
    cached = store.get(refresh_nonce)
    if cached and now - cached[0] <= cached[1]:
        return cached[2]

    articles = fetch_all_configured_feeds(max_entries_per_feed=15)
    ttl = 900.0 if len(articles) >= 120 else (45.0 if len(articles) > 0 else 5.0)
    store.clear()
    store[refresh_nonce] = (now, ttl, articles)
    return articles


# -----------------------------------------------------------------------------
# 4. EDITORIAL PAGE HEADER & ATTRIBUTION NOTICE
# -----------------------------------------------------------------------------
st.markdown(
    f'<div class="tl-section-kicker">📡 {t("news_badge_live")}</div>',
    unsafe_allow_html=True,
)
st.title(t("news_page_title"))
st.markdown(
    f'<p class="tl-page-intro">{t("news_page_desc")}</p>',
    unsafe_allow_html=True,
)

# Transparency & Attribution Disclaimer (Step 12)
st.markdown(
    f"""
    <div class="tl-limitation" style="margin-top: 0.25rem; margin-bottom: 1rem;">
        <strong>⚖️ Notice &amp; Attribution:</strong> {t("news_disclaimer_banner")}
    </div>
    """,
    unsafe_allow_html=True,
)

# Load all cached articles (supports session override for test runs)
if "feed_articles" in st.session_state and st.session_state["feed_articles"]:
    all_articles = st.session_state["feed_articles"]
else:
    with st.spinner(t("news_refreshing")):
        all_articles = get_cached_news_feed(refresh_nonce=st.session_state["feed_refresh_nonce"])

# Database Bookmarks & History records count
all_bookmarks = get_all_bookmarks()
bookmarked_ids = get_bookmarked_ids()
all_history = get_analysis_history(limit=50)

# -----------------------------------------------------------------------------
# 5. PRIMARY TABS: LIVE FEED | SAVED NEWS | ANALYSIS HISTORY
# -----------------------------------------------------------------------------
tab_feed, tab_bookmarks, tab_history = st.tabs([
    t("news_tab_live_feed"),
    t("news_tab_bookmarks", count=len(all_bookmarks)),
    t("news_tab_history", count=len(all_history)),
])

# =============================================================================
# TAB 1: LIVE FEED
# =============================================================================
with tab_feed:
    # Status bar & Refresh action
    col_stat_info, col_stat_btn = st.columns([4, 1])
    with col_stat_info:
        last_up_str = t("news_last_updated", time=st.session_state["feed_last_updated"])
        st.caption(f"🕒 {last_up_str} · *Updates rely on publisher RSS release schedules and TruthLens 15-minute caching.*")
    with col_stat_btn:
        if st.button(t("news_btn_refresh"), key="btn_refresh_news_feed", width="stretch"):
            _get_feed_cache_store().clear()
            st.cache_data.clear()
            st.session_state["feed_articles"] = None
            st.session_state["feed_refresh_nonce"] += 1
            st.session_state["feed_last_updated"] = datetime.datetime.now(datetime.timezone.utc).strftime("%d %b %Y, %H:%M UTC")
            st.rerun()

    # -------------------------------------------------------------------------
    # TRENDING IN AVAILABLE NEWS FEEDS (Section 6)
    # -------------------------------------------------------------------------
    current_ui_lang = get_current_ui_language()
    current_ui_lang_label = t(f"lang_display_{current_ui_lang}")

    trending_topics = extract_trending_topics(all_articles, top_n=8)
    if trending_topics:
        translated_topics = translate_topics_batch(trending_topics, target_language=current_ui_lang)
        with st.container(border=True):
            col_tr_hdr, col_tr_clr = st.columns([4, 1])
            with col_tr_hdr:
                st.markdown(f"**{t('news_trending_title')}**")
                st.caption(t("news_trending_desc"))
            with col_tr_clr:
                if st.session_state["active_trending_topic"]:
                    if st.button(t("news_trending_clear"), key="btn_clear_trending_topic", width="stretch"):
                        st.session_state["active_trending_topic"] = ""
                        st.session_state["news_search_query_input"] = ""
                        st.rerun()

            # Render topic pills in a clean 4-column grid so labels never truncate
            cols_per_row = 4
            for row_start in range(0, len(translated_topics), cols_per_row):
                row_items = translated_topics[row_start : row_start + cols_per_row]
                cols_topics = st.columns(cols_per_row)
                for col_idx, topic_item in enumerate(row_items):
                    i = row_start + col_idx
                    orig_topic = topic_item["topic"]
                    disp_topic = topic_item["display_topic"]
                    count = topic_item["count"]
                    with cols_topics[col_idx]:
                        is_active = (st.session_state["active_trending_topic"].lower() == orig_topic.lower())
                        btn_type = "primary" if is_active else "secondary"
                        if st.button(f"#{disp_topic} ({count})", key=f"topic_btn_{orig_topic}_{i}", type=btn_type, width="stretch"):
                            if is_active:
                                st.session_state["active_trending_topic"] = ""
                                st.session_state["news_search_query_input"] = ""
                            else:
                                st.session_state["active_trending_topic"] = orig_topic
                                st.session_state["news_search_query_input"] = orig_topic
                            st.rerun()

    # -------------------------------------------------------------------------
    # 6. ADVANCED FILTER CONTROLS BAR (Sections 3 & 4)
    # -------------------------------------------------------------------------
    with st.container(border=True):
        st.markdown("#### 🔍 Filter & Discover News")

        # Row 1: Region, Category, Publisher, Feed Language
        col_reg, col_cat, col_pub, col_lang = st.columns(4)

        # Region filter
        region_options = {
            "All": t("news_all"),
            "India": t("news_reg_india"),
            "International": t("news_reg_international"),
        }
        with col_reg:
            sel_reg_key = st.selectbox(
                t("news_filter_region"),
                options=list(region_options.keys()),
                format_func=lambda k: region_options.get(k, k),
                index=0,
                key="filter_region_select",
            )

        # Category filter (12 standard canonical categories)
        category_options = {
            "All News": t("news_cat_all_news"),
            "National": t("news_cat_national"),
            "International": t("news_cat_international"),
            "Politics": t("news_cat_politics"),
            "Sports": t("news_cat_sports"),
            "Technology": t("news_cat_technology"),
            "Business": t("news_cat_business"),
            "Education": t("news_cat_education"),
            "Health": t("news_cat_health"),
            "Science": t("news_cat_science"),
            "Entertainment": t("news_cat_entertainment"),
            "Environment": t("news_cat_environment"),
        }
        with col_cat:
            cat_keys = list(category_options.keys())
            curr_cat = st.session_state.get("filter_category_select", "All News")
            cat_idx = cat_keys.index(curr_cat) if curr_cat in cat_keys else 0
            sel_cat_key = st.selectbox(
                t("news_filter_category"),
                options=cat_keys,
                format_func=lambda k: category_options.get(k, k),
                index=cat_idx,
                key="filter_category_select",
            )

        # Publisher Filter (Section 4)
        available_publishers = get_unique_publishers(all_articles)
        pub_choices = ["All"] + available_publishers
        with col_pub:
            sel_pub = st.selectbox(
                t("news_filter_publisher"),
                options=pub_choices,
                format_func=lambda p: t("news_all_publishers") if p == "All" else p,
                index=0,
                key="filter_publisher_select",
            )

        # Feed Language Filter
        lang_filter_options = {
            "all": t("news_all_languages"),
            "en": "English",
            "hi": "हिन्दी (Hindi)",
            "kn": "ಕನ್ನಡ (Kannada)",
            "mr": "मराठी (Marathi)",
        }
        with col_lang:
            sel_lang_code = st.selectbox(
                t("news_filter_language"),
                options=list(lang_filter_options.keys()),
                format_func=lambda k: lang_filter_options.get(k, k),
                index=0,
                key="filter_language_select",
            )

        # Row 2: Advanced Date & Day Filtering (Section 3)
        col_date_mode, col_date_param1, col_date_param2 = st.columns([1.5, 1.5, 1.5])

        date_mode_map = {
            "all": t("news_date_all"),
            "today": t("news_date_today"),
            "yesterday": t("news_date_yesterday"),
            "this_week": t("news_date_this_week"),
            "this_month": t("news_date_this_month"),
            "specific_date": t("news_date_specific"),
            "day_of_week": t("news_date_day_of_week"),
            "custom_range": t("news_date_custom_range"),
        }

        with col_date_mode:
            sel_date_mode = st.selectbox(
                t("news_filter_date_mode"),
                options=list(date_mode_map.keys()),
                format_func=lambda m: date_mode_map.get(m, m),
                index=0,
                key="filter_date_mode_select",
            )

        specific_date_val = None
        day_of_week_val = None
        start_date_val = None
        end_date_val = None

        today_ist = datetime.datetime.now(INDIA_TZ).date()

        if sel_date_mode == "specific_date":
            with col_date_param1:
                specific_date_val = st.date_input(
                    t("news_date_specific"),
                    value=today_ist,
                    key="filter_specific_date_input",
                )
        elif sel_date_mode == "day_of_week":
            with col_date_param1:
                weekday_labels = {
                    "Monday": t("news_day_monday"),
                    "Tuesday": t("news_day_tuesday"),
                    "Wednesday": t("news_day_wednesday"),
                    "Thursday": t("news_day_thursday"),
                    "Friday": t("news_day_friday"),
                    "Saturday": t("news_day_saturday"),
                    "Sunday": t("news_day_sunday"),
                }
                day_of_week_val = st.selectbox(
                    t("news_date_day_of_week"),
                    options=DAYS_OF_WEEK,
                    format_func=lambda d: weekday_labels.get(d, d),
                    index=0,
                    key="filter_day_of_week_select",
                )
        elif sel_date_mode == "custom_range":
            with col_date_param1:
                start_date_val = st.date_input(
                    t("news_date_start"),
                    value=today_ist - datetime.timedelta(days=7),
                    key="filter_start_date_input",
                )
            with col_date_param2:
                end_date_val = st.date_input(
                    t("news_date_end"),
                    value=today_ist,
                    key="filter_end_date_input",
                )
            if start_date_val and end_date_val and end_date_val < start_date_val:
                st.error(t("news_date_invalid_range"))

        # Row 3: Keyword search & Clear Filters button
        col_search, col_clear = st.columns([4, 1])
        with col_search:
            search_query = st.text_input(
                label="Search Headlines",
                placeholder=t("news_search_placeholder"),
                key="news_search_query_input",
                label_visibility="collapsed",
            )
        with col_clear:
            st.button(
                t("news_btn_clear_filters"),
                width="stretch",
                key="btn_clear_filters",
                on_click=_clear_all_filters,
            )

        # Date limitation notice (Section 3.3)
        st.caption(t("news_date_limitation_note"))

    # -------------------------------------------------------------------------
    # 7. APPLY FILTERS & DISPLAY RESULTS
    # -------------------------------------------------------------------------
    filtered_articles = filter_articles(
        all_articles,
        region=sel_reg_key,
        category=sel_cat_key,
        language=sel_lang_code,
        publishers=[sel_pub] if sel_pub != "All" else None,
        date_mode=sel_date_mode,
        specific_date=specific_date_val,
        day_of_week=day_of_week_val,
        start_date=start_date_val,
        end_date=end_date_val,
        query=search_query,
    )

    # Build human-readable active date filter description
    date_filter_desc = ""
    if sel_date_mode == "today":
        date_filter_desc = f"Published Today ({today_ist.strftime('%d %b %Y')} IST)"
    elif sel_date_mode == "yesterday":
        yest_date = today_ist - datetime.timedelta(days=1)
        date_filter_desc = f"Published Yesterday ({yest_date.strftime('%d %b %Y')} IST)"
    elif sel_date_mode == "this_week":
        date_filter_desc = f"Published This Week (ISO Week {today_ist.isocalendar()[1]}, {today_ist.year} IST)"
    elif sel_date_mode == "this_month":
        date_filter_desc = f"Published This Month ({today_ist.strftime('%B %Y')} IST)"
    elif sel_date_mode == "specific_date" and specific_date_val:
        date_filter_desc = f"Published on {specific_date_val.strftime('%d %b %Y')} (IST)"
    elif sel_date_mode == "day_of_week" and day_of_week_val:
        date_filter_desc = f"Published on {day_of_week_val} (IST)"
    elif sel_date_mode == "custom_range" and start_date_val and end_date_val:
        date_filter_desc = f"Published between {start_date_val.strftime('%d %b %Y')} and {end_date_val.strftime('%d %b %Y')} (IST)"

    date_badge_html = f"<span style='color:#50C69A; font-size:0.85rem; font-weight:600;'>📅 {date_filter_desc}</span>" if date_filter_desc else ""

    st.markdown(
        f"<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:1rem; margin-top:0.5rem; flex-wrap:wrap; gap:0.5rem;'>"
        f"<div>"
        f"<span style='color:#A9BDB3; font-size:0.9rem; font-weight:600; font-variant-numeric:tabular-nums;'>{t('news_total_articles', count=len(filtered_articles))}</span>"
        f"{(' &nbsp;·&nbsp; ' + date_badge_html) if date_badge_html else ''}"
        f"</div>"
        f"<span class='tl-live-pill'><span class='tl-live-dot'></span>{t('news_badge_live')}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if not filtered_articles:
        if sel_cat_key not in ("All News", "All"):
            st.warning(f"⚠️ {t('news_no_articles_category')}")
        else:
            st.warning(f"⚠️ {t('news_no_articles_found')}")
        st.info(f"💡 {t('news_try_adjusting')}")
    else:
        # Pagination keeps DOM light (<150 widgets vs 4,300+) for instant filters & navigation
        ITEMS_PER_PAGE = 12
        filter_sig = (
            sel_reg_key,
            sel_cat_key,
            sel_pub,
            sel_lang_code,
            sel_date_mode,
            str(specific_date_val),
            str(day_of_week_val),
            str(start_date_val),
            str(end_date_val),
            search_query.strip(),
            len(filtered_articles),
        )
        if st.session_state.get("news_filter_sig") != filter_sig:
            st.session_state["news_filter_sig"] = filter_sig
            st.session_state["news_page_num"] = 1

        total_items = len(filtered_articles)
        total_pages = max(1, math.ceil(total_items / ITEMS_PER_PAGE))
        cur_page = max(1, min(int(st.session_state.get("news_page_num", 1)), total_pages))
        st.session_state["news_page_num"] = cur_page

        start_i = (cur_page - 1) * ITEMS_PER_PAGE
        end_i = min(start_i + ITEMS_PER_PAGE, total_items)
        page_articles = filtered_articles[start_i:end_i]

        # Dynamically translate ONLY the visible paginated cards (cached in memory + SQLite)
        if current_ui_lang != "en":
            with st.spinner(t("news_translating_feed", lang=current_ui_lang_label)):
                page_articles = translate_news_articles_batch(
                    page_articles,
                    target_language=current_ui_lang,
                )
        else:
            page_articles = translate_news_articles_batch(
                page_articles,
                target_language="en",
            )

        if total_pages > 1:
            p_prev, p_info, p_next = st.columns([1, 2.5, 1])
            with p_prev:
                if st.button(t("news_page_prev"), key="btn_news_prev_top", disabled=(cur_page <= 1), width="stretch"):
                    st.session_state["news_page_num"] = cur_page - 1
                    st.rerun()
            with p_info:
                st.markdown(
                    f"<div style='text-align:center; color:#A9BDB3; font-size:0.88rem; padding-top:0.45rem; font-weight:600; font-variant-numeric:tabular-nums;'>"
                    f"{t('news_page_indicator', page=cur_page, total_pages=total_pages, total=total_items)}</div>",
                    unsafe_allow_html=True,
                )
            with p_next:
                if st.button(t("news_page_next"), key="btn_news_next_top", disabled=(cur_page >= total_pages), width="stretch"):
                    st.session_state["news_page_num"] = cur_page + 1
                    st.rerun()

        # Render current page articles in 2-column responsive layout
        col_left, col_right = st.columns(2)

        for idx, art in enumerate(page_articles):
            target_col = col_left if idx % 2 == 0 else col_right

            with target_col:
                with st.container(border=True):
                    pub_name = art.get("source", "Publisher")
                    pub_country = art.get("publisher_country", "Unknown")
                    reg_name = art.get("region", "National")
                    reg_display = _translate_region_label(reg_name)
                    cat_name = art.get("category", "General")
                    cat_display = _translate_category_label(cat_name)
                    art_country = art.get("article_country", t("val_unknown_country"))
                    art_location = art.get("article_location", t("val_unknown_location"))
                    pub_date = art.get("published") or t("news_date_unavailable")
                    art_lang_code = art.get("language", "en").lower()
                    art_lang_name = FEED_LANGUAGES.get(art_lang_code, art_lang_code.upper())
                    lang_source = art.get("language_source", "Publisher RSS feed metadata")
                    art_id = art["id"]
                    is_saved = (art_id in bookmarked_ids or art.get("url") in bookmarked_ids)

                    # Top Card Row with Publisher and INTERACTIVE METADATA BADGES (Part B & C)
                    col_card_brand, col_card_badges = st.columns([1.0, 3.0])
                    with col_card_brand:
                        st.markdown(
                            f"<div style='font-weight:700; color:#50C69A; font-size:0.9rem; padding-top:4px;'>{html.escape(pub_name)}</div>",
                            unsafe_allow_html=True,
                        )

                    with col_card_badges:
                        c_b1, c_b2, c_b3 = st.columns([1.15, 1.25, 0.85])

                        # Badge 1: Country / Region Badge (Interactive Popover)
                        with c_b1:
                            reg_icon = "🇮🇳" if reg_name == "India" else "🌐"
                            with st.popover(f"{reg_icon} {reg_display}", help="View publisher country and region details"):
                                st.markdown(f"##### {t('badge_info_region_title')}")
                                st.markdown(f"- **{t('badge_info_publisher')}:** `{pub_name}`")
                                st.markdown(f"- **{t('badge_info_pub_country')}:** `{pub_country}`")
                                st.markdown(f"- **{t('badge_info_region')}:** `{reg_display}`")
                                st.markdown(f"- **{t('badge_info_art_country')}:** *{art_country}*")
                                st.markdown(f"- **{t('badge_info_art_location')}:** *{art_location}*")
                                st.caption(t("badge_info_region_desc"))
                                if st.button(t("btn_filter_this_region"), key=f"btn_pop_f_reg_{art_id}_{idx}", width="stretch"):
                                    st.session_state["filter_region_select"] = reg_name
                                    st.rerun()

                        # Badge 2: Category Badge (Interactive Popover)
                        with c_b2:
                            cat_label = cat_display if len(cat_display) <= 10 else f"{cat_display[:8]}…"
                            with st.popover(f"🏷️ {cat_label}", help=f"View category details: {cat_display}"):
                                st.markdown(f"##### {t('badge_info_cat_title')}")
                                st.markdown(f"- **{t('badge_info_cat')}:** `{cat_display}`")
                                st.caption(t("badge_info_cat_desc", cat=cat_display))
                                if st.button(t("btn_filter_this_category"), key=f"btn_pop_f_cat_{art_id}_{idx}", width="stretch"):
                                    st.session_state["filter_category_select"] = cat_name
                                    st.rerun()

                        # Badge 3: Language Badge (Interactive Popover)
                        with c_b3:
                            with st.popover(f"🗣️ {art_lang_code.upper()}", help=f"View language details: {art_lang_name}"):
                                st.markdown(f"##### {t('badge_info_lang_title')}")
                                st.markdown(f"- **{t('badge_info_lang')}:** `{art_lang_name}` ({art_lang_code})")
                                st.markdown(f"- **{t('badge_info_lang_source')}:** *{lang_source}*")
                                st.caption(t("badge_info_lang_desc"))
                                if st.button(t("btn_filter_this_language"), key=f"btn_pop_f_lang_{art_id}_{idx}", width="stretch"):
                                    st.session_state["filter_language_select"] = art_lang_code
                                    st.rerun()

                    # Safe thumbnail rendering via st.image (only up to 12 per page; hides broken hotlink URLs)
                    img_url = art.get("image_url")
                    if isinstance(img_url, str) and img_url.startswith(("https://", "http://")):
                        try:
                            st.image(img_url, width="stretch")
                        except Exception:
                            pass

                    # Translation indicator & Original <-> Translated per-card switch
                    trans_status = art.get("translation_status", "bypass")
                    show_orig_cards = st.session_state.get("card_show_original", set())
                    showing_original = art_id in show_orig_cards
                    if trans_status == "translated":
                        c_tr_lbl, c_tr_btn = st.columns([2.2, 1.3])
                        with c_tr_lbl:
                            badge_txt = (
                                t("news_showing_original_badge", lang=t(f"lang_display_{art_lang_code}"))
                                if showing_original
                                else t("news_translated_badge", lang=current_ui_lang_label)
                            )
                            st.markdown(
                                f"<div style='font-size:0.74rem; color:#50C69A; font-weight:600; padding-top:4px;'>🌐 {html.escape(badge_txt)}</div>",
                                unsafe_allow_html=True,
                            )
                        with c_tr_btn:
                            toggle_lbl = t("news_btn_show_translated") if showing_original else t("news_btn_show_original")
                            if st.button(toggle_lbl, key=f"btn_tr_toggle_{art_id}_{start_i + idx}", type="secondary", width="stretch"):
                                if showing_original:
                                    show_orig_cards.discard(art_id)
                                else:
                                    show_orig_cards.add(art_id)
                                st.session_state["card_show_original"] = show_orig_cards
                                st.rerun()
                    elif trans_status == "unavailable":
                        st.markdown(
                            f"<div style='font-size:0.74rem; color:#FBBF24; font-weight:600; margin-bottom:0.35rem;'>⚠️ {html.escape(t('news_translation_unavailable'))}</div>",
                            unsafe_allow_html=True,
                        )

                    # Headline (Original or Translated based on per-card toggle)
                    card_title = art.get("original_title", art["title"]) if showing_original else art.get("display_title", art["title"])
                    st.markdown(f"##### {card_title}")

                    # Summary / Description
                    card_desc = art.get("original_description", art.get("description", "")) if showing_original else art.get("display_description", art.get("description", ""))
                    if card_desc:
                        desc = card_desc
                        if len(desc) > 280:
                            desc = desc[:280] + "..."
                        st.caption(desc)

                    st.markdown(
                        f"<div style='font-size:0.75rem; color:#71877C; margin-top:0.25rem; margin-bottom:0.75rem;'>🕒 {html.escape(pub_date)}</div>",
                        unsafe_allow_html=True,
                    )

                    # Action buttons (Read, Bookmark, Analyze with TruthLens)
                    col_read, col_save, col_anal = st.columns([1.15, 0.85, 1.60])
                    with col_read:
                        st.link_button(
                            t("news_read_original"),
                            url=art["url"],
                            width="stretch",
                        )
                    with col_save:
                        if is_saved:
                            if st.button(t("news_btn_saved_article"), key=f"btn_unsave_{art_id}_{idx}", type="primary", width="stretch"):
                                remove_bookmark(art_id)
                                st.rerun()
                        else:
                            if st.button(t("news_btn_save_article"), key=f"btn_save_{art_id}_{idx}", type="secondary", width="stretch"):
                                add_bookmark(art)
                                st.rerun()
                    with col_anal:
                        # HANDOFF TO HOME PAGE FOR AUTOMATIC ANALYSIS (callback runs before rerun)
                        st.button(
                            t("news_btn_analyze"),
                            key=f"btn_card_analyze_{art_id}_{start_i + idx}",
                            type="primary",
                            width="stretch",
                            on_click=_queue_article_for_analysis,
                            args=(art,),
                        )

        if total_pages > 1:
            pb_prev, pb_info, pb_next = st.columns([1, 2.5, 1])
            with pb_prev:
                if st.button(t("news_page_prev"), key="btn_news_prev_bot", disabled=(cur_page <= 1), width="stretch"):
                    st.session_state["news_page_num"] = cur_page - 1
                    st.rerun()
            with pb_info:
                st.markdown(
                    f"<div style='text-align:center; color:#A9BDB3; font-size:0.88rem; padding-top:0.45rem; font-weight:600; font-variant-numeric:tabular-nums;'>"
                    f"{t('news_page_indicator', page=cur_page, total_pages=total_pages, total=total_items)}</div>",
                    unsafe_allow_html=True,
                )
            with pb_next:
                if st.button(t("news_page_next"), key="btn_news_next_bot", disabled=(cur_page >= total_pages), width="stretch"):
                    st.session_state["news_page_num"] = cur_page + 1
                    st.rerun()


# =============================================================================
# TAB 2: SAVED NEWS / BOOKMARKS (Section 5)
# =============================================================================
with tab_bookmarks:
    st.markdown("### 🔖 Saved News & Bookmarks")
    st.caption("Articles you have bookmarked for offline reference, reading, and analysis:")

    if not all_bookmarks:
        st.info(f"💡 {t('news_no_bookmarks')}")
    else:
        st.markdown(f"**Total Bookmarked Articles:** `{len(all_bookmarks)}`")
        display_bookmarks = translate_news_articles_batch(all_bookmarks, target_language=current_ui_lang)
        col_b_left, col_b_right = st.columns(2)

        for b_idx, b_art in enumerate(display_bookmarks):
            target_b_col = col_b_left if b_idx % 2 == 0 else col_b_right

            with target_b_col:
                with st.container(border=True):
                    b_pub = b_art.get("source") or b_art.get("publisher", "Publisher")
                    b_reg = _translate_region_label(b_art.get("region", "General"))
                    b_cat = _translate_category_label(b_art.get("category", "General"))
                    b_saved = b_art.get("saved_at", "")
                    b_id = b_art.get("id", f"bm_{b_idx}")
                    b_showing_orig = b_id in st.session_state.get("card_show_original", set())

                    st.markdown(
                        f"""
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.5rem;">
                            <span style="font-weight:700; color:#50C69A; font-size:0.85rem;">{html.escape(b_pub)}</span>
                            <div style="display:flex; gap:0.35rem;">
                                <span style="background:#0B1F19; color:#A9BDB3; font-size:0.72rem; padding:2px 7px; border-radius:4px; border:1px solid #244438;">{html.escape(b_reg)}</span>
                                <span style="background:#0B1F19; color:#A9BDB3; font-size:0.72rem; padding:2px 7px; border-radius:4px; border:1px solid #244438;">{html.escape(b_cat)}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    b_img = b_art.get("image_url")
                    if isinstance(b_img, str) and b_img.startswith(("https://", "http://")):
                        try:
                            st.image(b_img, width="stretch")
                        except Exception:
                            pass

                    if b_art.get("translation_status") == "translated":
                        c_bt_l, c_bt_r = st.columns([2.2, 1.3])
                        with c_bt_l:
                            b_badge = (
                                t("news_showing_original_badge", lang=t("lang_display_en"))
                                if b_showing_orig
                                else t("news_translated_badge", lang=current_ui_lang_label)
                            )
                            st.markdown(
                                f"<div style='font-size:0.74rem; color:#50C69A; font-weight:600; padding-top:4px;'>🌐 {html.escape(b_badge)}</div>",
                                unsafe_allow_html=True,
                            )
                        with c_bt_r:
                            b_tgl = t("news_btn_show_translated") if b_showing_orig else t("news_btn_show_original")
                            if st.button(b_tgl, key=f"btn_tr_b_{b_id}_{b_idx}", type="secondary", width="stretch"):
                                s_orig = st.session_state.get("card_show_original", set())
                                if b_showing_orig:
                                    s_orig.discard(b_id)
                                else:
                                    s_orig.add(b_id)
                                st.session_state["card_show_original"] = s_orig
                                st.rerun()

                    b_title_disp = b_art.get("original_title", b_art["title"]) if b_showing_orig else b_art.get("display_title", b_art["title"])
                    st.markdown(f"##### {b_title_disp}")

                    b_desc_disp = b_art.get("original_description", b_art.get("description", "")) if b_showing_orig else b_art.get("display_description", b_art.get("description", ""))
                    if b_desc_disp:
                        st.caption(b_desc_disp[:240] + "...")

                    st.markdown(
                        f"<div style='font-size:0.75rem; color:#71877C; margin-top:0.25rem; margin-bottom:0.75rem;'>"
                        f"🕒 {t('news_card_saved_at', time=b_saved)} | Published: {b_art.get('published') or t('news_date_unavailable')}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                    col_b_read, col_b_del, col_b_anal = st.columns([1, 1, 1.4])
                    with col_b_read:
                        st.link_button(
                            t("news_read_original"),
                            url=b_art["url"],
                            width="stretch",
                        )
                    with col_b_del:
                        if st.button(t("news_btn_remove_bookmark"), key=f"btn_remove_b_{b_art['id']}_{b_idx}", type="secondary", width="stretch"):
                            remove_bookmark(b_art["id"])
                            st.rerun()
                    with col_b_anal:
                        # HANDOFF TO HOME PAGE FOR AUTOMATIC ANALYSIS (FROM BOOKMARKS)
                        st.button(
                            t("news_btn_analyze"),
                            key=f"btn_analyze_b_{b_art['id']}_{b_idx}",
                            type="primary",
                            width="stretch",
                            on_click=_queue_article_for_analysis,
                            args=(b_art,),
                        )


# =============================================================================
# TAB 3: NEWS ANALYSIS HISTORY (Section 7)
# =============================================================================
with tab_history:
    st.markdown(f"### 📜 {t('news_history_title')}")
    st.caption(t("news_history_desc"))

    if not all_history:
        st.info(f"💡 {t('news_no_history')}")
    else:
        # History control bar
        col_h_count, col_h_clear = st.columns([4, 1.2])
        with col_h_count:
            st.markdown(f"**Total Analyses Recorded:** `{len(all_history)}` (Persisted locally)")
        with col_h_clear:
            if not st.session_state["confirm_clear_history"]:
                if st.button(t("news_btn_clear_history"), key="btn_init_clear_history", width="stretch"):
                    st.session_state["confirm_clear_history"] = True
                    st.rerun()
            else:
                st.warning(t("news_confirm_clear_history"))
                col_c1, col_c2 = st.columns(2)
                with col_c1:
                    if st.button(t("news_btn_confirm_clear"), key="btn_confirm_clear_hist", type="primary", width="stretch"):
                        clear_analysis_history()
                        st.session_state["confirm_clear_history"] = False
                        st.rerun()
                with col_c2:
                    if st.button(t("news_btn_cancel_clear"), key="btn_cancel_clear_hist", type="secondary", width="stretch"):
                        st.session_state["confirm_clear_history"] = False
                        st.rerun()

        st.markdown("---")

        # History cards (translate recent history titles when non-English UI is active)
        hist_display_list = translate_news_articles_batch(all_history[:25], target_language=current_ui_lang) if current_ui_lang != "en" else all_history
        for h_entry in hist_display_list:
            with st.container(border=True):
                h_title = h_entry.get("display_title") or h_entry.get("title", "Article")
                h_pub = h_entry.get("publisher", "Unknown Publisher")
                h_url = h_entry.get("url", "")
                h_label = h_entry.get("predicted_label", "Unknown")
                h_conf = h_entry.get("confidence", 0.0)
                h_fake_p = h_entry.get("prob_fake", 0.0)
                h_time = h_entry.get("analyzed_at", "")
                h_method = h_entry.get("input_method", "Live News Feed")
                is_fake_h = (h_label == "Fake")

                col_ht_info, col_ht_badge = st.columns([4, 1.5])
                with col_ht_info:
                    st.markdown(f"**{h_title}**")
                    meta_str = f"Publisher: `{h_pub}` | Method: `{h_method}` | Analyzed: `{h_time}`"
                    if h_url:
                        meta_str += f" | [{t('news_read_original')}]({h_url})"
                    st.caption(meta_str)

                with col_ht_badge:
                    if is_fake_h:
                        st.markdown(
                            f'<div style="background:rgba(251, 113, 133, 0.14); border:1px solid rgba(251, 113, 133, 0.45); '
                            f'color:#FB7185; padding:7px 12px; border-radius:8px; text-align:center; font-weight:700; font-variant-numeric:tabular-nums;">'
                            f'🚨 {t("badge_fake")}<br><span style="font-size:0.8rem; font-weight:500;">{h_conf:.1f}% Confidence</span></div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div style="background:rgba(16, 168, 121, 0.16); border:1px solid rgba(80, 198, 154, 0.45); '
                            f'color:#50C69A; padding:7px 12px; border-radius:8px; text-align:center; font-weight:700; font-variant-numeric:tabular-nums;">'
                            f'✅ {t("badge_real")}<br><span style="font-size:0.8rem; font-weight:500;">{h_conf:.1f}% Confidence</span></div>',
                            unsafe_allow_html=True,
                        )


# -----------------------------------------------------------------------------
# 8. COMPACT FOOTER
# -----------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    f"""
    <div style="display:flex; justify-content:space-between; align-items:center; color:#71877C; font-size:0.8rem; flex-wrap:wrap; gap:0.5rem;">
        <div>TruthLens Live News · Automated RSS Aggregation & Management</div>
        <div>{t('footer_note')}</div>
    </div>
    """,
    unsafe_allow_html=True,
)
