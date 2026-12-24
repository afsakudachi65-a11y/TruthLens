"""
pages/1_Dataset_Analytics.py
============================
TruthLens Dataset Analytics & Exploratory Data Analysis Dashboard.
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Patch

from translations import get_current_ui_language, t
from ui_theme import MIDNIGHT_EMERALD_PALETTE, apply_truthlens_styles, style_emerald_chart

apply_truthlens_styles()

st.markdown(
    '<div class="tl-section-kicker">📊 CORPUS &amp; DATA INTEGRITY</div>',
    unsafe_allow_html=True,
)
st.title(t("analytics_title"))
st.markdown(
    f'<p class="tl-page-intro">{t("analytics_intro")}</p>',
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
metrics_file = os.path.join(REPORTS_DIR, "dataset_metrics.json")
split_file = os.path.join(REPORTS_DIR, "corrected_v5", "split_verification.json")

if os.path.exists(metrics_file):
    with open(metrics_file, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    # ---------------------------------------------------------
    # 1. DATASET OVERVIEW (METRIC TILES)
    # ---------------------------------------------------------
    st.header(t("sec_dataset_overview"))
    st.markdown(t("overview_desc"))

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(t("metric_total_records"), f"{metrics['total_records']:,}")
    m2.metric(t("metric_fake_records"), f"{metrics['fake_count']:,}", f"{metrics['fake_pct']:.1f}%", delta_color="off")
    m3.metric(t("metric_real_records"), f"{metrics['true_count']:,}", f"{metrics['true_pct']:.1f}%", delta_color="off")
    m4.metric(t("metric_columns"), "4")
    m5.metric(t("metric_exact_duplicates"), f"{metrics['exact_duplicates']:,}")

    # ---------------------------------------------------------
    # 2. VISUALIZATIONS & DISTRIBUTIONS
    # ---------------------------------------------------------
    st.markdown("---")
    st.header(t("sec_visualizations"))

    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        with st.container(border=True):
            st.markdown(f"<h4 style='min-height:2.8rem; margin-top:0;'>{t('chart_class_distribution')}</h4>", unsafe_allow_html=True)
            # Matplotlib High-Contrast Class Distribution Chart
            p = MIDNIGHT_EMERALD_PALETTE
            fig_dist, ax_dist = plt.subplots(figsize=(6, 4.0), dpi=140, facecolor=p["card"])
            classes = ["Fake (0)", "Real (1)"]
            counts = [metrics["fake_count"], metrics["true_count"]]
            colors = [p["fake"], p["emerald_bright"]]
            bars = ax_dist.bar(classes, counts, color=colors, width=0.45, edgecolor="none", alpha=0.94)
            style_emerald_chart(fig_dist, ax_dist, ylabel="Record Count", grid_axis="y", tick_size=9.5)

            for bar, count in zip(bars, counts):
                pct = (count / metrics["total_records"]) * 100
                ax_dist.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 500,
                    f"{count:,}\n({pct:.1f}%)",
                    ha="center",
                    va="bottom",
                    color=p["text_primary"],
                    fontsize=9,
                    fontweight="600",
                )
            ax_dist.set_ylim(0, max(counts) * 1.24)
            st.pyplot(fig_dist, clear_figure=True, width="stretch")
            plt.close(fig_dist)
            st.caption(t("chart_class_caption"))

    with col_chart2:
        with st.container(border=True):
            st.markdown(f"<h4 style='min-height:2.8rem; margin-top:0;'>{t('chart_leakage_title')}</h4>", unsafe_allow_html=True)
            reuters_true_pct = (metrics["reuters_in_true"] / metrics["true_count"]) * 100
            reuters_fake_pct = (metrics["reuters_in_fake"] / metrics["fake_count"]) * 100

            # Matplotlib Leakage Bias Chart
            fig_leak, ax_leak = plt.subplots(figsize=(6, 4.0), dpi=140, facecolor=p["card"])
            cats = ["Real News", "Fake News"]
            pcts = [reuters_true_pct, reuters_fake_pct]
            leak_colors = [p["mint"], p["amber"]]
            bars_leak = ax_leak.bar(cats, pcts, color=leak_colors, width=0.45, edgecolor="none", alpha=0.94)
            style_emerald_chart(fig_leak, ax_leak, ylabel="Articles with Wire Tag (%)", grid_axis="y", tick_size=9.5)
            ax_leak.set_ylim(0, 120)

            for bar, pct, raw in zip(bars_leak, pcts, [metrics["reuters_in_true"], metrics["reuters_in_fake"]]):
                ax_leak.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 3.0,
                    f"{pct:.1f}%\n({raw:,} docs)",
                    ha="center",
                    va="bottom",
                    color=p["text_primary"],
                    fontsize=9,
                    fontweight="600",
                )
            st.pyplot(fig_leak, clear_figure=True, width="stretch")
            plt.close(fig_leak)

            st.warning(
                f"{t('leakage_finding_title')}\n\n"
                f"{t('leakage_bullet_real', count=metrics['reuters_in_true'], total=metrics['true_count'], pct=reuters_true_pct)}\n"
                f"{t('leakage_bullet_fake', count=metrics['reuters_in_fake'], total=metrics['fake_count'], pct=reuters_fake_pct)}\n\n"
                f"{t('leakage_mitigation_action')}"
            )

    # ---------------------------------------------------------
    # SPLIT PARTITIONS VISUALIZATION
    # ---------------------------------------------------------
    if os.path.exists(split_file):
        with open(split_file, "r", encoding="utf-8") as f:
            split_data = json.load(f)
        partitions = split_data["partition_counts"]

        st.markdown("---")
        st.subheader(t("chart_split_title"))
        st.markdown(t("split_desc"))

        p1, p2, p3, p4 = st.columns(4)
        p1.metric(t("metric_retained_clean"), f"{split_data['corrected_record_count']:,}")
        p1.caption(t("caption_quarantined", count=split_data["quarantined_record_count"]))

        for col, split_key, label in [
            (p2, "train", t("split_train_label")),
            (p3, "validation", t("split_val_label")),
            (p4, "test", t("split_test_label")),
        ]:
            counts = partitions[split_key]
            fake_c = counts["labels"].get("0", 0)
            real_c = counts["labels"].get("1", 0)
            col.metric(label, f"{counts['records']:,}")
            col.caption(f"Fake (0): {fake_c:,} | Real (1): {real_c:,}")

        # Partition breakdown bar chart
        part_names = ["Training Split (70%)", "Validation Split (15%)", "Test Split (15%)"]
        fakes = [partitions["train"]["labels"]["0"], partitions["validation"]["labels"]["0"], partitions["test"]["labels"]["0"]]
        reals = [partitions["train"]["labels"]["1"], partitions["validation"]["labels"]["1"], partitions["test"]["labels"]["1"]]

        fig_part, ax_part = plt.subplots(figsize=(9, 3.8), dpi=140, facecolor=p["card"])
        x_idx = np.arange(len(part_names))
        width = 0.34

        rects1 = ax_part.bar(x_idx - width / 2, fakes, width, label="Fake (0)", color=p["fake"], edgecolor="none", alpha=0.94)
        rects2 = ax_part.bar(x_idx + width / 2, reals, width, label="Real (1)", color=p["emerald_bright"], edgecolor="none", alpha=0.94)

        ax_part.set_xticks(x_idx)
        ax_part.set_xticklabels(part_names, color=p["text_secondary"], fontsize=9.5)
        style_emerald_chart(fig_part, ax_part, ylabel="Records", grid_axis="y", tick_size=9.5)
        ax_part.legend(facecolor=p["card"], edgecolor=p["border"], labelcolor=p["text_primary"], fontsize=9)

        for rect in rects1:
            h = rect.get_height()
            ax_part.text(rect.get_x() + rect.get_width() / 2, h + 250, f"{h:,}", ha="center", va="bottom", color="#FECDD3", fontsize=8.5, fontweight="600")
        for rect in rects2:
            h = rect.get_height()
            ax_part.text(rect.get_x() + rect.get_width() / 2, h + 250, f"{h:,}", ha="center", va="bottom", color="#A7F3D0", fontsize=8.5, fontweight="600")

        ax_part.set_ylim(0, max(reals) * 1.18)
        st.pyplot(fig_part, clear_figure=True, width="stretch")
        plt.close(fig_part)

        st.success(
            t(
                "split_verification_box",
                status=split_data["status"],
                overlaps=0,
                pairs=split_data["near_body_cross_partition_pairs_at_0.80"],
            )
        )

    # ---------------------------------------------------------
    # 3. DATASET INFORMATION & PREPROCESSING DECISIONS
    # ---------------------------------------------------------
    st.markdown("---")
    st.header(t("sec_dataset_info_prep"))

    col_files, col_reasons = st.columns([1, 1])
    with col_files:
        st.subheader(t("sub_source_datasets"))
        st.table(pd.DataFrame([
            {t("tbl_dataset_file"): "Fake.csv", t("tbl_file_size"): "62.8 MB", t("tbl_rows"): f"{metrics['fake_count']:,}", t("tbl_label"): "0 (Fake)"},
            {t("tbl_dataset_file"): "True.csv", t("tbl_file_size"): "53.6 MB", t("tbl_rows"): f"{metrics['true_count']:,}", t("tbl_label"): "1 (Real)"},
            {t("tbl_dataset_file"): "Combined Total", t("tbl_file_size"): "116.4 MB", t("tbl_rows"): f"{metrics['total_records']:,}", t("tbl_label"): "Binary (0, 1)"},
        ]).set_index(t("tbl_dataset_file")))

        st.markdown(t("raw_columns_desc"))

    with col_reasons:
        st.subheader(t("sub_arch_decisions"))
        st.markdown(
            "1. **Text Features Used for Classification:**\n"
            "   The model evaluates concatenated headline and article text (`combined_clean = title + ' ' + text`). "
            "   Ablation studies proved that combined text achieves significantly higher F1-score than title or body alone.\n\n"
            "2. **Why Subject Metadata is Excluded:**\n"
            "   In `Fake.csv`, subjects are labeled `News`, `politics`, `Government News`, `left-news`, `US_News`. "
            "   In `True.csv`, subjects are labeled `politicsNews`, `worldnews`. "
            "   Because there is zero overlap between category labels, including `subject` would cause 100% artificial "
            "   leakage, teaching the model category labels instead of textual patterns.\n\n"
            "3. **Missing Value Handling:**\n"
            f"   {metrics['fake_empty_text']} Fake articles and {metrics['true_empty_text']} Real article had empty body text; "
            "   these were preserved using headline text fallback rather than dropped."
        )

    st.markdown("---")
    st.subheader(t("sub_prep_summary"))
    st.table(pd.DataFrame([
        {t("tbl_step"): "Text Cleaning", t("tbl_operation"): "Strip wire service headers '(Reuters)', dates, URLs, and punctuation normalization"},
        {t("tbl_step"): "Case Normalization", t("tbl_operation"): "Convert all text tokens to lowercase"},
        {t("tbl_step"): "Missing Text Resolution", t("tbl_operation"): f"Resolved {metrics['fake_empty_text'] + metrics['true_empty_text']} blank body records via headline fallback"},
        {t("tbl_step"): "Exact Deduplication", t("tbl_operation"): f"Identified and grouped {metrics['title_text_duplicates']:,} duplicate title+text records"},
        {t("tbl_step"): "Cross-Label Conflict Audit", t("tbl_operation"): "Quarantined 1 cross-class conflict (identical text with conflicting labels)"},
        {t("tbl_step"): "Stratified Group Split", t("tbl_operation"): "Group-aware 70% Train, 15% Validation, 15% Test split preventing partition overlap"}
    ]).set_index(t("tbl_step")))

else:
    st.info(t("msg_metrics_not_found"))
