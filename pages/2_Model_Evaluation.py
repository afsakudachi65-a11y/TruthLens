"""
pages/2_Model_Evaluation.py
===========================
TruthLens Model Performance & Comparative Evaluation Dashboard.
"""

import json
import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from matplotlib.colors import LinearSegmentedColormap
from translations import get_current_ui_language, t
from ui_theme import MIDNIGHT_EMERALD_PALETTE, apply_truthlens_styles, style_emerald_chart


def _render_emerald_confusion_matrix(cm, title: str) -> None:
    """Render a Midnight Emerald styled confusion matrix heatmap from real counts."""
    p = MIDNIGHT_EMERALD_PALETTE
    arr = np.array(cm, dtype=float)
    cmap = LinearSegmentedColormap.from_list(
        "midnight_emerald", [p["bg_secondary"], p["emerald_primary"], p["mint"]]
    )
    fig, ax = plt.subplots(figsize=(4.4, 3.3), dpi=140, facecolor=p["card"])
    ax.imshow(arr, cmap=cmap, aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Fake (0)", "Pred Real (1)"], color=p["text_secondary"], fontsize=8.5)
    ax.set_yticklabels(["Actual Fake (0)", "Actual Real (1)"], color=p["text_secondary"], fontsize=8.5)
    ax.set_title(title, color=p["text_primary"], fontsize=10, fontweight="600", pad=10)
    for spine in ax.spines.values():
        spine.set_color(p["border"])
    max_val = arr.max() if arr.size else 1
    for i in range(2):
        for j in range(2):
            val = int(arr[i, j])
            txt_color = p["bg_primary"] if arr[i, j] > max_val * 0.55 else p["text_primary"]
            ax.text(j, i, f"{val:,}", ha="center", va="center", color=txt_color, fontsize=11, fontweight="700")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True, width="stretch")
    plt.close(fig)

apply_truthlens_styles()

st.markdown(
    '<div class="tl-section-kicker">📈 EMPIRICAL BENCHMARKS</div>',
    unsafe_allow_html=True,
)
st.title(t("eval_title"))
st.markdown(
    f'<p class="tl-page-intro">{t("eval_intro")}</p>',
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORRECTED_REPORTS_DIR = os.path.join(BASE_DIR, "reports", "corrected_v5")
HISTORICAL_REPORTS_DIR = os.path.join(BASE_DIR, "reports")
comparison_file = os.path.join(CORRECTED_REPORTS_DIR, "model_comparison.json")

if os.path.exists(comparison_file):
    with open(comparison_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    best_key = data.get("best_model", "linear_svm")
    models_dict = data.get("validation_results", {})
    best_stats = models_dict.get(best_key, {})
    final_test = data.get("final_test_results", {})

    # ---------------------------------------------------------
    # 1. ACTIVE MODEL IDENTIFICATION BANNER
    # ---------------------------------------------------------
    st.header(t("sec_active_model"))
    raw_active_desc = t("active_model_desc")
    html_active_desc = re.sub(r"\*\*(.+?)\*\*", r"<strong style='color:#F0F7F2;'>\1</strong>", raw_active_desc)
    html_active_desc = re.sub(r"`(.+?)`", r"<code style='color:#50C69A;background:#0B1F19;padding:1px 6px;border-radius:4px;border:1px solid #244438;'>\1</code>", html_active_desc)
    st.markdown(
        f"""
        <div class="tl-card" style="border-left: 4px solid #10A879;">
            <div class="tl-card-header">🛡️ {t("card_status_active")}</div>
            <h2 style="margin: 0 0 0.5rem 0; color: #F0F7F2; font-size: 1.55rem;">
                {t("active_model_name")}
            </h2>
            <p style="color: #A9BDB3; margin-bottom: 1rem; line-height: 1.6;">
                {html_active_desc}
            </p>
            <div style="display: flex; gap: 1.5rem; flex-wrap: wrap; font-variant-numeric: tabular-nums;">
                <div><span style="color: #71877C;">{t("label_artifact")}</span> <code style="color: #50C69A; font-weight: 600;">models/corrected_v5/best_model.joblib</code></div>
                <div><span style="color: #71877C;">{t("label_features")}</span> <strong style="color: #F0F7F2;">{t("label_features_val")}</strong></div>
                <div><span style="color: #71877C;">{t("label_val_f1")}</span> <strong style="color: #50C69A; font-size: 1.05rem;">{best_stats.get('f1_macro', 0)*100:.2f}%</strong></div>
                <div><span style="color: #71877C;">{t("label_test_acc")}</span> <strong style="color: #10A879; font-size: 1.05rem;">{final_test.get('accuracy', 0)*100:.2f}%</strong></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------
    # 2. VALIDATION BENCHMARK COMPARISON TABLE & CHART
    # ---------------------------------------------------------
    st.markdown("---")
    st.header(t("sec_validation_benchmark"))
    st.markdown(t("benchmark_desc"))

    records = []
    display_names = {
        "linear_svm": "Linear Support Vector Machine (Active)",
        "logistic_regression": "Logistic Regression",
        "multinomial_nb": "Multinomial Naive Bayes",
    }
    short_names = {
        "linear_svm": "Linear SVM (Active)",
        "logistic_regression": "Logistic Reg",
        "multinomial_nb": "Naive Bayes",
    }
    f1_scores = []
    model_plot_names = []

    for model_key in ["linear_svm", "logistic_regression", "multinomial_nb"]:
        if model_key in models_dict:
            m = models_dict[model_key]
            f1_val = m.get("f1_macro", 0) * 100
            f1_scores.append(f1_val)
            model_plot_names.append(short_names.get(model_key, model_key))
            records.append({
                t("col_model"): display_names.get(model_key, model_key),
                t("col_accuracy"): f"{m.get('accuracy', 0)*100:.2f}%" if "accuracy" in m else "Not available",
                t("col_f1"): f"{f1_val:.2f}%",
                t("col_precision"): f"{m.get('precision_macro', 0)*100:.2f}%" if "precision_macro" in m else "Not available",
                t("col_recall"): f"{m.get('recall_macro', 0)*100:.2f}%" if "recall_macro" in m else "Not available",
            })

    col_tbl, col_bench_chart = st.columns([3, 2])
    with col_tbl:
        with st.container(border=True):
            st.table(pd.DataFrame(records).set_index(t("col_model")))
            st.caption(t("result_label_mapping"))

    with col_bench_chart:
        with st.container(border=True):
            # Benchmark Bar Chart
            p = MIDNIGHT_EMERALD_PALETTE
            fig_bench, ax_bench = plt.subplots(figsize=(5, 3.2), dpi=140, facecolor=p["card"])
            bar_colors = [p["mint"], p["emerald_bright"], p["emerald_primary"]]
            bars = ax_bench.bar(model_plot_names, f1_scores, color=bar_colors, width=0.45, edgecolor="none", alpha=0.95)
            style_emerald_chart(fig_bench, ax_bench, ylabel="Macro F1 (%)", grid_axis="y", tick_size=8.5)
            ax_bench.set_ylim(90, 102)

            for bar, score in zip(bars, f1_scores):
                ax_bench.text(
                    bar.get_x() + bar.get_width() / 2,
                    score + 0.6,
                    f"{score:.2f}%",
                    ha="center",
                    va="bottom",
                    color=p["text_primary"],
                    fontsize=9,
                    fontweight="600",
                )
            st.pyplot(fig_bench, clear_figure=True, width="stretch")
            plt.close(fig_bench)

    # ---------------------------------------------------------
    # 3. DETAILED CLASSIFICATION REPORTS
    # ---------------------------------------------------------
    st.markdown("---")
    st.header(t("sec_per_class_metrics"))
    st.markdown(t("per_class_desc"))

    class_cols = st.columns(3)
    for idx, model_key in enumerate(["linear_svm", "logistic_regression", "multinomial_nb"]):
        m_data = models_dict.get(model_key, {})
        rep = m_data.get("classification_report", {})
        with class_cols[idx]:
            st.markdown(f"**{display_names.get(model_key, model_key)}**")
            if rep:
                fake_rep = rep.get("Fake", {})
                real_rep = rep.get("Real", {})
                st.table(pd.DataFrame([
                    {
                        "Class": "Fake (0)",
                        t("col_precision"): f"{fake_rep.get('precision', 0)*100:.2f}%",
                        t("col_recall"): f"{fake_rep.get('recall', 0)*100:.2f}%",
                        t("col_f1"): f"{fake_rep.get('f1-score', 0)*100:.2f}%",
                    },
                    {
                        "Class": "Real (1)",
                        t("col_precision"): f"{real_rep.get('precision', 0)*100:.2f}%",
                        t("col_recall"): f"{real_rep.get('recall', 0)*100:.2f}%",
                        t("col_f1"): f"{real_rep.get('f1-score', 0)*100:.2f}%",
                    },
                ]).set_index("Class"))
            else:
                st.info("Classification report details not available.")

    # ---------------------------------------------------------
    # 4. CONFUSION MATRICES ON VALIDATION SPLIT
    # ---------------------------------------------------------
    st.markdown("---")
    st.header(t("sec_confusion_matrices"))
    st.markdown(t("confusion_matrices_desc"))

    cm_cols = st.columns(3)
    for idx, model_key in enumerate(["linear_svm", "logistic_regression", "multinomial_nb"]):
        m_data = models_dict.get(model_key, {})
        cm = m_data.get("confusion_matrix", [])
        with cm_cols[idx]:
            short_title = display_names.get(model_key, model_key).split(" (")[0]
            st.subheader(short_title)
            if len(cm) == 2:
                df_cm = pd.DataFrame(
                    cm,
                    index=["Actual Fake (0)", "Actual Real (1)"],
                    columns=["Pred Fake (0)", "Pred Real (1)"]
                )
                st.dataframe(df_cm, width="stretch")
                _render_emerald_confusion_matrix(cm, f"{short_title} Validation")

    # ---------------------------------------------------------
    # 5. FINAL HELD-OUT TEST EVALUATION
    # ---------------------------------------------------------
    st.markdown("---")
    st.header(t("sec_final_test"))
    st.markdown(t("final_test_desc"))

    t1, t2, t3, t4 = st.columns(4)
    t1.metric(t("metric_test_accuracy"), f"{final_test.get('accuracy', 0)*100:.2f}%")
    t2.metric(t("metric_test_f1"), f"{final_test.get('f1_macro', 0)*100:.2f}%")
    t3.metric(t("metric_test_precision"), f"{final_test.get('precision_macro', 0)*100:.2f}%")
    t4.metric(t("metric_test_recall"), f"{final_test.get('recall_macro', 0)*100:.2f}%")

    test_cm = final_test.get("confusion_matrix", [])
    if len(test_cm) == 2:
        col_tcm, col_timg = st.columns([1, 1])
        with col_tcm:
            st.markdown(t("held_out_cm_title"))
            df_tcm = pd.DataFrame(
                test_cm,
                index=["Actual Fake (0)", "Actual Real (1)"],
                columns=["Pred Fake (0)", "Pred Real (1)"]
            )
            st.table(df_tcm)
            st.caption(
                t(
                    "cm_caption",
                    tn=test_cm[0][0],
                    fp=test_cm[0][1],
                    fn=test_cm[1][0],
                    tp=test_cm[1][1],
                )
            )
        with col_timg:
            _render_emerald_confusion_matrix(test_cm, t("cm_test_title"))

    # ---------------------------------------------------------
    # 6. FEATURE ABLATION & BENCHMARKING VISUALIZATIONS
    # ---------------------------------------------------------
    st.markdown("---")
    st.header(t("sec_visual_benchmarks"))

    col_v1, col_v2 = st.columns(2)
    p_comp = os.path.join(HISTORICAL_REPORTS_DIR, "model_performance_comparison.png")
    p_roc = os.path.join(HISTORICAL_REPORTS_DIR, "roc_curves_comparison.png")
    p_abl = os.path.join(HISTORICAL_REPORTS_DIR, "feature_ablation_comparison.png")

    with col_v1:
        if os.path.exists(p_comp):
            st.image(p_comp, caption="Comparative Validation Metrics", width="stretch")
    with col_v2:
        if os.path.exists(p_roc):
            st.image(p_roc, caption="Multi-Model ROC Curves", width="stretch")

    if os.path.exists(p_abl):
        st.subheader(t("sub_feature_ablation"))
        st.image(p_abl, caption="Feature Ablation Study (Combined achieves highest F1)", width="stretch")
        st.markdown(t("ablation_desc"))

else:
    st.info(t("msg_eval_not_found"))
