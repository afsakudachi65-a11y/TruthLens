"""Shared Midnight Emerald design system for TruthLens Streamlit pages."""

from typing import Optional
import streamlit as st

MIDNIGHT_EMERALD_PALETTE = {
    "bg_primary": "#071713",
    "bg_secondary": "#0B1F19",
    "card": "#102820",
    "card_elevated": "#16352A",
    "emerald_primary": "#087F5B",
    "emerald_bright": "#10A879",
    "mint": "#50C69A",
    "text_primary": "#F0F7F2",
    "text_secondary": "#A9BDB3",
    "text_muted": "#71877C",
    "border": "#244438",
    "real": "#10A879",
    "real_bright": "#50C69A",
    "fake": "#FB7185",
    "fake_deep": "#F43F5E",
    "amber": "#FBBF24",
}


def style_emerald_chart(
    figure,
    axis,
    ylabel: str = "",
    xlabel: str = "",
    title: str = "",
    grid_axis: str = "y",
    tick_size: float = 9.2,
) -> None:
    """Apply consistent Midnight Emerald dark styling to matplotlib figures."""
    p = MIDNIGHT_EMERALD_PALETTE
    figure.patch.set_facecolor(p["card"])
    axis.set_facecolor(p["bg_secondary"])
    axis.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        axis.grid(axis=grid_axis, color=p["border"], linestyle="--", alpha=0.55, linewidth=0.8)
    if ylabel:
        axis.set_ylabel(ylabel, color=p["text_secondary"], fontsize=9.5, labelpad=8)
    if xlabel:
        axis.set_xlabel(xlabel, color=p["text_secondary"], fontsize=9.5, labelpad=8)
    if title:
        axis.set_title(title, color=p["text_primary"], fontsize=10.8, fontweight="600", pad=12)
    axis.tick_params(colors=p["text_secondary"], labelsize=tick_size)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(p["border"])
    axis.spines["bottom"].set_color(p["border"])


def apply_truthlens_styles() -> None:
    """Apply the unified Midnight Emerald design system across TruthLens."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

        /* ====================================================================
           1. MIDNIGHT EMERALD DESIGN TOKENS & GLOBAL PALETTE
           ==================================================================== */
        :root {
            --tl-bg: #071713;
            --tl-bg-secondary: #0B1F19;
            --tl-surface-subtle: #0B1F19;
            --tl-surface: #102820;
            --tl-surface-elevated: #16352A;
            --tl-emerald: #087F5B;
            --tl-emerald-bright: #10A879;
            --tl-mint: #50C69A;
            --tl-accent: #50C69A;
            --tl-accent-strong: #10A879;
            --tl-accent-muted: rgba(16, 168, 121, 0.12);
            --tl-border: #244438;
            --tl-border-active: #10A879;
            --tl-text-primary: #F0F7F2;
            --tl-text-secondary: #A9BDB3;
            --tl-text-muted: #71877C;
            --tl-real: #10A879;
            --tl-real-mint: #50C69A;
            --tl-real-surface: rgba(16, 168, 121, 0.11);
            --tl-real-border: rgba(80, 198, 154, 0.38);
            --tl-fake: #FB7185;
            --tl-fake-surface: rgba(251, 113, 133, 0.10);
            --tl-fake-border: rgba(251, 113, 133, 0.38);
            --tl-radius: 12px;
            --tl-radius-sm: 8px;
            --tl-shadow-soft: 0 8px 24px rgba(2, 10, 8, 0.36);
            --tl-shadow-card: 0 4px 16px rgba(2, 10, 8, 0.24);
            --tl-font-display: "Plus Jakarta Sans", "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            --tl-font-body: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }

        /* Subtle entrance animation (GPU-composited, fast, low overhead) */
        @keyframes tlFadeUp {
            from {
                opacity: 0;
                transform: translateY(6px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        @keyframes tlPulseDot {
            0%, 100% {
                opacity: 1;
                transform: scale(1);
            }
            50% {
                opacity: 0.55;
                transform: scale(0.86);
            }
        }

        /* Main Canvas */
        .stApp {
            background:
                radial-gradient(1200px 520px at 82% -8%, rgba(8, 127, 91, 0.14) 0%, rgba(7, 23, 19, 0) 68%),
                var(--tl-bg) !important;
            color: var(--tl-text-secondary) !important;
            font-family: var(--tl-font-body);
            -webkit-font-smoothing: antialiased;
        }

        /* Frosted Streamlit Top Header */
        header[data-testid="stHeader"] {
            background-color: rgba(7, 23, 19, 0.86) !important;
            backdrop-filter: blur(12px);
            border-bottom: 1px solid rgba(36, 68, 56, 0.65);
        }

        .block-container {
            max-width: 1380px;
            padding-top: 3.1rem !important;
            padding-bottom: 3.5rem !important;
            padding-left: 2.25rem !important;
            padding-right: 2.25rem !important;
            animation: tlFadeUp 0.28s ease-out;
        }

        /* Custom Scrollbars */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        ::-webkit-scrollbar-track {
            background: var(--tl-bg);
        }
        ::-webkit-scrollbar-thumb {
            background: var(--tl-border);
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: var(--tl-emerald);
        }

        hr {
            border-color: var(--tl-border) !important;
            opacity: 0.6;
            margin: 1.55rem 0 !important;
        }

        /* ====================================================================
           2. TYPOGRAPHY & HIERARCHY
           ==================================================================== */
        h1, h2, h3, h4, h5, h6 {
            color: var(--tl-text-primary) !important;
            font-family: var(--tl-font-display) !important;
            font-weight: 700;
            letter-spacing: -0.024em;
        }

        h1 {
            font-size: 2.05rem;
            line-height: 1.18;
            margin-bottom: 0.5rem;
        }

        h2 {
            font-size: 1.38rem;
            line-height: 1.28;
            margin-top: 1.25rem;
            margin-bottom: 0.48rem;
        }

        h3 {
            font-size: 1.12rem;
            line-height: 1.35;
        }

        p, li, span, label, input, textarea {
            font-family: var(--tl-font-body);
            line-height: 1.6;
        }

        .tl-tabular {
            font-variant-numeric: tabular-nums;
        }

        .tl-page-intro {
            color: var(--tl-text-secondary);
            font-size: 0.98rem;
            margin-top: -0.2rem;
            margin-bottom: 1.3rem;
            max-width: 78ch;
            line-height: 1.62;
        }

        .tl-section-kicker {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            color: var(--tl-mint);
            font-family: var(--tl-font-body);
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.13em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }

        /* ====================================================================
           3. SIDEBAR NAVIGATION
           ==================================================================== */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #091B16 0%, #0B1F19 100%) !important;
            border-right: 1px solid var(--tl-border) !important;
        }

        section[data-testid="stSidebar"] img[data-testid="stLogo"] {
            height: 2.45rem !important;
            margin-top: 0.25rem;
        }

        section[data-testid="stSidebar"] div[data-testid="stSidebarNav"] {
            padding-top: 0.4rem !important;
        }

        section[data-testid="stSidebar"] div[data-testid="stSidebarNav"] header,
        section[data-testid="stSidebar"] div[data-testid="stSidebarNav"] span {
            color: var(--tl-text-secondary);
        }

        section[data-testid="stSidebar"] div[data-testid="stSidebarNav"] li a {
            border-radius: var(--tl-radius-sm) !important;
            padding: 0.5rem 0.78rem !important;
            margin-bottom: 3px !important;
            border-left: 3px solid transparent;
            color: var(--tl-text-secondary) !important;
            transition: background-color 0.2s ease, color 0.2s ease, border-color 0.2s ease, transform 0.18s ease !important;
        }

        section[data-testid="stSidebar"] div[data-testid="stSidebarNav"] li a:hover {
            background-color: rgba(16, 168, 121, 0.10) !important;
            color: var(--tl-text-primary) !important;
            transform: translateX(2px);
        }

        section[data-testid="stSidebar"] div[data-testid="stSidebarNav"] li a[aria-current="page"] {
            background: linear-gradient(90deg, rgba(16, 168, 121, 0.18) 0%, rgba(16, 40, 32, 0.92) 100%) !important;
            border-left: 3px solid var(--tl-mint) !important;
            color: var(--tl-text-primary) !important;
            font-weight: 600 !important;
            box-shadow: inset 0 0 0 1px rgba(80, 198, 154, 0.18);
        }

        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            color: var(--tl-text-primary) !important;
            font-size: 0.92rem !important;
            font-weight: 600 !important;
        }

        /* ====================================================================
           4. EDITORIAL HERO SECTION (Midnight Emerald Luxury)
           ==================================================================== */
        .tl-hero {
            position: relative;
            background:
                radial-gradient(640px 260px at 94% 6%, rgba(80, 198, 154, 0.12) 0%, rgba(16, 40, 32, 0) 65%),
                linear-gradient(155deg, #16352A 0%, #102820 52%, #0B1F19 100%);
            border: 1px solid var(--tl-border);
            border-radius: 14px;
            padding: 2.1rem 2.35rem 1.75rem 2.35rem;
            margin-bottom: 1.15rem;
            box-shadow: var(--tl-shadow-soft);
            animation: tlFadeUp 0.32s ease-out;
        }

        .tl-eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            color: var(--tl-mint);
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin: 0 0 0.75rem 0;
            padding: 0.3rem 0.78rem;
            border-radius: 999px;
            background: rgba(16, 168, 121, 0.12);
            border: 1px solid rgba(80, 198, 154, 0.28);
        }

        .tl-hero h1 {
            font-size: 2.42rem !important;
            font-weight: 800 !important;
            line-height: 1.14 !important;
            margin: 0 0 0.45rem 0 !important;
            color: var(--tl-text-primary) !important;
            letter-spacing: -0.032em !important;
        }

        .tl-hero-title {
            color: #CFE6DA !important;
            font-size: 1.12rem;
            font-weight: 500;
            margin: 0 0 0.65rem 0;
        }

        .tl-hero-copy {
            color: var(--tl-text-secondary) !important;
            font-size: 0.96rem;
            line-height: 1.66;
            margin: 0;
            max-width: 74ch;
        }

        .tl-hero-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 2rem;
            margin-top: 1.4rem;
            padding-top: 1.05rem;
            border-top: 1px solid rgba(36, 68, 56, 0.85);
        }

        .tl-hero-meta-item {
            display: flex;
            flex-direction: column;
            gap: 0.12rem;
        }

        .tl-hero-meta-label {
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: var(--tl-text-muted);
        }

        .tl-hero-meta-val {
            font-size: 0.9rem;
            font-weight: 600;
            color: var(--tl-text-primary);
            font-variant-numeric: tabular-nums;
        }

        /* Compact Feature Highlights Strip */
        .tl-feature-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.9rem;
            margin: 0.1rem 0 1rem 0;
        }

        .tl-feature-card {
            background: linear-gradient(160deg, var(--tl-surface) 0%, var(--tl-bg-secondary) 100%);
            border: 1px solid var(--tl-border);
            border-radius: var(--tl-radius);
            padding: 1rem 1.2rem;
            transition: border-color 0.22s ease, background-color 0.22s ease, transform 0.22s ease;
        }

        .tl-feature-card:hover {
            border-color: rgba(80, 198, 154, 0.45);
            background: linear-gradient(160deg, var(--tl-surface-elevated) 0%, var(--tl-surface) 100%);
            transform: translateY(-2px);
        }

        .tl-feature-title {
            color: var(--tl-mint);
            font-family: var(--tl-font-display);
            font-size: 0.92rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
        }

        .tl-feature-desc {
            color: var(--tl-text-secondary);
            font-size: 0.84rem;
            line-height: 1.52;
            margin: 0;
        }

        /* ====================================================================
           5. REFINED CARDS, STEPS & CALLOUTS
           ==================================================================== */
        .tl-card {
            background: linear-gradient(175deg, var(--tl-surface) 0%, #0D221B 100%);
            border: 1px solid var(--tl-border);
            border-radius: var(--tl-radius);
            padding: 1.38rem 1.58rem;
            margin-bottom: 1rem;
            box-shadow: var(--tl-shadow-card);
            transition: border-color 0.22s ease, transform 0.22s ease, box-shadow 0.22s ease;
        }

        .tl-card:hover {
            border-color: rgba(80, 198, 154, 0.45);
            transform: translateY(-1px);
            box-shadow: var(--tl-shadow-soft);
        }

        .tl-card-header {
            color: var(--tl-mint);
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.11em;
            margin-bottom: 0.5rem;
        }

        .tl-step {
            background: var(--tl-bg-secondary);
            border: 1px solid var(--tl-border);
            border-left: 3px solid var(--tl-emerald-bright);
            border-radius: var(--tl-radius);
            padding: 1.15rem 1.38rem;
            margin-bottom: 0.9rem;
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }

        .tl-step:hover {
            border-color: rgba(80, 198, 154, 0.5);
            background-color: var(--tl-surface);
        }

        .tl-limitation {
            background: linear-gradient(90deg, rgba(16, 40, 32, 0.92) 0%, rgba(11, 31, 25, 0.92) 100%);
            border: 1px solid var(--tl-border);
            border-left: 3px solid var(--tl-emerald-bright);
            border-radius: var(--tl-radius-sm);
            color: var(--tl-text-secondary);
            line-height: 1.58;
            margin: 0.75rem 0 1.25rem 0;
            padding: 0.88rem 1.15rem;
            font-size: 0.9rem;
        }

        .tl-result-note {
            color: var(--tl-text-muted);
            line-height: 1.55;
            font-size: 0.86rem;
            margin: 0.35rem 0 0.85rem 0;
        }

        /* ====================================================================
           6. PREDICTION RESULT CARDS (REAL & FAKE)
           ==================================================================== */
        .real-card {
            background: linear-gradient(155deg, rgba(18, 56, 43, 0.96) 0%, #0B231B 100%);
            border: 1px solid var(--tl-real-border);
            border-left: 5px solid var(--tl-mint);
            padding: 1.48rem 1.72rem;
            border-radius: var(--tl-radius);
            margin: 0.85rem 0 1.1rem 0;
            box-shadow: 0 8px 24px rgba(4, 24, 17, 0.38);
            animation: tlFadeUp 0.28s ease-out;
        }

        .real-card h2 {
            color: var(--tl-mint) !important;
            font-size: 1.72rem;
            margin: 0;
            letter-spacing: -0.01em;
        }

        .real-card p {
            color: #D9F5E8 !important;
            margin: 0.5rem 0 0 0;
            font-size: 0.96rem;
            line-height: 1.55;
        }

        .fake-card {
            background: linear-gradient(155deg, rgba(58, 22, 33, 0.96) 0%, #241016 100%);
            border: 1px solid var(--tl-fake-border);
            border-left: 5px solid var(--tl-fake);
            padding: 1.48rem 1.72rem;
            border-radius: var(--tl-radius);
            margin: 0.85rem 0 1.1rem 0;
            box-shadow: 0 8px 24px rgba(24, 6, 12, 0.36);
            animation: tlFadeUp 0.28s ease-out;
        }

        .fake-card h2 {
            color: var(--tl-fake) !important;
            font-size: 1.72rem;
            margin: 0;
            letter-spacing: -0.01em;
        }

        .fake-card p {
            color: #FFE4E6 !important;
            margin: 0.5rem 0 0 0;
            font-size: 0.96rem;
            line-height: 1.55;
        }

        /* ====================================================================
           7. PROBABILITY SPECTRUM BAR
           ==================================================================== */
        .tl-prob-container {
            background-color: var(--tl-surface);
            border: 1px solid var(--tl-border);
            border-radius: var(--tl-radius);
            padding: 1.1rem 1.35rem;
            margin: 0.9rem 0;
            font-variant-numeric: tabular-nums;
        }

        .tl-prob-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.6rem;
            font-size: 0.86rem;
            font-weight: 600;
        }

        .tl-prob-bar-wrapper {
            width: 100%;
            height: 12px;
            background-color: var(--tl-bg-secondary);
            border-radius: 6px;
            overflow: hidden;
            display: flex;
            border: 1px solid var(--tl-border);
        }

        .tl-prob-bar-fake {
            height: 100%;
            background: linear-gradient(90deg, #F43F5E 0%, #FB7185 100%);
            transition: width 0.45s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .tl-prob-bar-real {
            height: 100%;
            background: linear-gradient(90deg, #087F5B 0%, #50C69A 100%);
            transition: width 0.45s cubic-bezier(0.16, 1, 0.3, 1);
        }

        /* ====================================================================
           8. LIME BADGES & LEGENDS
           ==================================================================== */
        .tl-chart-legend {
            background: var(--tl-surface);
            border: 1px solid var(--tl-border);
            border-radius: var(--tl-radius);
            color: var(--tl-text-secondary);
            line-height: 1.55;
            margin: 0.65rem 0 0.9rem 0;
            padding: 0.88rem 1.18rem;
        }

        .badge-fake {
            display: inline-flex;
            align-items: center;
            background-color: rgba(251, 113, 133, 0.12);
            color: #FECDD3;
            border: 1px solid rgba(251, 113, 133, 0.36);
            padding: 3px 10px;
            border-radius: 6px;
            font-size: 0.84rem;
            font-weight: 600;
            margin: 3px;
            font-variant-numeric: tabular-nums;
            transition: background-color 0.16s ease, transform 0.16s ease;
        }

        .badge-fake:hover {
            background-color: rgba(251, 113, 133, 0.2);
            transform: translateY(-1px);
        }

        .badge-real {
            display: inline-flex;
            align-items: center;
            background-color: rgba(16, 168, 121, 0.14);
            color: #A7F3D0;
            border: 1px solid rgba(80, 198, 154, 0.38);
            padding: 3px 10px;
            border-radius: 6px;
            font-size: 0.84rem;
            font-weight: 600;
            margin: 3px;
            font-variant-numeric: tabular-nums;
            transition: background-color 0.16s ease, transform 0.16s ease;
        }

        .badge-real:hover {
            background-color: rgba(16, 168, 121, 0.22);
            transform: translateY(-1px);
        }

        .badge-weight {
            font-weight: 600;
            font-size: 0.78rem;
            margin-left: 5px;
            opacity: 0.9;
        }

        /* ====================================================================
           9. LATEST NEWS CARDS & METADATA BADGES
           ==================================================================== */
        .tl-news-card {
            background-color: var(--tl-surface);
            border: 1px solid var(--tl-border);
            border-radius: var(--tl-radius);
            padding: 1.25rem 1.45rem;
            margin-bottom: 1rem;
            transition: border-color 0.2s ease, transform 0.2s ease, box-shadow 0.2s ease;
        }

        .tl-news-card:hover {
            border-color: rgba(80, 198, 154, 0.45);
            transform: translateY(-1px);
            box-shadow: var(--tl-shadow-card);
        }

        .tl-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 2px 9px;
            border-radius: 6px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }

        .tl-badge-source {
            background: rgba(16, 168, 121, 0.12);
            color: var(--tl-mint);
            border: 1px solid rgba(80, 198, 154, 0.28);
        }

        .tl-badge-category {
            background: rgba(8, 127, 91, 0.18);
            color: #CFE6DA;
            border: 1px solid rgba(80, 198, 154, 0.25);
        }

        .tl-badge-region {
            background: rgba(80, 198, 154, 0.11);
            color: #8BE0BE;
            border: 1px solid rgba(80, 198, 154, 0.28);
        }

        .tl-badge-time {
            background: rgba(169, 189, 179, 0.08);
            color: var(--tl-text-secondary);
            border: 1px solid rgba(169, 189, 179, 0.2);
        }

        .tl-live-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background: rgba(16, 168, 121, 0.14);
            color: var(--tl-mint);
            border: 1px solid rgba(80, 198, 154, 0.34);
            font-size: 0.74rem;
            padding: 3px 10px;
            border-radius: 999px;
            font-weight: 700;
            letter-spacing: 0.05em;
        }

        .tl-live-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: var(--tl-mint);
            animation: tlPulseDot 2.2s ease-in-out infinite;
        }

        /* ====================================================================
           10. STREAMLIT WIDGET REFINEMENTS
           ==================================================================== */
        /* Uniform Metric Tiles */
        div[data-testid="stMetric"] {
            background: linear-gradient(165deg, var(--tl-surface) 0%, var(--tl-bg-secondary) 100%);
            border: 1px solid var(--tl-border);
            border-radius: var(--tl-radius);
            padding: 1rem 1.2rem;
            min-height: 112px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }

        div[data-testid="stMetric"]:hover {
            border-color: rgba(80, 198, 154, 0.45);
            transform: translateY(-1px);
        }

        div[data-testid="stMetric"] label {
            color: var(--tl-text-secondary) !important;
            font-size: 0.74rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.07em;
        }

        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: var(--tl-text-primary) !important;
            font-family: var(--tl-font-body) !important;
            font-variant-numeric: tabular-nums;
            font-weight: 700 !important;
            font-size: 1.75rem !important;
        }

        /* Inputs & Textareas */
        div[data-testid="stTextArea"] textarea,
        div[data-testid="stTextInput"] input {
            background-color: var(--tl-bg-secondary) !important;
            border: 1px solid var(--tl-border) !important;
            color: var(--tl-text-primary) !important;
            border-radius: var(--tl-radius-sm) !important;
            font-size: 0.94rem !important;
            line-height: 1.6 !important;
            transition: border-color 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease;
        }

        div[data-testid="stTextArea"] textarea::placeholder,
        div[data-testid="stTextInput"] input::placeholder {
            color: var(--tl-text-muted) !important;
        }

        div[data-testid="stTextArea"] textarea:focus,
        div[data-testid="stTextInput"] input:focus {
            background-color: var(--tl-surface) !important;
            border-color: var(--tl-emerald-bright) !important;
            box-shadow: 0 0 0 2px rgba(16, 168, 121, 0.25) !important;
        }

        /* Selectboxes & Date Inputs */
        div[data-testid="stSelectbox"] > div > div,
        div[data-testid="stMultiSelect"] > div > div,
        div[data-testid="stDateInput"] > div > div {
            background-color: var(--tl-bg-secondary) !important;
            border-color: var(--tl-border) !important;
            border-radius: var(--tl-radius-sm) !important;
            color: var(--tl-text-primary) !important;
            transition: border-color 0.18s ease;
        }

        div[data-testid="stSelectbox"] > div > div:hover,
        div[data-testid="stMultiSelect"] > div > div:hover,
        div[data-testid="stDateInput"] > div > div:hover {
            border-color: var(--tl-emerald-bright) !important;
        }

        /* Dropdown popover list styling */
        div[data-baseweb="popover"] ul,
        ul[role="listbox"] {
            background-color: var(--tl-surface) !important;
            border: 1px solid var(--tl-border) !important;
        }

        ul[role="listbox"] li[role="option"]:hover,
        ul[role="listbox"] [role="option"]:hover {
            background-color: var(--tl-surface-elevated) !important;
        }

        /* File Uploader Zone */
        section[data-testid="stFileUploaderDropzone"] {
            background-color: var(--tl-bg-secondary) !important;
            border: 1px dashed var(--tl-border) !important;
            border-radius: var(--tl-radius) !important;
            padding: 1.35rem !important;
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }

        section[data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--tl-mint) !important;
            background-color: rgba(22, 53, 42, 0.55) !important;
        }

        /* Container Borders (st.container(border=True)) */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(175deg, rgba(16, 40, 32, 0.72) 0%, rgba(11, 31, 25, 0.78) 100%);
            border: 1px solid var(--tl-border) !important;
            border-radius: var(--tl-radius) !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }

        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: rgba(80, 198, 154, 0.38) !important;
        }

        /* Buttons */
        .stButton > button,
        div[data-testid="stLinkButton"] > a {
            border-radius: var(--tl-radius-sm) !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            padding: 0.52rem 1.05rem !important;
            transition: background-color 0.2s ease, border-color 0.2s ease, transform 0.18s ease, box-shadow 0.2s ease !important;
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #10A879 0%, #087F5B 100%) !important;
            color: #F0F7F2 !important;
            border: 1px solid rgba(80, 198, 154, 0.35) !important;
            box-shadow: 0 4px 14px rgba(8, 127, 91, 0.28) !important;
        }

        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #50C69A 0%, #10A879 100%) !important;
            color: #071713 !important;
            transform: translateY(-1px) !important;
            box-shadow: 0 6px 18px rgba(16, 168, 121, 0.34) !important;
        }

        .stButton > button[kind="secondary"],
        div[data-testid="stLinkButton"] > a {
            background-color: var(--tl-surface) !important;
            border: 1px solid var(--tl-border) !important;
            color: var(--tl-text-primary) !important;
        }

        .stButton > button[kind="secondary"]:hover,
        div[data-testid="stLinkButton"] > a:hover {
            background-color: var(--tl-surface-elevated) !important;
            border-color: var(--tl-mint) !important;
            color: var(--tl-mint) !important;
            transform: translateY(-1px) !important;
        }

        /* Popover Buttons (Interactive Metadata Badges) */
        div[data-testid="stPopover"] > button {
            background-color: var(--tl-bg-secondary) !important;
            border: 1px solid var(--tl-border) !important;
            color: var(--tl-text-secondary) !important;
            border-radius: 6px !important;
            padding: 0.18rem 0.48rem !important;
            font-size: 0.74rem !important;
            font-weight: 600 !important;
            min-height: 1.85rem !important;
            white-space: nowrap !important;
            transition: border-color 0.18s ease, color 0.18s ease, background-color 0.18s ease !important;
        }

        div[data-testid="stPopover"] > button:hover {
            background-color: var(--tl-surface-elevated) !important;
            border-color: var(--tl-mint) !important;
            color: var(--tl-mint) !important;
        }

        /* Segmented Tabs (supports both <div role="tab"> and <button role="tab">) */
        div[data-testid="stTabs"] div[data-baseweb="tab-list"],
        div[data-testid="stTabs"] div[role="tablist"] {
            display: inline-flex !important;
            width: fit-content !important;
            max-width: 100% !important;
            background-color: var(--tl-bg-secondary);
            border: 1px solid var(--tl-border);
            border-radius: 10px;
            padding: 4px;
            gap: 4px;
        }

        div[data-testid="stTabs"] [role="tab"] {
            font-weight: 600 !important;
            color: var(--tl-text-secondary) !important;
            padding: 0.55rem 1.15rem !important;
            border-radius: 7px !important;
            font-size: 0.9rem !important;
            border: none !important;
            transition: background-color 0.18s ease, color 0.18s ease !important;
        }

        div[data-testid="stTabs"] [role="tab"]:hover {
            color: var(--tl-text-primary) !important;
            background-color: rgba(16, 40, 32, 0.75) !important;
        }

        div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, var(--tl-surface-elevated) 0%, var(--tl-surface) 100%) !important;
            color: var(--tl-mint) !important;
            box-shadow: inset 0 0 0 1px rgba(80, 198, 154, 0.32), 0 1px 4px rgba(0, 0, 0, 0.25);
        }

        /* Remove Streamlit default sliding red tab underline */
        div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {
            display: none !important;
        }

        /* Expanders */
        div[data-testid="stExpander"] {
            background-color: var(--tl-bg-secondary) !important;
            border: 1px solid var(--tl-border) !important;
            border-radius: var(--tl-radius) !important;
            margin-bottom: 0.75rem !important;
            transition: border-color 0.2s ease;
        }

        div[data-testid="stExpander"]:hover {
            border-color: rgba(80, 198, 154, 0.42) !important;
        }

        /* Tables */
        div[data-testid="stTable"] table {
            border-collapse: separate !important;
            border-spacing: 0 !important;
            border: 1px solid var(--tl-border) !important;
            border-radius: var(--tl-radius-sm) !important;
            overflow: hidden !important;
            background-color: var(--tl-surface) !important;
            font-variant-numeric: tabular-nums;
        }

        div[data-testid="stTable"] th {
            background-color: var(--tl-bg-secondary) !important;
            color: var(--tl-text-primary) !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
            border-bottom: 1px solid var(--tl-border) !important;
        }

        div[data-testid="stTable"] td {
            color: var(--tl-text-secondary) !important;
            font-size: 0.88rem !important;
            border-bottom: 1px solid rgba(36, 68, 56, 0.55) !important;
        }

        /* Alert Boxes */
        div[data-testid="stAlert"] {
            border-radius: var(--tl-radius-sm) !important;
            border: 1px solid var(--tl-border) !important;
            background-color: var(--tl-surface) !important;
        }

        /* Responsive Rules */
        @media (max-width: 900px) {
            .tl-feature-grid {
                grid-template-columns: 1fr;
            }
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 2.75rem !important;
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }
            .tl-hero {
                padding: 1.4rem 1.35rem;
            }
            .tl-hero h1 {
                font-size: 1.8rem !important;
            }
            .tl-hero-meta {
                gap: 1rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
