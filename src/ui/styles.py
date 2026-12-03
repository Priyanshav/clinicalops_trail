"""Custom CSS and page-level visual styling for Streamlit."""

import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

:root {
    --bg-canvas: #f8fafc;
    --bg-surface: #ffffff;
    --border-subtle: #e2e8f0;
    --text-primary: #0f172a;
    --text-muted: #64748b;
    --accent-primary: #2563eb;
    --accent-teal: #0891b2;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
}

.stApp {
    background-color: var(--bg-canvas);
}

header[data-testid="stHeader"] {
    background: rgba(248, 250, 252, 0.8);
    backdrop-filter: blur(8px);
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2.5rem;
    max-width: 1380px;
}

/* ── Sidebar ────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1120 0%, #0f172a 100%);
    border-right: 1px solid #1e293b;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stCaption {
    color: #94a3b8;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] strong {
    color: #f8fafc !important;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(148, 163, 184, 0.16);
    margin: 0.9rem 0;
}

/* Sidebar radio navigation pills */
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 4px;
}

[data-testid="stSidebar"] div[role="radiogroup"] > label {
    padding: 8px 12px;
    border-radius: 10px;
    border: 1px solid transparent;
    transition: all 0.15s ease;
    margin-bottom: 2px;
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(255, 255, 255, 0.05);
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(90deg, rgba(37, 99, 235, 0.24) 0%, rgba(8, 145, 178, 0.14) 100%);
    border: 1px solid rgba(59, 130, 246, 0.4);
}

[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #ffffff !important;
    font-weight: 600;
}

/* Sidebar multiselect styling */
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="select"] > div > div {
    background-color: #1e293b !important;
    border-color: #334155 !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] input,
[data-testid="stSidebar"] [data-baseweb="select"] svg {
    color: #cbd5e1 !important;
    fill: #94a3b8 !important;
}

[data-testid="stSidebar"] [data-baseweb="tag"] {
    background-color: rgba(37, 99, 235, 0.28) !important;
    border: 1px solid rgba(96, 165, 250, 0.4) !important;
    border-radius: 6px !important;
}

[data-testid="stSidebar"] [data-baseweb="tag"] span {
    color: #f1f5f9 !important;
}

/* ── Hero Page Banner ───────────────────────────────────────────── */
.hero-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 18px 22px;
    margin-bottom: 18px;
    background: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%);
    border: 1px solid var(--border-subtle);
    border-left: 4px solid var(--accent-primary);
    border-radius: 14px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

.hero-eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--accent-primary);
    margin-bottom: 4px;
}

.hero-title {
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    line-height: 1.2;
    margin: 0;
}

.hero-subtitle {
    font-size: 13px;
    color: var(--text-muted);
    margin-top: 4px;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 7px 13px;
    border-radius: 999px;
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    color: #1d4ed8;
    font-size: 12px;
    font-weight: 600;
    white-space: nowrap;
}

.hero-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2);
}

/* ── Metric Cards ───────────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}

[data-testid="stMetric"]:hover {
    border-color: #cbd5e1;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
}

[data-testid="stMetricLabel"] p {
    font-size: 11px !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--text-muted) !important;
}

[data-testid="stMetricValue"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 26px !important;
    font-weight: 800 !important;
    color: var(--text-primary) !important;
    letter-spacing: -0.02em;
}

/* ── Surface Cards (bordered containers) ────────────────────────── */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    padding: 14px 16px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
}

/* ── Section Headings ───────────────────────────────────────────── */
.section-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 0 0 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid #f1f5f9;
}

.section-title {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #475569;
}

.section-title::before {
    content: "";
    width: 3px;
    height: 13px;
    border-radius: 3px;
    background: linear-gradient(180deg, #2563eb 0%, #0891b2 100%);
    display: inline-block;
}

.section-sub {
    font-size: 11px;
    color: #94a3b8;
    font-weight: 500;
}

/* ── Tabs & Buttons ─────────────────────────────────────────────── */
div[data-testid="stTabs"] [role="tablist"] {
    gap: 6px;
    border-bottom: 1px solid var(--border-subtle);
    padding-bottom: 4px;
}

div[data-testid="stTabs"] button {
    font-size: 13px;
    font-weight: 600;
    border-radius: 8px;
    padding: 6px 14px;
}

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    font-size: 13px;
    border: 1px solid var(--border-subtle);
}

.stDownloadButton > button {
    border-radius: 9px;
    font-weight: 600;
    font-size: 13px;
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
    color: #ffffff !important;
    border: none !important;
    box-shadow: 0 2px 6px rgba(37, 99, 235, 0.25);
}

.stDownloadButton > button:hover {
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.35);
}

/* ── Sidebar Telemetry Card ─────────────────────────────────────── */
.sidebar-brand {
    padding: 4px 2px 6px;
}

.sidebar-pill {
    display: inline-block;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.28);
    padding: 3px 8px;
    border-radius: 999px;
    margin-bottom: 8px;
}

.sidebar-telemetry {
    background: rgba(30, 41, 59, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 12px;
    color: #cbd5e1;
}

.sidebar-telemetry-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 4px;
}

.sidebar-telemetry-row:last-child {
    margin-bottom: 0;
}

.sidebar-telemetry-val {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    color: #f8fafc;
}
</style>
"""


def inject_custom_styles() -> None:
    """Apply application-wide CSS styling."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
