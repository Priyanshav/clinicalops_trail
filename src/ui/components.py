"""Reusable UI components shared across dashboard pages."""

import html
import streamlit as st


def render_page_header(
    eyebrow: str,
    title: str,
    subtitle: str,
    badge_text: str | None = None,
) -> None:
    """Render a polished command-center header banner at the top of a page."""
    safe_eyebrow = html.escape(eyebrow)
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    badge_html = (
        f'<div class="hero-badge"><span class="hero-dot"></span>{html.escape(badge_text)}</div>'
        if badge_text
        else ""
    )

    st.markdown(
        f"""
        <div class="hero-header">
            <div>
                <div class="hero-eyebrow">{safe_eyebrow}</div>
                <h1 class="hero-title">{safe_title}</h1>
                <div class="hero-subtitle">{safe_subtitle}</div>
            </div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str, subtitle: str | None = None) -> None:
    """Render an uppercase section heading with an accent bar and optional right caption."""
    safe_title = html.escape(title)
    sub_html = f'<span class="section-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    st.markdown(
        f"""
        <div class="section-header">
            <span class="section-title">{safe_title}</span>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_flag_toggle_button(
    patient_id: str,
    *,
    flag_label: str = "🚨 Flag",
    unflag_label: str = "✅ Remove flag",
    key_prefix: str = "",
) -> None:
    """Render a button that toggles manual clinical flagging for a patient."""
    is_flagged = patient_id in st.session_state.flagged
    if is_flagged:
        key = f"{key_prefix}uf_{patient_id}" if key_prefix else None
        if st.button(unflag_label, key=key):
            st.session_state.flagged.discard(patient_id)
            st.rerun()
    else:
        key = f"{key_prefix}fl_{patient_id}" if key_prefix else None
        if st.button(flag_label, key=key, type="primary"):
            st.session_state.flagged.add(patient_id)
            st.rerun()
