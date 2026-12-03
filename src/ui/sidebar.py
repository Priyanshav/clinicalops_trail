"""Sidebar navigation and global filter controls."""

from dataclasses import dataclass
import html
import pandas as pd
import streamlit as st

from src.config import DATA_SOURCE_LABELS, PAGE_OPTIONS


@dataclass(frozen=True)
class SidebarSelection:
    """User-selected page and global filter criteria."""

    page: str
    selected_sites: list[str]
    selected_sex: list[str]


def render_sidebar(
    patients_df: pd.DataFrame,
    visits_df: pd.DataFrame,
    data_source: str,
) -> SidebarSelection:
    """Render sidebar navigation, global filters, and dataset summary."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-pill">Phase III • Command Center</div>
                <h2 style="margin:0;font-size:20px;font-weight:800;letter-spacing:-0.02em;">🧬 ClinicalOps India</h2>
                <div style="font-size:12px;color:#94a3b8;margin-top:2px;">Multi-Site Trial Operations</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        page = st.radio(
            "Navigation",
            PAGE_OPTIONS,
            label_visibility="collapsed",
        )
        st.divider()

        st.markdown("**Cohort Filters**")
        all_sites = sorted(patients_df["SiteName"].unique().tolist())
        selected_sites = st.multiselect("Sites", all_sites, default=all_sites)
        selected_sex = st.multiselect("Sex", ["M", "F"], default=["M", "F"])
        st.divider()

        source_label = html.escape(DATA_SOURCE_LABELS.get(data_source, data_source))
        st.markdown(
            f"""
            <div class="sidebar-telemetry">
                <div class="sidebar-telemetry-row">
                    <span>Patients</span>
                    <span class="sidebar-telemetry-val">{len(patients_df)}</span>
                </div>
                <div class="sidebar-telemetry-row">
                    <span>Total Visits</span>
                    <span class="sidebar-telemetry-val">{len(visits_df)}</span>
                </div>
                <div class="sidebar-telemetry-row">
                    <span>Data Source</span>
                    <span class="sidebar-telemetry-val">{source_label}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return SidebarSelection(
        page=page,
        selected_sites=selected_sites,
        selected_sex=selected_sex,
    )
