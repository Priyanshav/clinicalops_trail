"""Page 1: Enrollment Overview."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import AGE_BUCKETS, COLORS, SITES
from src.data.models import FilteredTrialData
from src.ui.charts import clean_figure
from src.ui.components import render_page_header, render_section_title


def render(data: FilteredTrialData) -> None:
    """Render the Enrollment Overview dashboard page."""
    patients = data.patients
    screening = data.screening
    selected_sites = data.selected_sites

    n_enrolled = len(patients)
    n_randomized = (
        int(patients["RandomizationDate"].notna().sum())
        if "RandomizationDate" in patients.columns
        else 0
    )
    n_screened = len(screening)
    n_target = sum(site.target_enrollment for site in SITES if site.name in selected_sites)
    pct_done = round(n_enrolled / max(n_target, 1) * 100, 1)

    render_page_header(
        eyebrow="Recruitment Operations • India Multi-Site",
        title="📊 Enrollment Overview",
        subtitle="Live recruitment velocity, randomization progress, and cohort demographics",
        badge_text=f"{len(selected_sites)} Sites Active • {pct_done}% Target",
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Enrolled", n_enrolled, f"{pct_done}% of target")
    c2.metric("Randomized", n_randomized, f"{round(n_randomized / max(n_enrolled, 1) * 100)}%")
    c3.metric("Screened", n_screened)
    c4.metric("Remaining", max(0, n_target - n_enrolled), delta_color="inverse")
    c5.metric("Sites Active", len(selected_sites))

    st.write("")
    _render_top_charts(patients, n_target)
    _render_bottom_charts(patients)


def _render_top_charts(patients: pd.DataFrame, n_target: int) -> None:
    """Render cumulative enrollment vs target and enrollment-by-city donut."""
    col_left, col_right = st.columns([2, 1])

    with col_left:
        with st.container(border=True):
            render_section_title("Cumulative enrollment vs target", f"Goal: {n_target} patients")
            if len(patients):
                ets = patients.sort_values("EnrollmentDate").copy()
                ets["Cumulative"] = range(1, len(ets) + 1)
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=ets.EnrollmentDate,
                        y=ets.Cumulative,
                        mode="lines",
                        name="Enrolled",
                        line=dict(color=COLORS["blue"], width=2.8),
                        fill="tozeroy",
                        fillcolor="rgba(37, 99, 235, 0.08)",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=[ets.EnrollmentDate.min(), ets.EnrollmentDate.max()],
                        y=[0, n_target],
                        mode="lines",
                        name="Target",
                        line=dict(color=COLORS["red"], width=1.8, dash="dot"),
                    )
                )
                fig.update_layout(
                    showlegend=True,
                    legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11)),
                    yaxis_title="Patients",
                )
                st.plotly_chart(clean_figure(fig, 300), use_container_width=True)
            else:
                st.info("No enrollment records match the active filters.")

    with col_right:
        with st.container(border=True):
            render_section_title("Enrollment by city")
            city_counts = (
                patients.groupby("City").size().reset_index(name="Count")
                if "City" in patients.columns
                else patients.groupby("SiteName")
                .size()
                .reset_index(name="Count")
                .rename(columns={"SiteName": "City"})
            )
            fig2 = px.pie(
                city_counts,
                names="City",
                values="Count",
                hole=0.64,
                color_discrete_sequence=[
                    COLORS["blue"],
                    COLORS["teal"],
                    COLORS["amber"],
                    COLORS["green"],
                    COLORS["purple"],
                ],
            )
            fig2.update_traces(textinfo="label+percent", textposition="outside")
            fig2.update_layout(showlegend=False)
            st.plotly_chart(clean_figure(fig2, 300), use_container_width=True)


def _render_bottom_charts(patients: pd.DataFrame) -> None:
    """Render weekly enrollment velocity and age distribution charts."""
    col_a, col_b = st.columns(2)

    with col_a:
        with st.container(border=True):
            render_section_title("Weekly enrollment velocity")
            weekly_df = patients.copy()
            weekly_df["Week"] = (
                pd.to_datetime(weekly_df.EnrollmentDate).dt.to_period("W").dt.start_time
            )
            weekly_counts = weekly_df.groupby("Week").size().reset_index(name="Count")
            fig3 = px.bar(
                weekly_counts,
                x="Week",
                y="Count",
                color_discrete_sequence=[COLORS["teal"]],
            )
            fig3.update_traces(marker_cornerradius=5)
            st.plotly_chart(clean_figure(fig3, 250), use_container_width=True)

    with col_b:
        with st.container(border=True):
            render_section_title("Age distribution")
            age_counts = patients.AgeBucket.value_counts().reindex(AGE_BUCKETS).reset_index()
            age_counts.columns = ["AgeBucket", "Count"]
            fig4 = px.bar(
                age_counts,
                x="AgeBucket",
                y="Count",
                color_discrete_sequence=[COLORS["purple"]],
            )
            fig4.update_traces(marker_cornerradius=5)
            st.plotly_chart(clean_figure(fig4, 250), use_container_width=True)
