"""Page 2: Recruitment Funnel."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS
from src.data.models import FilteredTrialData
from src.ui.charts import clean_figure
from src.ui.components import render_page_header, render_section_title


def render(data: FilteredTrialData) -> None:
    """Render the Recruitment Funnel page."""
    patients = data.patients
    screening = data.screening
    selected_sites = data.selected_sites

    screened = len(screening)
    passed = int((screening.ScreenResult == "Passed").sum())
    enrolled = len(patients)
    randomized = (
        int(patients["RandomizationDate"].notna().sum())
        if "RandomizationDate" in patients.columns
        else 0
    )

    pass_rate = round(passed / max(screened, 1) * 100, 1)
    render_page_header(
        eyebrow="Screening & Conversion • Funnel Analytics",
        title="🔻 Recruitment Funnel",
        subtitle="Stage-by-stage conversion efficiency and screen failure breakdown",
        badge_text=f"Screen Pass Rate: {pass_rate}%",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Screened", screened)
    c2.metric("Passed", passed, f"{pass_rate}%")
    c3.metric("Enrolled", enrolled, f"{round(enrolled / max(screened, 1) * 100, 1)}%")
    c4.metric("Randomized", randomized, f"{round(randomized / max(enrolled, 1) * 100, 1)}%")

    st.write("")
    _render_funnel_and_failures(screening, screened, passed, enrolled, randomized)
    _render_site_funnel_comparison(patients, screening, selected_sites)
    _render_screening_table(screening)


def _render_funnel_and_failures(
    screening: pd.DataFrame,
    screened: int,
    passed: int,
    enrolled: int,
    randomized: int,
) -> None:
    col_left, col_right = st.columns([3, 2])

    with col_left:
        with st.container(border=True):
            render_section_title("Overall funnel")
            fig = go.Figure(
                go.Funnel(
                    y=["Screened", "Passed Screen", "Enrolled", "Randomized"],
                    x=[screened, passed, enrolled, randomized],
                    textinfo="value+percent initial",
                    marker=dict(
                        color=[COLORS["blue"], COLORS["teal"], COLORS["amber"], COLORS["green"]]
                    ),
                    connector=dict(line=dict(color="#e2e8f0", width=1.5)),
                )
            )
            st.plotly_chart(clean_figure(fig, 340), use_container_width=True)

    with col_right:
        with st.container(border=True):
            render_section_title("Screen failure reasons")
            failures = (
                screening[screening.ScreenResult == "Failed"]
                .ReasonForFailure.value_counts()
                .reset_index()
            )
            failures.columns = ["Reason", "Count"]
            fig2 = px.bar(
                failures,
                y="Reason",
                x="Count",
                orientation="h",
                color_discrete_sequence=[COLORS["red"]],
            )
            fig2.update_traces(marker_cornerradius=5)
            fig2.update_layout(yaxis=dict(categoryorder="total ascending", title=""))
            st.plotly_chart(clean_figure(fig2, 340), use_container_width=True)


def _render_site_funnel_comparison(
    patients: pd.DataFrame,
    screening: pd.DataFrame,
    selected_sites: list[str],
) -> None:
    with st.container(border=True):
        render_section_title("Per-site funnel comparison")
        site_rows = []
        for site in selected_sites:
            site_patients = patients[patients.SiteName == site]
            site_rows.append(
                {
                    "Site": site,
                    "Screened": len(screening[screening.SiteName == site]),
                    "Enrolled": len(site_patients),
                    "Randomized": (
                        int(site_patients["RandomizationDate"].notna().sum())
                        if "RandomizationDate" in site_patients.columns
                        else 0
                    ),
                }
            )

        if not site_rows:
            st.info("Select at least one site to compare funnel stages.")
            return

        melted = pd.DataFrame(site_rows).melt(id_vars="Site", var_name="Stage", value_name="Count")
        fig3 = px.bar(
            melted,
            x="Site",
            y="Count",
            color="Stage",
            barmode="group",
            color_discrete_map={
                "Screened": COLORS["blue"],
                "Enrolled": COLORS["amber"],
                "Randomized": COLORS["green"],
            },
        )
        fig3.update_traces(marker_cornerradius=5)
        st.plotly_chart(clean_figure(fig3, 280), use_container_width=True)


def _render_screening_table(screening: pd.DataFrame) -> None:
    with st.container(border=True):
        render_section_title("Screening logs", f"{len(screening)} records")
        result_filter = st.selectbox("Filter", ["All", "Passed", "Failed"])
        visible = (
            screening.copy()
            if result_filter == "All"
            else screening[screening.ScreenResult == result_filter]
        )
        st.dataframe(
            visible[
                ["PatientPK", "SiteName", "City", "ScreeningDate", "ScreenResult", "ReasonForFailure"]
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "⬇️ Download screening CSV",
            visible.to_csv(index=False).encode(),
            "screening.csv",
            "text/csv",
        )
