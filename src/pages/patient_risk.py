"""Page 4: Patient Risk & Adherence."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import COLORS
from src.data.models import FilteredTrialData
from src.ml.model import score_patients
from src.ui.charts import clean_figure
from src.ui.components import render_flag_toggle_button, render_page_header, render_section_title


def render(data: FilteredTrialData) -> None:
    """Render the Patient Risk & Adherence page."""
    model_result = score_patients(
        data.features,
        n_trees=st.session_state.n_trees,
        dropout_threshold=st.session_state.dropout_threshold,
        risk_cutoff=st.session_state.risk_cutoff,
    )
    scored_df = model_result.scored_features
    visits = data.visits

    high_count = int((scored_df.RiskTier == "High").sum())
    medium_count = int((scored_df.RiskTier == "Medium").sum())
    low_count = int((scored_df.RiskTier == "Low").sum())
    completed_visits = visits[visits.VisitStatus == "Completed"]
    avg_adherence = float(completed_visits.MedicationTakenPercent.mean()) if len(completed_visits) else 0.0
    miss_rate = (visits.VisitStatus == "Missed").sum() / max(len(visits), 1) * 100

    render_page_header(
        eyebrow="Retention & Compliance • ML Risk Scoring",
        title="⚠️ Patient Risk & Adherence",
        subtitle="Random Forest dropout risk triage, medication compliance, and clinical flagging",
        badge_text=f"{high_count} High-Risk Alerts",
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("High Risk", high_count, delta_color="inverse")
    c2.metric("Medium Risk", medium_count)
    c3.metric("Low Risk", low_count)
    c4.metric("Avg Adherence", f"{avg_adherence:.1f}%")
    c5.metric("Missed Rate", f"{miss_rate:.1f}%", delta_color="inverse")

    st.write("")
    _render_risk_charts(visits, high_count, medium_count, low_count)
    _render_high_risk_patients(scored_df)
    _render_risk_export(scored_df)


def _render_risk_charts(
    visits: pd.DataFrame,
    high_count: int,
    medium_count: int,
    low_count: int,
) -> None:
    col_left, col_right = st.columns([1, 2])

    with col_left:
        with st.container(border=True):
            render_section_title("Risk tier breakdown")
            pie_df = pd.DataFrame(
                {"Tier": ["High", "Medium", "Low"], "Count": [high_count, medium_count, low_count]}
            )
            fig = px.pie(
                pie_df,
                names="Tier",
                values="Count",
                hole=0.64,
                color="Tier",
                color_discrete_map={
                    "High": COLORS["red"],
                    "Medium": COLORS["amber"],
                    "Low": COLORS["green"],
                },
            )
            fig.update_traces(textinfo="label+value", textposition="outside")
            fig.update_layout(showlegend=False)
            st.plotly_chart(clean_figure(fig, 280), use_container_width=True)

    with col_right:
        with st.container(border=True):
            render_section_title("Medication adherence by site", "Target ≥ 80%")
            adh_by_site = (
                visits[visits.VisitStatus == "Completed"]
                .groupby("SiteName")
                .MedicationTakenPercent.mean()
                .reset_index()
            )
            adh_by_site.columns = ["Site", "AvgAdh"]
            adh_by_site = adh_by_site.sort_values("AvgAdh", ascending=False)
            fig2 = px.bar(
                adh_by_site,
                x="Site",
                y="AvgAdh",
                color="AvgAdh",
                color_continuous_scale=[COLORS["red"], COLORS["amber"], COLORS["green"]],
                range_color=[60, 100],
            )
            fig2.update_traces(marker_cornerradius=5)
            fig2.update_coloraxes(showscale=False)
            fig2.add_hline(y=80, line_dash="dot", line_color="#64748b", annotation_text="80% target")
            fig2.update_layout(yaxis=dict(range=[50, 105], title="Avg adherence %"))
            st.plotly_chart(clean_figure(fig2, 280), use_container_width=True)


def _render_high_risk_patients(scored_df: pd.DataFrame) -> None:
    high_risk = scored_df[scored_df.RiskTier == "High"].sort_values("DropoutRiskScore", ascending=False)
    with st.container(border=True):
        render_section_title("High-risk patients — flag & add notes", f"{len(high_risk)} patients")
        if not len(high_risk):
            st.success("No patients currently exceed the high-risk threshold.")
            return

        for _, row in high_risk.iterrows():
            pid = row.PatientPK
            icon = "🚨" if pid in st.session_state.flagged else "⚠️"
            header = (
                f"{icon} {pid}  |  Score: {row.DropoutRiskScore:.3f}  |  "
                f"{row.SiteName}  |  Missed: {int(row.MissedVisits)}  |  Adh: {row.AvgMedAdherence:.1f}%"
            )
            with st.expander(header):
                col_note, col_action = st.columns([3, 1])
                with col_note:
                    note = st.text_area(
                        "Clinical note",
                        value=st.session_state.notes.get(pid, ""),
                        placeholder="Add follow-up intervention notes...",
                        key=f"note_{pid}",
                        height=80,
                    )
                    st.session_state.notes[pid] = note
                with col_action:
                    st.write("")
                    render_flag_toggle_button(pid)


def _render_risk_export(scored_df: pd.DataFrame) -> None:
    export_df = scored_df[
        [
            "PatientPK",
            "SiteName",
            "City",
            "DropoutRiskScore",
            "RiskTier",
            "MissedVisits",
            "AvgMedAdherence",
            "DiaryMissingCount",
        ]
    ].copy()
    export_df["ManuallyFlagged"] = export_df.PatientPK.isin(st.session_state.flagged)
    export_df["ClinicalNote"] = export_df.PatientPK.map(st.session_state.notes).fillna("")
    st.download_button(
        "⬇️ Download full risk report",
        export_df.to_csv(index=False).encode(),
        "risk_report.csv",
        "text/csv",
    )
