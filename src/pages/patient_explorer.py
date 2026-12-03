"""Page 5: Patient Explorer."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS
from src.data.models import FilteredTrialData
from src.ml.model import score_patients
from src.ui.charts import clean_figure
from src.ui.components import render_flag_toggle_button, render_page_header, render_section_title


def render(data: FilteredTrialData) -> None:
    """Render the Patient Explorer page."""
    model_result = score_patients(
        data.features,
        n_trees=st.session_state.n_trees,
        dropout_threshold=st.session_state.dropout_threshold,
        risk_cutoff=st.session_state.risk_cutoff,
    )
    scored_df = model_result.scored_features

    render_page_header(
        eyebrow="Patient Telemetry • Individual Drill-Down",
        title="🔍 Patient Explorer",
        subtitle="Search cohort records, inspect visit adherence timelines, and manage clinical notes",
        badge_text=f"{len(scored_df)} Patients Indexed",
    )

    with st.container(border=True):
        view = _apply_explorer_filters(scored_df)
        st.caption(f"Showing **{len(view)}** of **{len(scored_df)}** patients")

        display_df = view[
            [
                "PatientPK",
                "SiteName",
                "City",
                "RiskTier",
                "DropoutRiskScore",
                "MissedVisits",
                "AvgMedAdherence",
                "DiaryMissingCount",
                "AE_Count",
            ]
        ].copy()
        display_df.columns = [
            "Patient ID",
            "Site",
            "City",
            "Risk Tier",
            "Risk Score",
            "Missed Visits",
            "Avg Adherence %",
            "Diary Missing",
            "AEs",
        ]
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Risk Score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")
            },
        )

    _render_patient_deep_dive(view, data.visits)


def _apply_explorer_filters(scored_df: pd.DataFrame) -> pd.DataFrame:
    col1, col2, col3 = st.columns(3)
    with col1:
        search_query = st.text_input("Search patient ID", placeholder="e.g. PAT0042")
    with col2:
        risk_filter = st.selectbox("Risk tier", ["All", "High", "Medium", "Low"])
    with col3:
        site_filter = st.selectbox("Site", ["All"] + sorted(scored_df.SiteName.unique().tolist()))

    view = scored_df.copy()
    if search_query:
        view = view[view.PatientPK.str.upper().str.contains(search_query.upper())]
    if risk_filter != "All":
        view = view[view.RiskTier == risk_filter]
    if site_filter != "All":
        view = view[view.SiteName == site_filter]
    return view


def _render_patient_deep_dive(view: pd.DataFrame, visits: pd.DataFrame) -> None:
    with st.container(border=True):
        render_section_title("Individual patient deep-dive")
        patient_ids = sorted(view.PatientPK.tolist())
        if not patient_ids:
            st.info("No patients match the current filters.")
            return

        selected_pid = st.selectbox("Select patient", patient_ids)
        patient_row = view[view.PatientPK == selected_pid].iloc[0]
        patient_visits = visits[visits.PatientPK == selected_pid].sort_values("ScheduledDate")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Risk Score", f"{patient_row.DropoutRiskScore:.3f}")
        c2.metric("Risk Tier", str(patient_row.RiskTier))
        c3.metric("Missed Visits", int(patient_row.MissedVisits))
        c4.metric("Avg Adherence", f"{patient_row.AvgMedAdherence:.1f}%")

        if len(patient_visits):
            col_tl, col_chart = st.columns([3, 2])
            with col_tl:
                render_section_title("Visit timeline")
                visit_cols = [
                    col
                    for col in [
                        "VisitName",
                        "ScheduledDate",
                        "VisitStatus",
                        "MedicationTakenPercent",
                        "eDiarySubmitted",
                        "AE_Reported",
                    ]
                    if col in patient_visits.columns
                ]
                st.dataframe(
                    patient_visits[visit_cols].rename(
                        columns={
                            "VisitName": "Visit",
                            "ScheduledDate": "Date",
                            "VisitStatus": "Status",
                            "MedicationTakenPercent": "Med %",
                            "eDiarySubmitted": "Diary",
                            "AE_Reported": "AE",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

            with col_chart:
                completed = patient_visits[patient_visits.VisitStatus == "Completed"]
                render_section_title("Adherence trajectory")
                if len(completed):
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=completed.ScheduledDate,
                            y=completed.MedicationTakenPercent,
                            mode="lines+markers",
                            line=dict(color=COLORS["blue"], width=2.4),
                            marker=dict(size=7, color=COLORS["teal"]),
                        )
                    )
                    fig.add_hline(
                        y=80, line_dash="dot", line_color=COLORS["red"], annotation_text="80% target"
                    )
                    fig.update_layout(yaxis=dict(range=[0, 105], title="Medication %"))
                    st.plotly_chart(clean_figure(fig, 280), use_container_width=True)
                else:
                    st.info("No completed visits recorded yet.")

        render_section_title("Clinical notes & status")
        col_note, col_action = st.columns([3, 1])
        with col_note:
            note_value = st.text_area(
                "Clinical note",
                value=st.session_state.notes.get(selected_pid, ""),
                placeholder="Document clinical observations or follow-up actions...",
                key=f"exp_note_{selected_pid}",
                height=90,
            )
        with col_action:
            st.write("")
            if st.button("💾 Save note", use_container_width=True):
                st.session_state.notes[selected_pid] = note_value
                st.rerun()
            render_flag_toggle_button(
                selected_pid,
                flag_label="🚨 Flag patient",
                unflag_label="✅ Remove flag",
                key_prefix="exp_",
            )
