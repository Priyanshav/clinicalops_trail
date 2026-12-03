"""Page 7: Data Manager."""

import pandas as pd
import streamlit as st

from src.data.loader import parse_uploaded_csvs
from src.data.models import FilteredTrialData
from src.ui.components import render_page_header, render_section_title


def render(data: FilteredTrialData) -> None:
    """Render the Data Manager page."""
    render_page_header(
        eyebrow="EDC Ingestion & Governance • Data Ops",
        title="📁 Data Manager",
        subtitle="Upload custom EDC/EMR CSV exports, inspect tables, and audit column completeness",
        badge_text=f"{len(data.patients)} Patients • {len(data.visits)} Visits",
    )

    tab_upload, tab_preview, tab_quality = st.tabs(
        ["📤 Upload your data", "🔍 Preview datasets", "📊 Data quality"]
    )

    with tab_upload:
        _render_upload_tab()

    dataset_map = {
        "Patients": data.patients,
        "Visits": data.visits,
        "Screening": data.screening,
        "Data Quality": data.data_quality,
    }

    with tab_preview:
        _render_preview_tab(dataset_map)

    with tab_quality:
        _render_quality_tab(dataset_map)


def _render_upload_tab() -> None:
    with st.container(border=True):
        st.info(
            "Upload your own CSV exports from EDC/EMR systems. Columns must match the schema below."
        )
        col_left, col_right = st.columns([1, 1])

        with col_left:
            render_section_title("Required schema per file")
            st.markdown(
                """
- `dim_patient.csv` — PatientPK, Sex, AgeBucket, EnrollmentDate, SiteID
- `fact_visits.csv` — PatientPK, SiteID, VisitName, ScheduledDate, VisitStatus, MedicationTakenPercent, eDiarySubmitted, AE_Reported
- `fact_screening_enrollment.csv` — PatientPK, SiteID, ScreeningDate, ScreenResult, ReasonForFailure
- `fact_data_quality.csv` — SiteID, Date, DataCompletenessPct, TimelinessScore, QueriesOpen
                """
            )

        with col_right:
            render_section_title("CSV file uploaders")
            up_pat = st.file_uploader("dim_patient.csv", type="csv")
            up_vis = st.file_uploader("fact_visits.csv", type="csv")
            up_scr = st.file_uploader("fact_screening_enrollment.csv", type="csv")
            up_dq = st.file_uploader("fact_data_quality.csv", type="csv")

        if all([up_pat, up_vis, up_scr, up_dq]):
            if st.button("✅ Load uploaded data", type="primary"):
                try:
                    parsed = parse_uploaded_csvs(up_pat, up_vis, up_scr, up_dq)
                    st.session_state.uploaded = parsed
                    st.success(f"Loaded {len(parsed[0])} patients, {len(parsed[1])} visits.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error: {exc}")

        if st.session_state.uploaded:
            if st.button("🗑️ Clear uploaded data"):
                st.session_state.uploaded = None
                st.rerun()


def _render_preview_tab(dataset_map: dict[str, pd.DataFrame]) -> None:
    with st.container(border=True):
        render_section_title("Dataset inspector")
        selected_name = st.selectbox("Choose dataset", list(dataset_map.keys()))
        num_rows = st.slider("Rows to show", 10, 200, 50)
        df = dataset_map[selected_name]
        preview = df.head(num_rows)

        st.caption(f"Showing **{len(preview)}** of **{len(df)}** rows")
        st.dataframe(preview, use_container_width=True, hide_index=True)
        st.download_button(
            f"⬇️ Download {selected_name.lower()}",
            df.to_csv(index=False).encode(),
            f"{selected_name.lower().replace(' ', '_')}.csv",
            "text/csv",
        )


def _render_quality_tab(dataset_map: dict[str, pd.DataFrame]) -> None:
    with st.container(border=True):
        render_section_title("Column completeness audit")
        for name, df in dataset_map.items():
            with st.expander(f"{name} — {len(df)} rows"):
                if len(df) == 0:
                    st.info("No rows in current filter selection.")
                    continue
                completeness = ((1 - df.isnull().sum() / len(df)) * 100).round(1)
                dq_table = pd.DataFrame(
                    {"Column": completeness.index, "Completeness %": completeness.values}
                )
                incomplete = dq_table[dq_table["Completeness %"] < 100]
                if len(incomplete):
                    st.dataframe(
                        incomplete.sort_values("Completeness %"),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Completeness %": st.column_config.ProgressColumn(
                                min_value=0, max_value=100, format="%.1f%%"
                            )
                        },
                    )
                else:
                    st.success("All columns are 100% complete.")
