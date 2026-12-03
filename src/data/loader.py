"""CSV loading, upload parsing, and site metadata enrichment."""

from typing import Any
import pandas as pd
import streamlit as st

from src.config import DATA_DIR, SITE_CITY, SITE_NAME
from src.data.generator import generate_synthetic_data
from src.data.models import TrialDataset


def enrich_site_metadata(frames: list[pd.DataFrame]) -> None:
    """Populate missing SiteName and City columns in-place using SiteID."""
    for df in frames:
        if "SiteID" not in df.columns:
            continue
        if "SiteName" not in df.columns:
            df["SiteName"] = df["SiteID"].map(SITE_NAME).fillna("Unknown")
        if "City" not in df.columns:
            df["City"] = df["SiteID"].map(SITE_CITY).fillna("Unknown")


def _normalize_date_columns(patients_df: pd.DataFrame, visits_df: pd.DataFrame) -> None:
    """Parse primary date columns into pandas datetime."""
    patients_df["EnrollmentDate"] = pd.to_datetime(patients_df["EnrollmentDate"])
    visits_df["ScheduledDate"] = pd.to_datetime(visits_df["ScheduledDate"])


@st.cache_data(show_spinner=False)
def load_csvs() -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None, bool]:
    """Load default clinical trial CSV files from DATA_DIR."""
    try:
        patients_df = pd.read_csv(DATA_DIR / "dim_patient.csv")
        visits_df = pd.read_csv(DATA_DIR / "fact_visits.csv")
        screening_df = pd.read_csv(DATA_DIR / "fact_screening_enrollment.csv")
        dq_df = pd.read_csv(DATA_DIR / "fact_data_quality.csv")

        _normalize_date_columns(patients_df, visits_df)
        enrich_site_metadata([patients_df, visits_df, screening_df, dq_df])
        return patients_df, visits_df, screening_df, dq_df, True
    except Exception:
        return None, None, None, None, False


def parse_uploaded_csvs(
    patient_file: Any,
    visits_file: Any,
    screening_file: Any,
    dq_file: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read and normalize user-uploaded CSV buffers into DataFrames."""
    patients_df = pd.read_csv(patient_file)
    visits_df = pd.read_csv(visits_file)
    screening_df = pd.read_csv(screening_file)
    dq_df = pd.read_csv(dq_file)

    _normalize_date_columns(patients_df, visits_df)
    enrich_site_metadata([patients_df, visits_df, screening_df, dq_df])
    return patients_df, visits_df, screening_df, dq_df


def load_active_dataset() -> TrialDataset:
    """Resolve active trial dataset from uploaded state, local CSVs, or generator."""
    uploaded = st.session_state.get("uploaded")
    if uploaded:
        patients_df, visits_df, screening_df, dq_df = uploaded
        return TrialDataset(patients_df, visits_df, screening_df, dq_df, source="uploaded")

    patients_df, visits_df, screening_df, dq_df, loaded_ok = load_csvs()
    if loaded_ok and patients_df is not None:
        return TrialDataset(patients_df, visits_df, screening_df, dq_df, source="csv")

    patients_df, visits_df, screening_df, dq_df = generate_synthetic_data()
    return TrialDataset(patients_df, visits_df, screening_df, dq_df, source="generated")
