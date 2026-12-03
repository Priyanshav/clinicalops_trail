"""Synthetic clinical trial data generator used when CSV files are absent."""

import numpy as np
import pandas as pd
import streamlit as st

from src.config import AGE_BUCKETS, SITE_CITY, SITE_NAME, SITES


@st.cache_data(show_spinner=False)
def generate_synthetic_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate deterministic simulated clinical trial tables for fallback use."""
    np.random.seed(42)
    site_ids = [site.site_id for site in SITES]
    site_weights = [0.30, 0.25, 0.20, 0.12, 0.13]
    num_patients = 150

    patients = []
    for idx in range(1, num_patients + 1):
        site_id = np.random.choice(site_ids, p=site_weights)
        enrolled_at = pd.Timestamp("2024-02-01") + pd.Timedelta(days=int(np.random.randint(0, 180)))
        is_randomized = np.random.choice([0, 1], p=[0.12, 0.88])
        patients.append(
            {
                "PatientPK": f"PAT{idx:04d}",
                "Sex": np.random.choice(["M", "F"], p=[0.52, 0.48]),
                "AgeBucket": np.random.choice(AGE_BUCKETS, p=[0.15, 0.35, 0.35, 0.15]),
                "EnrollmentDate": enrolled_at,
                "RandomizationDate": (
                    enrolled_at + pd.Timedelta(days=int(np.random.randint(3, 14)))
                    if is_randomized
                    else None
                ),
                "SiteID": site_id,
                "SiteName": SITE_NAME[site_id],
                "City": SITE_CITY[site_id],
            }
        )
    patients_df = pd.DataFrame(patients)

    visit_names = ["Screening", "Baseline", "Week 2", "Week 4", "Week 8", "Week 12", "Week 16", "EOS"]
    visit_rows = []
    for _, patient in patients_df.iterrows():
        base_date = pd.Timestamp(patient.EnrollmentDate)
        for visit_idx, visit_name in enumerate(visit_names):
            scheduled = base_date + pd.Timedelta(days=visit_idx * 14)
            is_missed = np.random.random() < (0.04 + visit_idx * 0.02)
            status = "Missed" if is_missed else np.random.choice(["Completed", "Rescheduled"], p=[0.92, 0.08])
            adherence = (
                round(np.random.uniform(60, 100), 1)
                if status == "Completed"
                else round(np.random.uniform(0, 60), 1)
            )
            visit_rows.append(
                {
                    "PatientPK": patient.PatientPK,
                    "SiteID": patient.SiteID,
                    "SiteName": patient.SiteName,
                    "City": patient.City,
                    "VisitName": visit_name,
                    "ScheduledDate": scheduled,
                    "VisitStatus": status,
                    "MedicationTakenPercent": adherence,
                    "eDiarySubmitted": "Y" if (status == "Completed" and np.random.random() > 0.15) else "N",
                    "AE_Reported": int(np.random.random() < 0.12),
                }
            )
    visits_df = pd.DataFrame(visit_rows)

    failure_reasons = [
        "Exclusion criterion",
        "Prior medication",
        "Age out of range",
        "Consent withdrawn",
        "Lab values",
    ]
    screening_rows = []
    for _ in range(200):
        site_id = np.random.choice(site_ids, p=site_weights)
        result = np.random.choice(["Passed", "Failed"], p=[0.72, 0.28])
        screening_rows.append(
            {
                "PatientPK": f"PAT{np.random.randint(1, num_patients + 1):04d}",
                "SiteID": site_id,
                "SiteName": SITE_NAME[site_id],
                "City": SITE_CITY[site_id],
                "ScreeningDate": pd.Timestamp("2024-01-15") + pd.Timedelta(days=int(np.random.randint(0, 200))),
                "ScreenResult": result,
                "ReasonForFailure": np.random.choice(failure_reasons) if result == "Failed" else "",
            }
        )
    screening_df = pd.DataFrame(screening_rows)

    dq_rows = []
    for site_id in site_ids:
        for day_offset in range(180):
            dq_rows.append(
                {
                    "SiteID": site_id,
                    "SiteName": SITE_NAME[site_id],
                    "City": SITE_CITY[site_id],
                    "Date": pd.Timestamp("2024-01-15") + pd.Timedelta(days=day_offset),
                    "QueryCount": np.random.randint(0, 15),
                    "QueriesOpen": np.random.randint(0, 8),
                    "DataCompletenessPct": round(np.random.uniform(75, 100), 1),
                    "TimelinessScore": round(np.random.uniform(70, 100), 1),
                }
            )
    dq_df = pd.DataFrame(dq_rows)

    return patients_df, visits_df, screening_df, dq_df
