"""Patient-level feature engineering from visits and site data quality tables."""

import pandas as pd

from src.config import AGE_BUCKET_MAP, DEFAULT_DROPOUT_THRESHOLD, SITE_CITY


def build_patient_features(
    patients_df: pd.DataFrame,
    visits_df: pd.DataFrame,
    dq_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate visit adherence and site quality metrics per patient."""
    rows = []
    for _, patient in patients_df.iterrows():
        patient_id = patient.PatientPK
        site_id = patient.SiteID
        patient_visits = visits_df[visits_df.PatientPK == patient_id]
        site_dq = dq_df[dq_df.SiteID == site_id]

        total_visits = len(patient_visits)
        missed_visits = int((patient_visits.VisitStatus == "Missed").sum())
        completed_visits = int((patient_visits.VisitStatus == "Completed").sum())
        completed_df = patient_visits[patient_visits.VisitStatus == "Completed"]

        avg_adherence = (
            float(completed_df.MedicationTakenPercent.mean())
            if len(completed_df)
            else 0.0
        )
        site_dq_score = (
            float(site_dq.DataCompletenessPct.mean() * 0.6 + site_dq.TimelinessScore.mean() * 0.4)
            if len(site_dq)
            else 85.0
        )
        diary_missing = (
            int((patient_visits["eDiarySubmitted"] == "N").sum())
            if "eDiarySubmitted" in patient_visits.columns
            else 0
        )
        ae_count = (
            int(patient_visits["AE_Reported"].sum())
            if "AE_Reported" in patient_visits.columns
            else 0
        )

        age_bucket = patient.get("AgeBucket", "31-45")
        sex = patient.get("Sex", "M")

        rows.append(
            {
                "PatientPK": patient_id,
                "SiteID": site_id,
                "SiteName": patient.SiteName,
                "City": patient.get("City", SITE_CITY.get(site_id, "")),
                "AgeBucket": age_bucket,
                "Sex": sex,
                "MissedVisits": missed_visits,
                "CompletedVisits": completed_visits,
                "TotalVisits": total_visits,
                "MissedVisitRate": round(missed_visits / max(total_visits, 1), 4),
                "AvgMedAdherence": round(avg_adherence, 2),
                "DiaryMissingCount": diary_missing,
                "AE_Count": ae_count,
                "SiteDataQualityScore": round(site_dq_score, 2),
                "AgeBucket_Num": AGE_BUCKET_MAP.get(age_bucket, 2),
                "Sex_Num": 1 if sex == "F" else 0,
                "DroppedOut": 1 if missed_visits >= DEFAULT_DROPOUT_THRESHOLD else 0,
            }
        )

    return pd.DataFrame(rows)
