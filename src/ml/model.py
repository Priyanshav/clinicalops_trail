"""Random Forest dropout model training, evaluation, and patient scoring."""

from dataclasses import dataclass
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import AGE_BUCKET_MAP, MEDIUM_RISK_CUTOFF, ML_FEATURES


@dataclass(frozen=True)
class ModelTrainingResult:
    """Trained ML pipeline along with evaluation metrics and scored patients."""

    pipeline: Pipeline | None
    roc_auc: float
    feature_importance: pd.DataFrame
    scored_features: pd.DataFrame


def train_random_forest(
    features_df: pd.DataFrame,
    n_trees: int = 200,
    dropout_threshold: int = 3,
) -> tuple[Pipeline | None, float, pd.DataFrame, pd.DataFrame]:
    """Train a balanced Random Forest classifier for patient dropout risk."""
    df = features_df.copy()
    df["DroppedOut"] = (df["MissedVisits"] >= dropout_threshold).astype(int)

    X = df[ML_FEATURES]
    y = df["DroppedOut"]
    if y.nunique() < 2 or len(X) < 10:
        return None, 0.0, pd.DataFrame(), df

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    pipeline = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=n_trees,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    roc_auc = round(float(roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])), 4)
    feature_importance = pd.DataFrame(
        {
            "Feature": ML_FEATURES,
            "Importance": pipeline.named_steps["clf"].feature_importances_,
        }
    ).sort_values("Importance", ascending=False)

    return pipeline, roc_auc, feature_importance, df


def score_patients(
    features_df: pd.DataFrame,
    n_trees: int,
    dropout_threshold: int,
    risk_cutoff: float,
) -> ModelTrainingResult:
    """Train the dropout model and attach DropoutRiskScore and RiskTier columns."""
    pipeline, roc_auc, feature_importance, scored_df = train_random_forest(
        features_df, n_trees=n_trees, dropout_threshold=dropout_threshold
    )

    if pipeline is not None:
        scores = pipeline.predict_proba(scored_df[ML_FEATURES])[:, 1]
        scored_df["DropoutRiskScore"] = scores.round(4)
        scored_df["RiskTier"] = pd.cut(
            scored_df["DropoutRiskScore"],
            bins=[0, MEDIUM_RISK_CUTOFF, risk_cutoff, 1.001],
            labels=["Low", "Medium", "High"],
            right=False,
        )
    else:
        scored_df["DropoutRiskScore"] = 0.0
        scored_df["RiskTier"] = "Low"

    return ModelTrainingResult(
        pipeline=pipeline,
        roc_auc=roc_auc,
        feature_importance=feature_importance,
        scored_features=scored_df,
    )


def classify_risk_tier(score: float, risk_cutoff: float) -> str:
    """Map a continuous probability score to Low, Medium, or High risk tier."""
    if score >= risk_cutoff:
        return "High"
    if score >= MEDIUM_RISK_CUTOFF:
        return "Medium"
    return "Low"


def predict_single_patient(
    pipeline: Pipeline,
    *,
    missed_visits: int,
    completed_visits: int,
    avg_adherence: float,
    diary_missing: int,
    ae_count: int,
    site_dq_score: float,
    age_bucket: str,
    sex: str,
    risk_cutoff: float,
) -> tuple[float, str]:
    """Run what-if dropout risk prediction for a single hypothetical patient."""
    total_visits = missed_visits + completed_visits
    input_df = pd.DataFrame(
        [
            {
                "MissedVisits": missed_visits,
                "CompletedVisits": completed_visits,
                "AvgMedAdherence": avg_adherence,
                "DiaryMissingCount": diary_missing,
                "AE_Count": ae_count,
                "SiteDataQualityScore": site_dq_score,
                "AgeBucket_Num": AGE_BUCKET_MAP[age_bucket],
                "Sex_Num": 1 if sex == "F" else 0,
                "MissedVisitRate": round(missed_visits / max(total_visits, 1), 4),
            }
        ]
    )
    score = float(pipeline.predict_proba(input_df)[0, 1])
    return score, classify_risk_tier(score, risk_cutoff)
