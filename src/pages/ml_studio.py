"""Page 6: ML Model Studio."""

import plotly.express as px
import streamlit as st

from src.config import AGE_BUCKETS, COLORS, MEDIUM_RISK_CUTOFF
from src.data.models import FilteredTrialData
from src.ml.model import ModelTrainingResult, predict_single_patient, score_patients
from src.ui.charts import clean_figure
from src.ui.components import render_page_header, render_section_title


def render(data: FilteredTrialData) -> None:
    """Render the ML Model Studio page."""
    render_page_header(
        eyebrow="Predictive Analytics • Random Forest Pipeline",
        title="🤖 ML Model Studio",
        subtitle="Tune dropout classifier hyperparameters, inspect feature weights, and run what-if simulations",
        badge_text=f"Trees: {st.session_state.n_trees} • Cutoff: {st.session_state.risk_cutoff:.2f}",
    )

    _render_model_settings()

    with st.spinner("Training Random Forest..."):
        result = score_patients(
            data.features,
            n_trees=st.session_state.n_trees,
            dropout_threshold=st.session_state.dropout_threshold,
            risk_cutoff=st.session_state.risk_cutoff,
        )

    if result.pipeline is None:
        st.warning("Not enough positive samples — lower the dropout threshold.")
        st.stop()

    scored_df = result.scored_features
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC AUC", f"{result.roc_auc:.4f}")
    c2.metric("Trees", st.session_state.n_trees)
    c3.metric("Dropout threshold", f"≥{st.session_state.dropout_threshold} missed")
    c4.metric("High-risk count", int((scored_df.RiskTier == "High").sum()))

    st.write("")
    _render_diagnostic_charts(result)
    _render_what_if_predictor(result)

    st.download_button(
        "⬇️ Download scored patients",
        scored_df[
            [
                "PatientPK",
                "SiteName",
                "City",
                "DropoutRiskScore",
                "RiskTier",
                "MissedVisits",
                "AvgMedAdherence",
            ]
        ]
        .to_csv(index=False)
        .encode(),
        "patient_risk_scores.csv",
        "text/csv",
    )


def _render_model_settings() -> None:
    with st.container(border=True):
        col_set, col_run = st.columns([3, 1])
        with col_set:
            render_section_title("Model hyperparameters")
            n_trees = st.slider("Number of trees", 50, 500, st.session_state.n_trees, 50)
            threshold = st.slider(
                "Dropout threshold (missed visits)", 1, 6, st.session_state.dropout_threshold
            )
            risk_cutoff = st.slider("High-risk cutoff", 0.3, 0.9, st.session_state.risk_cutoff, 0.05)

        with col_run:
            st.write("")
            st.write("")
            st.write("")
            if st.button("🚀 Train model", use_container_width=True, type="primary"):
                st.session_state.n_trees = n_trees
                st.session_state.dropout_threshold = threshold
                st.session_state.risk_cutoff = risk_cutoff
                st.rerun()


def _render_diagnostic_charts(result: ModelTrainingResult) -> None:
    col_left, col_right = st.columns(2)

    with col_left:
        with st.container(border=True):
            render_section_title("Feature importance")
            fig = px.bar(
                result.feature_importance.sort_values("Importance"),
                y="Feature",
                x="Importance",
                orientation="h",
                color="Importance",
                color_continuous_scale=["#bfdbfe", COLORS["blue"]],
            )
            fig.update_traces(marker_cornerradius=5)
            fig.update_coloraxes(showscale=False)
            st.plotly_chart(clean_figure(fig, 340), use_container_width=True)

    with col_right:
        with st.container(border=True):
            render_section_title("Risk score distribution")
            fig2 = px.histogram(
                result.scored_features,
                x="DropoutRiskScore",
                nbins=30,
                color_discrete_sequence=[COLORS["purple"]],
            )
            fig2.update_traces(marker_cornerradius=4)
            fig2.add_vline(
                x=MEDIUM_RISK_CUTOFF,
                line_dash="dot",
                line_color=COLORS["amber"],
                annotation_text="Medium threshold",
            )
            fig2.add_vline(
                x=st.session_state.risk_cutoff,
                line_dash="dot",
                line_color=COLORS["red"],
                annotation_text="High threshold",
            )
            st.plotly_chart(clean_figure(fig2, 340), use_container_width=True)


def _render_what_if_predictor(result: ModelTrainingResult) -> None:
    with st.container(border=True):
        render_section_title("What-if predictor — simulate a hypothetical patient")
        col1, col2, col3 = st.columns(3)
        with col1:
            missed = st.number_input("Missed visits", 0, 8, 2)
            completed = st.number_input("Completed visits", 0, 8, 5)
            adherence = st.slider("Avg adherence %", 0.0, 100.0, 75.0, 1.0)
        with col2:
            diary_missing = st.number_input("Diary missing", 0, 8, 1)
            ae_count = st.number_input("Adverse events", 0, 5, 0)
            site_dq = st.slider("Site data quality", 60.0, 100.0, 85.0, 1.0)
        with col3:
            age_bucket = st.selectbox("Age bucket", AGE_BUCKETS, index=1)
            sex = st.selectbox("Sex", ["M", "F"])

        score, tier = predict_single_patient(
            result.pipeline,
            missed_visits=missed,
            completed_visits=completed,
            avg_adherence=adherence,
            diary_missing=diary_missing,
            ae_count=ae_count,
            site_dq_score=site_dq,
            age_bucket=age_bucket,
            sex=sex,
            risk_cutoff=st.session_state.risk_cutoff,
        )
        tier_color = {"High": COLORS["red"], "Medium": COLORS["amber"], "Low": COLORS["green"]}[tier]
        pct = min(max(int(round(score * 100)), 0), 100)

        st.markdown(
            f"""
            <div style="margin-top:14px;padding:18px 22px;border-radius:12px;
                 border:1px solid {tier_color}44;border-left:4px solid {tier_color};
                 background:{tier_color}0d;">
                <div style="display:flex;align-items:center;justify-content:space-between;gap:16px;">
                    <div style="display:flex;align-items:center;gap:18px;">
                        <div style="font-family:'JetBrains Mono',monospace;font-size:38px;
                             font-weight:700;color:{tier_color};line-height:1">{score:.3f}</div>
                        <div>
                            <div style="font-size:17px;font-weight:700;color:{tier_color}">{tier} Dropout Risk</div>
                            <div style="font-size:12px;color:#64748b;margin-top:2px;">
                                Predicted probability based on simulated patient profile
                            </div>
                        </div>
                    </div>
                    <div style="padding:5px 12px;border-radius:999px;background:{tier_color}1a;
                         color:{tier_color};font-size:12px;font-weight:700;">{pct}% Risk Index</div>
                </div>
                <div style="margin-top:12px;height:8px;border-radius:999px;background:#e2e8f0;overflow:hidden;">
                    <div style="width:{pct}%;height:100%;background:{tier_color};border-radius:999px;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
