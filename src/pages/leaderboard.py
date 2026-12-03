"""Page 3: Site Leaderboard."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS, SITE_CITY, SITE_TARGET
from src.data.models import FilteredTrialData
from src.ui.charts import clean_figure
from src.ui.components import render_page_header, render_section_title


def render(data: FilteredTrialData) -> None:
    """Render the Site Leaderboard page."""
    table = _build_leaderboard_table(data.patients, data.data_quality)

    top_badge = f"Leader: {table.iloc[0].SiteName}" if len(table) else "No Active Sites"
    render_page_header(
        eyebrow="Site Performance • Benchmarking",
        title="🏆 Site Leaderboard",
        subtitle="Site rankings across enrollment targets, EDC data quality, and open queries",
        badge_text=top_badge,
    )

    if len(table):
        c1, c2, c3 = st.columns(3)
        c1.metric("Top Site", table.iloc[0].SiteName, f"{table.iloc[0].Enrolled} enrolled")
        best_dq = table.sort_values("DataQualityScore", ascending=False).iloc[0]
        c2.metric("Best Quality", best_dq.SiteName, f"{best_dq.DataQualityScore:.1f}")
        most_queries = table.sort_values("Open Queries", ascending=False).iloc[0]
        c3.metric(
            "Most Queries",
            most_queries.SiteName,
            f"{most_queries['Open Queries']:.1f} avg",
            delta_color="inverse",
        )

    st.write("")
    with st.container(border=True):
        render_section_title("Site performance matrix", f"{len(table)} sites")
        display_df = table[
            [
                "Rank",
                "SiteName",
                "City",
                "Enrolled",
                "Target",
                "Pct Complete",
                "Randomized",
                "DataQualityScore",
                "Open Queries",
            ]
        ].rename(
            columns={
                "SiteName": "Site",
                "DataQualityScore": "DQ Score",
                "Pct Complete": "% Complete",
            }
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "% Complete": st.column_config.ProgressColumn(
                    min_value=0, max_value=100, format="%.1f%%"
                ),
                "DQ Score": st.column_config.ProgressColumn(
                    min_value=60, max_value=100, format="%.1f"
                ),
            },
        )
        st.download_button(
            "⬇️ Download leaderboard",
            display_df.to_csv(index=False).encode(),
            "site_leaderboard.csv",
            "text/csv",
        )

    _render_leaderboard_charts(table)


def _build_leaderboard_table(patients: pd.DataFrame, data_quality: pd.DataFrame) -> pd.DataFrame:
    """Aggregate enrollment, randomization, and data quality per site."""
    dq_agg = (
        data_quality.groupby(["SiteID", "SiteName"])
        .agg(
            DQScore=("DataCompletenessPct", "mean"),
            Timeliness=("TimelinessScore", "mean"),
            OpenQueries=("QueriesOpen", "mean"),
        )
        .reset_index()
    )
    dq_agg["DataQualityScore"] = (dq_agg.DQScore * 0.6 + dq_agg.Timeliness * 0.4).round(1)

    enrolled = patients.groupby(["SiteID", "SiteName"]).size().reset_index(name="Enrolled")
    randomized = (
        patients[patients.RandomizationDate.notna()]
        .groupby("SiteID")
        .size()
        .reset_index(name="Randomized")
        if "RandomizationDate" in patients.columns
        else pd.DataFrame(columns=["SiteID", "Randomized"])
    )

    table = enrolled.merge(randomized, on="SiteID", how="left").merge(
        dq_agg, on=["SiteID", "SiteName"]
    )
    table["Randomized"] = table.get("Randomized", 0).fillna(0).astype(int)
    table["Target"] = table.SiteID.map(SITE_TARGET)
    table["City"] = table.SiteID.map(SITE_CITY)
    table["Pct Complete"] = (table.Enrolled / table.Target * 100).round(1)
    table["Open Queries"] = table.OpenQueries.round(1)
    table = table.sort_values("Enrolled", ascending=False).reset_index(drop=True)
    table.insert(0, "Rank", range(1, len(table) + 1))
    return table


def _render_leaderboard_charts(table: pd.DataFrame) -> None:
    col_left, col_right = st.columns(2)

    with col_left:
        with st.container(border=True):
            render_section_title("Enrollment vs target by site")
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    name="Enrolled",
                    x=table.SiteName,
                    y=table.Enrolled,
                    marker_color=COLORS["blue"],
                    marker_cornerradius=5,
                )
            )
            fig.add_trace(
                go.Bar(
                    name="Target",
                    x=table.SiteName,
                    y=table.Target,
                    marker_color="#e2e8f0",
                    marker_cornerradius=5,
                )
            )
            fig.update_layout(
                barmode="overlay",
                showlegend=True,
                legend=dict(orientation="h", y=1.12, font=dict(size=11)),
            )
            st.plotly_chart(clean_figure(fig, 280), use_container_width=True)

    with col_right:
        with st.container(border=True):
            render_section_title("Data quality score")
            fig2 = px.bar(
                table.sort_values("DataQualityScore"),
                y="SiteName",
                x="DataQualityScore",
                orientation="h",
                color="DataQualityScore",
                color_continuous_scale=[COLORS["red"], COLORS["amber"], COLORS["green"]],
                range_color=[70, 100],
            )
            fig2.update_traces(marker_cornerradius=5)
            fig2.update_coloraxes(showscale=False)
            fig2.update_layout(yaxis_title="", xaxis=dict(range=[60, 100]))
            st.plotly_chart(clean_figure(fig2, 280), use_container_width=True)
