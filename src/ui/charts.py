"""Plotly figure formatting helpers."""

import plotly.graph_objects as go

from src.config import PLOT_BASE_LAYOUT


def clean_figure(fig: go.Figure, height: int = 300) -> go.Figure:
    """Apply consistent transparent background, typography, and subtle gridlines."""
    fig.update_layout(
        height=height,
        **PLOT_BASE_LAYOUT,
        xaxis=dict(gridcolor="#f1f5f9", zerolinecolor="#e2e8f0"),
        yaxis=dict(gridcolor="#f1f5f9", zerolinecolor="#e2e8f0"),
    )
    return fig
