"""Streamlit session state initialization and helpers."""

from typing import Any
import streamlit as st

from src.config import (
    DEFAULT_DROPOUT_THRESHOLD,
    DEFAULT_N_TREES,
    DEFAULT_RISK_CUTOFF,
)


def init_session_state() -> None:
    """Ensure all required keys exist in Streamlit session_state."""
    defaults: dict[str, Any] = {
        "notes": {},
        "flagged": set(),
        "n_trees": DEFAULT_N_TREES,
        "dropout_threshold": DEFAULT_DROPOUT_THRESHOLD,
        "risk_cutoff": DEFAULT_RISK_CUTOFF,
        "uploaded": None,
    }
    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value
