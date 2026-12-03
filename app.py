"""ClinicalOps India — Streamlit application entrypoint and page router."""

from typing import Callable
import warnings

import numpy as np
import streamlit as st

st.set_page_config(
    page_title="ClinicalOps India",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.config import PAGE_OPTIONS
from src.data.filters import filter_trial_data
from src.data.loader import load_active_dataset
from src.data.models import FilteredTrialData
from src.ml.features import build_patient_features
from src.pages import (
    data_manager,
    enrollment,
    funnel,
    leaderboard,
    ml_studio,
    patient_explorer,
    patient_risk,
)
from src.state import init_session_state
from src.ui.sidebar import render_sidebar
from src.ui.styles import inject_custom_styles

warnings.filterwarnings("ignore")
np.random.seed(42)

PAGE_RENDERERS: dict[str, Callable[[FilteredTrialData], None]] = {
    PAGE_OPTIONS[0]: enrollment.render,
    PAGE_OPTIONS[1]: funnel.render,
    PAGE_OPTIONS[2]: leaderboard.render,
    PAGE_OPTIONS[3]: patient_risk.render,
    PAGE_OPTIONS[4]: patient_explorer.render,
    PAGE_OPTIONS[5]: ml_studio.render,
    PAGE_OPTIONS[6]: data_manager.render,
}


def main() -> None:
    """Initialize application state, load and filter trial data, and render selected page."""
    inject_custom_styles()
    init_session_state()

    dataset = load_active_dataset()
    features_df = build_patient_features(dataset.patients, dataset.visits, dataset.data_quality)

    selection = render_sidebar(dataset.patients, dataset.visits, dataset.source)
    filtered_data = filter_trial_data(
        dataset=dataset,
        features_df=features_df,
        selected_sites=selection.selected_sites,
        selected_sex=selection.selected_sex,
    )

    renderer = PAGE_RENDERERS[selection.page]
    renderer(filtered_data)


if __name__ == "__main__":
    main()
