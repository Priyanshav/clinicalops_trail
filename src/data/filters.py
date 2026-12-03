"""Dataset filtering helpers based on active sidebar selections."""

import pandas as pd

from src.data.models import FilteredTrialData, TrialDataset


def filter_trial_data(
    dataset: TrialDataset,
    features_df: pd.DataFrame,
    selected_sites: list[str],
    selected_sex: list[str],
) -> FilteredTrialData:
    """Filter all trial tables and engineered features by site and sex."""
    filtered_patients = dataset.patients[
        dataset.patients["SiteName"].isin(selected_sites)
        & dataset.patients["Sex"].isin(selected_sex)
    ]
    active_site_ids = filtered_patients["SiteID"].unique()

    return FilteredTrialData(
        patients=filtered_patients,
        visits=dataset.visits[dataset.visits["SiteID"].isin(active_site_ids)],
        screening=dataset.screening[dataset.screening["SiteName"].isin(selected_sites)],
        data_quality=dataset.data_quality[dataset.data_quality["SiteID"].isin(active_site_ids)],
        features=features_df[features_df["SiteID"].isin(active_site_ids)].copy(),
        selected_sites=selected_sites,
    )
