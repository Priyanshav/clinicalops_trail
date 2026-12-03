"""Typed data containers passed across data, ML, and presentation layers."""

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class TrialDataset:
    """Raw clinical trial tables and their active source identifier."""

    patients: pd.DataFrame
    visits: pd.DataFrame
    screening: pd.DataFrame
    data_quality: pd.DataFrame
    source: str


@dataclass(frozen=True)
class FilteredTrialData:
    """Site- and demographic-filtered trial tables plus engineered features."""

    patients: pd.DataFrame
    visits: pd.DataFrame
    screening: pd.DataFrame
    data_quality: pd.DataFrame
    features: pd.DataFrame
    selected_sites: list[str]
