"""Application configuration, constants, site metadata, and theme tokens."""

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


@dataclass(frozen=True)
class SiteMetadata:
    """Static metadata for a clinical trial site."""

    site_id: str
    name: str
    city: str
    region: str
    principal_investigator: str
    target_enrollment: int


SITES: tuple[SiteMetadata, ...] = (
    SiteMetadata("SITE001", "AIIMS Delhi", "Delhi", "North India", "Dr. Sharma", 30),
    SiteMetadata("SITE002", "KEM Hospital Mumbai", "Mumbai", "West India", "Dr. Patil", 25),
    SiteMetadata("SITE003", "Apollo Chennai", "Chennai", "South India", "Dr. Rajan", 20),
    SiteMetadata("SITE004", "PGIMER Chandigarh", "Chandigarh", "North India", "Dr. Mehta", 15),
    SiteMetadata("SITE005", "Manipal Bengaluru", "Bengaluru", "South India", "Dr. Nair", 22),
)

SITE_NAME: dict[str, str] = {site.site_id: site.name for site in SITES}
SITE_CITY: dict[str, str] = {site.site_id: site.city for site in SITES}
SITE_TARGET: dict[str, int] = {site.site_id: site.target_enrollment for site in SITES}

COLORS: dict[str, str] = {
    "blue": "#2563eb",
    "green": "#059669",
    "amber": "#d97706",
    "red": "#e11d48",
    "purple": "#7c3aed",
    "teal": "#0891b2",
    "slate": "#475569",
}

PLOT_BASE_LAYOUT: dict[str, object] = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"family": "Plus Jakarta Sans, Inter, sans-serif", "size": 12, "color": "#334155"},
    "margin": {"t": 20, "b": 20, "l": 8, "r": 8},
    "hoverlabel": {
        "bgcolor": "#0f172a",
        "bordercolor": "#1e293b",
        "font": {"family": "Plus Jakarta Sans, Inter, sans-serif", "size": 12, "color": "#f8fafc"},
    },
}

AGE_BUCKETS: list[str] = ["18-30", "31-45", "46-60", "60+"]
AGE_BUCKET_MAP: dict[str, int] = {bucket: idx + 1 for idx, bucket in enumerate(AGE_BUCKETS)}

ML_FEATURES: list[str] = [
    "MissedVisits",
    "CompletedVisits",
    "AvgMedAdherence",
    "DiaryMissingCount",
    "AE_Count",
    "SiteDataQualityScore",
    "AgeBucket_Num",
    "Sex_Num",
    "MissedVisitRate",
]

DEFAULT_N_TREES: int = 200
DEFAULT_DROPOUT_THRESHOLD: int = 3
DEFAULT_RISK_CUTOFF: float = 0.6
MEDIUM_RISK_CUTOFF: float = 0.3

PAGE_OPTIONS: list[str] = [
    "📊  Enrollment Overview",
    "🔻  Recruitment Funnel",
    "🏆  Site Leaderboard",
    "⚠️  Patient Risk",
    "🔍  Patient Explorer",
    "🤖  ML Model Studio",
    "📁  Data Manager",
]

DATA_SOURCE_LABELS: dict[str, str] = {
    "csv": "📂 CSV files",
    "generated": "🔧 Generated",
    "uploaded": "📤 Uploaded",
}
