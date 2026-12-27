"""Shared helpers: project root, frozen config loading, week-index <-> date conversion."""
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> dict:
    """Load configs/config.yaml (the frozen methodology parameters)."""
    with open(path or ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def week_start(week_index: int, cfg: dict | None = None) -> pd.Timestamp:
    """Sunday that starts project week `week_index` (week 1 = 2023-02-26)."""
    cfg = cfg or load_config()
    return pd.Timestamp(cfg["calendar"]["first_week_start"]) + pd.Timedelta(weeks=week_index - 1)


def week_index(date, cfg: dict | None = None) -> int:
    """Project week index (Sunday-Saturday weeks) of a calendar date."""
    cfg = cfg or load_config()
    d = pd.Timestamp(date).normalize()
    return int((d - pd.Timestamp(cfg["calendar"]["first_week_start"])).days // 7 + 1)
