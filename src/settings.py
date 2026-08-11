"""Settings for CN futures Prophet + Markowitz demo."""

from __future__ import annotations

from pathlib import Path

# Package / workspace paths
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PACKAGE_ROOT.parent
OUTPUT_DIR = PACKAGE_ROOT / "output"
DEFAULT_PANEL_CSV = OUTPUT_DIR / "daily_panel.csv"

# Folder name is Chinese "data" (UTF-8); use escapes so source stays ASCII-safe
_DATA = "\u6570\u636e"
BIN2 = WORKSPACE_ROOT / _DATA / "bin 2"
BIN_NEW = WORKSPACE_ROOT / _DATA / "bin new"
ROLL_REPORT = WORKSPACE_ROOT / _DATA / "report" / "master_contract_report.csv"

# Universe (time-series per product; N=4)
PRODUCTS: tuple[str, ...] = ("p", "rb", "jm", "ru")

# Date window (YYYY-MM-DD); None end = last available panel date
START_DATE = "2022-01-04"
END_DATE: str | None = None

# Markowitz
MINIMUM_ALLOCATION = 0.05
MAXIMUM_ALLOCATION = 1.0
RISK_AVERSION = 5.0
COV_LOOKBACK_DAYS = 252

# Prophet
PROPHET_PARAMS = {
    "yearly_seasonality": True,
    "weekly_seasonality": True,
    "daily_seasonality": False,
}

# Walk-forward sanity
WALKFORWARD_MIN_TRAIN = 252
WALKFORWARD_STEP = 20
WALKFORWARD_MAX_STEPS = 40
