"""Load daily panel into per-product Price/Returns frames (replaces yfinance)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .settings import DEFAULT_PANEL_CSV, END_DATE, PRODUCTS, START_DATE

logger = logging.getLogger(__name__)


def _filter_dates(df: pd.DataFrame, start_date: str, end_date: str | None) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    start = pd.Timestamp(start_date)
    out = out[out["date"] >= start]
    if end_date:
        out = out[out["date"] <= pd.Timestamp(end_date)]
    return out


def extract_data(
    products: tuple[str, ...] = PRODUCTS,
    panel_csv: Path = DEFAULT_PANEL_CSV,
    start_date: str = START_DATE,
    end_date: str | None = END_DATE,
) -> dict[str, pd.DataFrame]:
    """
    Load panel CSV and return {product: DataFrame(Price, Returns) indexed by date}.
    """
    if not panel_csv.exists():
        raise FileNotFoundError(
            f"Daily panel not found: {panel_csv}. Run: python scripts/build_daily_panel.py"
        )

    raw = pd.read_csv(panel_csv)
    raw = _filter_dates(raw, start_date, end_date)

    all_data: dict[str, pd.DataFrame] = {}
    for product in products:
        sub = raw[raw["product"] == product].sort_values("date")
        if sub.empty:
            logger.warning("No rows for product %s", product)
            continue
        df = pd.DataFrame(
            {
                "Price": sub["price"].astype(float).values,
                "Returns": sub["price"].astype(float).pct_change().values,
            },
            index=pd.to_datetime(sub["date"]).dt.date,
        )
        df.index.name = "Date"
        df = df.dropna()
        if df.empty:
            logger.warning("Empty series after returns for %s", product)
            continue
        all_data[product] = df
        logger.info("%s: %d trading days (%s → %s)", product, len(df), df.index[0], df.index[-1])

    return all_data
