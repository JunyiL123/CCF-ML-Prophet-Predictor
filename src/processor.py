"""Align calendars and attach predicted rows."""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd

logger = logging.getLogger(__name__)


def preprocess_data(all_data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Intersect dates across products so Markowitz sees a common calendar."""
    if not all_data:
        return {}

    normalised: dict[str, pd.DataFrame] = {}
    for product, df in all_data.items():
        copy = df.copy()
        copy.index = pd.to_datetime(copy.index).date
        normalised[product] = copy

    common = sorted(set.intersection(*(set(df.index) for df in normalised.values())))
    if not common:
        logger.warning("No common dates across products")
        return {}

    logger.info("Aligned %d common trading days", len(common))
    return {product: df.loc[common] for product, df in normalised.items()}


def next_calendar_day(last: date) -> date:
    return last + timedelta(days=1)


def append_predictions(
    portfolio_data: dict[str, pd.DataFrame],
    predictions: dict[str, float],
    predicted_returns: dict[str, float],
) -> dict[str, pd.DataFrame]:
    """Append one predicted row per product (for logging / optional charts)."""
    updated: dict[str, pd.DataFrame] = {}
    for product, df in portfolio_data.items():
        copy = df.copy()
        pred_date = next_calendar_day(copy.index[-1])
        new_row = pd.DataFrame(
            {"Price": [predictions[product]], "Returns": [predicted_returns[product]]},
            index=[pred_date],
        )
        updated[product] = pd.concat([copy, new_row])
    return updated
