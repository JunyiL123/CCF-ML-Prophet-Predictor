"""Prophet one-step-ahead price forecasts with CN exchange holidays."""

from __future__ import annotations

import logging
from datetime import date

import holidays as hol_lib
import pandas as pd
from prophet import Prophet

from .settings import PROPHET_PARAMS

logger = logging.getLogger(__name__)

# Quiet Stan / cmdstan chatter during batch fits
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


def _cn_holidays(start_year: int, end_year: int) -> pd.DataFrame:
    """China public holidays as Prophet holiday frame (proxy for CN futures calendar)."""
    years = list(range(start_year, end_year + 1))
    cn = hol_lib.country_holidays("CN", years=years)
    rows: list[dict] = []
    for day, name in sorted(cn.items()):
        label = str(name).lower().replace(" ", "_").replace("'", "")
        rows.append(
            {
                "holiday": label,
                "ds": pd.Timestamp(day),
                "lower_window": -1,
                "upper_window": 1,
            }
        )
    if not rows:
        return pd.DataFrame(columns=["holiday", "ds", "lower_window", "upper_window"])
    return pd.DataFrame(rows).drop_duplicates(subset=["holiday", "ds"]).sort_values("ds")


class ProphetModel:
    """Fit Prophet per price series and predict the next calendar day."""

    def __init__(self) -> None:
        self.model: Prophet | None = None

    def fit(self, price_series: pd.Series) -> ProphetModel:
        df = pd.DataFrame(
            {
                "ds": pd.to_datetime(price_series.index),
                "y": price_series.astype(float).values,
            }
        )
        start_year = int(pd.to_datetime(price_series.index.min()).year)
        end_year = int(pd.to_datetime(price_series.index.max()).year)
        holidays = _cn_holidays(start_year - 1, end_year + 1)

        params = dict(PROPHET_PARAMS)
        if not holidays.empty:
            params["holidays"] = holidays
            logger.info("Prophet using %d CN holiday rows", len(holidays))

        # Quiet Stan logs
        self.model = Prophet(**params)
        self.model.fit(df)
        return self

    def predict_next(self, price_series: pd.Series) -> float:
        self.fit(price_series)
        last_date = pd.to_datetime(price_series.index[-1])
        future = pd.DataFrame({"ds": [last_date + pd.Timedelta(days=1)]})
        if self.model is None:
            raise RuntimeError("Model not fitted")
        forecast = self.model.predict(future)
        return float(forecast["yhat"].iloc[0])

    def predict_for_products(
        self,
        portfolio_data: dict[str, pd.DataFrame],
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        predictions: dict[str, float] = {}
        predicted_returns: dict[str, float] = {}
        current_prices: dict[str, float] = {}

        for product, df in portfolio_data.items():
            current = float(df["Price"].iloc[-1])
            current_prices[product] = current
            pred = self.predict_next(df["Price"])
            predictions[product] = pred
            predicted_returns[product] = (pred - current) / current if current else 0.0
            logger.info(
                "%s: price=%.4f → yhat=%.4f (ret=%.4f%%)",
                product,
                current,
                pred,
                predicted_returns[product] * 100,
            )

        return predictions, predicted_returns, current_prices
