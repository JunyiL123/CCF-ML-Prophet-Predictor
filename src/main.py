"""CLI: Prophet forecasts + Markowitz weights for CN futures panel."""

from __future__ import annotations

import json
import logging
import sys
from datetime import date
from typing import Any

import pandas as pd

from .extractor import extract_data
from .model import ProphetModel
from .optimiser import equal_weight, min_variance_weights, optimize_prophet_markowitz
from .processor import append_predictions, preprocess_data
from .settings import END_DATE, OUTPUT_DIR, PRODUCTS, START_DATE

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_optimisation(
    products: tuple[str, ...] = PRODUCTS,
    start_date: str = START_DATE,
    end_date: str | None = END_DATE,
) -> dict[str, Any]:
    logger.info("Extracting panel for %s", products)
    raw = extract_data(products=products, start_date=start_date, end_date=end_date)
    if not raw:
        logger.error("No data extracted")
        return {}

    portfolio = preprocess_data(raw)
    if not portfolio:
        return {}

    as_of = portfolio[next(iter(portfolio))].index[-1]
    logger.info("As-of date: %s", as_of)

    model = ProphetModel()
    predictions, predicted_returns, current_prices = model.predict_for_products(portfolio)

    prophet_w = optimize_prophet_markowitz(portfolio, predicted_returns)
    eq_w = equal_weight(list(portfolio.keys()))
    mv_w = min_variance_weights(portfolio)

    _ = append_predictions(portfolio, predictions, predicted_returns)

    return {
        "date": as_of.isoformat() if isinstance(as_of, date) else str(as_of),
        "prediction_date": (pd.Timestamp(as_of) + pd.Timedelta(days=1)).date().isoformat(),
        "current_prices": current_prices,
        "predictions": predictions,
        "predicted_returns": predicted_returns,
        "weights_prophet_markowitz": prophet_w,
        "weights_equal": eq_w,
        "weights_min_variance": mv_w,
    }


def _print_result(result: dict[str, Any]) -> None:
    print("\n=== CN Futures Prophet + Markowitz ===")
    print(f"As of: {result['date']}  → predict: {result['prediction_date']}")
    print("\nPredicted returns:")
    for p, r in result["predicted_returns"].items():
        print(
            f"  {p:4s}  {r*100:+.3f}%   "
            f"(price {result['current_prices'][p]:.2f} → {result['predictions'][p]:.2f})"
        )
    print("\nWeights (Prophet–Markowitz):")
    for p, w in result["weights_prophet_markowitz"].items():
        print(f"  {p:4s}  {w*100:6.2f}%")
    print("\nWeights (equal):")
    for p, w in result["weights_equal"].items():
        print(f"  {p:4s}  {w*100:6.2f}%")
    print("\nWeights (min-variance):")
    for p, w in result["weights_min_variance"].items():
        print(f"  {p:4s}  {w*100:6.2f}%")


def main() -> None:
    try:
        result = run_optimisation()
        if not result:
            sys.exit(1)
        _print_result(result)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUTPUT_DIR / "latest_optimisation.json"
        serialisable = {
            k: (
                {kk: float(vv) for kk, vv in v.items()}
                if isinstance(v, dict) and v and isinstance(next(iter(v.values())), (float, int))
                else v
            )
            for k, v in result.items()
        }
        out.write_text(json.dumps(serialisable, indent=2), encoding="utf-8")
        print(f"\nSaved {out}")
    except Exception as exc:
        logger.exception("Optimisation failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
