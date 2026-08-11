"""Walk-forward one-step Prophet return accuracy (sanity, not an edge claim)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .extractor import extract_data
from .model import ProphetModel
from .processor import preprocess_data
from .settings import (
    OUTPUT_DIR,
    PRODUCTS,
    START_DATE,
    WALKFORWARD_MAX_STEPS,
    WALKFORWARD_MIN_TRAIN,
    WALKFORWARD_STEP,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def walkforward_evaluate(
    products: tuple[str, ...] = PRODUCTS,
    min_train: int = WALKFORWARD_MIN_TRAIN,
    step: int = WALKFORWARD_STEP,
    max_steps: int = WALKFORWARD_MAX_STEPS,
) -> pd.DataFrame:
    raw = extract_data(products=products, start_date=START_DATE, end_date=None)
    portfolio = preprocess_data(raw)
    if not portfolio:
        raise RuntimeError("No aligned portfolio data")

    # Common index
    dates = list(portfolio[next(iter(portfolio))].index)
    n = len(dates)
    if n <= min_train + 1:
        raise RuntimeError(f"Need > {min_train}+1 days; have {n}")

    model = ProphetModel()
    rows: list[dict] = []
    # End indices where we predict the next day's return
    end_idxs = list(range(min_train, n - 1, step))[:max_steps]
    logger.info("Walk-forward: %d origin dates (min_train=%d, step=%d)", len(end_idxs), min_train, step)

    for i, end_i in enumerate(end_idxs):
        as_of = dates[end_i - 1]
        next_day = dates[end_i]
        logger.info("[%d/%d] as_of=%s → next=%s", i + 1, len(end_idxs), as_of, next_day)
        for product, df in portfolio.items():
            hist = df.loc[:as_of]
            if len(hist) < min_train:
                continue
            try:
                # Suppress Prophet verbose logs during batch
                pred_price = model.predict_next(hist["Price"])
            except Exception as exc:
                logger.warning("%s @ %s failed: %s", product, as_of, exc)
                continue
            cur = float(hist["Price"].iloc[-1])
            pred_ret = (pred_price - cur) / cur if cur else 0.0
            actual_ret = float(df.loc[next_day, "Returns"])
            naive_ret = float(hist["Returns"].iloc[-1])  # previous day return
            rows.append(
                {
                    "as_of": as_of,
                    "next_day": next_day,
                    "product": product,
                    "pred_ret": pred_ret,
                    "actual_ret": actual_ret,
                    "naive_ret": naive_ret,
                    "abs_err": abs(pred_ret - actual_ret),
                    "naive_abs_err": abs(naive_ret - actual_ret),
                    "sign_hit": int(np.sign(pred_ret) == np.sign(actual_ret) and actual_ret != 0),
                    "naive_sign_hit": int(np.sign(naive_ret) == np.sign(actual_ret) and actual_ret != 0),
                }
            )

    return pd.DataFrame(rows)


def summarise(detail: pd.DataFrame) -> pd.DataFrame:
    if detail.empty:
        return detail
    rows = []
    for product, g in detail.groupby("product"):
        rows.append(
            {
                "product": product,
                "n": len(g),
                "mae": g["abs_err"].mean(),
                "naive_mae": g["naive_abs_err"].mean(),
                "sign_hit_rate": g["sign_hit"].mean(),
                "naive_sign_hit_rate": g["naive_sign_hit"].mean(),
                "mae_vs_naive": g["abs_err"].mean() - g["naive_abs_err"].mean(),
            }
        )
    overall = {
        "product": "ALL",
        "n": len(detail),
        "mae": detail["abs_err"].mean(),
        "naive_mae": detail["naive_abs_err"].mean(),
        "sign_hit_rate": detail["sign_hit"].mean(),
        "naive_sign_hit_rate": detail["naive_sign_hit"].mean(),
        "mae_vs_naive": detail["abs_err"].mean() - detail["naive_abs_err"].mean(),
    }
    rows.append(overall)
    return pd.DataFrame(rows)


def main() -> None:
    try:
        detail = walkforward_evaluate()
        summary = summarise(detail)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        detail_path = OUTPUT_DIR / "walkforward_detail.csv"
        summary_path = OUTPUT_DIR / "walkforward_summary.csv"
        detail.to_csv(detail_path, index=False)
        summary.to_csv(summary_path, index=False)
        print("\n=== Walk-forward summary (Prophet vs naive last-return) ===")
        print(summary.to_string(index=False))
        print(f"\nSaved {detail_path}")
        print(f"Saved {summary_path}")
        print(
            "\nNote: this is a sanity check, not an edge claim. "
            "MAE_vs_naive < 0 would mean Prophet beats persistence on avg abs error."
        )
    except Exception as exc:
        logger.exception("Walk-forward failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
