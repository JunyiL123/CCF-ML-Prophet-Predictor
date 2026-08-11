#!/usr/bin/env python3
"""Day-by-day Prophet accuracy through 2023 (expanding window, one-step ahead)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.extractor import extract_data  # noqa: E402
from src.model import ProphetModel  # noqa: E402
from src.processor import preprocess_data  # noqa: E402
from src.settings import DEFAULT_PANEL_CSV, OUTPUT_DIR, PRODUCTS, START_DATE  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def run_day_by_day(
    year: int = 2023,
    min_train: int = 60,
    products: tuple[str, ...] = PRODUCTS,
    history_start: str = START_DATE,
) -> pd.DataFrame:
    """
    For each trading day T in `year` (with enough history):
      train Prophet on prices with date <= T (history from history_start),
      predict next trading day's return, compare to actual.
    """
    raw = extract_data(
        products=products,
        panel_csv=DEFAULT_PANEL_CSV,
        start_date=history_start,
        end_date=None,
    )
    portfolio = preprocess_data(raw)
    if not portfolio:
        raise RuntimeError("No aligned portfolio")

    dates = list(portfolio[next(iter(portfolio))].index)
    # Indices i where dates[i] is in year and dates[i+1] exists (predict next)
    origins: list[int] = []
    for i in range(len(dates) - 1):
        d = dates[i]
        if d.year != year:
            continue
        if i + 1 < min_train:
            # need enough rows in the series (index position)
            pass
        # history length up to i inclusive
        if i + 1 < min_train:
            continue
        origins.append(i)

    # Filter: len(hist) = i+1 >= min_train
    origins = [i for i in origins if (i + 1) >= min_train]
    logger.info(
        "Day-by-day %s: %d origin days (min_train=%d, history_start=%s)",
        year,
        len(origins),
        min_train,
        history_start,
    )

    model = ProphetModel()
    rows: list[dict] = []

    for k, i in enumerate(origins):
        as_of = dates[i]
        next_day = dates[i + 1]
        if (k + 1) % 20 == 0 or k == 0:
            logger.info("[%d/%d] as_of=%s → %s", k + 1, len(origins), as_of, next_day)

        for product, df in portfolio.items():
            hist = df.loc[:as_of]
            if len(hist) < min_train:
                continue
            try:
                pred_price = model.predict_next(hist["Price"])
            except Exception as exc:
                logger.warning("%s @ %s failed: %s", product, as_of, exc)
                continue
            cur = float(hist["Price"].iloc[-1])
            pred_ret = (pred_price - cur) / cur if cur else 0.0
            actual_ret = float(df.loc[next_day, "Returns"])
            naive_ret = float(hist["Returns"].iloc[-1])
            rows.append(
                {
                    "as_of": as_of.isoformat(),
                    "next_day": next_day.isoformat(),
                    "year": year,
                    "month": as_of.month,
                    "product": product,
                    "pred_price": pred_price,
                    "actual_price": float(df.loc[next_day, "Price"]),
                    "pred_ret": pred_ret,
                    "actual_ret": actual_ret,
                    "naive_ret": naive_ret,
                    "abs_err": abs(pred_ret - actual_ret),
                    "naive_abs_err": abs(naive_ret - actual_ret),
                    "price_abs_err": abs(pred_price - float(df.loc[next_day, "Price"])),
                    "sign_hit": int(
                        np.sign(pred_ret) == np.sign(actual_ret) and actual_ret != 0
                    ),
                    "naive_sign_hit": int(
                        np.sign(naive_ret) == np.sign(actual_ret) and actual_ret != 0
                    ),
                }
            )

    return pd.DataFrame(rows)


def summarise(detail: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    by_product = (
        detail.groupby("product", as_index=False)
        .agg(
            n=("abs_err", "count"),
            mae=("abs_err", "mean"),
            naive_mae=("naive_abs_err", "mean"),
            price_mae=("price_abs_err", "mean"),
            sign_hit_rate=("sign_hit", "mean"),
            naive_sign_hit_rate=("naive_sign_hit", "mean"),
        )
        .assign(mae_vs_naive=lambda x: x["mae"] - x["naive_mae"])
    )
    overall = pd.DataFrame(
        [
            {
                "product": "ALL",
                "n": len(detail),
                "mae": detail["abs_err"].mean(),
                "naive_mae": detail["naive_abs_err"].mean(),
                "price_mae": detail["price_abs_err"].mean(),
                "sign_hit_rate": detail["sign_hit"].mean(),
                "naive_sign_hit_rate": detail["naive_sign_hit"].mean(),
                "mae_vs_naive": detail["abs_err"].mean() - detail["naive_abs_err"].mean(),
            }
        ]
    )
    by_product = pd.concat([by_product, overall], ignore_index=True)

    by_month = (
        detail.groupby(["month", "product"], as_index=False)
        .agg(
            n=("abs_err", "count"),
            mae=("abs_err", "mean"),
            sign_hit_rate=("sign_hit", "mean"),
            naive_sign_hit_rate=("naive_sign_hit", "mean"),
        )
    )

    # Daily pooled across products
    by_day = (
        detail.groupby(["as_of", "next_day"], as_index=False)
        .agg(
            mae=("abs_err", "mean"),
            sign_hit_rate=("sign_hit", "mean"),
            naive_sign_hit_rate=("naive_sign_hit", "mean"),
            n=("abs_err", "count"),
        )
    )
    return by_product, by_month, by_day


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--min-train", type=int, default=60)
    parser.add_argument("--history-start", default=START_DATE)
    args = parser.parse_args()

    detail = run_day_by_day(
        year=args.year,
        min_train=args.min_train,
        history_start=args.history_start,
    )
    if detail.empty:
        logger.error("No rows")
        sys.exit(1)

    by_product, by_month, by_day = summarise(detail)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"day_by_day_{args.year}"
    detail.to_csv(OUTPUT_DIR / f"{stem}_detail.csv", index=False)
    by_product.to_csv(OUTPUT_DIR / f"{stem}_by_product.csv", index=False)
    by_month.to_csv(OUTPUT_DIR / f"{stem}_by_month.csv", index=False)
    by_day.to_csv(OUTPUT_DIR / f"{stem}_by_day.csv", index=False)

    print("\n=== By product ===")
    print(by_product.to_string(index=False))
    print("\n=== By month (pooled hint: see CSV) ===")
    monthly = (
        detail.groupby("month")
        .agg(mae=("abs_err", "mean"), sign_hit=("sign_hit", "mean"), n=("abs_err", "count"))
        .reset_index()
    )
    print(monthly.to_string(index=False))
    print(f"\nSaved {OUTPUT_DIR / stem}_*.csv")


if __name__ == "__main__":
    main()
