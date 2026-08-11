#!/usr/bin/env python3
"""Fit Prophet on a date window; plot actual vs in-sample fit + multi-day forecast."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from prophet import Prophet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.extractor import extract_data  # noqa: E402
from src.model import _cn_holidays  # noqa: E402
from src.settings import DEFAULT_PANEL_CSV, OUTPUT_DIR, PRODUCTS, PROPHET_PARAMS  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def fit_and_forecast(
    price: pd.Series,
    horizon_days: int,
) -> pd.DataFrame:
    """Return ds, yhat, yhat_lower, yhat_upper for history + horizon calendar days."""
    df = pd.DataFrame({"ds": pd.to_datetime(price.index), "y": price.astype(float).values})
    start_year = int(df["ds"].min().year)
    end_year = int(df["ds"].max().year) + 1
    holidays = _cn_holidays(start_year - 1, end_year + 1)
    params = dict(PROPHET_PARAMS)
    if not holidays.empty:
        params["holidays"] = holidays
    model = Prophet(**params)
    model.fit(df)
    future = model.make_future_dataframe(periods=horizon_days, freq="D", include_history=True)
    forecast = model.predict(future)
    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2023-08-02")
    parser.add_argument("--horizon", type=int, default=10, help="Calendar days ahead to forecast")
    parser.add_argument("--products", nargs="+", default=list(PRODUCTS))
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train = extract_data(
        products=tuple(args.products),
        panel_csv=DEFAULT_PANEL_CSV,
        start_date=args.start,
        end_date=args.end,
    )
    # Actuals after train end (for overlay on forecast window)
    post = extract_data(
        products=tuple(args.products),
        panel_csv=DEFAULT_PANEL_CSV,
        start_date=args.end,
        end_date=None,
    )

    all_rows: list[dict] = []
    canvas_payload: dict = {
        "train_start": args.start,
        "train_end": args.end,
        "horizon_days": args.horizon,
        "products": {},
    }

    n = len(train)
    fig, axes = plt.subplots(n, 1, figsize=(11, 3.2 * n), sharex=False)
    if n == 1:
        axes = [axes]

    cutoff = pd.Timestamp(args.end)

    for ax, (product, df) in zip(axes, train.items()):
        logger.info("Fitting %s (%d days)", product, len(df))
        fc = fit_and_forecast(df["Price"], horizon_days=args.horizon)
        actual = pd.DataFrame(
            {"ds": pd.to_datetime(df.index), "actual": df["Price"].astype(float).values}
        )
        merged = fc.merge(actual, on="ds", how="left")

        # Post-cutoff actuals from full panel
        if product in post and not post[product].empty:
            post_act = pd.DataFrame(
                {
                    "ds": pd.to_datetime(post[product].index),
                    "actual_post": post[product]["Price"].astype(float).values,
                }
            )
            merged = merged.merge(post_act, on="ds", how="left")
            merged["actual"] = merged["actual"].fillna(merged["actual_post"])

        merged["segment"] = merged["ds"].apply(
            lambda d: "forecast" if pd.Timestamp(d) > cutoff else "in_sample"
        )

        for _, row in merged.iterrows():
            all_rows.append(
                {
                    "product": product,
                    "ds": row["ds"].date().isoformat(),
                    "actual": None if pd.isna(row["actual"]) else float(row["actual"]),
                    "yhat": float(row["yhat"]),
                    "yhat_lower": float(row["yhat_lower"]),
                    "yhat_upper": float(row["yhat_upper"]),
                    "segment": row["segment"],
                }
            )

        # Canvas-friendly downsampled points (daily is fine for ~7 months)
        series_pts = []
        for _, row in merged.iterrows():
            series_pts.append(
                {
                    "date": row["ds"].strftime("%Y-%m-%d"),
                    "actual": None if pd.isna(row["actual"]) else round(float(row["actual"]), 2),
                    "yhat": round(float(row["yhat"]), 2),
                    "segment": row["segment"],
                }
            )
        canvas_payload["products"][product] = series_pts

        in_s = merged[merged["segment"] == "in_sample"]
        fut = merged[merged["segment"] == "forecast"]

        ax.plot(in_s["ds"], in_s["actual"], color="black", lw=1.4, label="actual (train)")
        ax.plot(in_s["ds"], in_s["yhat"], color="C0", lw=1.2, label="Prophet fit (in-sample)")
        ax.plot(fut["ds"], fut["yhat"], color="C1", lw=1.6, label=f"forecast (+{args.horizon}d)")
        ax.fill_between(
            fut["ds"],
            fut["yhat_lower"],
            fut["yhat_upper"],
            color="C1",
            alpha=0.2,
            label="forecast 80% interval",
        )
        if fut["actual"].notna().any():
            ax.plot(
                fut["ds"],
                fut["actual"],
                color="black",
                lw=1.0,
                ls="--",
                marker="o",
                ms=3,
                label="actual (after train end)",
            )
        ax.axvline(cutoff, color="gray", ls=":", lw=1)
        ax.set_title(f"{product}: train {args.start} → {args.end}")
        ax.set_ylabel("price")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    png_path = OUTPUT_DIR / f"prophet_fit_{args.start}_{args.end}.png"
    fig.savefig(png_path, dpi=140)
    plt.close(fig)
    logger.info("Saved %s", png_path)

    csv_path = OUTPUT_DIR / f"prophet_fit_{args.start}_{args.end}.csv"
    pd.DataFrame(all_rows).to_csv(csv_path, index=False)
    logger.info("Saved %s", csv_path)

    json_path = OUTPUT_DIR / f"prophet_fit_{args.start}_{args.end}_canvas.json"
    json_path.write_text(json.dumps(canvas_payload), encoding="utf-8")
    logger.info("Saved %s", json_path)

    # Print near-term forecast table
    print(f"\nTrain window: {args.start} → {args.end}")
    print(f"Forecast horizon: {args.horizon} calendar days after last train day\n")
    detail = pd.DataFrame(all_rows)
    fut_only = detail[detail["segment"] == "forecast"]
    for product in args.products:
        sub = fut_only[fut_only["product"] == product]
        print(f"=== {product} next days ===")
        print(sub[["ds", "yhat", "yhat_lower", "yhat_upper", "actual"]].to_string(index=False))
        print()


if __name__ == "__main__":
    main()
