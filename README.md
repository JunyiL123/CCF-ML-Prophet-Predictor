# CN Futures Prophet Portfolio

Educational demo adapting [Prophet Forecasting For Portfolio Optimisation](https://github.com/egorhowell/Prophet-Forecasting-For-Portfolio-Optimisation) to Chinese futures (`p`, `rb`, `jm`, `ru`) using local tick bins -- not yfinance / AkShare.

## What is ML vs what is not

| Piece | Role |
| --- | --- |
| **Prophet** | Time-series model (trend + seasonality + holidays). Fits each product daily price, forecasts next-day price, then predicted return `(yhat - price) / price`. This is the only ML step (additive regression, not a neural net). |
| **Markowitz** | Classical mean-variance optimisation: maximise `mu'w - (lambda/2) w'Sigma w` with weights summing to 1 and long-only. Here `mu` = Prophet predicted returns; `Sigma` = historical return covariance. |
| **Baselines** | Equal-weight and min-variance (`mu=0`) so you can see when Prophet actually moves allocations. |

**Target style:** per-product **time-series** next-day returns (not cross-sectional ranks). With only four commodities, CS ranking has almost no power.

## Data

- Preferred: `数据/bin 2/` (+ optional `数据/bin new/`) via `scripts/build_daily_panel.py`
- Dominant contract from `数据/report/master_contract_report.csv` when available; last bar of that contract each session
- Output panel: `output/daily_panel.csv`

## Setup

```bash
cd "ML Prophet"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Build daily panel from bins (once)
python scripts/build_daily_panel.py

# One-shot optimisation as of last panel date
python -m src.main

# Walk-forward Prophet return accuracy (sanity, not an edge claim)
python -m src.walkforward
```

## Honest caveats

- Prophet on near-random-walk futures closes is a teaching pipeline, not live alpha.
- Portfolio weights are a notional risk budget across four products -- not margin-aware CN futures sizing.
- AkShare / Streamlit / cloud hosting are out of v1.


## Walk-forward sanity (bins `2022-01`..`2025-10`)

34 origins x 4 products (min_train=252, step=20). Prophet next-day return vs naive last-return:

| product | MAE | naive MAE | sign hit | naive sign hit |
| --- | --- | --- | --- | --- |
| ALL | 0.051 | 0.015 | 54.4% | 54.4% |

Prophet MAE is **worse** than persistence here (`mae_vs_naive > 0`). Treat the pipeline as a teaching demo, not an edge. Artifacts: `output/walkforward_summary.csv`, `output/latest_optimisation.json`.
