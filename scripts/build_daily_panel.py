#!/usr/bin/env python3
"""Build daily_panel.csv from local clean.bin roots + roll report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running without install
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bin_io import build_daily_panel  # noqa: E402
from src.settings import BIN2, BIN_NEW, DEFAULT_PANEL_CSV, OUTPUT_DIR, PRODUCTS, ROLL_REPORT  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CN futures daily price panel from bins")
    parser.add_argument("--include-holdout", action="store_true", help="Also read 数据/bin new")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_PANEL_CSV,
        help="Output CSV path",
    )
    args = parser.parse_args()

    roots = [BIN2]
    if args.include_holdout:
        roots.append(BIN_NEW)

    print(f"Products: {PRODUCTS}")
    print(f"Roots: {[str(r) for r in roots]}")
    print(f"Roll report: {ROLL_REPORT} (exists={ROLL_REPORT.exists()})")

    df = build_daily_panel(roots, PRODUCTS, roll_report=ROLL_REPORT)
    if df.empty:
        print("ERROR: empty panel", file=sys.stderr)
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = args.out
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows → {out}")
    print(df.groupby("product").size().to_string())
    print(f"Date range: {df['date'].min()} → {df['date'].max()}")


if __name__ == "__main__":
    main()
