"""Bin readers + dominant-contract daily panel helpers."""

from __future__ import annotations

import logging
import struct
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def product_of(contract: str) -> str:
    i = 0
    while i < len(contract) and contract[i].isalpha():
        i += 1
    return contract[:i].lower()


def iter_bars(path: Path):
    """Yield (date, time, price, contract) from a Java clean.bin file."""
    with path.open("rb") as f:
        while True:
            hdr = f.read(4 + 4 + 8 + 2)
            if len(hdr) < 18:
                break
            date, time, price, ln = struct.unpack(">iidH", hdr)
            raw = f.read(ln)
            if len(raw) < ln:
                break
            yield date, time, price, raw.decode("utf-8", errors="replace")


def load_roll_schedule(path: Path) -> dict[str, list[tuple[int, str]]]:
    """
    Map product -> sorted list of (effective_from_yyyymmdd, contract).

    For each product: seed with first row's from_contract at day 0, then each
    change_date switches to to_contract (inclusive).
    """
    if not path.exists():
        logger.warning("Roll report missing: %s", path)
        return {}

    df = pd.read_csv(path)
    schedules: dict[str, list[tuple[int, str]]] = {}
    for prod, grp in df.groupby(df["product"].str.lower()):
        grp = grp.sort_values("change_date")
        first = grp.iloc[0]
        events: list[tuple[int, str]] = [(0, str(first["from_contract"]))]
        for _, row in grp.iterrows():
            events.append((int(row["change_date"]), str(row["to_contract"])))
        schedules[str(prod)] = events
    return schedules


def dominant_contract(schedule: list[tuple[int, str]], session_day: int) -> str | None:
    if not schedule:
        return None
    chosen = schedule[0][1]
    for change, contract in schedule:
        if session_day >= change:
            chosen = contract
        else:
            break
    return chosen


def list_bin_files(roots: list[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if root.exists():
            files.extend(sorted(root.glob("data_*_clean.bin")))
    by_name: dict[str, Path] = {}
    for p in files:
        by_name[p.name] = p
    return sorted(by_name.values(), key=lambda p: p.name)


def build_daily_panel(
    roots: list[Path],
    products: tuple[str, ...],
    roll_report: Path | None = None,
) -> pd.DataFrame:
    """
    One row per (session_day, product): last price of the dominant contract that day.

    Falls back to last bar of any contract for that product if no roll schedule.
    """
    schedules = load_roll_schedule(roll_report) if roll_report else {}
    rows: list[dict] = []

    for path in list_bin_files(roots):
        try:
            day = int(path.name.split("_")[1])
        except (IndexError, ValueError):
            continue

        # last price per contract, and fallback last per product
        last_by_contract: dict[str, float] = {}
        last_by_product: dict[str, float] = {}
        for _date, _time, price, contract in iter_bars(path):
            prod = product_of(contract)
            if prod not in products:
                continue
            last_by_contract[contract] = float(price)
            last_by_product[prod] = float(price)

        for prod in products:
            sched = schedules.get(prod, [])
            dom = dominant_contract(sched, day) if sched else None
            price: float | None = None
            contract_used: str | None = None
            if dom and dom in last_by_contract:
                price = last_by_contract[dom]
                contract_used = dom
            elif prod in last_by_product:
                price = last_by_product[prod]
                contract_used = "any"
            if price is None:
                continue
            rows.append(
                {
                    "session_day": day,
                    "date": pd.Timestamp(str(day)),
                    "product": prod,
                    "price": price,
                    "contract": contract_used,
                    "year": day // 10000,
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["product", "session_day"]).reset_index(drop=True)
