"""Helpers for choosing the baseline and current periods of a comparison."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

PRESETS = (
    "Last 7 days vs previous 7",
    "Last 30 days vs previous 30",
    "Latest month vs previous month",
    "Second half vs first half of data",
    "Custom",
)


@dataclass(frozen=True)
class PeriodPair:
    base_start: pd.Timestamp
    base_end: pd.Timestamp
    cur_start: pd.Timestamp
    cur_end: pd.Timestamp

    def describe(self) -> str:
        f = lambda t: t.strftime("%d %b %Y")  # noqa: E731
        return f"{f(self.cur_start)} → {f(self.cur_end)}  vs  {f(self.base_start)} → {f(self.base_end)}"


def slice_period(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df[(df["Date"] >= start) & (df["Date"] <= end)]


def preset_periods(dates: pd.Series, preset: str) -> PeriodPair | None:
    """Return the period pair for a preset, anchored on the latest date in the data."""
    dates = pd.to_datetime(dates).dropna()
    if dates.empty:
        return None
    lo, hi = dates.min().normalize(), dates.max().normalize()

    if preset.startswith("Last "):
        n = 7 if "7" in preset else 30
        cur_start = hi - pd.Timedelta(days=n - 1)
        base_end = cur_start - pd.Timedelta(days=1)
        base_start = base_end - pd.Timedelta(days=n - 1)
        pair = PeriodPair(base_start, base_end, cur_start, hi)
    elif preset == "Latest month vs previous month":
        cur_start = hi.replace(day=1)
        prev_end_full = cur_start - pd.Timedelta(days=1)
        base_start = prev_end_full.replace(day=1)
        cur_days = (hi - cur_start).days + 1
        # Compare like with like when the latest month is only partly covered.
        base_end = min(prev_end_full, base_start + pd.Timedelta(days=cur_days - 1))
        pair = PeriodPair(base_start, base_end, cur_start, hi)
    elif preset == "Second half vs first half of data":
        span = (hi - lo).days + 1
        if span < 2:
            return None
        half = span // 2
        pair = PeriodPair(lo, lo + pd.Timedelta(days=half - 1), hi - pd.Timedelta(days=half - 1), hi)
    else:
        return None

    if pair.base_end < lo:  # not enough history for this preset
        return None
    return pair
