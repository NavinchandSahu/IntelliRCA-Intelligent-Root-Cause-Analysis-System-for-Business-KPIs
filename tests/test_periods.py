import pandas as pd

from core.periods import preset_periods


def dates(start, end):
    return pd.Series(pd.date_range(start, end))


def test_last_30_vs_previous_30():
    p = preset_periods(dates("2026-01-01", "2026-03-31"), "Last 30 days vs previous 30")
    assert p.cur_end == pd.Timestamp("2026-03-31") and p.cur_start == pd.Timestamp("2026-03-02")
    assert p.base_end == pd.Timestamp("2026-03-01") and (p.base_end - p.base_start).days == 29


def test_not_enough_history_returns_none():
    assert preset_periods(dates("2026-03-20", "2026-03-31"), "Last 30 days vs previous 30") is None


def test_partial_latest_month_is_compared_like_for_like():
    p = preset_periods(dates("2026-01-01", "2026-03-10"), "Latest month vs previous month")
    assert p.cur_start == pd.Timestamp("2026-03-01") and p.cur_end == pd.Timestamp("2026-03-10")
    assert p.base_start == pd.Timestamp("2026-02-01") and p.base_end == pd.Timestamp("2026-02-10")


def test_halves_do_not_overlap():
    p = preset_periods(dates("2026-01-01", "2026-01-10"), "Second half vs first half of data")
    assert p.base_end < p.cur_start
