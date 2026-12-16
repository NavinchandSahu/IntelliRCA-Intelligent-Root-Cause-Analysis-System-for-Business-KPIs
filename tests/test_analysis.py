from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.analysis import (
    build_insights,
    compute_kpis,
    contribution_analysis,
    detect_row_anomalies,
    detect_series_anomalies,
    driver_analysis,
    explain_anomaly_date,
    price_volume_mix,
    segment_contributions,
)
from core.periods import preset_periods, slice_period
from core.validation import suggest_mapping, validate_and_clean

SAMPLE = Path(__file__).resolve().parent.parent / "sample_data" / "sample_sales.csv"


@pytest.fixture(scope="module")
def sample():
    raw = pd.read_csv(SAMPLE)
    res = validate_and_clean(raw, suggest_mapping(list(raw.columns)))
    assert res.ok, res.errors
    return res


def test_kpis_handle_zero_revenue():
    df = pd.DataFrame({"Revenue": [0.0, 0.0], "Cost": [5.0, 5.0]})
    df["Profit"] = df["Revenue"] - df["Cost"]
    k = compute_kpis(df)
    assert np.isnan(k["margin"]) and k["loss_ratio"] == 1.0  # NaN, not inf / crash


def test_contribution_shares_sum_to_one():
    base = pd.DataFrame({"P": list("AB"), "Profit": [100.0, 50.0]})
    cur = pd.DataFrame({"P": list("AB"), "Profit": [40.0, 55.0]})
    t, totals = contribution_analysis(base, cur, "Profit", "P")
    assert totals["delta"] == pytest.approx(-55)
    assert t["share_of_change"].sum() == pytest.approx(1.0)
    assert t.index[0] == "A"  # biggest mover first


def test_price_volume_mix_reconciles_exactly():
    rng = np.random.default_rng(0)
    base = pd.DataFrame({"P": rng.choice(list("ABC"), 200), "Revenue": rng.uniform(10, 100, 200), "Q": rng.integers(1, 9, 200)})
    cur = pd.DataFrame({"P": rng.choice(list("ABCD"), 200), "Revenue": rng.uniform(10, 120, 200), "Q": rng.integers(1, 9, 200)})
    pvm = price_volume_mix(base, cur, "P", "Q")  # 'D' is a brand-new segment
    parts = pvm["Volume effect"] + pvm["Mix effect"] + pvm["Price effect"]
    assert np.allclose(parts, pvm["Revenue change"])
    assert pvm["Revenue change"].sum() == pytest.approx(cur["Revenue"].sum() - base["Revenue"].sum())


def test_series_anomaly_detects_spike_and_ignores_noise():
    rng = np.random.default_rng(1)
    s = pd.Series(100 + rng.normal(0, 2, 60), index=pd.date_range("2026-01-01", periods=60))
    s.iloc[30] = 300
    res = detect_series_anomalies(s, threshold=4)
    assert res["is_anomaly"].sum() == 1 and res["is_anomaly"].iloc[30]
    quiet = detect_series_anomalies(s.drop(s.index[30]), threshold=4)
    assert quiet["is_anomaly"].sum() == 0  # no fixed 15% quota any more


def test_row_anomalies_respect_contamination(sample):
    flagged = detect_row_anomalies(sample.df, ["Revenue", "Cost", "Profit"], contamination=0.02)
    assert 0.5 * 0.02 * len(sample.df) < len(flagged) < 1.5 * 0.02 * len(sample.df)


# ---- end-to-end checks against the planted story in the sample data ----------
def test_rca_finds_planted_laptop_west_discount(sample):
    df = sample.df
    pair = preset_periods(df["Date"], "Last 30 days vs previous 30")
    base, cur = slice_period(df, pair.base_start, pair.base_end), slice_period(df, pair.cur_start, pair.cur_end)

    seg = segment_contributions(base, cur, "Profit", ["Product", "Region"])
    assert seg.iloc[0]["segment"] in ("Product=Laptop | Region=West", "Product=Laptop", "Region=West")
    assert "Laptop" in seg.iloc[0]["segment"] or "West" in seg.iloc[0]["segment"]
    assert seg.iloc[0]["delta"] < 0

    pvm = price_volume_mix(base, cur, "Product", sample.volume_col)
    assert pvm["Price effect"].idxmin() == "Laptop"  # cause = price/discount, not volume
    assert pvm.loc["Laptop", "Price effect"] < 0


def test_cost_spike_is_found_and_explained(sample):
    df = sample.df
    daily_cost = df.groupby("Date")["Cost"].sum()
    res = detect_series_anomalies(daily_cost)
    spike = pd.Timestamp("2026-09-15")
    assert res.loc[spike, "is_anomaly"] and res.loc[spike, "direction"] == "high"
    why = explain_anomaly_date(df, spike, "Cost", ["Product", "Region"])
    assert {w["segment"] for w in why} == {"Tablet", "North"}


def test_driver_analysis_ignores_financial_columns(sample):
    result, msg = driver_analysis(sample.df, "Margin %")
    assert result is not None, msg
    factors = set(result.importances["Factor"])
    assert not factors & {"Revenue", "Cost", "Profit"}
    assert "Discount_Pct" in factors
    assert result.importances.iloc[0]["Factor"] in ("Discount_Pct", "Product")


def test_driver_analysis_small_data_message():
    df = pd.DataFrame({"Revenue": [1.0] * 10, "Cost": [0.5] * 10, "Profit": [0.5] * 10, "Product": list("ABABABABAB")})
    result, msg = driver_analysis(df)
    assert result is None and msg


def test_insights_mention_main_problem(sample):
    pair = preset_periods(sample.df["Date"], "Last 30 days vs previous 30")
    ins = build_insights(sample.df, sample.dimensions, sample.volume_col, pair)
    texts = " ".join(i.text for i in ins)
    assert "Profit went from" in texts and "Laptop" in texts
    assert "cost spike" in texts.lower()
