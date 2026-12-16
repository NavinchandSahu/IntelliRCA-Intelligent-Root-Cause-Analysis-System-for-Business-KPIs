from pathlib import Path

import pandas as pd
import pytest

from core.analysis import driver_analysis
from core.evaluation import build_report, evaluate_driver_model, run_all
from core.validation import suggest_mapping, validate_and_clean

SAMPLE = Path(__file__).resolve().parent.parent / "sample_data" / "sample_sales.csv"


@pytest.fixture(scope="module")
def sample():
    raw = pd.read_csv(SAMPLE)
    return validate_and_clean(raw, suggest_mapping(list(raw.columns)))


def test_driver_model_survives_one_absurd_row(sample):
    """Regression: one row with a -1,780 % margin used to push CV R2 to -0.58."""
    df = sample.df.copy()
    df.loc[0, "Cost"] = df.loc[0, "Cost"] * 5000
    df["Profit"] = df["Revenue"] - df["Cost"]
    result, msg = driver_analysis(df, "Margin %")
    assert result is not None, msg
    assert result.n_clipped >= 1
    assert result.r2_cv > 0.6 and result.r2_cv_std < 0.15


def test_clipping_keeps_genuine_loss_rows(sample):
    """5-MAD capping once flattened 28 real loss-making rows; only extreme rows may be capped now."""
    result, _ = driver_analysis(sample.df, "Margin %")
    assert result.n_clipped <= 5


def test_driver_model_beats_no_skill_baseline(sample):
    ev = evaluate_driver_model(sample.df)
    cv = ev["cv"].set_index("Model")
    assert cv.loc["Random forest (used in app)", "R² (mean)"] > 0.7
    assert cv.loc["Always predict the mean (no-skill)", "R² (mean)"] < 0.05


def test_full_evaluation_runs_and_meets_minimum_quality(sample):
    res = run_all(sample.df, sample.dimensions, sample.volume_col, trials=6)
    for key in ("driver", "series", "rows", "rca"):
        assert "error" not in res[key], (key, res[key])

    t = res["series"]["table"]
    robust10 = t[(t["Detector"].str.startswith("Robust")) & (t["Spike size (σ)"] == 10)].iloc[0]
    assert robust10["Recall"] > 0.9 and robust10["Precision"] > 0.8
    v1 = t[(t["Detector"].str.contains("v1")) & (t["Spike size (σ)"] == 10)].iloc[0]
    assert v1["False alarms / 100 clean days"] > 5 * robust10["False alarms / 100 clean days"]

    rca = res["rca"]["table"].set_index("Injected revenue drop")
    assert rca.loc["20%", "Top-1 is the segment or its parent"] >= 0.9

    md = build_report(res, "sample")
    assert "Random forest" in md and "Root-cause ranking" in md
