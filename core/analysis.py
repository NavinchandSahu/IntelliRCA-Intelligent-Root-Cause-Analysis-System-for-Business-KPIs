"""Pure analysis functions (no Streamlit imports) - easy to test and reuse.

Conventions: the cleaned DataFrame has canonical columns ``Revenue``, ``Cost`` and
``Profit`` plus optional ``Date``, ``Product``, ``Region``, ``Sales``/``Quantity``
and any extra categorical or numeric columns.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.periods import PeriodPair, slice_period

METRICS = ("Profit", "Revenue", "Cost")


def sdiv(a: float, b: float) -> float:
    """Division that returns NaN instead of raising / returning inf."""
    return float(a) / float(b) if b not in (0, 0.0) and not pd.isna(b) else float("nan")


# --------------------------------------------------------------------------- KPIs
def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    revenue, cost = float(df["Revenue"].sum()), float(df["Cost"].sum())
    profit = revenue - cost
    losses = df["Profit"] < 0
    return {
        "rows": int(len(df)),
        "revenue": revenue,
        "cost": cost,
        "profit": profit,
        "margin": sdiv(profit, revenue),
        "loss_ratio": float(losses.mean()) if len(df) else float("nan"),
        "loss_amount": float(df.loc[losses, "Profit"].sum()),
    }


def aggregate_time(df: pd.DataFrame, metric: str, freq: str = "D") -> pd.Series:
    """Sum *metric* per day/week/month. Empty bins are dropped (no fake zeros)."""
    if "Date" not in df.columns:
        return pd.Series(dtype=float)
    if freq == "D":
        return df.groupby("Date")[metric].sum().sort_index()
    grouped = df.set_index("Date")[metric].resample(freq)
    totals, counts = grouped.sum(), grouped.count()
    return totals[counts > 0]


def group_summary(df: pd.DataFrame, dim: str, volume_col: str | None = None) -> pd.DataFrame:
    cols = ["Revenue", "Cost", "Profit"] + ([volume_col] if volume_col else [])
    out = df.groupby(dim)[cols].sum()
    out["Margin"] = np.where(out["Revenue"] != 0, out["Profit"] / out["Revenue"].where(out["Revenue"] != 0), np.nan)
    out["Loss rows %"] = df.assign(_l=df["Profit"] < 0).groupby(dim)["_l"].mean() * 100
    return out.sort_values("Profit")


# ------------------------------------------------------------------- anomalies
def detect_series_anomalies(series: pd.Series, window: int = 7, threshold: float = 3.5) -> pd.DataFrame:
    """Robust time-series anomaly detection.

    Compares each point with a centred rolling median (so trends are tolerated) and
    scores the residual with a MAD-based z-score (so outliers do not inflate the scale).
    Unlike the original fixed ``contamination=0.15`` IsolationForest, the number of
    flagged points depends on the data and on the chosen threshold.
    """
    s = series.astype(float)
    cols = ["value", "baseline", "z", "is_anomaly", "direction"]
    if len(s) < 8:
        return pd.DataFrame(columns=cols)
    baseline = s.rolling(window, center=True, min_periods=max(3, window // 2)).median()
    resid = s - baseline
    mad = np.nanmedian(np.abs(resid - np.nanmedian(resid)))
    scale = 1.4826 * mad
    if not scale or np.isnan(scale):
        scale = float(np.nanstd(resid))
    if not scale or np.isnan(scale):
        return pd.DataFrame({"value": s, "baseline": baseline, "z": 0.0, "is_anomaly": False, "direction": "high"})
    z = resid / scale
    return pd.DataFrame(
        {
            "value": s,
            "baseline": baseline,
            "z": z,
            "is_anomaly": z.abs() > threshold,
            "direction": np.where(z > 0, "high", "low"),
        }
    )


def explain_anomaly_date(
    df: pd.DataFrame, date: pd.Timestamp, metric: str, dims: list[str], top_n: int = 1
) -> list[dict]:
    """For a flagged date, find the segments that deviate most from their own usual level."""
    out: list[dict] = []
    for dim in dims:
        pivot = df.pivot_table(index="Date", columns=dim, values=metric, aggfunc="sum")
        if date not in pivot.index:
            continue
        expected = pivot.median().fillna(0)
        actual = pivot.loc[date].fillna(0)
        dev = (actual - expected).sort_values(key=lambda x: x.abs(), ascending=False)
        for seg in dev.index[:top_n]:
            out.append(
                {
                    "dimension": dim,
                    "segment": str(seg),
                    "actual": float(actual[seg]),
                    "expected": float(expected[seg]),
                    "deviation": float(dev[seg]),
                }
            )
    return out


def row_anomaly_scores(
    df: pd.DataFrame, features: list[str], contamination: float = 0.03, seed: int = 42
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(scores, flags)`` for every row (higher score = more unusual), or None if too little data."""
    features = [f for f in features if f in df.columns]
    if len(df) < 20 or not features:
        return None
    X = StandardScaler().fit_transform(df[features].astype(float))
    iso = IsolationForest(contamination=contamination, random_state=seed).fit(X)
    return -iso.score_samples(X), iso.predict(X) == -1


def detect_row_anomalies(
    df: pd.DataFrame, features: list[str], contamination: float = 0.03, seed: int = 42
) -> pd.DataFrame:
    """Multivariate IsolationForest over several numeric columns (not only Profit)."""
    res = row_anomaly_scores(df, features, contamination, seed)
    if res is None:
        return df.iloc[0:0].assign(anomaly_score=[])
    scores, flags = res
    flagged = df.loc[flags].copy()
    flagged["anomaly_score"] = scores[flags]
    return flagged.sort_values("anomaly_score", ascending=False)


# ------------------------------------------------------- period comparison / RCA
def _by_segment(df: pd.DataFrame, dims: list[str], metric: str) -> pd.Series:
    return df.groupby(dims)[metric].sum()


def contribution_analysis(base: pd.DataFrame, cur: pd.DataFrame, metric: str, dim: str) -> tuple[pd.DataFrame, dict]:
    """How much did each segment of *dim* contribute to the change in *metric*?"""
    b = _by_segment(base, [dim], metric)
    c = _by_segment(cur, [dim], metric)
    t = pd.concat([b.rename("base"), c.rename("current")], axis=1).fillna(0.0)
    t["delta"] = t["current"] - t["base"]
    t["delta_pct"] = np.where(t["base"] != 0, t["delta"] / t["base"].abs().where(t["base"] != 0), np.nan)
    total_delta = float(t["delta"].sum())
    t["share_of_change"] = t["delta"] / total_delta if total_delta else np.nan
    t = t.sort_values("delta", key=lambda x: x.abs(), ascending=False)
    totals = {
        "base": float(t["base"].sum()),
        "current": float(t["current"].sum()),
        "delta": total_delta,
        "delta_pct": sdiv(total_delta, abs(t["base"].sum())),
    }
    t.index.name = dim
    return t, totals


def segment_contributions(
    base: pd.DataFrame, cur: pd.DataFrame, metric: str, dims: list[str], max_dims: int = 2, top_n: int = 10
) -> pd.DataFrame:
    """Rank 1- and 2-dimension segments (e.g. 'Product=A | Region=West') by their change."""
    dims = dims[:4]  # keep the number of combinations small
    frames = []
    for k in range(1, min(max_dims, len(dims)) + 1):
        for combo in itertools.combinations(dims, k):
            combo = list(combo)
            b = _by_segment(base, combo, metric)
            c = _by_segment(cur, combo, metric)
            t = pd.concat([b.rename("base"), c.rename("current")], axis=1).fillna(0.0)
            t["delta"] = t["current"] - t["base"]
            idx = t.index.to_frame(index=False)
            t["segment"] = [
                " | ".join(f"{d}={v}" for d, v in zip(combo, row)) for row in idx.itertuples(index=False, name=None)
            ]
            t["level"] = k
            frames.append(t.reset_index(drop=True))
    if not frames:
        return pd.DataFrame(columns=["segment", "level", "base", "current", "delta", "share_of_change"])
    allseg = pd.concat(frames, ignore_index=True)
    total = float(cur[metric].sum() - base[metric].sum())
    allseg["share_of_change"] = allseg["delta"] / total if total else np.nan
    allseg = allseg.sort_values("delta", key=lambda x: x.abs(), ascending=False).head(top_n)
    return allseg[["segment", "level", "base", "current", "delta", "share_of_change"]].reset_index(drop=True)


def price_volume_mix(base: pd.DataFrame, cur: pd.DataFrame, dim: str, vol_col: str) -> pd.DataFrame:
    """Decompose the change in revenue into volume, mix and price effects per segment.

    volume_i = (V1_tot - V0_tot) * mix0_i * P0_i
    mix_i    = V1_tot * (mix1_i - mix0_i) * P0_i
    price_i  = V1_i * (P1_i - P0_i)
    and volume_i + mix_i + price_i == Revenue1_i - Revenue0_i  (exactly).
    New / discontinued segments use the other period's price so no price effect is invented.
    """
    r0 = base.groupby(dim)["Revenue"].sum()
    r1 = cur.groupby(dim)["Revenue"].sum()
    v0 = base.groupby(dim)[vol_col].sum()
    v1 = cur.groupby(dim)[vol_col].sum()
    t = pd.concat([r0.rename("r0"), r1.rename("r1"), v0.rename("v0"), v1.rename("v1")], axis=1).fillna(0.0)

    p0 = (t["r0"] / t["v0"]).where(t["v0"] > 0)
    p1 = (t["r1"] / t["v1"]).where(t["v1"] > 0)
    p0f, p1f = p0.fillna(p1).fillna(0.0), p1.fillna(p0).fillna(0.0)

    v0t, v1t = t["v0"].sum(), t["v1"].sum()
    mix0 = t["v0"] / v0t if v0t > 0 else pd.Series(0.0, index=t.index)
    mix1 = t["v1"] / v1t if v1t > 0 else pd.Series(0.0, index=t.index)

    out = pd.DataFrame(index=t.index)
    out["Revenue change"] = t["r1"] - t["r0"]
    out["Volume effect"] = (v1t - v0t) * mix0 * p0f
    out["Mix effect"] = v1t * (mix1 - mix0) * p0f
    out["Price effect"] = t["v1"] * (p1f - p0f)
    out["Base price"] = p0
    out["Current price"] = p1
    out.index.name = dim
    return out.sort_values("Revenue change", key=lambda x: x.abs(), ascending=False)


# ---------------------------------------------------------------------- drivers
@dataclass
class DriverResult:
    importances: pd.DataFrame
    r2: float            # score on the held-out split used for permutation importance
    n_rows: int
    target: str
    r2_cv: float = float("nan")      # 5-fold cross-validated R2 (more trustworthy than one split)
    r2_cv_std: float = float("nan")
    n_clipped: int = 0   # extreme target values capped to keep the model stable


def prepare_driver_data(df: pd.DataFrame, target: str = "Margin %", max_rows: int = 20000):
    """Build ``(data, num_cols, cat_cols)`` for the driver model, or ``(None, message)``.

    Revenue, Cost and Profit are excluded on purpose: Profit = Revenue - Cost, so they
    would trivially 'explain' profit (the circular logic of the original correlation chart).
    """
    if target not in ("Margin %", "Profit"):
        return None, "Unknown target."
    data = df[df["Revenue"] != 0].copy()
    data["Margin %"] = data["Profit"] / data["Revenue"] * 100

    banned = {"Revenue", "Cost", "Profit", "Margin %"}
    if "Date" in data.columns:
        data["Month"] = data["Date"].dt.month
        data["Weekday"] = data["Date"].dt.dayofweek
    num_cols = [c for c in data.select_dtypes(include=np.number).columns if c not in banned]
    cat_cols = [
        c for c in data.columns
        if c not in banned and c != "Date" and c not in num_cols
        and (data[c].dtype == object or pd.api.types.is_string_dtype(data[c]))
        and 2 <= data[c].nunique() <= 30
    ]
    num_cols = [c for c in num_cols if data[c].nunique() > 1]
    if not num_cols + cat_cols:
        return None, "No usable factor columns found (need e.g. Product, Region, Quantity, Discount...)."
    if len(data) < 50:
        return None, "At least 50 rows are needed for a reliable driver analysis."
    if len(data) > max_rows:
        data = data.sample(max_rows, random_state=42)
    data, n_clipped = clip_extreme_target(data, target)
    return (data, num_cols, cat_cols, n_clipped), ""


def clip_extreme_target(data: pd.DataFrame, target: str) -> tuple[pd.DataFrame, int]:
    """Cap only *extreme* target values (beyond the wider of the 1-99 % range and median +/- 10 MAD).

    Evaluation showed a single row with a -1,780 % margin dropped the forest's cross-validated R2
    from 0.87 to -0.58, because squared-error trees chase outliers. 5 MAD was tried first but it
    also capped 28 genuinely loss-making rows (the real signal); 10 MAD only touches extreme rows.
    """
    y = data[target]
    med = float(y.median())
    mad = 1.4826 * float(np.median(np.abs(y - med)))
    q_lo, q_hi = (float(v) for v in y.quantile([0.01, 0.99]))
    lo, hi = min(q_lo, med - 10 * mad), max(q_hi, med + 10 * mad)
    if mad == 0:  # constant-ish target: nothing sensible to clip
        return data, 0
    clipped = y.clip(lo, hi)
    n = int((clipped != y).sum())
    out = data.copy()
    out[target] = clipped
    return out, n


def build_driver_model(num_cols: list[str], cat_cols: list[str], seed: int = 42) -> Pipeline:
    """The exact model used by the Drivers section."""
    pre = ColumnTransformer(
        [("num", "passthrough", num_cols), ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)]
    )
    rf = RandomForestRegressor(n_estimators=150, min_samples_leaf=5, random_state=seed, n_jobs=1)
    return Pipeline([("pre", pre), ("rf", rf)])


def driver_analysis(df: pd.DataFrame, target: str = "Margin %", max_rows: int = 20000) -> tuple[DriverResult | None, str]:
    """Which non-financial factors explain the target? (Permutation importance on a held-out set.)"""
    prep, msg = prepare_driver_data(df, target, max_rows)
    if prep is None:
        return None, msg
    data, num_cols, cat_cols, n_clipped = prep
    features = num_cols + cat_cols
    X, y = data[features], data[target]
    model = build_driver_model(num_cols, cat_cols)
    cv_scores = cross_val_score(model, X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    model.fit(X_tr, y_tr)
    r2 = float(model.score(X_te, y_te))
    perm = permutation_importance(model, X_te, y_te, n_repeats=5, random_state=42, n_jobs=1)
    imp = (
        pd.DataFrame({"Factor": features, "Importance": perm.importances_mean, "Std": perm.importances_std})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    return DriverResult(imp, r2, len(data), target, float(cv_scores.mean()), float(cv_scores.std()), n_clipped), ""


# --------------------------------------------------------------------- insights
@dataclass
class Insight:
    level: str  # "success" | "info" | "warning" | "error"
    text: str


def _money(x: float, symbol: str) -> str:
    return f"{'-' if x < 0 else ''}{symbol}{abs(x):,.0f}"


def build_insights(
    df: pd.DataFrame,
    dims: list[str],
    volume_col: str | None = None,
    pair: PeriodPair | None = None,
    symbol: str = "₹",
) -> list[Insight]:
    """Plain-language findings, ordered roughly by importance."""
    out: list[Insight] = []
    k = compute_kpis(df)

    # 1. Period comparison headline
    if pair is not None and "Date" in df.columns:
        base, cur = slice_period(df, pair.base_start, pair.base_end), slice_period(df, pair.cur_start, pair.cur_end)
        if len(base) and len(cur):
            b, c = base["Profit"].sum(), cur["Profit"].sum()
            pct = sdiv(c - b, abs(b))
            pct_txt = f" ({pct:+.1%})" if not np.isnan(pct) else ""
            level = "error" if c < b else "success"
            text = f"Profit went from {_money(b, symbol)} to {_money(c, symbol)}{pct_txt} in the selected comparison."
            seg = segment_contributions(base, cur, "Profit", dims, top_n=1) if dims else pd.DataFrame()
            if len(seg) and (c - b) != 0:
                s = seg.iloc[0]
                text += f" Biggest contributor: {s['segment']} ({_money(s['delta'], symbol)}, {s['share_of_change']:.0%} of the change)."
            out.append(Insight(level, text))

    # 2. Overall health
    lr = k["loss_ratio"]
    if lr > 0.4:
        out.append(Insight("error", f"{lr:.0%} of transactions are loss-making - a high share."))
    elif lr > 0.2:
        out.append(Insight("warning", f"{lr:.0%} of transactions are loss-making - moderate."))
    else:
        out.append(Insight("success", f"Only {lr:.0%} of transactions are loss-making; the business is largely profitable."))
    if not np.isnan(k["margin"]):
        out.append(Insight("info", f"Overall margin is {k['margin']:.1%} on revenue of {_money(k['revenue'], symbol)}."))

    # 3. Segment findings for the first two dimensions
    for dim in dims[:2]:
        g = group_summary(df, dim, volume_col)
        if len(g) < 2:
            continue
        losers = g[g["Profit"] < 0]
        if len(losers):
            names = ", ".join(f"{i} ({_money(r.Profit, symbol)})" for i, r in losers.head(3).iterrows())
            out.append(Insight("error", f"Loss-making {dim.lower()}(s): {names}."))
        else:
            worst = g["Margin"].idxmin()
            out.append(Insight("warning", f"Lowest-margin {dim.lower()}: {worst} ({g.loc[worst, 'Margin']:.1%})."))
        if volume_col and len(g) >= 4:
            hi_vol = g[volume_col] >= g[volume_col].quantile(0.75)
            low_margin = g["Margin"] < k["margin"] if not np.isnan(k["margin"]) else hi_vol & False
            flagged = g[hi_vol & low_margin]
            if len(flagged):
                out.append(
                    Insight("warning", f"High-volume but below-average margin ({dim.lower()}): {', '.join(map(str, flagged.index[:3]))}.")
                )

    # 4. Time-based findings
    if "Date" in df.columns and df["Date"].nunique() >= 8:
        monthly = aggregate_time(df, "Profit", "MS")
        if len(monthly) >= 2:
            worst = monthly.idxmin()
            days = int(df.loc[df["Date"].dt.to_period("M") == worst.to_period("M"), "Date"].nunique())
            note = f" (only {days} days of data - may be incomplete)" if days < 25 else ""
            out.append(Insight("warning", f"Worst month: {worst.strftime('%b %Y')} with profit of {_money(monthly.min(), symbol)}{note}."))
        cost_anom = detect_series_anomalies(aggregate_time(df, "Cost", "D"))
        spikes = cost_anom[cost_anom["is_anomaly"] & (cost_anom["direction"] == "high")]
        if len(spikes):
            top = spikes["z"].idxmax()
            out.append(
                Insight("warning", f"{len(spikes)} abnormal cost spike day(s); the largest was {top.strftime('%d %b %Y')} "
                                   f"({_money(spikes.loc[top, 'value'], symbol)} vs ~{_money(spikes.loc[top, 'baseline'], symbol)} normal).")
            )

    # 5. Pricing hint - measured *within* segments, so cheap high-volume products
    #    (e.g. accessories) do not create a misleading negative correlation.
    if volume_col and df[volume_col].nunique() > 1 and df["Revenue"].nunique() > 1:
        if dims:
            vol = df[volume_col] - df.groupby(dims[0])[volume_col].transform("mean")
            rev = df["Revenue"] - df.groupby(dims[0])["Revenue"].transform("mean")
        else:
            vol, rev = df[volume_col], df["Revenue"]
        corr = vol.corr(rev)
        if not np.isnan(corr) and corr < 0.3:
            out.append(Insight("warning", f"Within each {dims[0].lower() if dims else 'group'}, revenue is only weakly tied to {volume_col} "
                                          f"(r={corr:.2f}); pricing or discounting may be driving revenue."))
    return out
