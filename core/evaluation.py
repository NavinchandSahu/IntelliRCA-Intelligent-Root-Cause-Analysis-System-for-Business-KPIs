"""Model evaluation for IntelliRCA.

Three kinds of "model" are evaluated, each in the way that fits it:

1. Driver model (RandomForest)  -> supervised metrics: cross-validated R2 / MAE / RMSE against
   simple baselines, an out-of-time test, and stability of the importance ranking.
2. Anomaly detectors            -> there are no labels, so anomalies are *injected* at known
   positions and precision / recall / false-alarm rate are measured, against alternative detectors.
3. Root-cause ranking           -> a known shift is injected into a known segment and we check
   whether the contribution analysis ranks that segment first.

Everything calls the same functions the app uses (core.analysis), so the numbers describe the real thing.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.analysis import (
    build_driver_model,
    contribution_analysis,
    detect_series_anomalies,
    prepare_driver_data,
    row_anomaly_scores,
    segment_contributions,
)


# ============================================================ 1. driver model (supervised)
def _ridge_baseline(num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        [("num", StandardScaler(), num_cols), ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)]
    )
    return Pipeline([("pre", pre), ("m", Ridge(alpha=1.0))])


def evaluate_driver_model(df: pd.DataFrame, target: str = "Margin %", n_splits: int = 5, seed: int = 42) -> dict:
    """Cross-validated accuracy, out-of-time accuracy and importance stability."""
    prep, msg = prepare_driver_data(df, target)
    if prep is None:
        return {"error": msg}
    data, num_cols, cat_cols, n_clipped = prep
    features = num_cols + cat_cols
    X, y = data[features], data[target]

    models = {
        "Random forest (used in app)": lambda: build_driver_model(num_cols, cat_cols, seed),
        "Ridge regression (simple baseline)": lambda: _ridge_baseline(num_cols, cat_cols),
        "Always predict the mean (no-skill)": lambda: DummyRegressor(strategy="mean"),
    }

    cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    for name, make in models.items():
        r = cross_validate(make(), X, y, cv=cv, scoring={"r2": "r2", "mae": "neg_mean_absolute_error",
                                                          "rmse": "neg_root_mean_squared_error"})
        rows.append({"Model": name, "R² (mean)": r["test_r2"].mean(), "R² (std)": r["test_r2"].std(),
                     "MAE": -r["test_mae"].mean(), "RMSE": -r["test_rmse"].mean()})
    cv_table = pd.DataFrame(rows)

    # Out-of-time: train on the earliest 75 %, test on the latest 25 % (what really happens in use).
    oot = None
    if "Date" in data.columns and data["Date"].nunique() >= 8:
        ordered = data.sort_values("Date", kind="stable")
        cut = int(len(ordered) * 0.75)
        tr, te = ordered.iloc[:cut], ordered.iloc[cut:]
        oot_rows = []
        for name, make in models.items():
            m = make().fit(tr[features], tr[target])
            pred = m.predict(te[features])
            oot_rows.append({"Model": name, "R² (out-of-time)": r2_score(te[target], pred),
                             "MAE": mean_absolute_error(te[target], pred)})
        oot = pd.DataFrame(oot_rows)

    # Stability: does the importance ranking depend on the random split?
    tops, top3 = [], []
    for s in range(5):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=s)
        m = build_driver_model(num_cols, cat_cols, seed=s).fit(X_tr, y_tr)
        p = permutation_importance(m, X_te, y_te, n_repeats=5, random_state=s, n_jobs=1)
        order = pd.Series(p.importances_mean, index=features).sort_values(ascending=False)
        tops.append(order.index[0])
        top3.append(set(order.index[:3]))
    modal = max(set(tops), key=tops.count)
    jacc = [len(a & b) / len(a | b) for a, b in itertools.combinations(top3, 2)]
    stability = {"top factor": modal, "top-1 agreement": tops.count(modal) / len(tops),
                 "top-3 overlap (Jaccard)": float(np.mean(jacc)), "n_rows": len(data),
                 "target std": float(y.std()), "n_clipped": n_clipped}
    return {"cv": cv_table, "oot": oot, "stability": stability, "target": target}


# ============================================ 2a. time-series anomaly detector (injected truth)
def _robust_scale(series: pd.Series, window: int = 7) -> float:
    base = series.rolling(window, center=True, min_periods=max(3, window // 2)).median()
    resid = series - base
    return float(1.4826 * np.nanmedian(np.abs(resid - np.nanmedian(resid)))) or float(np.nanstd(resid)) or 1.0


def _pick_positions(n: int, k: int, rng: np.random.Generator, spacing: int = 7) -> list[int]:
    chosen: list[int] = []
    for pos in rng.permutation(np.arange(3, n - 3)):
        if all(abs(pos - c) >= spacing for c in chosen):
            chosen.append(int(pos))
        if len(chosen) == k:
            break
    return chosen


def _detectors(window: int, threshold: float) -> dict:
    return {
        "Robust rolling-median (used in app)":
            lambda s: detect_series_anomalies(s, window=window, threshold=threshold)["is_anomaly"].to_numpy(),
        "Plain global z-score (|z| > 3)":
            lambda s: (np.abs((s - s.mean()) / s.std()) > 3).to_numpy(),
        "IsolationForest, fixed 15 % (v1 approach)":
            lambda s: IsolationForest(contamination=0.15, random_state=0).fit_predict(s.to_numpy().reshape(-1, 1)) == -1,
    }


def evaluate_series_detector(series: pd.Series, magnitudes=(3, 4, 6, 10), trials: int = 30, window: int = 7,
                             threshold: float = 3.5, seed: int = 0) -> dict:
    """Inject spikes of known size (in robust sigmas) and measure how well each detector finds them."""
    series = series.astype(float)
    n = len(series)
    if n < 30:
        return {"error": "Need at least 30 time points for a meaningful evaluation."}
    scale = _robust_scale(series, window)
    natural = detect_series_anomalies(series, window=window, threshold=threshold)["is_anomaly"].to_numpy()
    k = max(3, int(0.05 * n))
    rng = np.random.default_rng(seed)
    dets = _detectors(window, threshold)

    acc: dict[tuple[str, float], list] = {}
    for mag in magnitudes:
        for _ in range(trials):
            pos = _pick_positions(n, k, rng)
            sign = rng.choice([-1, 1], size=len(pos))
            s2 = series.copy()
            s2.iloc[pos] = s2.iloc[pos].to_numpy() + sign * mag * scale
            truth = np.zeros(n, bool)
            truth[pos] = True
            ignore = natural & ~truth  # real anomalies already in the data: not counted as false alarms
            for name, fn in dets.items():
                flag = np.asarray(fn(s2), bool)
                tp = int((flag & truth).sum())
                fp = int((flag & ~truth & ~ignore).sum())
                fn_ = int((truth & ~flag).sum())
                clean = int((~truth & ~ignore).sum())
                acc.setdefault((name, mag), []).append((tp, fp, fn_, clean))

    rows = []
    for (name, mag), vals in acc.items():
        tp, fp, fn_, clean = np.sum(vals, axis=0)
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn_) if tp + fn_ else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and (prec + rec) else float("nan")
        rows.append({"Detector": name, "Spike size (σ)": mag, "Precision": prec, "Recall": rec, "F1": f1,
                     "False alarms / 100 clean days": 100 * fp / clean})
    table = pd.DataFrame(rows)

    # Threshold sweep for the production detector (trade-off between catching spikes and false alarms)
    sweep_rows = []
    for thr in (2.5, 3.0, 3.5, 4.0, 5.0):
        tp = fp = fn_ = clean = 0
        rng2 = np.random.default_rng(seed + 1)
        for _ in range(trials):
            pos = _pick_positions(n, k, rng2)
            sign = rng2.choice([-1, 1], size=len(pos))
            mags = rng2.choice([3, 4, 6, 10], size=len(pos))
            s2 = series.copy()
            s2.iloc[pos] = s2.iloc[pos].to_numpy() + sign * mags * scale
            truth = np.zeros(n, bool)
            truth[pos] = True
            flag = detect_series_anomalies(s2, window=window, threshold=thr)["is_anomaly"].to_numpy()
            ignore = natural & ~truth
            tp += (flag & truth).sum(); fn_ += (truth & ~flag).sum()
            fp += (flag & ~truth & ~ignore).sum(); clean += (~truth & ~ignore).sum()
        sweep_rows.append({"Threshold": thr, "Recall": tp / (tp + fn_), "Precision": tp / (tp + fp) if tp + fp else float("nan"),
                           "False alarms / 100 clean days": 100 * fp / clean})
    return {"table": table, "sweep": pd.DataFrame(sweep_rows), "natural_flag_rate": float(natural.mean()), "n": n}


# ================================================ 2b. row-level IsolationForest (injected truth)
def evaluate_row_detector(df: pd.DataFrame, features: list[str], rate: float = 0.03, trials: int = 8,
                          contamination: float = 0.03, seed: int = 0) -> dict:
    features = [f for f in features if f in df.columns]
    if len(df) < 100 or not features:
        return {"error": "Need at least 100 rows."}
    rng = np.random.default_rng(seed)
    kinds = {"Cost × 4 (cost blow-up)": ("Cost", 4.0), "Revenue × 0.25 (revenue crash)": ("Revenue", 0.25)}
    rows = []
    setups = {"Multivariate IsolationForest (used in app)": (features, contamination),
              "Profit-only IsolationForest, 15 % (v1 approach)": (["Profit"], 0.15)}
    for kind, (col, factor) in kinds.items():
        for sname, (feats, cont) in setups.items():
            aucs, aps, precs, recs = [], [], [], []
            for _ in range(trials):
                d = df.copy()
                idx = rng.choice(len(d), size=max(3, int(rate * len(d))), replace=False)
                truth = np.zeros(len(d), bool)
                truth[idx] = True
                d.loc[d.index[idx], col] = d.loc[d.index[idx], col] * factor
                d["Profit"] = d["Revenue"] - d["Cost"]
                out = row_anomaly_scores(d, feats, cont)
                if out is None:
                    continue
                scores, flags = out
                aucs.append(roc_auc_score(truth, scores)); aps.append(average_precision_score(truth, scores))
                tp = (flags & truth).sum()
                precs.append(tp / flags.sum() if flags.sum() else 0.0); recs.append(tp / truth.sum())
            rows.append({"Injected problem": kind, "Detector": sname, "ROC-AUC": np.mean(aucs),
                         "Avg precision": np.mean(aps), "Precision @ flag": np.mean(precs), "Recall @ flag": np.mean(recs)})
    return {"table": pd.DataFrame(rows), "rate": rate}


# ===================================================== 3. root-cause ranking (injected truth)
def evaluate_rca_ranking(df: pd.DataFrame, dims: list[str], shifts=(0.05, 0.10, 0.20, 0.40), trials: int = 40,
                         seed: int = 0, window_days: int = 30) -> dict:
    """Shrink revenue of one known segment in the 'current' window and check we find it."""
    if "Date" not in df.columns or not dims:
        return {"error": "Needs a Date column and at least one segment column."}
    lo = df["Date"].min()
    span = (df["Date"].max() - lo).days + 1
    w = min(window_days, span // 2)
    if w < 7:
        return {"error": "Need at least 14 days of data."}
    base = df[(df["Date"] >= lo) & (df["Date"] < lo + pd.Timedelta(days=w))]
    cur0 = df[(df["Date"] >= lo + pd.Timedelta(days=w)) & (df["Date"] < lo + pd.Timedelta(days=2 * w))]
    use_dims = dims[:2]
    rng = np.random.default_rng(seed)
    combos = cur0.groupby(use_dims).size().reset_index()[use_dims].astype(str).to_records(index=False).tolist()
    if len(combos) < 2:
        return {"error": "Need at least two segments."}

    rows = []
    for shift in shifts:
        top1_parent = top3_exact = dim1_top1 = 0
        for _ in range(trials):
            seg = combos[int(rng.integers(len(combos)))]
            mask = np.ones(len(cur0), bool)
            for d, v in zip(use_dims, seg):
                mask &= (cur0[d].astype(str) == v).to_numpy()
            cur = cur0.copy()
            cur.loc[mask, "Revenue"] = cur.loc[mask, "Revenue"] * (1 - shift)
            cur["Profit"] = cur["Revenue"] - cur["Cost"]
            label = " | ".join(f"{d}={v}" for d, v in zip(use_dims, seg))
            ranked = segment_contributions(base, cur, "Profit", use_dims, max_dims=len(use_dims), top_n=3)
            parents = {f"{d}={v}" for d, v in zip(use_dims, seg)}
            if len(ranked):
                top = ranked.iloc[0]["segment"]
                top1_parent += int(top == label or top in parents)
                top3_exact += int(label in set(ranked["segment"]))
            t1, _tot = contribution_analysis(base, cur, "Profit", use_dims[0])
            dim1_top1 += int(str(t1.index[0]) == seg[0])
        rows.append({"Injected revenue drop": f"{shift:.0%}", "Top-1 is the segment or its parent": top1_parent / trials,
                     "Exact segment in top-3": top3_exact / trials,
                     f"Top-1 {use_dims[0]} is correct": dim1_top1 / trials})
    return {"table": pd.DataFrame(rows), "dims": use_dims, "window_days": w, "n_segments": len(combos)}


# ============================================================================== report
def _md(df: pd.DataFrame, fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(format(v, fmt[c]) if c in fmt and isinstance(v, (int, float, np.floating)) and v == v
                         else (f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def build_report(results: dict, dataset_name: str) -> str:
    L = [f"# IntelliRCA model evaluation - {dataset_name}", ""]

    d = results.get("driver")
    L += ["## 1. Driver model (RandomForest)", ""]
    if not d or "error" in d:
        L += [f"_Skipped: {d.get('error') if d else 'not run'}_", ""]
    else:
        L += [f"Target: **{d['target']}** · {d['stability']['n_rows']:,} rows · target std = {d['stability']['target std']:.2f}", "",
              "**Cross-validated (5-fold, random split)**", "", _md(d["cv"]), ""]
        if d["oot"] is not None:
            L += ["**Out-of-time test** (train on earliest 75 %, test on latest 25 %)", "", _md(d["oot"]), ""]
        st = d["stability"]
        L += [f"**Importance stability over 5 random splits:** top factor = `{st['top factor']}`, "
              f"same top factor in {st['top-1 agreement']:.0%} of runs, top-3 overlap = {st['top-3 overlap (Jaccard)']:.2f}",
              f"Extreme target values capped before training: {st['n_clipped']} row(s).", ""]

    s = results.get("series")
    L += ["## 2a. Time-series anomaly detector", ""]
    if not s or "error" in s:
        L += [f"_Skipped: {s.get('error') if s else 'not run'}_", ""]
    else:
        L += [f"Series of {s['n']} points; spikes injected at known positions (size in robust σ), 5 % of points per trial. "
              f"Natural flag rate on the untouched series: {s['natural_flag_rate']:.1%}.", "",
              _md(s["table"]), "", "**Threshold sweep for the app's detector** (mixed spike sizes 3-10σ)", "", _md(s["sweep"]), ""]

    r = results.get("rows")
    L += ["## 2b. Row-level outlier detector (IsolationForest)", ""]
    if not r or "error" in r:
        L += [f"_Skipped: {r.get('error') if r else 'not run'}_", ""]
    else:
        L += [f"{r['rate']:.0%} of rows corrupted per trial.", "", _md(r["table"]), ""]

    c = results.get("rca")
    L += ["## 3. Root-cause ranking", ""]
    if not c or "error" in c:
        L += [f"_Skipped: {c.get('error') if c else 'not run'}_", ""]
    else:
        L += [f"Revenue of one {' × '.join(c['dims'])} segment was cut in the current {c['window_days']}-day window "
              f"({c['n_segments']} possible segments); did the analysis point at it?", "", _md(c["table"]), ""]
    return "\n".join(L)


def run_all(df: pd.DataFrame, dims: list[str], volume_col: str | None, trials: int = 30) -> dict:
    res: dict = {"driver": evaluate_driver_model(df)}
    if "Date" in df.columns:
        res["series"] = evaluate_series_detector(df.groupby("Date")["Profit"].sum().sort_index(), trials=trials)
    res["rows"] = evaluate_row_detector(df, ["Revenue", "Cost", "Profit"] + ([volume_col] if volume_col else []),
                                        trials=max(3, trials // 4))
    res["rca"] = evaluate_rca_ranking(df, dims, trials=trials + 10)
    return res
