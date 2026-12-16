"""Streamlit pages. All heavy logic lives in ``core``; this file only wires UI to it."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from core import db
from core.analysis import (
    METRICS,
    aggregate_time,
    build_insights,
    compute_kpis,
    contribution_analysis,
    detect_row_anomalies,
    detect_series_anomalies,
    driver_analysis,
    explain_anomaly_date,
    group_summary,
    price_volume_mix,
    sdiv,
    segment_contributions,
)
from core.config import BASE_DIR, Settings
from core.periods import PRESETS, PeriodPair, preset_periods, slice_period
from core.report import build_excel, build_markdown
from core.storage import StorageError, check_upload, read_dataframe, resolve_path, save_bytes
from core.validation import CANONICAL, REQUIRED, suggest_mapping, validate_and_clean
from ui import charts
from ui.components import (
    clean_inf,
    delta_text,
    money,
    num_col,
    pct,
    render_insights,
    show_chart,
    show_table,
)

PAGE_HOME, PAGE_GUIDE, PAGE_ANALYZE = "🏠 Home", "📘 Guide", "📈 Analyze"
PAGE_HISTORY, PAGE_COMPARE = "🕒 History", "⚖️ Compare datasets"
PAGES = [PAGE_HOME, PAGE_GUIDE, PAGE_ANALYZE, PAGE_HISTORY, PAGE_COMPARE]
SAMPLE_PATH = BASE_DIR / "sample_data" / "sample_sales.csv"
SECTIONS = ["Overview", "Root cause", "Anomalies", "Drivers", "Findings & export"]


# ----------------------------------------------------------------------------- state
def init_state(engine) -> None:
    st.session_state.setdefault("page", PAGE_HOME)
    st.session_state.setdefault("active_upload_id", None)
    st.session_state.setdefault("uploader_nonce", 0)
    # Deep link ?id=<number> - parsed as an integer, never used as a path.
    if "deeplink_done" not in st.session_state:
        st.session_state["deeplink_done"] = True
        raw = st.query_params.get("id")
        if raw and str(raw).isdigit() and db.get_upload(engine, int(raw)):
            st.session_state["active_upload_id"] = int(raw)
            st.session_state["page"] = PAGE_ANALYZE


def _open_dataset(upload_id: int) -> None:  # used as a button callback
    st.session_state["active_upload_id"] = upload_id
    st.session_state["page"] = PAGE_ANALYZE


def _close_dataset() -> None:
    st.session_state["active_upload_id"] = None
    st.session_state["uploader_nonce"] += 1


# --------------------------------------------------------------------------- caching
@st.cache_data(show_spinner=False)
def _load_raw(upload_dir: str, stored_name: str) -> pd.DataFrame:
    return read_dataframe(resolve_path(upload_dir, stored_name))


@st.cache_data(show_spinner=False)
def _validate(raw: pd.DataFrame, mapping: dict):
    return validate_and_clean(raw, mapping)


@st.cache_data(show_spinner="Training the driver model…")
def _drivers(df: pd.DataFrame, target: str):
    return driver_analysis(df, target)


# ------------------------------------------------------------------------ simple pages
def page_home() -> None:
    st.subheader("Find out *why* your KPIs moved, not just that they did")
    st.markdown(
        """
Upload a sales / finance dataset and IntelliRCA will:

- **Compare two periods** and rank the products, regions and combinations that explain the change
- **Split revenue changes** into volume, mix and price effects
- **Detect anomalies** in daily revenue, cost or profit - and point to the segment behind each one
- **Rank the factors** associated with margin (discounts, quantity, region, …)
- **Write plain-language findings** and export them to Excel or Markdown

👉 Open **📈 Analyze** to upload a file, or try the built-in sample dataset (it contains planted problems to find).
        """
    )


def page_guide() -> None:
    st.subheader("Preparing your dataset")
    st.markdown(
        """
**Required columns:** `Revenue`, `Cost`  
**Optional columns:** `Date`, `Product`, `Region`, `Sales`, `Quantity` - plus any extra columns
(e.g. `Discount_Pct`) which are used as segments or as drivers.

Your column names do not have to match exactly: after uploading you can **map** your own columns
(e.g. `Amount` → `Revenue`). Common names are detected automatically.

| Column | Used for |
|---|---|
| Revenue, Cost | Profit = Revenue − Cost; every analysis |
| Date | Trends, period comparison, anomaly detection |
| Product, Region, other text columns | Segmenting: "where did the change come from?" |
| Quantity (or Sales) | **Volume** (units sold) for the price / volume / mix split. If both exist, Quantity is used. |
| Numeric extras (Discount, Marketing…) | Candidate **drivers** of margin |

**How the analysis works**
- *Root cause* compares a **current** period with a **baseline** period (choose a preset in the sidebar) and shows each segment's
  contribution to the change.
- *Anomalies* use a rolling median and a robust z-score, so the number of flagged days depends on your data and the
  sensitivity you choose - not on a fixed quota.
- *Drivers* show statistical **association**, not proof of cause. Check the model score (R²) before trusting them.

Files up to 50 MB (`.csv`, `.xlsx`). Rows with unreadable Revenue/Cost values are dropped, and you are told how many.
        """
    )


# ------------------------------------------------------------------- upload & analysis
@dataclass
class Ctx:
    df: pd.DataFrame
    dims: list[str]
    volume_col: str | None
    pair: PeriodPair | None
    symbol: str
    name: str
    key: str  # unique per dataset, used for widget keys


def _ingest(settings: Settings, engine, name: str, data: bytes) -> bool:
    try:
        check_upload(name, data, settings.allowed_extensions, settings.max_upload_mb)
        stored_name, digest = save_bytes(settings.upload_dir, name, data)
        uid, created = db.add_upload(
            engine, file_name=name[:255], stored_name=stored_name, digest=digest, size=len(data)
        )
    except StorageError as exc:
        st.error(str(exc))
        return False
    if not created:
        st.toast("This exact file was uploaded before - reopening it.", icon="ℹ️")
    st.session_state["active_upload_id"] = uid  # already on the Analyze page; don't touch the nav widget
    return True


def _upload_view(settings: Settings, engine) -> None:
    st.subheader("Upload a dataset")
    file = st.file_uploader(
        "CSV or Excel file", type=["csv", "xlsx"], key=f"uploader_{st.session_state['uploader_nonce']}"
    )
    if file is not None and _ingest(settings, engine, file.name, file.getvalue()):
        st.rerun()
    st.caption(f"Max {settings.max_upload_mb} MB. Required columns: Revenue and Cost (you can map your own names next).")
    if SAMPLE_PATH.exists() and st.button("✨ Try the sample dataset"):
        if _ingest(settings, engine, "sample_sales.csv", SAMPLE_PATH.read_bytes()):
            st.rerun()


def _mapping_ui(raw: pd.DataFrame, key: str) -> dict[str, str | None]:
    cols = list(raw.columns)
    suggested = suggest_mapping(cols)
    needs_attention = any(suggested[c] is None for c in REQUIRED)
    none_label = "— none —"
    mapping: dict[str, str | None] = {}
    with st.expander("🧩 Column mapping", expanded=needs_attention):
        st.caption("Tell IntelliRCA which of your columns plays which role. Detected automatically where possible.")
        grid = st.columns(4)
        for i, canon in enumerate(CANONICAL):
            options = [none_label] + cols
            default = options.index(suggested[canon]) if suggested[canon] in cols else 0
            label = f"{canon}{' *' if canon in REQUIRED else ''}"
            choice = grid[i % 4].selectbox(label, options, index=default, key=f"map_{key}_{canon}")
            mapping[canon] = None if choice == none_label else choice
    return mapping


def _sidebar_filters(df: pd.DataFrame, dims: list[str], key: str, symbol_default: str):
    st.sidebar.header("Settings")
    symbol = st.sidebar.text_input("Currency symbol", symbol_default, max_chars=3, key=f"sym_{key}")
    st.sidebar.header("Filters")
    out = df
    if "Date" in df.columns:
        lo, hi = df["Date"].min().date(), df["Date"].max().date()
        rng = st.sidebar.date_input("Date range", (lo, hi), min_value=lo, max_value=hi, key=f"rng_{key}")
        if isinstance(rng, (tuple, list)) and len(rng) == 2:
            out = out[(out["Date"] >= pd.Timestamp(rng[0])) & (out["Date"] <= pd.Timestamp(rng[1]))]
    for dim in dims[:4]:
        options = sorted(df[dim].unique().tolist())
        chosen = st.sidebar.multiselect(dim, options, key=f"flt_{key}_{dim}")
        if chosen:
            out = out[out[dim].isin(chosen)]
    return out, symbol


def _sidebar_comparison(df: pd.DataFrame, key: str) -> PeriodPair | None:
    if "Date" not in df.columns or df["Date"].nunique() < 4:
        return None
    st.sidebar.header("Comparison (root cause)")
    preset = st.sidebar.selectbox("Compare", PRESETS, index=1, key=f"preset_{key}")
    if preset != "Custom":
        pair = preset_periods(df["Date"], preset)
        if pair is None:
            st.sidebar.caption("⚠️ Not enough history for this preset - choose another or use Custom.")
        else:
            st.sidebar.caption(pair.describe())
        return pair
    lo, hi = df["Date"].min().date(), df["Date"].max().date()
    mid = lo + (hi - lo) / 2
    base = st.sidebar.date_input("Baseline period", (lo, mid), min_value=lo, max_value=hi, key=f"cb_{key}")
    cur = st.sidebar.date_input("Current period", (mid, hi), min_value=lo, max_value=hi, key=f"cc_{key}")
    if all(isinstance(x, (tuple, list)) and len(x) == 2 for x in (base, cur)):
        return PeriodPair(*(pd.Timestamp(t) for t in (*base, *cur)))
    return None


def page_analyze(settings: Settings, engine) -> None:
    active = st.session_state.get("active_upload_id")
    if active is None:
        _upload_view(settings, engine)
        return

    rec = db.get_upload(engine, active)
    if rec is None:
        _close_dataset()
        st.rerun()

    top = st.columns([6, 2])
    top[0].subheader(f"📂 {rec['file_name']}")
    top[1].button("Choose another dataset", on_click=_close_dataset)

    try:
        raw = _load_raw(str(settings.upload_dir), rec["stored_name"])
    except StorageError as exc:
        st.error(str(exc))
        return

    key = str(rec["id"])
    mapping = _mapping_ui(raw, key)
    res = _validate(raw, mapping)
    for e in res.errors:
        st.error(e)
    if not res.ok:
        return
    for w in res.warnings:
        st.warning(w)

    # Persist headline KPIs once so History / Compare load instantly.
    if rec.get("revenue") is None:
        db.update_kpis(engine, rec["id"], len(res.df), compute_kpis(res.df))

    df, symbol = _sidebar_filters(res.df, res.dimensions, key, settings.currency_symbol)
    if df.empty:
        st.warning("The current filters leave no data. Adjust them in the sidebar.")
        return
    pair = _sidebar_comparison(df, key)
    ctx = Ctx(df, res.dimensions, res.volume_col, pair, symbol, rec["file_name"], key)

    section = st.radio("Section", SECTIONS, horizontal=True, key=f"section_{key}", label_visibility="collapsed")
    {"Overview": _overview, "Root cause": _root_cause, "Anomalies": _anomalies,
     "Drivers": _drivers_section, "Findings & export": _findings}[section](ctx)


# ---------------------------------------------------------------------------- sections
def _overview(ctx: Ctx) -> None:
    df, sym = ctx.df, ctx.symbol
    k = compute_kpis(df)
    c = st.columns(5)
    c[0].metric("Revenue", money(k["revenue"], sym))
    c[1].metric("Cost", money(k["cost"], sym))
    c[2].metric("Profit", money(k["profit"], sym))
    c[3].metric("Margin", pct(k["margin"]))
    c[4].metric("Loss-making rows", pct(k["loss_ratio"]))

    if ctx.pair is not None:
        base, cur = slice_period(df, ctx.pair.base_start, ctx.pair.base_end), slice_period(df, ctx.pair.cur_start, ctx.pair.cur_end)
        if len(base) and len(cur):
            kb, kc = compute_kpis(base), compute_kpis(cur)
            st.caption(f"Current period vs baseline - {ctx.pair.describe()}")
            m = st.columns(4)
            m[0].metric("Revenue (current)", money(kc["revenue"], sym), delta_text(kc["revenue"], kb["revenue"], sym))
            m[1].metric("Cost (current)", money(kc["cost"], sym), delta_text(kc["cost"], kb["cost"], sym), delta_color="inverse")
            m[2].metric("Profit (current)", money(kc["profit"], sym), delta_text(kc["profit"], kb["profit"], sym))
            if not (np.isnan(kc["margin"]) or np.isnan(kb["margin"])):
                m[3].metric("Margin (current)", pct(kc["margin"]), f"{(kc['margin'] - kb['margin']) * 100:+.1f} pp")

    if "Date" in df.columns:
        st.markdown("#### Trend")
        a, b = st.columns(2)
        metric = a.selectbox("Metric", METRICS, key=f"tm_{ctx.key}")
        freq_label = b.selectbox("Granularity", ["Daily", "Weekly", "Monthly"], key=f"tf_{ctx.key}")
        freq = {"Daily": "D", "Weekly": "W", "Monthly": "MS"}[freq_label]
        series = aggregate_time(df, metric, freq)
        if len(series) > 1:
            show_chart(charts.trend_chart(series, f"{metric} ({freq_label.lower()})"), key=f"trend_{ctx.key}")

    if ctx.dims:
        st.markdown("#### Segments")
        dim = st.selectbox("Break down by", ctx.dims, key=f"sd_{ctx.key}")
        g = group_summary(df, dim, ctx.volume_col)
        a, b = st.columns(2)
        with a:
            show_chart(charts.segment_bar(g["Profit"], f"Profit by {dim}", sym), key=f"bar_{ctx.key}")
        with b:
            show_chart(charts.donut(g["Revenue"], f"Revenue share by {dim}"), key=f"donut_{ctx.key}")
        show_table(
            clean_inf(g.sort_values("Profit", ascending=False)),
            column_config={"Margin": st.column_config.NumberColumn("Margin", format="percent"),
                           "Loss rows %": num_col("Loss rows %", "%.1f")},
        )
        if len(ctx.dims) >= 2:
            st.markdown("#### Margin heatmap")
            r, cdim = st.columns(2)
            row_dim = r.selectbox("Rows", ctx.dims, index=0, key=f"hr_{ctx.key}")
            col_opts = [d for d in ctx.dims if d != row_dim]
            col_dim = cdim.selectbox("Columns", col_opts, key=f"hc_{ctx.key}")
            show_chart(charts.margin_heatmap(df, row_dim, col_dim, f"Margin: {row_dim} × {col_dim}"), key=f"heat_{ctx.key}")

    st.markdown("#### Profit per transaction")
    show_chart(charts.histogram(df["Profit"], "Distribution of profit per row"), key=f"hist_{ctx.key}")


def _root_cause(ctx: Ctx) -> None:
    sym = ctx.symbol
    if "Date" not in ctx.df.columns:
        st.info("Root-cause comparison needs a Date column. Map one in *Column mapping*.")
        return
    if ctx.pair is None:
        st.info("Pick a valid comparison in the sidebar (the chosen preset needs more history, or the custom ranges are incomplete).")
        return
    base, cur = slice_period(ctx.df, ctx.pair.base_start, ctx.pair.base_end), slice_period(ctx.df, ctx.pair.cur_start, ctx.pair.cur_end)
    if base.empty or cur.empty:
        st.warning("One of the two periods contains no data. Choose different periods in the sidebar.")
        return
    st.caption(f"Current vs baseline: {ctx.pair.describe()}")

    metric = st.selectbox("What changed?", METRICS, key=f"rm_{ctx.key}")
    good_when_up = metric != "Cost"
    b_tot, c_tot = float(base[metric].sum()), float(cur[metric].sum())
    m = st.columns(3)
    m[0].metric(f"{metric} - baseline", money(b_tot, sym))
    m[1].metric(f"{metric} - current", money(c_tot, sym), delta_text(c_tot, b_tot, sym),
                delta_color="normal" if good_when_up else "inverse")
    m[2].metric("Change", money(c_tot - b_tot, sym))
    if metric == "Profit":
        d_rev, d_cost = cur["Revenue"].sum() - base["Revenue"].sum(), cur["Cost"].sum() - base["Cost"].sum()
        st.info(f"Δ Profit = Δ Revenue ({money(d_rev, sym)}) − Δ Cost ({money(d_cost, sym)}) = {money(d_rev - d_cost, sym)}")

    if not ctx.dims:
        st.info("Add a Product/Region (or other text) column to see *where* the change came from.")
        return

    st.markdown("#### Where did the change come from?")
    dim = st.selectbox("Break down by", ctx.dims, key=f"rd_{ctx.key}")
    table, totals = contribution_analysis(base, cur, metric, dim)
    show_chart(charts.waterfall(totals["base"], totals["current"], table["delta"], f"{metric}: baseline → current by {dim}",
                                good_when_up, symbol=sym), key=f"wf_{ctx.key}")
    disp = table.assign(share_of_change=table["share_of_change"] * 100, delta_pct=table["delta_pct"] * 100)
    show_table(
        clean_inf(disp),
        column_config={"base": num_col("Baseline"), "current": num_col("Current"), "delta": num_col("Change"),
                       "delta_pct": num_col("Change %", "%.1f"), "share_of_change": num_col("Share of total change %", "%.1f")},
    )

    st.markdown("#### Top contributing segments (single and two-way)")
    seg = segment_contributions(base, cur, metric, ctx.dims, top_n=10)
    seg_disp = seg.assign(share_of_change=seg["share_of_change"] * 100)
    show_table(
        clean_inf(seg_disp),
        column_config={"segment": "Segment", "level": st.column_config.NumberColumn("Dims", format="%d"),
                       "base": num_col("Baseline"), "current": num_col("Current"), "delta": num_col("Change"),
                       "share_of_change": num_col("Share of total change %", "%.1f")},
        hide_index=True,
    )
    st.caption("Shares can exceed 100% or be negative when some segments move the opposite way to the total.")

    if ctx.volume_col:
        st.markdown("#### Revenue: volume vs mix vs price")
        pdim = st.selectbox("Segment by", ctx.dims, key=f"pd_{ctx.key}")
        pvm = price_volume_mix(base, cur, pdim, ctx.volume_col)
        tot = pvm[["Revenue change", "Volume effect", "Mix effect", "Price effect"]].sum()
        show_chart(charts.pvm_waterfall(float(base["Revenue"].sum()), float(cur["Revenue"].sum()), float(tot["Volume effect"]),
                                        float(tot["Mix effect"]), float(tot["Price effect"]), sym), key=f"pvm_{ctx.key}")
        worst = pvm["Price effect"].idxmin()
        if pvm.loc[worst, "Price effect"] < 0:
            st.warning(f"Largest negative price effect: **{worst}** ({money(pvm.loc[worst, 'Price effect'], sym)}) - "
                       f"revenue per unit fell from {money(pvm.loc[worst, 'Base price'], sym)} to {money(pvm.loc[worst, 'Current price'], sym)}. "
                       "Check discounts and price changes.")
        show_table(clean_inf(pvm), column_config={c: num_col(c) for c in pvm.columns})
        st.caption(f"Volume = units from '{ctx.volume_col}'. Volume + Mix + Price add up exactly to the revenue change.")


def _anomalies(ctx: Ctx) -> None:
    sym, df = ctx.symbol, ctx.df
    if "Date" not in df.columns or df["Date"].nunique() < 8:
        st.info("Anomaly detection needs a Date column with at least 8 distinct days.")
        return
    a, b, c = st.columns(3)
    metric = a.selectbox("Metric", METRICS, key=f"am_{ctx.key}")
    threshold = b.slider("Sensitivity (z-score threshold)", 2.0, 6.0, 3.5, 0.1, key=f"at_{ctx.key}",
                         help="Lower = more days flagged. 3.5 is a common robust default.")
    window = c.selectbox("Baseline window (days)", [5, 7, 14, 21], index=1, key=f"aw_{ctx.key}")

    series = aggregate_time(df, metric, "D")
    res = detect_series_anomalies(series, window=window, threshold=threshold)
    flagged = res[res["is_anomaly"]]
    show_chart(charts.trend_chart(series, f"Daily {metric}", anomalies=flagged, baseline=res["baseline"]), key=f"an_{ctx.key}")

    if flagged.empty:
        st.success("No anomalous days at this sensitivity. Lower the threshold to be stricter.")
    else:
        st.markdown(f"**{len(flagged)} anomalous day(s)** - most extreme first (cause = segment furthest from its own usual level that day):")
        rows = []
        for date, r in flagged.reindex(flagged["z"].abs().sort_values(ascending=False).index).head(15).iterrows():
            why = explain_anomaly_date(df, date, metric, ctx.dims[:3])
            cause = " · ".join(f"{w['dimension']}={w['segment']} ({money(w['deviation'], sym)} vs usual)" for w in why)
            rows.append({"Date": date.date(), "Direction": r["direction"], "Actual": r["value"], "Expected": r["baseline"],
                         "z-score": r["z"], "Likely cause": cause})
        show_table(pd.DataFrame(rows), column_config={"Actual": num_col("Actual"), "Expected": num_col("Expected"),
                                                      "z-score": num_col("z-score", "%.1f")}, hide_index=True)

    with st.expander("Row-level outliers (multivariate IsolationForest)"):
        feats = [f for f in ["Revenue", "Cost", "Profit", ctx.volume_col] if f]
        contamination = st.slider("Expected share of outlier rows", 0.005, 0.10, 0.03, 0.005, key=f"ac_{ctx.key}")
        out = detect_row_anomalies(df, feats, contamination)
        st.caption(f"Uses {', '.join(feats)} together, so a row can be unusual in combination even if each value looks normal.")
        show_table(out.head(100), hide_index=True)


def _drivers_section(ctx: Ctx) -> None:
    target = st.selectbox("Explain which outcome?", ["Margin %", "Profit"], key=f"dt_{ctx.key}")
    result, msg = _drivers(ctx.df, target)
    if result is None:
        st.info(msg)
        return
    show_chart(charts.importance_bar(result.importances, f"Factors associated with {target}"), key=f"drv_{ctx.key}")
    score = f"cross-validated R² = {result.r2_cv:.2f} ± {result.r2_cv_std:.2f} over 5 folds ({result.n_rows:,} rows)"
    if result.r2_cv < 0.1:
        st.warning(f"The model explains little of the variation ({score}), so treat these rankings as weak hints.")
    elif result.r2_cv_std > 0.15:
        st.warning(f"The model's accuracy is unstable across folds ({score}); rankings may not be reliable.")
    else:
        st.success(f"Model quality: {score}.")
    if result.n_clipped:
        st.caption(f"{result.n_clipped} extreme row(s) were capped before training so a single bad row cannot distort the model.")
    top = result.importances.iloc[0]
    st.write(f"Strongest associated factor: **{top['Factor']}**.")
    show_table(result.importances, hide_index=True)
    st.caption("Revenue, Cost and Profit are excluded - they define profit, so they would trivially 'explain' it. "
               "This shows association, not proof of cause.")


def _findings(ctx: Ctx) -> None:
    insights = build_insights(ctx.df, ctx.dims, ctx.volume_col, ctx.pair, ctx.symbol)
    render_insights(insights)
    kpis = compute_kpis(ctx.df)

    st.markdown("#### Export")
    tables: dict[str, pd.DataFrame] = {}
    if "Date" in ctx.df.columns:
        tables["Daily"] = ctx.df.groupby("Date")[["Revenue", "Cost", "Profit"]].sum()
    for dim in ctx.dims[:2]:
        tables[f"By {dim}"[:31]] = group_summary(ctx.df, dim, ctx.volume_col)
    if ctx.pair is not None and ctx.dims:
        base, cur = slice_period(ctx.df, ctx.pair.base_start, ctx.pair.base_end), slice_period(ctx.df, ctx.pair.cur_start, ctx.pair.cur_end)
        if len(base) and len(cur):
            tables["Top segments (Profit)"] = segment_contributions(base, cur, "Profit", ctx.dims, top_n=20)
            if ctx.volume_col:
                tables["Price-volume-mix"] = price_volume_mix(base, cur, ctx.dims[0], ctx.volume_col)
    a, b = st.columns(2)
    a.download_button("⬇️ Excel report", build_excel(kpis, insights, clean_dict(tables), ctx.symbol),
                      file_name="intellirca_report.xlsx",
                      mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    b.download_button("⬇️ Markdown summary", build_markdown(ctx.name, kpis, insights, ctx.symbol),
                      file_name="intellirca_summary.md", mime="text/markdown")


def clean_dict(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {k: clean_inf(v) for k, v in tables.items()}


# ------------------------------------------------------------------------------ history
def _request_delete(upload_id: int) -> None:
    st.session_state["confirm_delete"] = upload_id


def _cancel_delete() -> None:
    st.session_state["confirm_delete"] = None


def page_history(settings: Settings, engine) -> None:
    st.subheader("🕒 Upload history")
    rows = db.list_uploads(engine)
    if not rows:
        st.info("No datasets uploaded yet.")
        return

    pending = st.session_state.get("confirm_delete")
    if pending is not None:
        rec = db.get_upload(engine, pending)
        if rec:
            st.warning(f"Delete **{rec['file_name']}** and its stored file? This cannot be undone.")
            y, n, _ = st.columns([1, 1, 6])
            if y.button("Yes, delete", type="primary"):
                try:
                    resolve_path(settings.upload_dir, rec["stored_name"]).unlink(missing_ok=True)
                except StorageError:
                    pass
                db.delete_upload(engine, pending)
                if st.session_state.get("active_upload_id") == pending:
                    st.session_state["active_upload_id"] = None
                st.session_state["confirm_delete"] = None
                st.rerun()
            n.button("Cancel", on_click=_cancel_delete)

    widths = [4, 2.4, 1.2, 2, 2, 1.2, 1.2]
    for col, label in zip(st.columns(widths), ["Dataset", "Uploaded", "Rows", "Revenue", "Profit", "", ""]):
        col.markdown(f"**{label}**")
    st.divider()
    for r in rows:
        c = st.columns(widths)
        c[0].write(r["file_name"])
        c[1].write(r["uploaded_at"].strftime("%d %b %Y %H:%M"))
        c[2].write(f"{r['n_rows']:,}" if r["n_rows"] else "–")
        c[3].write(money(r["revenue"], settings.currency_symbol) if r["revenue"] is not None else "–")
        c[4].write(money(r["profit"], settings.currency_symbol) if r["profit"] is not None else "–")
        c[5].button("Open", key=f"open_{r['id']}", on_click=_open_dataset, args=(r["id"],))
        c[6].button("🗑️", key=f"del_{r['id']}", on_click=_request_delete, args=(r["id"],), help="Delete")


# ------------------------------------------------------------------------------ compare
def _prepare(settings: Settings, rec: dict):
    raw = _load_raw(str(settings.upload_dir), rec["stored_name"])
    return _validate(raw, suggest_mapping(list(raw.columns)))


def page_compare(settings: Settings, engine) -> None:
    st.subheader("⚖️ Compare two datasets")
    rows = db.list_uploads(engine)
    if len(rows) < 2:
        st.info("Upload at least two datasets to compare them.")
        return
    labels = {r["id"]: f"{r['file_name']} · {r['uploaded_at']:%d %b %Y %H:%M}" for r in rows}
    a, b = st.columns(2)
    id_a = a.selectbox("Dataset A (baseline)", list(labels), format_func=labels.get, key="cmp_a")
    id_b = b.selectbox("Dataset B (current)", list(labels), index=1, format_func=labels.get, key="cmp_b")
    if id_a == id_b:
        st.info("Choose two different datasets.")
        return
    try:
        ra, rb = _prepare(settings, db.get_upload(engine, id_a)), _prepare(settings, db.get_upload(engine, id_b))
    except StorageError as exc:
        st.error(str(exc))
        return
    for name, r in (("A", ra), ("B", rb)):
        if not r.ok:
            st.error(f"Dataset {name} could not be prepared: {' '.join(r.errors)} Open it in *Analyze* and fix the column mapping.")
            return

    sym = settings.currency_symbol
    ka, kb = compute_kpis(ra.df), compute_kpis(rb.df)
    st.dataframe(
        pd.DataFrame({
            "KPI": ["Rows", "Revenue", "Cost", "Profit", "Margin %", "Loss-making rows %"],
            "A": [ka["rows"], ka["revenue"], ka["cost"], ka["profit"], ka["margin"] * 100, ka["loss_ratio"] * 100],
            "B": [kb["rows"], kb["revenue"], kb["cost"], kb["profit"], kb["margin"] * 100, kb["loss_ratio"] * 100],
        }).assign(**{"B − A": lambda d: d["B"] - d["A"]}),
        hide_index=True,
    )
    shared = [d for d in ra.dimensions if d in rb.dimensions]
    if not shared:
        st.info("No shared segment column (e.g. Product) in both datasets, so no breakdown is available.")
        return
    dim = st.selectbox("Compare by", shared, key="cmp_dim")
    table, totals = contribution_analysis(ra.df, rb.df, "Profit", dim)
    show_chart(charts.grouped_bar(ra.df.groupby(dim)["Profit"].sum(), rb.df.groupby(dim)["Profit"].sum(), "A", "B",
                                  f"Profit by {dim}"), key="cmp_bar")
    show_chart(charts.waterfall(totals["base"], totals["current"], table["delta"], f"Profit A → B by {dim}", symbol=sym), key="cmp_wf")
    show_table(clean_inf(table.assign(share_of_change=table["share_of_change"] * 100, delta_pct=table["delta_pct"] * 100)),
               column_config={"share_of_change": num_col("Share of change %", "%.1f"), "delta_pct": num_col("Change %", "%.1f")})
