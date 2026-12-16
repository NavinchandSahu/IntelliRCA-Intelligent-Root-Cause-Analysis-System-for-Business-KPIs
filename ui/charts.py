"""Plotly figures. Each function returns a figure; rendering happens in the pages."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

POS, NEG, NEUTRAL, WARN = "#10b981", "#ef4444", "#6366f1", "#f59e0b"


def _layout(fig: go.Figure, title: str | None = None, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=title,
        height=height,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        legend=dict(orientation="h", y=-0.2),
        hovermode="x unified",
    )
    return fig


def trend_chart(series: pd.Series, title: str, rolling: int = 7, anomalies: pd.DataFrame | None = None,
                baseline: pd.Series | None = None) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=series.index, y=series.values, mode="lines", name=title, line=dict(color=NEUTRAL, width=1.6))
    if baseline is not None:
        fig.add_scatter(x=baseline.index, y=baseline.values, mode="lines", name="Expected (rolling median)",
                        line=dict(color=WARN, dash="dot", width=1.2))
    elif rolling and len(series) >= rolling:
        fig.add_scatter(x=series.index, y=series.rolling(rolling).mean(), mode="lines",
                        name=f"{rolling}-period average", line=dict(color=WARN, dash="dot", width=1.2))
    if anomalies is not None and len(anomalies):
        fig.add_scatter(x=anomalies.index, y=anomalies["value"], mode="markers", name="Anomaly",
                        marker=dict(color=NEG, size=11, symbol="x"))
    return _layout(fig, title)


def segment_bar(values: pd.Series, title: str, symbol: str = "") -> go.Figure:
    v = values.sort_values()
    fig = go.Figure(
        go.Bar(x=v.values, y=[str(i) for i in v.index], orientation="h",
               marker_color=[POS if x >= 0 else NEG for x in v.values],
               hovertemplate=f"%{{y}}: {symbol}%{{x:,.0f}}<extra></extra>")
    )
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, height=max(260, 28 * len(v) + 90))


def donut(values: pd.Series, title: str) -> go.Figure:
    v = values[values > 0]
    fig = go.Figure(go.Pie(labels=[str(i) for i in v.index], values=v.values, hole=0.55, sort=False))
    fig.update_layout(hovermode="closest")
    return _layout(fig, title)


def histogram(values: pd.Series, title: str) -> go.Figure:
    fig = go.Figure(go.Histogram(x=values, nbinsx=40, marker_color=NEUTRAL))
    fig.add_vline(x=0, line_dash="dash", line_color=NEG)
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, height=300)


def margin_heatmap(df: pd.DataFrame, rows: str, cols: str, title: str) -> go.Figure:
    g = df.groupby([rows, cols])[["Profit", "Revenue"]].sum()
    margin = (g["Profit"] / g["Revenue"].replace(0, np.nan)).unstack(cols)
    fig = go.Figure(
        go.Heatmap(z=margin.values, x=[str(c) for c in margin.columns], y=[str(i) for i in margin.index],
                   colorscale="RdYlGn", zmid=0, text=np.round(margin.values * 100, 1), texttemplate="%{text}%",
                   colorbar=dict(title="Margin", tickformat=".0%"))
    )
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, height=max(280, 50 * len(margin) + 120))


def waterfall(base: float, cur: float, deltas: pd.Series, title: str, good_when_up: bool = True,
              top_n: int = 8, symbol: str = "") -> go.Figure:
    d = deltas.sort_values(key=lambda x: x.abs(), ascending=False)
    top, rest = d.head(top_n), d.iloc[top_n:]
    labels = ["Baseline"] + [str(i) for i in top.index] + (["Other"] if len(rest) else []) + ["Current"]
    values = [base] + list(top.values) + ([float(rest.sum())] if len(rest) else []) + [cur]
    measure = ["absolute"] + ["relative"] * (len(labels) - 2) + ["total"]
    up, down = (POS, NEG) if good_when_up else (NEG, POS)
    fig = go.Figure(
        go.Waterfall(x=labels, y=values, measure=measure, connector=dict(line=dict(color="rgba(148,163,184,.5)")),
                     increasing=dict(marker=dict(color=up)), decreasing=dict(marker=dict(color=down)),
                     totals=dict(marker=dict(color=NEUTRAL)),
                     hovertemplate=f"%{{x}}: {symbol}%{{y:,.0f}}<extra></extra>")
    )
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, height=400)


def pvm_waterfall(base_rev: float, cur_rev: float, volume: float, mix: float, price: float, symbol: str = "") -> go.Figure:
    labels = ["Baseline revenue", "Volume", "Mix", "Price", "Current revenue"]
    fig = go.Figure(
        go.Waterfall(x=labels, y=[base_rev, volume, mix, price, cur_rev],
                     measure=["absolute", "relative", "relative", "relative", "total"],
                     increasing=dict(marker=dict(color=POS)), decreasing=dict(marker=dict(color=NEG)),
                     totals=dict(marker=dict(color=NEUTRAL)),
                     hovertemplate=f"%{{x}}: {symbol}%{{y:,.0f}}<extra></extra>")
    )
    fig.update_layout(hovermode="closest")
    return _layout(fig, "Revenue change: volume vs mix vs price", height=380)


def importance_bar(imp: pd.DataFrame, title: str) -> go.Figure:
    d = imp.head(12).iloc[::-1]
    fig = go.Figure(go.Bar(x=d["Importance"], y=d["Factor"], orientation="h", marker_color=NEUTRAL,
                           error_x=dict(type="data", array=d["Std"], visible=True)))
    fig.update_layout(hovermode="closest", xaxis_title="Drop in model score when the factor is shuffled")
    return _layout(fig, title, height=max(280, 30 * len(d) + 100))


def grouped_bar(a: pd.Series, b: pd.Series, name_a: str, name_b: str, title: str) -> go.Figure:
    idx = a.index.union(b.index)
    fig = go.Figure()
    fig.add_bar(x=[str(i) for i in idx], y=a.reindex(idx).fillna(0).values, name=name_a, marker_color=NEUTRAL)
    fig.add_bar(x=[str(i) for i in idx], y=b.reindex(idx).fillna(0).values, name=name_b, marker_color=WARN)
    fig.update_layout(barmode="group")
    return _layout(fig, title)
