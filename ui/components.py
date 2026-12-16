"""Small Streamlit helpers and number formatting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.analysis import Insight


def money(x: float, symbol: str = "₹") -> str:
    if x is None or pd.isna(x):
        return "n/a"
    return f"{'-' if x < 0 else ''}{symbol}{abs(x):,.0f}"


def pct(x: float, digits: int = 1) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.{digits}%}"


def show_chart(fig, key: str | None = None) -> None:
    """Render a Plotly figure full-width (works across Streamlit versions)."""
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_table(df: pd.DataFrame, **kwargs) -> None:
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kwargs)


def render_insights(insights: list[Insight]) -> None:
    for i in insights:
        getattr(st, i.level if i.level in ("success", "info", "warning", "error") else "info")(i.text)


def num_col(label: str, fmt: str = "%.0f"):
    return st.column_config.NumberColumn(label, format=fmt)


def delta_text(cur: float, base: float, symbol: str = "") -> str | None:
    if pd.isna(cur) or pd.isna(base):
        return None
    d = cur - base
    rel = f" ({d / abs(base):+.1%})" if base else ""
    return f"{'-' if d < 0 else '+'}{symbol}{abs(d):,.0f}{rel}"


def clean_inf(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)
