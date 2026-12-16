"""Report exports (Excel workbook and Markdown summary)."""
from __future__ import annotations

import io
from datetime import datetime

import pandas as pd

from core.analysis import Insight


def build_excel(kpis: dict, insights: list[Insight], tables: dict[str, pd.DataFrame], symbol: str = "₹") -> bytes:
    """One workbook: Summary + one sheet per supplied table."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        summary = pd.DataFrame(
            [
                ("Rows", kpis["rows"]),
                (f"Revenue ({symbol})", kpis["revenue"]),
                (f"Cost ({symbol})", kpis["cost"]),
                (f"Profit ({symbol})", kpis["profit"]),
                ("Margin", kpis["margin"]),
                ("Loss-making rows (share)", kpis["loss_ratio"]),
            ],
            columns=["KPI", "Value"],
        )
        summary.to_excel(xw, sheet_name="Summary", index=False)
        pd.DataFrame([(i.level.upper(), i.text) for i in insights], columns=["Level", "Finding"]).to_excel(
            xw, sheet_name="Findings", index=False
        )
        for name, table in tables.items():
            if table is None or len(table) == 0:
                continue
            table.to_excel(xw, sheet_name=name[:31], index=not isinstance(table.index, pd.RangeIndex))
        for ws in xw.book.worksheets:  # readable column widths
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 80)
    return buf.getvalue()


def build_markdown(dataset_name: str, kpis: dict, insights: list[Insight], symbol: str = "₹") -> str:
    icon = {"error": "🔴", "warning": "🟠", "info": "🔵", "success": "🟢"}
    lines = [
        f"# IntelliRCA report - {dataset_name}",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M}_",
        "",
        "## Key figures",
        f"- Revenue: {symbol}{kpis['revenue']:,.0f}",
        f"- Cost: {symbol}{kpis['cost']:,.0f}",
        f"- Profit: {symbol}{kpis['profit']:,.0f}",
        f"- Margin: {kpis['margin']:.1%}" if kpis["margin"] == kpis["margin"] else "- Margin: n/a",
        f"- Loss-making transactions: {kpis['loss_ratio']:.1%}",
        "",
        "## Findings",
    ]
    lines += [f"- {icon.get(i.level, '•')} {i.text}" for i in insights]
    return "\n".join(lines) + "\n"
