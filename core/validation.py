"""Column mapping, validation and cleaning of uploaded datasets."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

REQUIRED = ("Revenue", "Cost")
OPTIONAL = ("Date", "Product", "Region", "Sales", "Quantity")
CANONICAL = REQUIRED + OPTIONAL
NUMERIC = ("Revenue", "Cost", "Sales", "Quantity")

ALIASES: dict[str, tuple[str, ...]] = {
    "Revenue": ("revenue", "revenues", "total_revenue", "amount", "income", "turnover", "net_revenue"),
    "Cost": ("cost", "costs", "total_cost", "expense", "expenses", "cogs"),
    "Date": ("date", "order_date", "transaction_date", "invoice_date", "day", "timestamp", "datetime"),
    "Product": ("product", "product_name", "item", "item_name", "sku"),
    "Region": ("region", "area", "zone", "territory"),
    "Sales": ("sales", "units_sold", "units", "orders"),
    "Quantity": ("quantity", "qty"),
}

MAX_DIM_CARDINALITY = 50
_NON_DIM = ("Date", "Revenue", "Cost", "Profit", "Sales", "Quantity")


def _norm(name: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def suggest_mapping(columns: list[str]) -> dict[str, str | None]:
    """Guess which uploaded column plays which role. Each source column is used once."""
    normalised = {c: _norm(c) for c in columns}
    mapping: dict[str, str | None] = {k: None for k in CANONICAL}
    used: set[str] = set()
    for mode in ("exact", "alias"):
        for canon in CANONICAL:
            if mapping[canon] is not None:
                continue
            wanted = {_norm(canon)} if mode == "exact" else set(ALIASES[canon])
            for col, n in normalised.items():
                if col not in used and n in wanted:
                    mapping[canon] = col
                    used.add(col)
                    break
    return mapping


def apply_mapping(df: pd.DataFrame, mapping: dict[str, str | None]) -> pd.DataFrame:
    """Rename mapped source columns to the canonical names used by the analysis."""
    out = df.copy()
    chosen = {canon: src for canon, src in mapping.items() if src and src in out.columns}
    sources = set(chosen.values())
    # Move away any *unmapped* column that already uses a canonical name.
    for canon in chosen:
        if canon in out.columns and canon not in sources:
            out = out.rename(columns={canon: f"{canon}_original"})
    # Rename via temporary names so swaps such as Revenue<->Cost work.
    out = out.rename(columns={src: f"__tmp_{canon}" for canon, src in chosen.items()})
    out = out.rename(columns={f"__tmp_{canon}": canon for canon in chosen})
    return out


def _to_number(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype(str).str.replace(r"[,\s₹$€£]", "", regex=True)
    cleaned = cleaned.str.replace(r"^\((.*)\)$", r"-\1", regex=True)  # (100) -> -100
    return pd.to_numeric(cleaned, errors="coerce")


@dataclass
class ValidationResult:
    df: pd.DataFrame | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)
    volume_col: str | None = None

    @property
    def ok(self) -> bool:
        return not self.errors and self.df is not None


def detect_dimensions(df: pd.DataFrame) -> list[str]:
    """Categorical columns usable for segmenting (Product and Region first)."""
    dims = []
    for col in df.columns:
        if col in _NON_DIM:
            continue
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            continue
        if pd.api.types.is_numeric_dtype(s) and col not in ("Product", "Region"):
            continue
        if 2 <= s.nunique(dropna=True) <= MAX_DIM_CARDINALITY:
            dims.append(col)
    priority = [c for c in ("Product", "Region") if c in dims]
    return priority + [c for c in dims if c not in priority]


def pick_volume_column(df: pd.DataFrame) -> str | None:
    """Volume = units sold. Prefer Quantity, else Sales (documented as units/orders)."""
    for col in ("Quantity", "Sales"):
        if col in df.columns and df[col].notna().any():
            return col
    return None


def validate_and_clean(raw: pd.DataFrame, mapping: dict[str, str | None]) -> ValidationResult:
    res = ValidationResult(df=None)

    if raw is None or raw.empty:
        res.errors.append("The dataset has no rows.")
        return res

    missing = [c for c in REQUIRED if not mapping.get(c)]
    if missing:
        res.errors.append(f"Please map the required column(s): {', '.join(missing)}.")
        return res
    for canon, src in mapping.items():
        if src and src not in raw.columns:
            res.errors.append(f"Mapped column '{src}' for {canon} was not found in the file.")
    chosen = [s for s in mapping.values() if s]
    if len(chosen) != len(set(chosen)):
        res.errors.append("The same file column is mapped to more than one role.")
    if res.errors:
        return res

    df = apply_mapping(raw, mapping)
    n_start = len(df)

    for col in NUMERIC:
        if col in df.columns:
            df[col] = _to_number(df[col])

    bad = df[list(REQUIRED)].isna().any(axis=1)
    if bad.any():
        res.warnings.append(f"Dropped {int(bad.sum())} row(s) with missing/non-numeric Revenue or Cost.")
        df = df.loc[~bad].copy()
    if df.empty:
        res.errors.append("No valid rows remain after cleaning Revenue and Cost.")
        return res

    if "Date" in df.columns:
        parsed = pd.to_datetime(df["Date"], errors="coerce", format="mixed")
        invalid = parsed.isna()
        if invalid.mean() > 0.5:
            res.warnings.append("The Date column could not be parsed; time-based analysis is disabled.")
            df = df.drop(columns=["Date"])
        else:
            if invalid.any():
                res.warnings.append(f"Dropped {int(invalid.sum())} row(s) with an invalid Date.")
            df = df.loc[~invalid].copy()
            df["Date"] = parsed.loc[~invalid].dt.normalize()

    for col in list(df.columns):
        if col in ("Date",) + NUMERIC:
            continue
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            continue
        if col in ("Product", "Region") or not pd.api.types.is_numeric_dtype(s):
            df[col] = s.astype("object").where(s.notna(), "Unknown").astype(str).str.strip()

    if (df["Revenue"] < 0).any() or (df["Cost"] < 0).any():
        res.warnings.append("Some Revenue or Cost values are negative (refunds/credits?). They are kept as-is.")
    n_dup = int(df.duplicated().sum())
    if n_dup:
        res.warnings.append(f"{n_dup} fully duplicated row(s) found. They are kept; remove them if unintended.")
    if len(df) < n_start * 0.5:
        res.warnings.append("More than half of the rows were dropped - please check your column mapping.")

    df["Profit"] = df["Revenue"] - df["Cost"]
    df = df.reset_index(drop=True)

    res.df = df
    res.dimensions = detect_dimensions(df)
    res.volume_col = pick_volume_column(df)
    return res
