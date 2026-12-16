import pandas as pd

from core.validation import apply_mapping, suggest_mapping, validate_and_clean


def test_suggest_mapping_uses_aliases_once():
    m = suggest_mapping(["order_date", "Item", "Zone", "Amount", "Expenses", "Qty", "Units"])
    assert m["Date"] == "order_date" and m["Product"] == "Item" and m["Region"] == "Zone"
    assert m["Revenue"] == "Amount" and m["Cost"] == "Expenses"
    assert m["Quantity"] == "Qty" and m["Sales"] == "Units"


def test_mapping_swap_does_not_clash():
    df = pd.DataFrame({"Revenue": [1, 2], "Cost": [10, 20]})
    out = apply_mapping(df, {"Revenue": "Cost", "Cost": "Revenue"})
    assert list(out["Revenue"]) == [10, 20] and list(out["Cost"]) == [1, 2]


def test_missing_required_columns_gives_friendly_error():
    r = validate_and_clean(pd.DataFrame({"x": [1]}), {"Revenue": None, "Cost": None})
    assert not r.ok and "required" in r.errors[0].lower()


def test_cleaning_numbers_dates_and_missing():
    raw = pd.DataFrame(
        {
            "Revenue": ["1,000", "₹2,000", "bad", "(500)"],
            "Cost": [400, 900, 10, 600],
            "Date": ["2026-01-01", "2026-01-02", "2026-01-03", "not a date"],
            "Product": ["A", None, "B", "A"],
        }
    )
    r = validate_and_clean(raw, suggest_mapping(list(raw.columns)))
    assert r.ok
    df = r.df
    assert len(df) == 2  # 'bad' revenue row and invalid-date row dropped
    assert df["Revenue"].tolist() == [1000, 2000]
    assert (df["Profit"] == df["Revenue"] - df["Cost"]).all()
    assert "Unknown" in df["Product"].tolist()
    assert any("Dropped" in w for w in r.warnings)


def test_unparseable_date_column_is_disabled_not_fatal():
    raw = pd.DataFrame({"Revenue": [1, 2, 3], "Cost": [1, 1, 1], "Date": ["x", "y", "z"]})
    r = validate_and_clean(raw, suggest_mapping(list(raw.columns)))
    assert r.ok and "Date" not in r.df.columns


def test_dimensions_and_volume_detection():
    raw = pd.DataFrame(
        {"Revenue": [10, 20, 30, 40], "Cost": [5, 5, 5, 5], "Product": list("ABAB"), "Region": list("XXYY"),
         "Quantity": [1, 2, 3, 4], "Sales": [9, 9, 9, 9]}
    )
    r = validate_and_clean(raw, suggest_mapping(list(raw.columns)))
    assert r.dimensions[:2] == ["Product", "Region"]
    assert r.volume_col == "Quantity"
