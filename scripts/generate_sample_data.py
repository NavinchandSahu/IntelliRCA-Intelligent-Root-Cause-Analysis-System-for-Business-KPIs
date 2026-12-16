"""Generate sample_data/sample_sales.csv with a known, planted story.

Planted problems (so you can check that IntelliRCA finds them):
  1. In the last 30 days, 'Laptop' in 'West' is heavily discounted -> revenue per unit collapses.
  2. 'Tablet' in 'North' has a one-day cost spike (e.g. a bulk purchase booked in error).
  3. 'Accessory' is high volume but has a thin margin everywhere.
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
dates = pd.date_range("2026-06-01", "2026-11-30", freq="D")
products = {  # base price, unit cost, base daily units
    "Laptop": (60000, 46000, 4),
    "Phone": (30000, 22000, 6),
    "Tablet": (25000, 18000, 4),
    "Accessory": (1500, 1300, 30),
}
regions = {"North": 1.0, "South": 0.9, "East": 0.8, "West": 1.1}
last30_start = dates.max() - pd.Timedelta(days=29)
spike_day = pd.Timestamp("2026-09-15")

rows = []
for d in dates:
    season = 1 + 0.08 * np.sin(2 * np.pi * d.dayofyear / 365) + (0.1 if d.dayofweek >= 5 else 0)
    for p, (price, unit_cost, units) in products.items():
        for r, rf in regions.items():
            qty = max(1, int(round(units * rf * season * rng.normal(1, 0.08))))
            discount = float(np.clip(rng.normal(5, 1.5), 0, 15))
            if p == "Laptop" and r == "West" and d >= last30_start:
                discount = float(np.clip(rng.normal(35, 3), 25, 45))
            revenue = qty * price * (1 - discount / 100) * rng.normal(1, 0.02)
            cost = qty * unit_cost * rng.normal(1, 0.02)
            if p == "Tablet" and r == "North" and d == spike_day:
                cost *= 25
            marketing = float(np.clip(rng.normal(3, 1), 0, 8))
            rows.append((d.date().isoformat(), p, r, qty, round(revenue, 2), round(cost, 2), round(discount, 1), round(marketing, 1)))

df = pd.DataFrame(rows, columns=["Date", "Product", "Region", "Sales", "Revenue", "Cost", "Discount_Pct", "Marketing_Pct"])
out = Path(__file__).resolve().parent.parent / "sample_data" / "sample_sales.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"Wrote {len(df):,} rows to {out}")
