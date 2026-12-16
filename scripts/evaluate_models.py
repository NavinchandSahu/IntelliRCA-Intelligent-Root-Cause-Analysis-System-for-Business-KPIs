"""Evaluate the models used by IntelliRCA.

    python scripts/evaluate_models.py                      # uses sample_data/sample_sales.csv
    python scripts/evaluate_models.py --csv my_data.csv    # your own data (column names are auto-mapped)
    python scripts/evaluate_models.py --quick              # fewer trials, faster
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from core.evaluation import build_report, run_all  # noqa: E402
from core.validation import suggest_mapping, validate_and_clean  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(ROOT / "sample_data" / "sample_sales.csv"))
    ap.add_argument("--out", default=str(ROOT / "evaluation_report.md"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    path = Path(args.csv)
    raw = pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path)
    res = validate_and_clean(raw, suggest_mapping(list(raw.columns)))
    if not res.ok:
        print("Dataset problem:", *res.errors, sep="\n  - ")
        return 1
    t0 = time.time()
    results = run_all(res.df, res.dimensions, res.volume_col, trials=10 if args.quick else 30)
    report = build_report(results, path.name)
    Path(args.out).write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved to {args.out}  ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
