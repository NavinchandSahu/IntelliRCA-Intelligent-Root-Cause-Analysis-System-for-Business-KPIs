# IntelliRCA - Intelligent Root-Cause Analysis for Business KPIs

Upload a sales/finance dataset and find out **why** revenue, cost or profit changed - not just that it did.

## Features

| Area | What you get |
|---|---|
| **Root cause** | Compare a current vs baseline period; rank products, regions and two-way combinations by their contribution to the change; waterfall charts |
| **Price / volume / mix** | Splits a revenue change into volume, mix and price effects per segment (reconciles exactly) |
| **Anomalies** | Rolling-median + robust z-score on daily Revenue/Cost/Profit, adjustable sensitivity, each anomaly linked to the segment behind it; optional multivariate row outliers |
| **Drivers** | Permutation importance of non-financial factors (discount, quantity, region …) on margin or profit, with a held-out R² so you know how far to trust it |
| **Findings & export** | Plain-language findings, Excel workbook and Markdown summary |
| **Data handling** | Column-mapping UI, validation with clear messages, SHA-256 de-duplicated upload history, dataset comparison, delete |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

No database setup is needed: without `DATABASE_URL` the app uses a local SQLite file (`data/intellirca.db`).
On the **Analyze** page click **✨ Try the sample dataset**.

### What the sample dataset should reveal
`sample_data/sample_sales.csv` (regenerate with `python scripts/generate_sample_data.py`) has three planted problems:
1. **Laptop in West** is heavily discounted in the last 30 days → Root cause shows it as the top contributor and the price/volume/mix split shows a *price* effect, not a volume one.
2. **Tablet in North** has a one-day cost spike on 15 Sep 2026 → Anomalies flags it and names the segment.
3. **Accessory** is high-volume with thin margins → listed in Findings.

## Configuration (`.env`, see `.env.example`)

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | local SQLite | e.g. `mysql+pymysql://rca_user:PASSWORD@localhost:3306/rca_system` |
| `UPLOAD_DIR` | `uploads` | where uploaded files are stored |
| `MAX_UPLOAD_MB` | `50` | upload limit (also set `server.maxUploadSize` in `.streamlit/config.toml`) |
| `CURRENCY_SYMBOL` | `₹` | default currency symbol (editable in the sidebar) |
| `APP_PASSWORD` | empty | optional shared password for the whole app |

### MySQL
Create a dedicated user (see the commented lines in `sql/schema.sql`), set `DATABASE_URL`, start the app - the table is created automatically.

### Docker
```bash
echo "MYSQL_PASSWORD=choose-a-password" > .env
docker compose up --build        # http://localhost:8501
```

## Dataset format
Required: `Revenue`, `Cost`. Optional: `Date`, `Product`, `Region`, `Sales`, `Quantity`, plus any extra text columns (used as segments) or numeric columns (used as drivers).
Your own column names can be mapped in the app. **Volume** for the price/volume/mix split is `Quantity` if present, otherwise `Sales` (treated as units/orders).

## Project structure
```
app.py                   entry point (routing, optional password gate)
core/                    pure logic - no Streamlit imports
  analysis.py            KPIs, anomalies, contribution, price/volume/mix, drivers, insights
  validation.py          column mapping + cleaning
  periods.py             comparison-period presets
  storage.py             safe file storage (sanitised names, traversal guard)
  db.py                  SQLAlchemy layer (MySQL or SQLite)
  report.py              Excel / Markdown export
  config.py              settings from environment
ui/                      Streamlit pages, Plotly charts, theme
tests/                   pytest suite incl. a headless end-to-end app test
scripts/generate_sample_data.py
scripts/evaluate_models.py   model evaluation (core/evaluation.py)
sample_data/sample_sales.csv
```

## Evaluating the models

```bash
python scripts/evaluate_models.py                    # sample data; writes evaluation_report.md
python scripts/evaluate_models.py --csv my_data.csv  # your own data
python scripts/evaluate_models.py --quick            # fewer trials
```
Because anomaly and root-cause detection have no labelled answers, the script **injects known problems** (spikes, cost blow-ups,
a revenue drop in one segment) and measures whether they are found. The driver model is scored with cross-validation, an
out-of-time test and a stability check, each against simple baselines. See `evaluation_report.md` for the latest numbers on the sample data.

## Tests
```bash
pip install -r requirements-dev.txt
pytest
```
The suite covers path-traversal protection, DB de-duplication, validation edge cases, the exact price/volume/mix reconciliation,
detection of the planted sample problems, and a headless walk through every page of the app.

## What changed from v1

| v1 problem | Now |
|---|---|
| `?file=` used in a file path (path traversal) | Datasets are opened by integer id; stored names are sanitised and verified to stay inside `uploads/` |
| DB `root`/`password` hard-coded | `DATABASE_URL` from environment / `.env` |
| Table never created → crash on fresh DB | Created automatically |
| Same name re-uploaded overwrote the file / was ignored | Content-hash storage and de-duplication |
| Every widget change re-saved the file and retrained the model | Upload handled once; heavy steps cached |
| Missing columns → `KeyError` | Column mapping + validation messages |
| `Cost/Revenue` with revenue 0 → `inf` | Safe division |
| Month grouping merged different years | Year-month grouping |
| Matplotlib figures never closed | Plotly figures (no leak) |
| IsolationForest on Profit only, always flags 15% | Robust time-series detection with adjustable sensitivity + optional multivariate model |
| "Drivers" were circular (Profit vs Revenue/Cost) | Financial columns excluded; held-out R² shown |
| Descriptive `groupby().min()` only | Period comparison, contribution analysis, price/volume/mix |
| ~700 duplicated lines in `app.py` / `styledapp.py` | One app, one theme |
| README promised reports/comparison | Excel/Markdown export and dataset comparison implemented |
| No tests, no requirements | pytest suite, `requirements.txt`, Dockerfile |
| Driver model score came from one lucky split; one extreme row broke it (found by the evaluation) | 5-fold cross-validated R², extreme targets capped, regression test |

## Known limitations
- `APP_PASSWORD` is a single shared password. There are no per-user accounts or per-user history.
- Driver analysis shows statistical association, not causation. The forest cannot extrapolate to values it has never seen (e.g. a brand-new discount level): out-of-time R² is lower than cross-validated R² - see the evaluation report.
- The MySQL and Docker setups were written to standard practice but not run against a live MySQL server or Docker daemon during development; the SQLite path and the full app are tested.
- Not included yet: scheduled runs / alerts, direct database or warehouse connectors.
