# Operations Data Governance & Anomaly Detection Platform

A working proof-of-concept that automates the kind of manual work described in
operations, BI, and data-governance job postings: ingesting messy multi-source
transaction data, enforcing governance rules, catching statistical anomalies
before they reach a report, and surfacing all of it in a live dashboard.

Built to demo end-to-end in an interview or a pre-sales/discovery call —
run three scripts, open one dashboard, and walk through the architecture live.

## Why this project exists

Operations and BI teams routinely lose hours to manual reconciliation and
full-portfolio scans looking for bad data. This POC shows what it looks like
when that work is automated: a pipeline that ingests, validates, flags, and
reports without a human doing the first pass.

## Architecture

```mermaid
flowchart LR
    A[Synthetic Transaction Feed<br/>generate_data.py] --> B[ETL + Governance Checks<br/>etl_pipeline.py]
    B --> C[(SQLite Warehouse<br/>warehouse.db)]
    B --> D[governance_violations.csv]
    C --> E[Anomaly Detection<br/>Isolation Forest + K-Means<br/>anomaly_detection.py]
    E --> C
    C --> F[Streamlit Dashboard<br/>dashboard.py]
```

**Pipeline stages**

1. **`src/generate_data.py`** — generates ~12,000 synthetic borrower/lender
   transactions across 4 regions and 4 processing teams, with realistic
   anomalies deliberately injected (negative amounts, missing lender IDs,
   duplicate transaction IDs, out-of-range amounts, invalid currency codes).
2. **`src/etl_pipeline.py`** — applies governance rules (referential integrity,
   valid enumerations, range checks, duplicate detection), splits records into
   clean vs. violation, computes daily KPIs, and loads everything into a local
   SQLite warehouse.
3. **`src/anomaly_detection.py`** — engineers per-borrower features (z-score of
   transaction amount, transaction frequency), runs an **Isolation Forest** to
   flag statistically anomalous individual transactions, and a **K-Means**
   model to segment borrowers into behavioral cohorts for prioritized review.
4. **`dashboard.py`** — a Streamlit console with KPI cards, a volume/
   reconciliation trend, a filterable flagged-anomalies table, and a cohort
   scatter plot.

## Run it locally

```bash
cd project-1-dataops-anomaly-poc
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt

python src/generate_data.py       # -> data/raw_transactions.csv
python src/etl_pipeline.py        # -> data/warehouse.db, governance_violations.csv
python src/anomaly_detection.py   # -> data/flagged_anomalies.csv

streamlit run dashboard.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`).

## Run the tests

```bash
pytest -v
```

## Talking points for an interview / discovery call

- **Data governance enforcement**: the pipeline encodes concrete rules
  (referential integrity, enumeration validity, duplicate detection, range
  checks) rather than relying on manual review — the same class of rule set
  used for regulatory-compliant reporting.
- **Anomaly detection choice**: Isolation Forest was chosen over a simple
  threshold rule because it catches multivariate outliers (e.g., an amount
  that's normal in isolation but anomalous for that specific borrower's
  history) — the z-score and frequency features make that possible.
- **Cohort clustering**: K-Means groups borrowers by behavior so an ops team
  can prioritize which cohort to review first instead of scanning the full
  portfolio — directly mirrors a full-portfolio-scan reduction use case.
- **Why SQLite, not a "real" warehouse**: keeps the POC dependency-free and
  runnable by anyone in under 5 minutes; the same code swaps to Postgres/
  Snowflake by changing the connection string — worth saying out loud if asked
  about production scaling.
- **CI**: `.github/workflows/ci.yml` runs the full pipeline + test suite on
  every push, so this isn't just a notebook — it's built and verified like a
  real deliverable.

## Repo structure

```
project-1-dataops-anomaly-poc/
├── src/
│   ├── generate_data.py
│   ├── etl_pipeline.py
│   └── anomaly_detection.py
├── tests/
│   └── test_pipeline.py
├── dashboard.py
├── requirements.txt
└── .github/workflows/ci.yml
```
