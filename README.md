# Operations Data Governance & Anomaly Detection Platform

A working proof-of-concept that automates the kind of manual work common in operations, BI, and data-governance roles: ingesting messy multi-source transaction data, enforcing governance rules, catching statistical anomalies before they reach a report, and surfacing all of it in a live dashboard.

Runnable end to end in under 5 minutes: three scripts and one dashboard command.

## Why this project exists

Operations and BI teams routinely lose hours to manual reconciliation and full-portfolio scans looking for bad data. This POC shows what it looks like when that work is automated: a pipeline that ingests, validates, flags, and reports without a human doing the first pass.

## Pipeline stages

1. src/generate_data.py - generates ~12,000 synthetic borrower/lender transactions across 4 regions and 4 processing teams, with realistic anomalies deliberately injected.
2. src/etl_pipeline.py - applies governance rules such as referential integrity, valid enumerations, range checks, and duplicate detection, splits records into clean vs. violation, computes daily KPIs, and loads everything into a local SQLite warehouse.
3. src/anomaly_detection.py - engineers per-borrower features, runs an Isolation Forest to flag statistically anomalous individual transactions, and a K-Means model to segment borrowers into behavioral cohorts.
4. dashboard.py - a Streamlit console with KPI cards, a volume/reconciliation trend, a filterable flagged-anomalies table, and a cohort scatter plot.

## Run it locally

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/generate_data.py
python src/etl_pipeline.py
python src/anomaly_detection.py

streamlit run dashboard.py

Open the local URL Streamlit prints, usually http://localhost:8501.

## Run the tests

pytest -v

## Key Design Decisions

- Data governance enforcement: the pipeline encodes concrete rules rather than relying on manual review, the same class of rule set used for regulatory-compliant reporting.
- Anomaly detection choice: Isolation Forest catches multivariate outliers, for example an amount that is normal in isolation but anomalous for that specific borrower's history.
- Cohort clustering: K-Means groups borrowers by behavior so an ops team can prioritize which cohort to review first instead of scanning the full portfolio.
- Why SQLite, not a real warehouse: keeps the POC dependency-free and runnable by anyone in under 5 minutes; swaps to Postgres or Snowflake by changing the connection string.
- CI: .github/workflows/ci.yml runs the full pipeline and test suite on every push.

## Repo structure

project-1-dataops-anomaly-poc/ contains src/, tests/, dashboard.py, requirements.txt, and .github/workflows/ci.yml
