"""
ETL + data-governance layer for the DataOps Anomaly Detection POC.

Reads the raw transaction feed, applies data-governance validation rules
(the kind of checks a real capital-markets ops team enforces: referential
integrity, valid enumerations, duplicate detection, range checks), writes a
governance violations log, and loads the cleaned data + rollup KPIs into a
local SQLite warehouse that the dashboard and anomaly-detection layer read from.

Run:
    python src/etl_pipeline.py
Outputs:
    data/warehouse.db            (SQLite: clean_transactions, kpi_daily, governance_violations)
    data/governance_violations.csv
"""

import os
import sqlite3

import pandas as pd

RAW_PATH = os.path.join("data", "raw_transactions.csv")
DB_PATH = os.path.join("data", "warehouse.db")
VIOLATIONS_PATH = os.path.join("data", "governance_violations.csv")

VALID_STATUSES = {"Settled", "Pending", "Reconciled", "Exception"}
VALID_CURRENCIES = {"USD", "EUR", "GBP"}
MAX_REASONABLE_AMOUNT = 500_000  # flags egregious outliers before modeling even runs


def load_raw(path=RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def run_governance_checks(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Applies governance rules and splits records into (clean, violations).
    A record can trip more than one rule; violations are logged per rule so
    the "governance breach" reporting mirrors what a real ops team would see.
    """
    violations = []

    def flag(mask, rule_name):
        hits = df[mask].copy()
        if len(hits):
            hits["violation_rule"] = rule_name
            violations.append(hits)

    flag(df["lender_id"].isna(), "missing_lender_id")
    flag(df["borrower_id"].isna(), "missing_borrower_id")
    flag(df["amount"] < 0, "negative_amount")
    flag(df["amount"].abs() > MAX_REASONABLE_AMOUNT, "amount_out_of_range")
    flag(~df["status"].isin(VALID_STATUSES), "invalid_status_code")
    flag(~df["currency"].isin(VALID_CURRENCIES), "invalid_currency_code")
    flag(df["transaction_id"].duplicated(keep="first"), "duplicate_transaction_id")

    violations_df = (
        pd.concat(violations).drop_duplicates(subset=["transaction_id", "violation_rule"])
        if violations else pd.DataFrame(columns=list(df.columns) + ["violation_rule"])
    )

    bad_ids = set(violations_df["transaction_id"]) if len(violations_df) else set()
    clean_df = df[~df["transaction_id"].isin(bad_ids)].copy()

    return clean_df, violations_df


def compute_daily_kpis(clean_df: pd.DataFrame) -> pd.DataFrame:
    df = clean_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    kpi = (
        df.groupby("date")
        .agg(
            transaction_count=("transaction_id", "count"),
            total_amount=("amount", "sum"),
            avg_amount=("amount", "mean"),
            reconciliation_rate=("reconciled_flag", "mean"),
        )
        .reset_index()
        .sort_values("date")
    )
    return kpi


def load_to_warehouse(clean_df, violations_df, kpi_df, db_path=DB_PATH):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        clean_df.to_sql("clean_transactions", conn, if_exists="replace", index=False)
        violations_df.to_sql("governance_violations", conn, if_exists="replace", index=False)
        kpi_df.to_sql("kpi_daily", conn, if_exists="replace", index=False)
    finally:
        conn.close()


def main():
    raw = load_raw()
    clean, violations = run_governance_checks(raw)
    kpis = compute_daily_kpis(clean)

    load_to_warehouse(clean, violations, kpis)
    violations.to_csv(VIOLATIONS_PATH, index=False)

    clean.to_csv(os.path.join("data", "clean_transactions.csv"), index=False)

    print(f"Raw records:        {len(raw)}")
    print(f"Governance breaches:{len(violations)} ({len(violations)/len(raw):.2%})")
    print(f"Clean records:      {len(clean)}")
    print(f"Loaded warehouse -> {DB_PATH}")


if __name__ == "__main__":
    main()
