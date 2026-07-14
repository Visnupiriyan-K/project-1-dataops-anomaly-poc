"""
Streamlit dashboard for the DataOps Anomaly Detection POC.

This is the screen you pull up live in an interview: KPI cards, a volume/
reconciliation trend, a flagged-anomalies table with filters, and a cohort
scatter plot. It reads only from the local SQLite warehouse built by
src/etl_pipeline.py and src/anomaly_detection.py -- run the pipeline first.

Run:
    streamlit run dashboard.py
"""

import os
import sqlite3

import pandas as pd
import plotly.express as px
import streamlit as st

DB_PATH = os.path.join("data", "warehouse.db")

st.set_page_config(page_title="Ops Data Governance & Anomaly Console", layout="wide")


@st.cache_data
def load_table(table_name):
    conn = sqlite3.connect(DB_PATH)
    try:
        return pd.read_sql(f"SELECT * FROM {table_name}", conn)
    finally:
        conn.close()


def main():
    st.title("Operations Data Governance & Anomaly Detection Console")
    st.caption(
        "Proof-of-concept: automated ETL + governance validation + ML-based anomaly "
        "detection over simulated capital-markets transaction data."
    )

    if not os.path.exists(DB_PATH):
        st.error(
            "No warehouse found yet. From the project-1-dataops-anomaly-poc folder, run:\n\n"
            "1. python src/generate_data.py\n2. python src/etl_pipeline.py\n"
            "3. python src/anomaly_detection.py\n\nthen re-run this dashboard."
        )
        return

    kpi = load_table("kpi_daily")
    scored = load_table("scored_transactions")
    violations = load_table("governance_violations")

    kpi["date"] = pd.to_datetime(kpi["date"])

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Transactions (clean)", f"{len(scored):,}")
    col2.metric("Total Volume", f"${scored['amount'].sum():,.0f}")
    col3.metric("Avg. Reconciliation Rate", f"{kpi['reconciliation_rate'].mean():.1%}")
    col4.metric("Governance Breaches Caught", f"{len(violations):,}")

    st.subheader("Daily Transaction Volume & Reconciliation Rate")
    fig = px.line(kpi, x="date", y=["transaction_count", "reconciliation_rate"],
                  labels={"value": "Value", "date": "Date", "variable": "Metric"})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Flagged Anomalies")
    flagged = scored[scored["anomaly_score"] > 0].sort_values("if_raw_score", ascending=False)

    teams = ["All"] + sorted(scored["processing_team"].dropna().unique().tolist())
    team_filter = st.selectbox("Filter by processing team", teams)
    if team_filter != "All":
        flagged = flagged[flagged["processing_team"] == team_filter]

    st.dataframe(
        flagged[["transaction_id", "date", "borrower_id", "amount", "status",
                 "processing_team", "cohort", "if_raw_score"]].head(200),
        use_container_width=True,
    )

    st.subheader("Borrower Cohort Segmentation (K-Means)")
    cohort_view = scored.groupby("cohort").agg(
        borrowers=("borrower_id", "nunique"),
        avg_amount=("amount", "mean"),
        avg_reconciliation=("reconciled_flag", "mean"),
    ).reset_index()
    st.dataframe(cohort_view, use_container_width=True)

    fig2 = px.scatter(
        scored.sample(min(2000, len(scored)), random_state=1),
        x="amount", y="if_raw_score", color="cohort",
        hover_data=["borrower_id", "transaction_type"],
        labels={"if_raw_score": "Anomaly Score", "amount": "Transaction Amount"},
    )
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("Governance Violations Log"):
        st.dataframe(violations, use_container_width=True)


if __name__ == "__main__":
    main()
