import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.etl_pipeline import run_governance_checks, compute_daily_kpis
from src.anomaly_detection import engineer_features, run_isolation_forest


@pytest.fixture
def sample_df():
    return pd.DataFrame([
        {"transaction_id": "A1", "date": "2026-01-01 10:00:00", "borrower_id": "BOR-1",
         "lender_id": "LEN-1", "transaction_type": "Repayment", "amount": 500.0,
         "currency": "USD", "status": "Settled", "region": "US-East",
         "processing_team": "Loan Ops", "reconciled_flag": 1},
        {"transaction_id": "A2", "date": "2026-01-02 10:00:00", "borrower_id": "BOR-2",
         "lender_id": None, "transaction_type": "Disbursement", "amount": -200.0,
         "currency": "USD", "status": "Settled", "region": "US-East",
         "processing_team": "Loan Ops", "reconciled_flag": 1},
        {"transaction_id": "A3", "date": "2026-01-03 10:00:00", "borrower_id": "BOR-3",
         "lender_id": "LEN-2", "transaction_type": "Fee", "amount": 50.0,
         "currency": "XXX", "status": "Settled", "region": "EU",
         "processing_team": "Compliance Review", "reconciled_flag": 1},
    ])


def test_governance_flags_missing_lender_and_negative_amount(sample_df):
    clean, violations = run_governance_checks(sample_df)
    assert "A2" in violations["transaction_id"].values
    assert "A3" in violations["transaction_id"].values
    assert "A1" in clean["transaction_id"].values
    assert "A2" not in clean["transaction_id"].values


def test_clean_records_pass_through(sample_df):
    clean, violations = run_governance_checks(sample_df)
    assert len(clean) == 1
    assert clean.iloc[0]["transaction_id"] == "A1"


def test_compute_daily_kpis_shape(sample_df):
    clean, _ = run_governance_checks(sample_df)
    kpi = compute_daily_kpis(clean)
    assert set(["date", "transaction_count", "total_amount",
                "avg_amount", "reconciliation_rate"]).issubset(kpi.columns)
    assert kpi["transaction_count"].sum() == len(clean)


def test_engineer_features_adds_zscore_column(sample_df):
    clean, _ = run_governance_checks(sample_df)
    featured = engineer_features(clean)
    assert "amount_zscore" in featured.columns
    assert "borrower_txn_frequency" in featured.columns


def test_isolation_forest_produces_binary_flag(sample_df):
    clean, _ = run_governance_checks(sample_df)
    featured = engineer_features(clean)
    scored = run_isolation_forest(featured, contamination=0.34)
    assert set(scored["anomaly_score"].unique()).issubset({0, 1})
