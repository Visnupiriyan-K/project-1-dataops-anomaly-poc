"""
Synthetic data generator for the DataOps Anomaly Detection POC.

Simulates 6 months of borrower/lender transaction activity across multiple
operational teams and regions, mirroring the shape of real capital-markets
operations data (without using any real/confidential records). A small
percentage of records are deliberately corrupted or made anomalous so the
downstream pipeline and anomaly-detection layer have something real to catch.

Run:
    python src/generate_data.py
Outputs:
    data/raw_transactions.csv
"""

import os
import random
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

N_RECORDS = 12000
ANOMALY_RATE = 0.025  # ~2.5% of records are true anomalies (ground truth, hidden from the pipeline)
START_DATE = datetime(2026, 1, 1)
END_DATE = datetime(2026, 6, 30)

TEAMS = ["Loan Ops", "Reconciliation", "Compliance Review", "Client Onboarding"]
REGIONS = ["US-East", "US-West", "EU", "APAC"]
TXN_TYPES = ["Disbursement", "Repayment", "Fee", "Adjustment", "Transfer"]
STATUSES = ["Settled", "Pending", "Reconciled", "Exception"]
CURRENCIES = ["USD", "EUR", "GBP"]


def random_date(start, end):
    delta = end - start
    return start + timedelta(days=random.randint(0, delta.days),
                              seconds=random.randint(0, 86399))


def generate_records(n=N_RECORDS):
    borrower_ids = [f"BOR-{i:05d}" for i in range(1, 900)]
    lender_ids = [f"LEN-{i:04d}" for i in range(1, 60)]

    rows = []
    n_anomalies = int(n * ANOMALY_RATE)
    anomaly_idx = set(random.sample(range(n), n_anomalies))

    for i in range(n):
        is_anomaly = i in anomaly_idx
        txn_type = random.choice(TXN_TYPES)
        base_amount = {
            "Disbursement": np.random.lognormal(mean=9.5, sigma=0.6),
            "Repayment": np.random.lognormal(mean=8.8, sigma=0.5),
            "Fee": np.random.lognormal(mean=5.0, sigma=0.4),
            "Adjustment": np.random.lognormal(mean=6.5, sigma=1.0),
            "Transfer": np.random.lognormal(mean=9.0, sigma=0.5),
        }[txn_type]
        amount = round(base_amount, 2)
        status = random.choices(STATUSES, weights=[0.55, 0.15, 0.25, 0.05])[0]

        row = {
            "transaction_id": str(uuid.uuid4())[:8].upper(),
            "date": random_date(START_DATE, END_DATE).strftime("%Y-%m-%d %H:%M:%S"),
            "borrower_id": random.choice(borrower_ids),
            "lender_id": random.choice(lender_ids),
            "transaction_type": txn_type,
            "amount": amount,
            "currency": random.choice(CURRENCIES),
            "status": status,
            "region": random.choice(REGIONS),
            "processing_team": random.choice(TEAMS),
            "reconciled_flag": 1 if status in ("Settled", "Reconciled") else 0,
            "is_true_anomaly": int(is_anomaly),  # ground truth, NOT used by the pipeline
        }

        if is_anomaly:
            anomaly_kind = random.choice([
                "extreme_amount", "negative_amount", "missing_lender",
                "duplicate_id", "stale_status", "currency_mismatch",
            ])
            if anomaly_kind == "extreme_amount":
                row["amount"] = round(amount * random.uniform(15, 40), 2)
            elif anomaly_kind == "negative_amount":
                row["amount"] = -abs(round(amount, 2))
            elif anomaly_kind == "missing_lender":
                row["lender_id"] = None
            elif anomaly_kind == "duplicate_id" and rows:
                row["transaction_id"] = rows[-1]["transaction_id"]
            elif anomaly_kind == "stale_status":
                row["status"] = "Exception"
                row["reconciled_flag"] = 0
            elif anomaly_kind == "currency_mismatch":
                row["currency"] = "XXX"

        rows.append(row)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_records()
    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "raw_transactions.csv")
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} records -> {out_path}")
    print(f"True anomalies embedded: {df['is_true_anomaly'].sum()} "
          f"({df['is_true_anomaly'].mean():.2%})")
