"""
Anomaly detection layer for the DataOps Anomaly Detection POC.

Mirrors the two techniques described in the author's professional experience:
  1. Isolation Forest -> flags statistically anomalous individual transactions
     (unsupervised outlier detection on engineered numeric features).
  2. K-Means cohort clustering -> segments borrowers into behavioral cohorts
     so ops teams can prioritize review by cohort rather than scanning the
     full portfolio manually.

Run:
    python src/anomaly_detection.py
Outputs:
    data/flagged_anomalies.csv
    Prints a precision/recall readout against the embedded ground-truth
    labels (is_true_anomaly) purely so you can talk through model quality
    in an interview -- a production system would not have ground truth.
"""

import os
import sqlite3

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

DB_PATH = os.path.join("data", "warehouse.db")
OUT_PATH = os.path.join("data", "flagged_anomalies.csv")


def load_clean_transactions(db_path=DB_PATH) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql("SELECT * FROM clean_transactions", conn)
    finally:
        conn.close()
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    borrower_group = df.groupby("borrower_id")["amount"]
    df["amount_mean_by_borrower"] = borrower_group.transform("mean")
    df["amount_std_by_borrower"] = borrower_group.transform("std").fillna(1.0).replace(0, 1.0)
    df["amount_zscore"] = (df["amount"] - df["amount_mean_by_borrower"]) / df["amount_std_by_borrower"]

    txn_freq = df.groupby("borrower_id")["transaction_id"].transform("count")
    df["borrower_txn_frequency"] = txn_freq

    return df


def run_isolation_forest(df: pd.DataFrame, contamination=0.03) -> pd.DataFrame:
    features = df[["amount", "amount_zscore", "borrower_txn_frequency", "reconciled_flag"]].fillna(0)
    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    df["anomaly_score"] = -model.fit_predict(X)  # 1 = predicted anomaly, -1 flattened to 1
    df["anomaly_score"] = df["anomaly_score"].clip(lower=0)
    df["if_raw_score"] = -model.decision_function(X)  # higher = more anomalous
    return df


def run_cohort_clustering(df: pd.DataFrame, n_clusters=4) -> pd.DataFrame:
    borrower_profile = (
        df.groupby("borrower_id")
        .agg(avg_amount=("amount", "mean"),
             txn_count=("transaction_id", "count"),
             reconciliation_rate=("reconciled_flag", "mean"))
        .reset_index()
    )
    scaler = StandardScaler()
    X = scaler.fit_transform(borrower_profile[["avg_amount", "txn_count", "reconciliation_rate"]])

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    borrower_profile["cohort"] = model.fit_predict(X)

    return df.merge(borrower_profile[["borrower_id", "cohort"]], on="borrower_id", how="left")


def evaluate_against_ground_truth(df: pd.DataFrame):
    if "is_true_anomaly" not in df.columns:
        return
    predicted = df["anomaly_score"] > 0
    actual = df["is_true_anomaly"] == 1

    tp = int((predicted & actual).sum())
    fp = int((predicted & ~actual).sum())
    fn = int((~predicted & actual).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0

    print("\n--- Model evaluation vs. embedded ground truth (for talking points only) ---")
    print(f"Precision: {precision:.2%}   Recall: {recall:.2%}   Flagged: {predicted.sum()}")


def main():
    df = load_clean_transactions()
    df = engineer_features(df)
    df = run_isolation_forest(df)
    df = run_cohort_clustering(df)

    evaluate_against_ground_truth(df)

    flagged = df[df["anomaly_score"] > 0].sort_values("if_raw_score", ascending=False)
    flagged.to_csv(OUT_PATH, index=False)

    # also persist the full scored table + cohorts back to the warehouse for the dashboard
    conn = sqlite3.connect(DB_PATH)
    try:
        df.to_sql("scored_transactions", conn, if_exists="replace", index=False)
    finally:
        conn.close()

    print(f"\nFlagged {len(flagged)} of {len(df)} clean transactions -> {OUT_PATH}")


if __name__ == "__main__":
    main()
