"""Audit the real PaySim CSV before designing features or SQL queries.

Measures exact row counts, fraud distribution, merchant zero-balances,
account repeat rates (nameOrig vs nameDest), and post-transaction balance
discrepancies that motivate dropping leaky columns.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import EXPECTED_RAW_COLUMNS

DEFAULT_CSV = Path("data/PS_20174392719_1491204439457_log.csv")
DEFAULT_OUT = Path("results/data_audit.json")


def run_audit(csv_path: Path = DEFAULT_CSV, out_path: Path = DEFAULT_OUT) -> dict:
    if not csv_path.exists():
        raise FileNotFoundError(f"PaySim CSV not found at {csv_path}")

    df = pd.read_csv(csv_path)
    missing_cols = [c for c in EXPECTED_RAW_COLUMNS if c not in df.columns]

    n_rows = int(len(df))
    fraud_count = int(df["isFraud"].sum())
    flagged_count = int(df["isFlaggedFraud"].sum())

    # Fraud breakdown by transaction type
    by_type = {}
    for tx_type, grp in df.groupby("type"):
        f_cnt = int(grp["isFraud"].sum())
        cnt = int(len(grp))
        by_type[str(tx_type)] = {
            "rows": cnt,
            "fraud_count": f_cnt,
            "fraud_rate": round(f_cnt / cnt, 6) if cnt else 0.0,
        }

    # Account repeat rates (crucial to decide what SQL account history is real!)
    orig_counts = df["nameOrig"].value_counts()
    dest_counts = df["nameDest"].value_counts()

    orig_unique = int(len(orig_counts))
    dest_unique = int(len(dest_counts))
    orig_gt1 = int((orig_counts > 1).sum())
    dest_gt1 = int((dest_counts > 1).sum())
    dest_gt5 = int((dest_counts > 5).sum())

    # Fraudster-touched account repeat stats
    fraud_df = df[df["isFraud"] == 1]
    fraud_orig_in_all = int(orig_counts.loc[fraud_df["nameOrig"].unique()].gt(1).sum())
    fraud_dest_in_all = int(dest_counts.loc[fraud_df["nameDest"].unique()].gt(1).sum())
    fraud_dest_multi_fraud = int((fraud_df["nameDest"].value_counts() > 1).sum())

    # Merchant vs customer destination balances
    is_merchant = df["nameDest"].astype(str).str.startswith("M")
    merch_df = df[is_merchant]
    cust_dest_df = df[~is_merchant]

    # Exact-drain pattern check on pre-transaction fields (useful context for Phase 1 & 2)
    drain_mask = (df["oldbalanceOrg"] > 0) & (np.abs(df["amount"] - df["oldbalanceOrg"]) < 1e-2)
    drain_fraud_rate = float(df.loc[drain_mask, "isFraud"].mean()) if drain_mask.any() else 0.0
    fraud_drain_share = float(drain_mask.loc[df["isFraud"] == 1].mean()) if fraud_count else 0.0

    # Balance-error leakage demonstration (why newbalanceOrig/newbalanceDest MUST be dropped)
    orig_err = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    orig_err_nonzero_legit = float((orig_err[df["isFraud"] == 0].abs() > 1e-2).mean())
    orig_err_nonzero_fraud = float((orig_err[df["isFraud"] == 1].abs() > 1e-2).mean())

    # isFlaggedFraud crosstab
    tp_flag = int(((df["isFlaggedFraud"] == 1) & (df["isFraud"] == 1)).sum())
    fp_flag = int(((df["isFlaggedFraud"] == 1) & (df["isFraud"] == 0)).sum())

    audit = {
        "csv_path": str(csv_path),
        "rows": n_rows,
        "columns": list(df.columns),
        "missing_expected_columns": missing_cols,
        "missing_values_total": int(df.isna().sum().sum()),
        "step_min": int(df["step"].min()),
        "step_max": int(df["step"].max()),
        "step_unique": int(df["step"].nunique()),
        "fraud_count": fraud_count,
        "fraud_rate": round(fraud_count / n_rows, 6),
        "flagged_fraud_count": flagged_count,
        "flagged_fraud_true_positives": tp_flag,
        "flagged_fraud_false_positives": fp_flag,
        "by_type": by_type,
        "account_history_support": {
            "nameOrig_unique": orig_unique,
            "nameOrig_pct_unique": round(100.0 * orig_unique / n_rows, 3),
            "nameOrig_with_gt1_tx": orig_gt1,
            "nameOrig_max_tx": int(orig_counts.max()),
            "fraud_nameOrig_with_gt1_tx": fraud_orig_in_all,
            "nameDest_unique": dest_unique,
            "nameDest_pct_unique": round(100.0 * dest_unique / n_rows, 3),
            "nameDest_with_gt1_tx": dest_gt1,
            "nameDest_with_gt5_tx": dest_gt5,
            "nameDest_max_tx": int(dest_counts.max()),
            "fraud_nameDest_with_gt1_tx": fraud_dest_in_all,
            "fraud_nameDest_multiple_fraud_tx": fraud_dest_multi_fraud,
        },
        "merchant_destinations": {
            "rows": int(len(merch_df)),
            "fraud_count": int(merch_df["isFraud"].sum()),
            "oldbalanceDest_zero_pct": round(100.0 * float((merch_df["oldbalanceDest"] == 0).mean()), 3)
            if len(merch_df)
            else 0.0,
            "newbalanceDest_zero_pct": round(100.0 * float((merch_df["newbalanceDest"] == 0).mean()), 3)
            if len(merch_df)
            else 0.0,
            "customer_dest_oldbalanceDest_zero_pct": round(
                100.0 * float((cust_dest_df["oldbalanceDest"] == 0).mean()), 3
            )
            if len(cust_dest_df)
            else 0.0,
        },
        "pre_tx_exact_drain_check": {
            "rows_matching_amount_eq_oldbalanceOrg": int(drain_mask.sum()),
            "fraud_rate_when_exact_drain": round(drain_fraud_rate, 6),
            "share_of_all_fraud_with_exact_drain": round(fraud_drain_share, 6),
        },
        "leakage_check_post_tx_balance_error": {
            "legit_pct_with_nonzero_orig_err": round(100.0 * orig_err_nonzero_legit, 3),
            "fraud_pct_with_nonzero_orig_err": round(100.0 * orig_err_nonzero_fraud, 3),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    result = run_audit()
    print(json.dumps(result, indent=2))
