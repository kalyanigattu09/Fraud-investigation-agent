"""Shared feature engineering and leakage-guard definitions for PaySim.

Keeping training and inference feature logic in one module prevents
training-serving skew and guarantees leaky columns are never fed to a model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Raw columns documented in PaySim (PS_20174392719_1491204439457_log.csv).
EXPECTED_RAW_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

# Columns explicitly forbidden as model inputs.
EXCLUDED_COLUMNS = {
    "isFraud": "Target label.",
    "isFlaggedFraud": "Simulator built-in rule flag (>200k transfers); not an independent input.",
    "newbalanceOrig": "Post-transaction balance; leaks PaySim fraud via ledger error patterns.",
    "newbalanceDest": "Post-transaction balance; leaks PaySim fraud via ledger error patterns.",
    "nameOrig": "Raw high-cardinality sender ID (almost never repeats in PaySim).",
    "nameDest": "Raw high-cardinality recipient ID (only prefix C/M is used safely).",
    "step": "Raw simulation hour index (excluded to prevent overfitting to time; only step % 24 is used).",
}

TX_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

# Final ordered numeric feature list fed to both Logistic Regression and PyTorch MLP.
FEATURE_COLUMNS = [
    "log_amount",
    "log_oldbalanceOrg",
    "log_oldbalanceDest",
    "log_amount_to_orig_ratio",
    "orig_balance_zero",
    "dest_balance_zero",
    "is_dest_merchant",
    "exceeds_orig_balance",
    "drains_orig_exact",
    "hour_sin",
    "hour_cos",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]


def assert_no_leakage(feature_names: list[str]) -> None:
    """Raise ValueError if any excluded/leaky column slips into model features."""
    bad = [col for col in feature_names if col in EXCLUDED_COLUMNS]
    if bad:
        reasons = ", ".join(f"{c} ({EXCLUDED_COLUMNS[c]})" for c in bad)
        raise ValueError(f"Leakage guard triggered! Forbidden features found: {reasons}")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly pre-transaction numeric features from PaySim rows.

    Only reads: step (mod 24), type, amount, oldbalanceOrg, oldbalanceDest,
    and whether nameDest starts with 'M' (merchant). Never reads post-transaction
    balances, isFlaggedFraud, or isFraud.
    """
    required_safe = ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest", "nameDest"]
    missing = [c for c in required_safe if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required pre-transaction columns: {missing}")

    amount = np.clip(df["amount"].to_numpy(dtype=np.float64), 0.0, None)
    old_org = np.clip(df["oldbalanceOrg"].to_numpy(dtype=np.float64), 0.0, None)
    old_dest = np.clip(df["oldbalanceDest"].to_numpy(dtype=np.float64), 0.0, None)
    step = df["step"].to_numpy(dtype=np.float64)
    tx_type = df["type"].astype(str).str.upper()
    name_dest = df["nameDest"].astype(str)

    hour = np.mod(step, 24.0)
    hour_rad = 2.0 * np.pi * hour / 24.0

    # Safe ratio: avoids division by zero when oldbalanceOrg is 0.
    ratio = amount / (old_org + 1.0)
    # Clip extreme values before log1p for numerical stability.
    log_ratio = np.log1p(np.clip(ratio, 0.0, 1e9))

    out = pd.DataFrame(
        {
            "log_amount": np.log1p(amount),
            "log_oldbalanceOrg": np.log1p(old_org),
            "log_oldbalanceDest": np.log1p(old_dest),
            "log_amount_to_orig_ratio": log_ratio,
            "orig_balance_zero": (old_org == 0.0).astype(np.float32),
            "dest_balance_zero": (old_dest == 0.0).astype(np.float32),
            "is_dest_merchant": name_dest.str.startswith("M").astype(np.float32).to_numpy(),
            "exceeds_orig_balance": (amount > old_org).astype(np.float32),
            "drains_orig_exact": ((old_org > 0.0) & (np.abs(amount - old_org) < 1e-2)).astype(np.float32),
            "hour_sin": np.sin(hour_rad),
            "hour_cos": np.cos(hour_rad),
        },
        index=df.index,
    )

    for t in TX_TYPES:
        out[f"type_{t}"] = (tx_type == t).astype(np.float32).to_numpy()

    cols = list(out.columns)
    assert_no_leakage(cols)
    return out[FEATURE_COLUMNS].astype(np.float32)
