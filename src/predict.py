"""Inference helper for scoring a single PaySim-shaped transaction."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.features import build_features
from src.train import FraudMLP

MODELS_DIR = Path("models")


@lru_cache(maxsize=1)
def _load_artifacts(models_dir: str = str(MODELS_DIR)):
    base = Path(models_dir)
    prep = joblib.load(base / "preprocessor.joblib")
    ckpt = torch.load(base / "fraud_mlp.pt", map_location="cpu", weights_only=True)
    model = FraudMLP(
        in_features=ckpt["in_features"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, prep


def score_transaction(tx: dict) -> dict:
    """Score one pre-transaction dict and return probability + key risk signals.

    Expected keys: step, type, amount, oldbalanceOrg, oldbalanceDest, nameDest.
    """
    model, prep = _load_artifacts()
    df = pd.DataFrame([tx])
    X_raw = build_features(df)
    X_scaled = prep["scaler"].transform(X_raw.to_numpy(dtype=np.float32))

    with torch.no_grad():
        logit = model(torch.from_numpy(X_scaled.astype(np.float32)))
        prob = float(torch.sigmoid(logit).item())

    threshold = float(prep["mlp_threshold"])
    row = X_raw.iloc[0]

    signals = []
    if tx["type"] in ("TRANSFER", "CASH_OUT"):
        signals.append(f"Transaction type is {tx['type']}")
    if row["drains_orig_exact"] == 1.0:
        signals.append("Amount matches full origin balance (exact drain)")
    if row["exceeds_orig_balance"] == 1.0:
        signals.append("Amount exceeds origin old balance")
    if row["orig_balance_zero"] == 1.0:
        signals.append("Origin balance is 0 before transaction")
    if row["dest_balance_zero"] == 1.0 and row["is_dest_merchant"] == 0.0:
        signals.append("Non-merchant destination balance is 0 before transaction")

    return {
        "risk_score": round(prob, 6),
        "threshold": round(threshold, 6),
        "flagged_by_model": prob >= threshold,
        "risk_signals": signals,
        "model": "pytorch_mlp_v1",
    }
