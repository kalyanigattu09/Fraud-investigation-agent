"""Phase 1: Train Logistic Regression baseline and PyTorch MLP fraud classifier.

Key safeguards:
- Strict time-based split by `step` (no random shuffling across time).
- Excludes all leaky columns via `src.features.assert_no_leakage`.
- Fits StandardScaler on the training split only.
- Handles severe class imbalance:
    * LogisticRegression: class_weight="balanced"
    * PyTorch MLP: BCEWithLogitsLoss(pos_weight=n_neg/n_pos)
- Tunes classification threshold strictly on the validation split (max F1).
- Reports honest metrics on validation and held-out test splits.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from src.features import EXCLUDED_COLUMNS, FEATURE_COLUMNS, assert_no_leakage, build_features

DEFAULT_CSV = Path("data/PS_20174392719_1491204439457_log.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FraudMLP(nn.Module):
    """Small, explainable MLP for tabular fraud risk scoring."""

    def __init__(self, in_features: int, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def find_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Pick threshold on the validation set that maximizes F1 score (including 0.5)."""
    candidates = np.unique(
        np.concatenate(
            [
                np.array([0.5], dtype=np.float64),
                np.linspace(0.05, 0.95, 19),
                np.quantile(probs, np.linspace(0.5, 0.9999, 100)),
            ]
        )
    )
    best_t = 0.5
    best_f1 = -1.0
    for t in candidates:
        preds = (probs >= t).astype(np.int64)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return best_t


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 6),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 6),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 6),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def make_time_split(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2):
    """Split strictly by sorted unique `step` values so no step crosses splits."""
    steps = np.sort(df["step"].unique())
    n_steps = len(steps)
    train_end_step = int(steps[int(n_steps * train_frac) - 1])
    val_end_step = int(steps[int(n_steps * (train_frac + val_frac)) - 1])

    train_mask = df["step"] <= train_end_step
    val_mask = (df["step"] > train_end_step) & (df["step"] <= val_end_step)
    test_mask = df["step"] > val_end_step
    return train_mask, val_mask, test_mask, train_end_step, val_end_step


def train_pytorch_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 8,
    batch_size: int = 4096,
    lr: float = 1e-3,
    hidden_dim: int = 64,
    dropout: float = 0.2,
    seed: int = 42,
    pos_weight_cap: float | None = 50.0,
) -> tuple[FraudMLP, list[dict], float, float, str]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_pos = float(y_train.sum())
    n_neg = float(len(y_train) - n_pos)
    raw_pos_weight = n_neg / max(n_pos, 1.0)
    effective_pos_weight = min(raw_pos_weight, pos_weight_cap) if pos_weight_cap else raw_pos_weight

    model = FraudMLP(X_train.shape[1], hidden_dim=hidden_dim, dropout=dropout).to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([effective_pos_weight], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    X_train_t = torch.from_numpy(X_train.astype(np.float32)).to(device)
    y_train_t = torch.from_numpy(y_train.astype(np.float32)).to(device)
    X_val_t = torch.from_numpy(X_val.astype(np.float32)).to(device)
    n_train = X_train_t.shape[0]

    best_val_pr = -1.0
    best_state = None
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        # Direct tensor batch slicing is much faster than Python DataLoader on millions of tabular rows.
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_train_t[idx]
            yb = y_train_t[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * xb.shape[0]

        avg_loss = total_loss / n_train
        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_t)).cpu().numpy()
        val_pr = float(average_precision_score(y_val, val_probs))
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 6), "val_pr_auc": round(val_pr, 6)})
        print(f"  Epoch {epoch}/{epochs} | train_loss={avg_loss:.5f} | val_pr_auc={val_pr:.5f}", flush=True)

        if val_pr > best_val_pr:
            best_val_pr = val_pr
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu")
    model.eval()
    return model, history, round(raw_pos_weight, 3), round(effective_pos_weight, 3), str(device)


@torch.no_grad()
def predict_mlp_proba(model: FraudMLP, X: np.ndarray, batch_size: int = 32768) -> np.ndarray:
    model.eval()
    probs = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start : start + batch_size].astype(np.float32))
        probs.append(torch.sigmoid(model(xb)).numpy())
    return np.concatenate(probs)


def main(csv_path: Path = DEFAULT_CSV) -> dict:
    assert_no_leakage(FEATURE_COLUMNS)
    print(f"Loading PaySim data from {csv_path} ...")
    df = pd.read_csv(csv_path)

    train_mask, val_mask, test_mask, train_end_step, val_end_step = make_time_split(df)

    print("Building leak-free pre-transaction features ...")
    X_all = build_features(df)
    y_all = df["isFraud"].to_numpy(dtype=np.int64)

    X_train_raw = X_all.loc[train_mask].to_numpy(dtype=np.float32)
    y_train = y_all[train_mask.to_numpy()]
    X_val_raw = X_all.loc[val_mask].to_numpy(dtype=np.float32)
    y_val = y_all[val_mask.to_numpy()]
    X_test_raw = X_all.loc[test_mask].to_numpy(dtype=np.float32)
    y_test = y_all[test_mask.to_numpy()]

    split_summary = {
        "train": {
            "step_min": int(df.loc[train_mask, "step"].min()),
            "step_max": int(train_end_step),
            "rows": int(len(y_train)),
            "fraud_count": int(y_train.sum()),
            "fraud_rate": round(float(y_train.mean()), 6),
        },
        "val": {
            "step_min": int(df.loc[val_mask, "step"].min()),
            "step_max": int(val_end_step),
            "rows": int(len(y_val)),
            "fraud_count": int(y_val.sum()),
            "fraud_rate": round(float(y_val.mean()), 6),
        },
        "test": {
            "step_min": int(df.loc[test_mask, "step"].min()),
            "step_max": int(df.loc[test_mask, "step"].max()),
            "rows": int(len(y_test)),
            "fraud_count": int(y_test.sum()),
            "fraud_rate": round(float(y_test.mean()), 6),
        },
    }
    print("Time-based split summary:", flush=True)
    print(json.dumps(split_summary, indent=2), flush=True)

    # Fit scaler strictly on train split!
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    # 1. Logistic Regression Baseline
    print("\nTraining Logistic Regression baseline (class_weight='balanced') ...", flush=True)
    logreg = LogisticRegression(class_weight="balanced", max_iter=300, random_state=42)
    logreg.fit(X_train, y_train)
    lr_val_probs = logreg.predict_proba(X_val)[:, 1]
    lr_test_probs = logreg.predict_proba(X_test)[:, 1]
    lr_best_t = find_best_f1_threshold(y_val, lr_val_probs)
    print(f"  Logistic Regression done | val_pr_auc={average_precision_score(y_val, lr_val_probs):.5f}", flush=True)

    lr_coefs = sorted(
        zip(FEATURE_COLUMNS, (round(float(c), 4) for c in logreg.coef_[0])),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )
    lr_metrics = {
        "val_at_0_5": compute_metrics(y_val, lr_val_probs, 0.5),
        "val_at_tuned_threshold": compute_metrics(y_val, lr_val_probs, lr_best_t),
        "test_at_0_5": compute_metrics(y_test, lr_test_probs, 0.5),
        "test_at_tuned_threshold": compute_metrics(y_test, lr_test_probs, lr_best_t),
        "coefficients_sorted_by_abs": [{"feature": f, "coef": c} for f, c in lr_coefs],
    }

    # 2. PyTorch MLP
    print("\nTraining PyTorch MLP (BCEWithLogitsLoss with capped pos_weight=50.0) ...", flush=True)
    mlp, history, raw_pw, eff_pw, device_used = train_pytorch_mlp(
        X_train, y_train, X_val, y_val, epochs=6, batch_size=16384, lr=2e-3, hidden_dim=64, dropout=0.2, seed=42
    )
    mlp_val_probs = predict_mlp_proba(mlp, X_val)
    mlp_test_probs = predict_mlp_proba(mlp, X_test)
    mlp_best_t = find_best_f1_threshold(y_val, mlp_val_probs)

    mlp_metrics = {
        "device": device_used,
        "raw_pos_weight": raw_pw,
        "effective_pos_weight_used": eff_pw,
        "history": history,
        "val_at_0_5": compute_metrics(y_val, mlp_val_probs, 0.5),
        "val_at_tuned_threshold": compute_metrics(y_val, mlp_val_probs, mlp_best_t),
        "test_at_0_5": compute_metrics(y_test, mlp_test_probs, 0.5),
        "test_at_tuned_threshold": compute_metrics(y_test, mlp_test_probs, mlp_best_t),
    }

    # Save artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(logreg, MODELS_DIR / "logreg_baseline.joblib")
    torch.save(
        {
            "state_dict": mlp.state_dict(),
            "in_features": X_train.shape[1],
            "hidden_dim": 64,
            "dropout": 0.2,
            "feature_columns": FEATURE_COLUMNS,
        },
        MODELS_DIR / "fraud_mlp.pt",
    )
    joblib.dump(
        {
            "scaler": scaler,
            "feature_columns": FEATURE_COLUMNS,
            "mlp_threshold": mlp_best_t,
            "logreg_threshold": lr_best_t,
            "train_end_step": train_end_step,
            "val_end_step": val_end_step,
        },
        MODELS_DIR / "preprocessor.joblib",
    )

    report = {
        "dataset": str(csv_path),
        "feature_columns": FEATURE_COLUMNS,
        "excluded_columns": EXCLUDED_COLUMNS,
        "split_summary": split_summary,
        "logistic_regression": lr_metrics,
        "pytorch_mlp": mlp_metrics,
    }
    out_path = RESULTS_DIR / "phase1_metrics.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== TEST SET COMPARISON (threshold tuned on validation split) ===")
    for name, m in [
        ("Logistic Regression", lr_metrics["test_at_tuned_threshold"]),
        ("PyTorch MLP", mlp_metrics["test_at_tuned_threshold"]),
    ]:
        print(
            f"{name:20s} | PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} "
            f"| P={m['precision']:.4f} | R={m['recall']:.4f} | F1={m['f1']:.4f} | thr={m['threshold']:.4f}"
        )
    print(f"\nSaved metrics to {out_path}")
    return report


if __name__ == "__main__":
    main()
