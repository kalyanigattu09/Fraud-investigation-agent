"""Phase 3: SQLite loader and strictly read-only account history tool.

Only loads pre-transaction PaySim columns (`step`, `type`, `amount`, `nameOrig`,
`oldbalanceOrg`, `nameDest`, `oldbalanceDest`) into the `transactions` table so
the agent can never read `isFraud`, `isFlaggedFraud`, or post-transaction balances.

Based on our Phase 1 audit (`results/data_audit.json`):
- `nameOrig` (sender) is 99.854% unique (max 3 tx). Rolling sender history is sparse.
- `nameDest` (recipient) repeats heavily (459,658 recipients with >1 tx; max 113 tx),
  so SQL queries focus on recipient fan-in history prior to the current `step`.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pandas as pd

DEFAULT_CSV = Path("data/PS_20174392719_1491204439457_log.csv")
DEFAULT_DB = Path("data/paysim.db")
DEMO_DB = Path("data/paysim_demo.db")


def resolve_db_path(db_path: Path | None = None) -> Path:
    """Use explicit path, else full `paysim.db`, else compact cloud `paysim_demo.db`."""
    if db_path is not None:
        return db_path
    if DEFAULT_DB.exists():
        return DEFAULT_DB
    if DEMO_DB.exists():
        return DEMO_DB
    return DEFAULT_DB

SAFE_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "nameDest",
    "oldbalanceDest",
]

_FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|ANALYZE)\b",
    re.IGNORECASE,
)


def build_sqlite_db(
    csv_path: Path = DEFAULT_CSV,
    db_path: Path = DEFAULT_DB,
    chunksize: int = 200_000,
) -> dict:
    """Load pre-transaction PaySim columns into an indexed SQLite database."""
    if not csv_path.exists():
        raise FileNotFoundError(f"PaySim CSV not found at {csv_path}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode = OFF;")
        conn.execute("PRAGMA synchronous = OFF;")
        conn.execute(
            """
            CREATE TABLE transactions (
                tx_id INTEGER PRIMARY KEY AUTOINCREMENT,
                step INTEGER NOT NULL,
                type TEXT NOT NULL,
                amount REAL NOT NULL,
                nameOrig TEXT NOT NULL,
                oldbalanceOrg REAL NOT NULL,
                nameDest TEXT NOT NULL,
                oldbalanceDest REAL NOT NULL
            )
            """
        )

        total_rows = 0
        for chunk in pd.read_csv(csv_path, usecols=SAFE_COLUMNS, chunksize=chunksize):
            rows = list(
                zip(
                    chunk["step"].astype(int).tolist(),
                    chunk["type"].astype(str).tolist(),
                    chunk["amount"].astype(float).tolist(),
                    chunk["nameOrig"].astype(str).tolist(),
                    chunk["oldbalanceOrg"].astype(float).tolist(),
                    chunk["nameDest"].astype(str).tolist(),
                    chunk["oldbalanceDest"].astype(float).tolist(),
                )
            )
            conn.executemany(
                """
                INSERT INTO transactions
                    (step, type, amount, nameOrig, oldbalanceOrg, nameDest, oldbalanceDest)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            total_rows += len(rows)
            if total_rows % 1_000_000 == 0:
                print(f"  Loaded {total_rows:,} rows into SQLite ...", flush=True)

        conn.commit()
        print("Creating SQLite indexes on nameDest, nameOrig, step ...", flush=True)
        conn.execute("CREATE INDEX idx_tx_dest_step ON transactions (nameDest, step);")
        conn.execute("CREATE INDEX idx_tx_orig_step ON transactions (nameOrig, step);")
        conn.execute("CREATE INDEX idx_tx_step ON transactions (step);")
        conn.commit()
    finally:
        conn.close()

    size_mb = round(db_path.stat().st_size / (1024 * 1024), 2)
    return {"db_path": str(db_path), "rows": total_rows, "size_mb": size_mb, "columns": SAFE_COLUMNS}


def _open_readonly(db_path: Path | None = None) -> sqlite3.Connection:
    resolved = resolve_db_path(db_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"SQLite DB not found at {resolved}. Run `python -m src.db` or ensure data/paysim_demo.db exists."
        )
    uri = f"{resolved.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def validate_readonly_sql(sql: str) -> str:
    """Allow only a single safe SELECT statement with no comments or mutations."""
    cleaned = sql.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise ValueError("Empty SQL query is not allowed.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed.")
    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise ValueError("SQL comments are not allowed.")
    if not cleaned.upper().startswith("SELECT"):
        raise ValueError("Only read-only SELECT queries are allowed.")
    if _FORBIDDEN_SQL_PATTERN.search(cleaned):
        raise ValueError("Forbidden SQL keyword detected; database is strictly read-only.")
    return cleaned


def run_readonly_sql(sql: str, params: tuple = (), max_rows: int = 50, db_path: Path | None = None) -> list[dict]:
    """Execute a validated read-only SELECT query with a hard row limit."""
    safe_sql = validate_readonly_sql(sql)
    conn = _open_readonly(db_path)
    try:
        cur = conn.execute(safe_sql, params)
        rows = cur.fetchmany(min(max_rows, 50))
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_account_history(
    name_orig: str,
    name_dest: str,
    current_step: int,
    db_path: Path | None = None,
) -> dict:
    """Fetch strictly prior (`step < current_step`) history for recipient and sender.

    Focuses on recipient (`nameDest`) fan-in metrics because PaySim supports them,
    and explicitly flags PaySim's sparse `nameOrig` limitation.
    """
    is_merchant = str(name_dest).startswith("M")
    conn = _open_readonly(db_path)
    try:
        dest_agg = conn.execute(
            """
            SELECT
                COUNT(*) AS prior_tx_count,
                COUNT(DISTINCT nameOrig) AS distinct_senders,
                SUM(CASE WHEN type IN ('TRANSFER', 'CASH_OUT') THEN 1 ELSE 0 END) AS transfer_cashout_count,
                ROUND(COALESCE(SUM(amount), 0.0), 2) AS total_inbound_amount,
                ROUND(COALESCE(MAX(amount), 0.0), 2) AS max_inbound_amount,
                SUM(CASE WHEN oldbalanceDest = 0 THEN 1 ELSE 0 END) AS zero_old_balance_count,
                MIN(step) AS first_seen_step,
                MAX(step) AS last_seen_step
            FROM transactions
            WHERE nameDest = ? AND step < ?
            """,
            (str(name_dest), int(current_step)),
        ).fetchone()

        dest_recent = conn.execute(
            """
            SELECT step, type, amount, nameOrig, oldbalanceDest
            FROM transactions
            WHERE nameDest = ? AND step < ?
            ORDER BY step DESC
            LIMIT 5
            """,
            (str(name_dest), int(current_step)),
        ).fetchall()

        orig_agg = conn.execute(
            """
            SELECT COUNT(*) AS prior_tx_count,
                   ROUND(COALESCE(SUM(amount), 0.0), 2) AS total_outbound_amount
            FROM transactions
            WHERE nameOrig = ? AND step < ?
            """,
            (str(name_orig), int(current_step)),
        ).fetchone()
    finally:
        conn.close()

    orig_count = int(orig_agg["prior_tx_count"] or 0)
    dest_count = int(dest_agg["prior_tx_count"] or 0)

    sender_note = (
        "PaySim limitation: nameOrig is 99.854% unique, so 0 prior sender transactions "
        "is normal and must NOT be treated as suspicious."
        if orig_count == 0
        else f"Found {orig_count} prior transaction(s) for sender {name_orig}."
    )

    dest_note = (
        "Merchant destination (M*): oldbalanceDest=0 is normal in PaySim."
        if is_merchant
        else (
            f"Customer recipient had {dest_count} prior inbound transaction(s) "
            f"from {int(dest_agg['distinct_senders'] or 0)} distinct sender(s) before step {current_step}."
        )
    )

    return {
        "query_scope": f"strictly prior rows (step < {int(current_step)}), read-only SQLite",
        "recipient_history": {
            "account": str(name_dest),
            "is_merchant": is_merchant,
            "prior_tx_count": dest_count,
            "distinct_senders": int(dest_agg["distinct_senders"] or 0),
            "transfer_cashout_count": int(dest_agg["transfer_cashout_count"] or 0),
            "total_inbound_amount": float(dest_agg["total_inbound_amount"] or 0.0),
            "max_inbound_amount": float(dest_agg["max_inbound_amount"] or 0.0),
            "zero_old_balance_count": int(dest_agg["zero_old_balance_count"] or 0),
            "first_seen_step": dest_agg["first_seen_step"],
            "last_seen_step": dest_agg["last_seen_step"],
            "recent_sample": [dict(r) for r in dest_recent],
            "note": dest_note,
        },
        "sender_history": {
            "account": str(name_orig),
            "prior_tx_count": orig_count,
            "total_outbound_amount": float(orig_agg["total_outbound_amount"] or 0.0),
            "note": sender_note,
        },
    }


if __name__ == "__main__":
    print("Building read-only PaySim SQLite DB (pre-transaction columns only) ...", flush=True)
    info = build_sqlite_db()
    print(json.dumps(info, indent=2), flush=True)
