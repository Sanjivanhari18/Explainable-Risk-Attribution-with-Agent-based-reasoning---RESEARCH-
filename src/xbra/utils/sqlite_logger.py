"""SQLite audit log — design Rule 4: every module logs its inputs/outputs.

Database: data/xbra_pipeline.db
Tables:
  module_calls       — per-node timing + success/failure, used for Table 5
  consistency_checks — per-bias LLM numeric-check pass/fail, paper metric
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Optional

from config.settings import DATA_DIR

DB_PATH = DATA_DIR / "xbra_pipeline.db"


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS module_calls (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            investor_id  TEXT    NOT NULL DEFAULT '',
            module_name  TEXT    NOT NULL,
            stage        TEXT    NOT NULL DEFAULT '',
            duration_ms  REAL    NOT NULL DEFAULT 0,
            success      INTEGER NOT NULL DEFAULT 1,
            inputs_json  TEXT,
            outputs_json TEXT,
            error_msg    TEXT    NOT NULL DEFAULT '',
            ts           TEXT    NOT NULL
        );
        CREATE TABLE IF NOT EXISTS consistency_checks (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            investor_id  TEXT    NOT NULL DEFAULT '',
            bias_name    TEXT    NOT NULL DEFAULT '',
            passed       INTEGER NOT NULL,
            expected_json TEXT,
            full_text    TEXT,
            ts           TEXT    NOT NULL
        );
    """)
    conn.commit()


@contextmanager
def _db():
    conn = _get_conn()
    _ensure_schema(conn)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def log_call(
    module_name: str,
    *,
    investor_id: str = "",
    stage: str = "",
    duration_ms: float = 0.0,
    success: bool = True,
    inputs: Optional[Dict[str, Any]] = None,
    outputs: Optional[Dict[str, Any]] = None,
    error_msg: str = "",
) -> None:
    """Log one pipeline node invocation. Never raises — a logging failure must never crash the pipeline."""
    try:
        with _db() as conn:
            conn.execute(
                """INSERT INTO module_calls
                   (investor_id, module_name, stage, duration_ms, success,
                    inputs_json, outputs_json, error_msg, ts)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    investor_id, module_name, stage,
                    round(duration_ms, 2), int(success),
                    json.dumps(inputs, default=str)[:4096] if inputs else None,
                    json.dumps(outputs, default=str)[:4096] if outputs else None,
                    error_msg[:500],
                    datetime.utcnow().isoformat(),
                ),
            )
    except Exception:
        pass


def log_consistency_check(
    *,
    investor_id: str,
    bias_name: str,
    passed: bool,
    expected: Dict[str, float],
    full_text: str = "",
) -> None:
    """Log the result of a numeric-consistency check on LLM output (design Rule 2)."""
    try:
        with _db() as conn:
            conn.execute(
                """INSERT INTO consistency_checks
                   (investor_id, bias_name, passed, expected_json, full_text, ts)
                   VALUES (?,?,?,?,?,?)""",
                (
                    investor_id, bias_name, int(passed),
                    json.dumps(expected, default=str),
                    full_text[:500],
                    datetime.utcnow().isoformat(),
                ),
            )
    except Exception:
        pass


def consistency_check_stats() -> Dict[str, int]:
    """Aggregate pass/fail counts for paper reporting ('N out of M checks flagged')."""
    try:
        with _db() as conn:
            row = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(passed),0) FROM consistency_checks"
            ).fetchone()
            if row and row[0]:
                return {"total": int(row[0]), "passed": int(row[1]),
                        "failed": int(row[0]) - int(row[1])}
    except Exception:
        pass
    return {"total": 0, "passed": 0, "failed": 0}


def latency_stats() -> Dict[str, Dict[str, float]]:
    """Per-module average + max latency (ms). Used to build Table 5."""
    try:
        with _db() as conn:
            rows = conn.execute(
                """SELECT module_name, COUNT(*) AS calls,
                          AVG(duration_ms) AS avg_ms,
                          MAX(duration_ms) AS max_ms
                   FROM module_calls
                   WHERE success = 1
                   GROUP BY module_name
                   ORDER BY avg_ms DESC"""
            ).fetchall()
            return {
                r[0]: {"calls": int(r[1]),
                       "avg_ms": round(r[2], 1),
                       "max_ms": round(r[3], 1)}
                for r in rows
            }
    except Exception:
        return {}
