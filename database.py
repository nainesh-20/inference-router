import sqlite3
from datetime import datetime, timezone

DB_PATH = "router.db"

# Module-level singleton — shared across FastAPI and dashboard processes.
# check_same_thread=False is safe here because we serialize all writes via
# asyncio.to_thread in main.py, so no true concurrent writes occur.
_conn: sqlite3.Connection | None = None


def get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
    return _conn


def init_db() -> None:
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            id                    INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp             TEXT NOT NULL,
            prompt_preview        TEXT,
            mode                  TEXT NOT NULL,
            complexity            TEXT NOT NULL,
            classification_reason TEXT,
            latency_ms            REAL,
            input_tokens          INTEGER,
            output_tokens         INTEGER,
            estimated_cost_usd    REAL,
            model_used            TEXT
        )
    """)
    conn.commit()


def insert_request(metadata: dict) -> None:
    conn = get_conn()
    conn.execute("""
        INSERT INTO requests
            (timestamp, prompt_preview, mode, complexity, classification_reason,
             latency_ms, input_tokens, output_tokens, estimated_cost_usd, model_used)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        metadata["timestamp"],
        metadata["prompt_preview"],
        metadata["mode"],
        metadata["complexity"],
        metadata["classification_reason"],
        metadata["latency_ms"],
        metadata["input_tokens"],
        metadata["output_tokens"],
        metadata["estimated_cost_usd"],
        metadata["model_used"],
    ))
    conn.commit()


def get_recent_requests(limit: int = 20) -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM requests ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(row) for row in rows]


def get_summary_stats() -> dict:
    conn = get_conn()
    row = conn.execute("""
        SELECT
            COUNT(*)                                                AS total_requests,
            SUM(CASE WHEN mode='fast_mode' THEN 1 ELSE 0 END)      AS fast_mode_count,
            SUM(CASE WHEN mode='thorough_mode' THEN 1 ELSE 0 END)   AS thorough_mode_count,
            AVG(CASE WHEN mode='fast_mode' THEN latency_ms END)     AS avg_latency_fast,
            AVG(CASE WHEN mode='thorough_mode' THEN latency_ms END) AS avg_latency_thorough,
            SUM(estimated_cost_usd)                                 AS total_cost_usd,
            AVG(input_tokens + output_tokens)                       AS avg_total_tokens
        FROM requests
    """).fetchone()

    total = row["total_requests"] or 0
    avg_tokens = row["avg_total_tokens"] or 810  # fallback: assumes ~810 tokens/request
    simulated = total * avg_tokens / 1_000_000 * 0.18

    return {
        "total_requests":                    total,
        "fast_mode_count":                   row["fast_mode_count"] or 0,
        "thorough_mode_count":               row["thorough_mode_count"] or 0,
        "avg_latency_fast":                  row["avg_latency_fast"] or 0.0,
        "avg_latency_thorough":              row["avg_latency_thorough"] or 0.0,
        "total_cost_usd":                    row["total_cost_usd"] or 0.0,
        "simulated_cost_if_all_thorough_usd": simulated,
    }
