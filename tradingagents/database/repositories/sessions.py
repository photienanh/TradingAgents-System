"""Bảng analysis_sessions."""

from typing import Any, Dict

from tradingagents.database.connection import connection, to_jsonb


def load_all() -> Dict[str, Dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT session_id, payload FROM analysis_sessions ORDER BY created_at NULLS FIRST"
        )
        return {r["session_id"]: r["payload"] for r in rows}


def save(session_id: str, payload: Dict[str, Any]) -> None:
    with connection() as conn:
        conn.execute(
            "INSERT INTO analysis_sessions(session_id, ticker, status, created_at, payload)"
            " VALUES (%s, %s, %s, %s, %s) ON CONFLICT (session_id) DO UPDATE SET"
            " ticker = EXCLUDED.ticker, status = EXCLUDED.status,"
            " payload = EXCLUDED.payload, updated_at = now()",
            (
                session_id, payload.get("ticker"), payload.get("status"),
                payload.get("created_at"), to_jsonb(payload),
            ),
        )


def delete(session_id: str) -> None:
    with connection() as conn:
        conn.execute("DELETE FROM analysis_sessions WHERE session_id = %s", (session_id,))
