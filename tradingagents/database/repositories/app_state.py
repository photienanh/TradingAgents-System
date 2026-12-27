"""Bảng app_state: trạng thái dạng key-value của ứng dụng."""

from typing import Any

from tradingagents.database.connection import connection, to_jsonb


def get_state(key: str) -> Any:
    with connection() as conn:
        row = conn.execute("SELECT value FROM app_state WHERE key = %s", (key,)).fetchone()
    return row["value"] if row else None


def set_state(key: str, value: Any) -> None:
    with connection() as conn:
        conn.execute(
            "INSERT INTO app_state(key, value) VALUES (%s, %s) ON CONFLICT (key)"
            " DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
            (key, to_jsonb(value)),
        )
