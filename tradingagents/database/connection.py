"""Connection pool và migration cho PostgreSQL."""

import json
import logging
import math
import threading
from pathlib import Path
from typing import Any, Optional

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from tradingagents.core.config import database_params

log = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_MIGRATION_LOCK_ID = 727_001

_pool: Optional[ConnectionPool] = None
_pool_lock = threading.Lock()


def _get_pool() -> ConnectionPool:
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ConnectionPool(
                kwargs={**database_params(), "row_factory": dict_row, "connect_timeout": 10},
                min_size=1,
                max_size=10,
                check=ConnectionPool.check_connection,
                timeout=15,
                open=True,
            )
        return _pool


def connection():
    """Mượn một connection. Khối `with` là một transaction: commit khi xong, rollback khi lỗi."""
    return _get_pool().connection()


def close_pool() -> None:
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.close()
            _pool = None


def run_migrations() -> None:
    """Chạy các file SQL trong migrations/ chưa được áp dụng, theo thứ tự tên file."""
    with connection() as conn:
        # Khoá để nhiều tiến trình khởi động cùng lúc không chạy trùng.
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK_ID,))
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
        )
        applied = {r["version"] for r in conn.execute("SELECT version FROM schema_migrations")}
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            if path.stem in applied:
                continue
            conn.execute(path.read_text(encoding="utf-8"))
            conn.execute("INSERT INTO schema_migrations(version) VALUES (%s)", (path.stem,))
            log.info("[Database] Đã áp dụng migration %s", path.stem)


def _json_clean(value: Any) -> Any:
    """JSONB không nhận NaN/Infinity và ký tự NUL (hay gặp trong tin tức crawl về)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        return {_json_clean(str(k)): _json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(v) for v in value]
    return value


def to_jsonb(value: Any) -> Jsonb:
    return Jsonb(_json_clean(value), dumps=lambda v: json.dumps(v, ensure_ascii=False, default=str))
