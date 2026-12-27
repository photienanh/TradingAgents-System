"""Test chạy trên database riêng `<POSTGRES_DB>_test`, không đụng dữ liệu thật."""

import os

import psycopg
import pytest

from tradingagents.core.config import database_params

_params = database_params()
_TEST_DB = f"{_params['dbname']}_test"
os.environ["POSTGRES_DB"] = _TEST_DB


@pytest.fixture(scope="session")
def _database():
    try:
        admin = psycopg.connect(**{**_params, "connect_timeout": 3}, autocommit=True)
    except psycopg.OperationalError as exc:
        pytest.skip(f"Cần PostgreSQL (docker compose up -d db): {exc}")
    with admin:
        admin.execute(f'DROP DATABASE IF EXISTS "{_TEST_DB}" WITH (FORCE)')
        admin.execute(f'CREATE DATABASE "{_TEST_DB}"')
    from tradingagents.database.connection import close_pool, run_migrations
    run_migrations()
    yield
    close_pool()
    with psycopg.connect(**_params, autocommit=True) as admin:
        admin.execute(f'DROP DATABASE "{_TEST_DB}" WITH (FORCE)')


@pytest.fixture
def db(_database):
    from tradingagents.database.connection import connection
    with connection() as conn:
        assert conn.info.dbname == _TEST_DB
        conn.execute(
            "TRUNCATE tickers, daily_prices, analysis_sessions, app_state, alpha_hypotheses,"
            " alpha_candidates, alpha_library, alpha_signals, alpha_knowledge"
        )
