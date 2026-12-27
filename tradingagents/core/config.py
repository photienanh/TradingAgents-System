"""Cấu hình chung: biến môi trường, kết nối database và cấu hình mặc định của pipeline."""

import os
from typing import Any, Dict

from dotenv import load_dotenv

load_dotenv()

DEFAULT_CONFIG: Dict[str, Any] = {
    # LLM: None = lấy LLM_PROVIDER trong .env (xem tradingagents/llm/providers.py)
    "llm_provider": None,

    # Debate
    "max_debate_rounds":       1,
    "max_risk_discuss_rounds": 1,
    "max_recur_limit":         100,

    # Data vendors
    "data_vendors": {
        "core_stock_apis":         "yfinance",
        "technical_indicators":    "yfinance",
        "fundamental_data":        "yfinance",
        "news_data":               "cafef",
        "social_data":             "f247",
        "global_data":             "vietstock",
        "insider_transaction_data": "yfinance",
    },
    "tool_vendors": {},
}

_config: Dict[str, Any] = DEFAULT_CONFIG.copy()


def set_config(config: Dict[str, Any]) -> None:
    """Ghi đè cấu hình đang dùng cho các data vendor."""
    _config.update(config)


def get_config() -> Dict[str, Any]:
    return _config.copy()


def database_params() -> Dict[str, Any]:
    """Tham số kết nối PostgreSQL, dùng chung tên biến với container `db`."""
    password = os.getenv("POSTGRES_PASSWORD")
    if not password:
        raise RuntimeError("Thiếu POSTGRES_PASSWORD trong .env. Chạy `make db` để tự sinh.")
    return {
        "host":     os.getenv("POSTGRES_HOST", "localhost"),
        "port":     int(os.getenv("POSTGRES_PORT", "5432")),
        "dbname":   os.getenv("POSTGRES_DB", "tradingagents"),
        "user":     os.getenv("POSTGRES_USER", "tradingagents"),
        "password": password,
        # Thời gian không kèm múi giờ do ứng dụng ghi là giờ địa phương.
        "options":  f"-c timezone={os.getenv('TZ') or 'Asia/Ho_Chi_Minh'}",
    }
