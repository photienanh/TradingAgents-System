"""
Điểm import vnstock duy nhất của project.

vnstock là tuỳ chọn: từ 10/11/2026 thế hệ 4 không còn cài mới được (gói vnai đã bị gỡ),
nên máy cài sau ngày đó không có thư viện này. Khi vắng, mọi lời gọi báo VnstockUnavailable để
router chuyển sang nguồn khác.

Khi có thư viện, module xử lý hai vấn đề của nó:

- vnstock bắt buộc có vnstock_ezchart nhưng bản 1.0.2 đóng gói thiếu file nên
  không import được. Project không vẽ biểu đồ bằng vnstock, chỉ cần module tồn tại.
- Khi vượt hạn mức, vnai gọi sys.exit(); SystemExit lọt qua `except Exception`
  làm phiên phân tích treo. Ở đây để RateLimitExceeded đi ra như lỗi thường.
"""

import sys
import types

import pandas as pd

from tradingagents.datasources.normalize import normalize_ohlcv


def _ensure_chart_backend() -> None:
    try:
        import vnstock_ezchart  # noqa: F401
    except ImportError:
        stub = types.ModuleType("vnstock_ezchart")
        stub.Chart = type("Chart", (), {})
        sys.modules["vnstock_ezchart"] = stub


class VnstockUnavailable(RuntimeError):
    """vnstock chưa được cài."""


try:
    _ensure_chart_backend()
    from vnai.beam import quota as _quota

    _quota.CleanErrorContext.__exit__ = lambda self, exc_type, exc, tb: False

    from vnai.beam.quota import RateLimitExceeded
    from vnstock import Company, Finance, Listing, Quote, Trading, register_user

    VNSTOCK_AVAILABLE = True
except ImportError:
    VNSTOCK_AVAILABLE = False

    class RateLimitExceeded(Exception):
        pass

    def _unavailable(*args, **kwargs):
        raise VnstockUnavailable("vnstock chưa được cài nên không dùng được nguồn này")

    Company = Finance = Listing = Quote = Trading = register_user = _unavailable

__all__ = [
    "Company", "Finance", "Listing", "Quote", "RateLimitExceeded", "Trading",
    "VNSTOCK_AVAILABLE", "VnstockUnavailable", "fetch_ohlcv", "register_user",
]


def fetch_ohlcv(symbol: str, start: str, end: str, source: str = "KBS") -> pd.DataFrame:
    """Lấy OHLCV theo ngày. Giá cổ phiếu được đổi từ nghìn đồng sang đồng; chỉ số giữ nguyên điểm."""
    symbol = symbol.upper()
    # KBS trả thiếu 1-2 phiên cuối so với `end`, nên lấy dư rồi cắt lại.
    query_end = (pd.Timestamp(end) + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    df = Quote(symbol=symbol, source=source).history(start=start, end=query_end)
    if df is not None and len(symbol) == 3:  # mã cổ phiếu luôn có 3 ký tự
        prices = ["open", "high", "low", "close"]
        df = df.assign(**{c: df[c] * 1000 for c in prices if c in df.columns})
    return normalize_ohlcv(df, start, end)
