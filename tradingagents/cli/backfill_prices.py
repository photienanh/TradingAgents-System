"""
Nạp thêm lịch sử giá cũ từ Yahoo cho các mã đã có trong database.

    python -m tradingagents.cli.backfill_prices [--start 2011-06-01]

Alpha-GPT cần nhiều năm dữ liệu để chia train/validation/test. Lệnh chỉ thêm các phiên trước phiên đầu
tiên của mỗi mã, không sửa phiên đã có. Chạy lại không tạo dữ liệu trùng.
Yahoo không có các mã đã rời sàn, nên kết quả backtest trên dữ liệu cũ lạc quan hơn thực tế một chút.
"""

import argparse
import logging

import pandas as pd

from tradingagents.database.connection import close_pool, connection, run_migrations
from tradingagents.datasources.market_data import VNSTOCK_FALLBACK_TICKERS, extend_history
from tradingagents.datasources.yahoo_finance import fetch_history_with_value

log = logging.getLogger("backfill_prices")

_BATCH = 100
_OVERLAP_DAYS = 90
_ATTEMPTS = 3


def _first_days() -> pd.Series:
    with connection() as conn:
        rows = conn.execute("SELECT symbol, min(trade_date) AS day FROM daily_prices GROUP BY symbol")
        return pd.Series({r["symbol"]: pd.Timestamp(r["day"]) for r in rows}).sort_values()


def _download(symbols: list, start: str, end: str) -> dict:
    """Yahoo thỉnh thoảng trả về rỗng cho vài mã trong một lô lớn, nên tải lại riêng các mã đó."""
    found: dict = {}
    for _ in range(_ATTEMPTS):
        missing = [s for s in symbols if s not in found]
        if not missing:
            break
        batch = fetch_history_with_value(missing, start, end)
        found.update({s: frame for s, frame in batch.items() if not frame.empty})
    return found


def backfill(start: str) -> int:
    first = _first_days()
    first = first[(first > pd.Timestamp(start)) & ~first.index.isin(VNSTOCK_FALLBACK_TICKERS)]
    total, extended, no_data = 0, 0, []
    for i in range(0, len(first), _BATCH):
        batch = first.iloc[i:i + _BATCH]     # đã xếp theo ngày đầu tiên nên mỗi lô tải vừa đủ
        end = (batch.max() + pd.Timedelta(days=_OVERLAP_DAYS)).strftime("%Y-%m-%d")
        found = _download(list(batch.index), start, end)
        no_data += [s for s in batch.index if s not in found]
        for symbol, older in found.items():
            added = extend_history(symbol, older)
            total += added
            extended += added > 0
        log.info("Đã xử lý %d/%d mã, thêm %d phiên", i + len(batch), len(first), total)
    if no_data:
        log.warning("Yahoo không trả dữ liệu cho %d mã: %s", len(no_data), ", ".join(no_data))
    log.info("Xong: %d mã có thêm lịch sử, tổng %d phiên", extended, total)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--start", default="2011-06-01", help="Ngày bắt đầu (mặc định 2011-06-01)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    run_migrations()
    try:
        backfill(args.start)
    finally:
        close_pool()


if __name__ == "__main__":
    main()
