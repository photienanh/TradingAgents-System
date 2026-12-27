"""Kho giá nội bộ: đọc giá kèm chỉ báo và cập nhật phiên mới từ Yahoo/vnstock vào database."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from tradingagents.core.indicators import add_technical_indicators
from tradingagents.database.repositories import prices
from tradingagents.datasources.yahoo_finance import fetch_ohlcv as fetch_yahoo_ohlcv

log = logging.getLogger(__name__)

# Các mã Yahoo thiếu hoặc sai dữ liệu
VNSTOCK_FALLBACK_TICKERS = {
    "ASG", "CLC", "CMV", "CVT", "GTA", "HTV", "HU1", "NAV", "NVT",
    "OPC", "PGI", "PNC", "S4A", "SSC", "STG", "TDM", "TMP", "TPC",
    "TVT", "UIC", "VAB", "VAF",
}

# Số mã đầu tiên kiểm tra để phát hiện ngày nghỉ
HOLIDAY_PROBE_COUNT = 5


_OHLCV = ["open", "high", "low", "close", "volume"]


def load_ticker_frame(ticker: str) -> Optional[pd.DataFrame]:
    """OHLCV + industry + chỉ báo kỹ thuật, index theo ngày. None nếu chưa có dữ liệu."""
    raw = prices.load_prices(ticker)
    if raw.empty:
        return None
    return add_technical_indicators(raw.drop(columns=["ticker", "value"]).set_index("time"))


def _fetch_remote(ticker: str, start: str, end: str) -> pd.DataFrame:
    if ticker not in VNSTOCK_FALLBACK_TICKERS:
        return fetch_yahoo_ohlcv(ticker, start, end, keep_no_trade=True)
    try:
        from tradingagents.datasources.vnstock_client import fetch_ohlcv
        return fetch_ohlcv(ticker, start=start, end=end)
    except Exception as exc:
        log.warning("[MarketData] vnstock lỗi với %s: %s", ticker, exc)
        return pd.DataFrame()


def _should_refresh(
    last_date: Optional[date], now: datetime, daily_start_hour: int
) -> Tuple[bool, str]:
    if last_date is None:
        return True, "no_data"
    days_behind = (now.date() - last_date).days
    if days_behind <= 0:
        return False, "up_to_date"
    if days_behind >= 2:
        return True, f"backfill_{days_behind}d"
    if now.hour >= daily_start_hour:
        return True, "scheduled_update"
    return False, "before_market_open"


def _rescale_history(local: pd.DataFrame, remote: pd.DataFrame) -> pd.DataFrame:
    """
    Sau khi trả cổ tức/chia tách, nguồn điều chỉnh lại toàn bộ giá cũ còn database thì chưa.
    Nhân giá và khối lượng cũ theo tỷ lệ ở phiên trùng nhau sớm nhất để không tạo bước nhảy giả.
    """
    # Bỏ phiên cuối đã lưu vì có thể được lưu giữa giờ giao dịch.
    closed = local.sort_values("time").iloc[:-1]
    both = closed[closed["volume"] > 0].merge(
        remote[remote["volume"] > 0], on="time", suffixes=("_local", "_remote")
    )
    if both.empty:
        return local
    first = both.iloc[0]
    price_ratio = first["close_remote"] / first["close_local"]
    if abs(price_ratio - 1) > 0.002:
        prices = ["open", "high", "low", "close"]
        local[prices] = (local[prices].astype(float) * price_ratio).round(2)
        volume_ratio = first["volume_remote"] / first["volume_local"]
        if abs(volume_ratio - 1) > 0.002:
            local["volume"] = (local["volume"] * volume_ratio).round().astype("int64")
    return local


def extend_history(ticker: str, older: pd.DataFrame) -> int:
    """
    Thêm các phiên trước phiên đầu tiên trong database; phiên đã có không đổi.
    Giá và khối lượng cũ được đưa về cùng mức điều chỉnh bằng tỷ lệ ở đoạn trùng nhau.
    Trả về số phiên đã thêm, 0 nếu không có đoạn trùng đủ tin cậy.
    """
    local = prices.load_prices(ticker)
    if local.empty or older.empty:
        return 0
    both = older[older["volume"] > 0].merge(
        local[local["volume"] > 0], on="time", suffixes=("_old", "_local")
    ).sort_values("time")
    same = both["close_old"].pct_change().corr(both["close_local"].pct_change())
    if len(both) < 10 or not same > 0.9:
        log.warning("[MarketData] Bỏ qua lịch sử cũ của %s: hai nguồn không khớp", ticker)
        return 0

    older = older[older["time"] < local["time"].min()].copy()
    columns = ["open", "high", "low", "close"]
    older[columns] = (older[columns] * both["close_local"].iloc[0] / both["close_old"].iloc[0]).round(2)
    volume_ratio = (both["volume_local"] / both["volume_old"]).median()
    if abs(volume_ratio - 1) > 0.02:
        older["volume"] = (older["volume"] * volume_ratio).round()
    older = older[(older[columns] > 0).all(axis=1)]
    if older.empty:
        return 0
    keep = ["time", *_OHLCV, "value"]
    prices.save_prices(ticker, pd.concat([older[keep], local[keep]], ignore_index=True))
    return len(older)


def refresh_ticker(
    ticker: str,
    daily_start_hour: int = 9,
    now: Optional[datetime] = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Lấy các phiên mới của một mã và gộp vào lịch sử trong database."""
    now = now or datetime.now()
    ticker = ticker.upper()
    local = prices.load_prices(ticker)
    before_day = None if local.empty else local["time"].max().date()

    should, reason = _should_refresh(before_day, now, daily_start_hour)
    if force_refresh:
        should, reason = True, "force_refresh"

    result = {
        "changed": False,
        "new_rows": 0,
        "before_day": before_day,
        "after_day": before_day,
        "attempted": should,
        "reason": reason,
    }
    if not should:
        return result

    start = before_day - timedelta(days=5) if before_day else now.date() - timedelta(days=365 * 5)
    remote = _fetch_remote(ticker, start.isoformat(), now.date().isoformat())
    if remote.empty:
        return result

    remote = remote[["time", *_OHLCV]].copy()
    remote["time"] = pd.to_datetime(remote["time"], errors="coerce").dt.normalize()
    remote = remote.dropna()
    if remote.empty:
        return result

    merged = remote
    if not local.empty:
        history = local[["time", *_OHLCV]]
        # Dòng khối lượng 0 mà nguồn không còn trả về là ngày nghỉ bị lưu nhầm.
        stale = (
            (history["volume"] == 0)
            & (history["time"] >= remote["time"].min())
            & ~history["time"].isin(remote["time"])
        )
        history = _rescale_history(history[~stale].copy(), remote)
        merged = pd.concat([history, remote], ignore_index=True)

    # keep="last" để dữ liệu mới lấy về ghi đè dữ liệu cũ cùng ngày
    merged = merged.drop_duplicates(subset=["time"], keep="last").sort_values("time")
    prices.save_prices(ticker, merged)

    added = len(merged) - len(local)
    result.update(
        changed=added > 0 or reason.startswith("backfill"),
        new_rows=max(added, 0),
        after_day=merged["time"].max().date(),
    )
    return result


def refresh_market_data_daily(
    tickers: Optional[List[str]] = None,
    daily_start_hour: int = 9,
    skip_holiday_check: bool = False,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Cập nhật các phiên mới cho từng mã; tickers=None là mọi mã trong database."""
    if tickers is None:
        tickers = prices.list_tickers()
    total_tickers = len(tickers)

    now = datetime.now()
    changed, skipped = [], []
    failed = []
    new_rows_total = 0
    holiday_detected = False
    holiday_probe_ticker = None

    # Kiểm tra holiday: thử HOLIDAY_PROBE_COUNT mã đầu tiên
    probe_no_new = 0

    for idx, ticker in enumerate(tickers, start=1):
        try:
            result = refresh_ticker(
                ticker,
                daily_start_hour=daily_start_hour,
                now=now,
                force_refresh=force_refresh,
            )
            is_changed = bool(result.get("changed"))
            n_new = int(result.get("new_rows") or 0)
            attempted = bool(result.get("attempted"))
            reason = result.get("reason", "")

            # Kiểm tra holiday từ các mã probe đầu tiên
            if idx <= HOLIDAY_PROBE_COUNT and attempted:
                if holiday_probe_ticker is None:
                    holiday_probe_ticker = ticker
                before_day = result.get("before_day")
                after_day = result.get("after_day")
                if before_day is not None and after_day is not None and after_day <= before_day:
                    probe_no_new += 1
                else:
                    # Có mã mới → không phải holiday
                    probe_no_new = 0

            if not skip_holiday_check and idx == HOLIDAY_PROBE_COUNT and probe_no_new >= HOLIDAY_PROBE_COUNT:
                holiday_detected = True
                log.info(
                    "[MarketData] Holiday detected: %d/%d probe tickers had no new data. Stopping.",
                    probe_no_new, HOLIDAY_PROBE_COUNT,
                )
                skipped.append(ticker)
                break

            if is_changed:
                changed.append(ticker)
                new_rows_total += n_new
            else:
                skipped.append(ticker)
        except Exception:
            log.exception("[MarketData] Error refreshing %s", ticker)
            failed.append(ticker)

    return {
        "target_day": date.today().isoformat(),
        "updated": changed,
        "skipped": skipped,
        "failed": failed,
        "new_rows": new_rows_total,
        "holiday_detected": holiday_detected,
        "holiday_probe_ticker": holiday_probe_ticker,
        "completed": len(changed) + len(skipped) + len(failed),
        "total": total_tickers,
    }
