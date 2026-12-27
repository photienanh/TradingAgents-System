"""Cập nhật giá + tín hiệu alpha mỗi ngày một lần, và cache tín hiệu cho API."""

from __future__ import annotations

import logging
import os
import threading
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from tradingagents.alpha.signals import compute_ticker_signal, load_alpha_definitions
from tradingagents.database.repositories import alphas as alphas_repo
from tradingagents.database.repositories import prices
from tradingagents.database.repositories.app_state import get_state, set_state
from tradingagents.datasources.market_data import refresh_market_data_daily

log = logging.getLogger(__name__)

DAILY_START_HOUR = int(os.getenv("ALPHAGPT_DAILY_START_HOUR") or "9")
_LAST_RUN_KEY = "alpha_last_run_day"

_STATE_LOCK = threading.Lock()
_STATUS: Dict[str, Any] = {
    "running": False,
    "last_run_day": None,
    "last_run_at": None,
    "last_error": None,
}
_SIGNALS_CACHE: Dict[str, Dict[str, Any]] = {}


def run_daily_update(tickers: Optional[List[str]] = None, force: bool = False) -> Dict[str, Any]:
    """Cập nhật giá rồi tính lại tín hiệu; ngày nghỉ thì giữ tín hiệu cũ."""
    market = refresh_market_data_daily(
        tickers=tickers,
        daily_start_hour=DAILY_START_HOUR,
        skip_holiday_check=force,
        force_refresh=force,
    )
    if market.get("holiday_detected"):
        log.info("[DailyUpdate] Ngày nghỉ, giữ nguyên tín hiệu cũ.")
        return {"market": market, "n_signals": 0}

    definitions = load_alpha_definitions()
    signals = [
        compute_ticker_signal(ticker, top_alphas=definitions)
        for ticker in (tickers or prices.list_tickers())
    ]
    alphas_repo.save_signals(date.today(), signals)
    log.info("[DailyUpdate] Hoàn thành %d/%d mã", market["completed"], market["total"])
    return {"market": market, "n_signals": len(signals)}


def _is_after_daily_start(now: datetime) -> bool:
    return now.hour >= DAILY_START_HOUR


def _load_latest_cache() -> None:
    global _SIGNALS_CACHE
    try:
        _SIGNALS_CACHE = {
            row["ticker"]: {**row, "as_of": row["as_of"].isoformat()}
            for row in alphas_repo.latest_signals()
        }
    except Exception as exc:
        log.warning("[AlphaManager] Không đọc được tín hiệu: %s", exc)


def _run_daily_task(force: bool = False) -> None:
    with _STATE_LOCK:
        if _STATUS["running"]:
            return
        _STATUS["running"] = True
        _STATUS["last_error"] = None

    try:
        result = run_daily_update(force=force)
        _load_latest_cache()
        with _STATE_LOCK:
            _STATUS["last_run_day"] = date.today().isoformat()
            _STATUS["last_run_at"]  = datetime.now().isoformat()
            _STATUS["last_result"]  = result
        set_state(_LAST_RUN_KEY, date.today().isoformat())
    except Exception as exc:
        log.exception("[AlphaManager] Daily update failed")
        with _STATE_LOCK:
            _STATUS["last_error"] = str(exc)
    finally:
        with _STATE_LOCK:
            _STATUS["running"] = False

def _check_should_skip() -> Optional[Dict[str, Any]]:
    """Trả về dict nếu nên skip, None nếu được phép chạy."""
    with _STATE_LOCK:
        running  = _STATUS["running"]
        last_day = _STATUS.get("last_run_day")

    if running:
        return {"accepted": False, "message": "Alpha daily update already running"}

    now = datetime.now()
    if not _is_after_daily_start(now):
        return {
            "accepted": False,
            "message": f"Alpha daily update is scheduled after {DAILY_START_HOUR:02d}:00",
            "scheduled_after": f"{DAILY_START_HOUR:02d}:00",
        }

    if last_day == date.today().isoformat():
        return {"accepted": False, "message": "Alpha daily update already completed today"}

    return None

def trigger_if_needed(force: bool = False) -> Dict[str, Any]:
    if not force:
        skip = _check_should_skip()
        if skip:
            return skip
    thread = threading.Thread(
        target=_run_daily_task,
        kwargs={"force": force},
        daemon=True,
        name="alpha-daily-runner",
    )
    thread.start()
    return {"accepted": True, "message": "Alpha daily update started"}


def get_status() -> Dict[str, Any]:
    with _STATE_LOCK:
        status = dict(_STATUS)
    status["n_cached_signals"] = len(_SIGNALS_CACHE)
    status["market_data_tickers"] = len(prices.list_tickers())
    return status


def _ensure_cache_loaded() -> None:
    if not _SIGNALS_CACHE:
        _load_latest_cache()


def get_signal_for_ticker(ticker: str) -> Dict[str, Any]:
    t = ticker.upper().strip()
    _ensure_cache_loaded()

    if t in _SIGNALS_CACHE:
        payload = dict(_SIGNALS_CACHE[t])
        payload.setdefault("ticker", t)
        return payload
    
    return {
        "enabled": False,
        "ticker": t,
        "side": "neutral",
        "signal_today": None,
        "error": "Ticker signal not found in daily cache",
    }


def get_all_signals(limit: Optional[int] = None) -> Dict[str, Dict[str, Any]]:
    _ensure_cache_loaded()
    if limit is None or limit <= 0:
        return dict(_SIGNALS_CACHE)

    items = list(_SIGNALS_CACHE.items())[:limit]
    return {k: v for k, v in items}


def init_alpha_manager() -> Dict[str, Any]:
    with _STATE_LOCK:
        _STATUS["last_run_day"] = get_state(_LAST_RUN_KEY)
    _load_latest_cache()
    return get_status()
