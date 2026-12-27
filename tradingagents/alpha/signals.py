"""
Tín hiệu hằng ngày từ các alpha trong thư viện, dùng cùng bộ tính với backtest.

Cả thị trường được tính một lần rồi xếp hạng, vì tín hiệu của một mã chỉ có nghĩa khi so với các mã khác.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from tradingagents.alpha.config import DEFAULT_CONFIG, METRIC_VERSION, PipelineConfig
from tradingagents.alpha.engine import operators
from tradingagents.alpha.engine.dataset import load_panel
from tradingagents.alpha.engine.expression import Evaluator, parse
from tradingagents.alpha.engine.validators import validate_formula
from tradingagents.database.repositories import alphas as alphas_repo
from tradingagents.database.repositories import prices

log = logging.getLogger(__name__)

EMPTY_LIBRARY = "Chưa có alpha nào đạt chuẩn trong thư viện"


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
        return out if np.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def load_alpha_definitions() -> List[Dict[str, Any]]:
    """Alpha dùng được để tính tín hiệu, tốt nhất trước. Bỏ alpha chấm bằng thước đo cũ."""
    valid: List[Dict[str, Any]] = []
    for alpha in alphas_repo.list_library():
        if alpha.get("metric_version") != METRIC_VERSION or safe_float(alpha.get("ir_val")) is None:
            log.warning("[Signals] Bỏ qua alpha %s: chấm bằng thước đo cũ", alpha.get("id", "?"))
            continue
        is_valid, err = validate_formula(alpha["formula"])
        if not is_valid:
            log.warning("[Signals] Bỏ qua alpha %s: %s", alpha.get("id", "?"), err)
            continue
        description = alpha.get("description") or ""
        if description.startswith("GP"):
            description = description.split(": ", 1)[-1]
        valid.append({**alpha, "description": description})
    valid.sort(key=lambda a: a["ir_val"], reverse=True)
    return valid


def _side(percentile: float, config: PipelineConfig) -> str:
    """buy: nhóm được mua; hold: chỉ giữ nếu đã có; avoid: danh mục không nắm (không phải bán khống)."""
    if percentile > 1 - config.entry_quantile:
        return "buy"
    return "hold" if percentile > 1 - config.exit_quantile else "avoid"


def _no_signal(ticker: str, reason: str, as_of: Optional[datetime] = None) -> Dict[str, Any]:
    return {
        "ticker": ticker, "enabled": False, "side": "neutral", "signal_today": None, "percentile": None,
        "ir_val": None, "excess_return": None, "used_alphas": [], "reason": reason,
        "as_of": (as_of or datetime.now()).isoformat(),
    }


def compute_market_signals(
    trade_date: Any = None,
    alphas: Optional[List[Dict[str, Any]]] = None,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> Dict[str, Dict[str, Any]]:
    """
    Tín hiệu của mọi mã tại phiên gần nhất không sau `trade_date` (None: phiên mới nhất).
    Dữ liệu sau `trade_date` không được đọc.
    """
    alphas = load_alpha_definitions() if alphas is None else alphas
    if not alphas:
        return {t: _no_signal(t, EMPTY_LIBRARY) for t in prices.list_tickers()}

    panel = load_panel(end=trade_date, config=config)
    evaluator = Evaluator(panel)
    as_of = panel.dates[-1].to_pydatetime()
    members = panel.universe.iloc[-1]

    votes = {i: evaluator.signal(parse(a["formula"])).iloc[-1] for i, a in enumerate(alphas)}
    weights = {i: max(safe_float(a.get("ir_val")) or 0.0, 1e-6) for i, a in enumerate(alphas)}
    total = sum(vote.fillna(0.5) * weights[i] for i, vote in votes.items())
    percentiles = operators.rank(total.to_frame().T, universe=members.to_frame().T).iloc[0]

    quality = {
        "ir_val": round(float(np.mean([a["ir_val"] for a in alphas])), 4),
        "excess_return": round(float(np.mean([a.get("excess_return") or 0.0 for a in alphas])), 4),
    }
    signals = {}
    for ticker in panel.universe.columns:
        if not members[ticker]:
            signals[ticker] = _no_signal(
                ticker,
                f"Ngoài nhóm {config.universe_size} mã thanh khoản nhất phiên {as_of:%d/%m/%Y}",
                as_of,
            )
            continue
        percentile = float(percentiles[ticker])
        signals[ticker] = {
            "ticker": ticker,
            "enabled": True,
            "side": _side(percentile, config),
            "signal_today": round(2 * percentile - 1, 4),
            "percentile": round(percentile, 4),
            **quality,
            "used_alphas": [
                {"id": a["id"], "ir_val": a["ir_val"], "percentile": safe_float(votes[i][ticker])}
                for i, a in enumerate(alphas)
            ],
            "reason": None,
            "as_of": as_of.isoformat(),
        }
    return signals


def compute_ticker_signal(
    ticker: str, trade_date: Any = None, alphas: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    ticker = ticker.upper().strip()
    signals = compute_market_signals(trade_date, alphas)
    return signals.get(ticker) or _no_signal(ticker, f"Không có dữ liệu giá cho {ticker}")
