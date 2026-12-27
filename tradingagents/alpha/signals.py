"""Tính tín hiệu hằng ngày cho từng mã từ các alpha trong thư viện."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from tradingagents.alpha.engine import operators as op
from tradingagents.alpha.engine.validators import validate_formula
from tradingagents.database.repositories import alphas as alphas_repo
from tradingagents.datasources.market_data import load_ticker_frame

log = logging.getLogger(__name__)

SLIGHTLY_LONG_THRESHOLD = 0.30
SLIGHTLY_SHORT_THRESHOLD = -0.30
LONG_THRESHOLD = 0.80
SHORT_THRESHOLD = -0.80


def safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
        return out if np.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def load_alpha_definitions(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    alphas = alphas_repo.list_library()
    valid: List[Dict[str, Any]] = []
    for alpha in alphas:
        formula = str(alpha.get("formula", "")).strip()
        ic_oos = safe_float(alpha.get("ic_oos"))
        if not formula or ic_oos is None:
            continue
        is_valid, err = validate_formula(formula)
        if not is_valid:
            log.warning("[DailyRunner] Bỏ qua alpha %s: %s", alpha.get("id", "?"), err)
            continue
        description = str(alpha.get("description", ""))
        if description.startswith("GP"):
            description = description.split(': ', 1)[1]
        valid.append({
            "id":          str(alpha.get("id", "")),
            "description": description,
            "hypothesis":  str(alpha.get("hypothesis", "")),
            "formula":     formula,
            "ic_oos":      ic_oos,
            "sharpe_oos":  safe_float(alpha.get("sharpe_oos")),
            "return_oos":  safe_float(alpha.get("return_oos")),
        })
    valid.sort(key=lambda a: a["ic_oos"], reverse=True)
    return valid if limit is None else valid[:limit]


def _build_namespace(df: pd.DataFrame) -> Dict[str, Any]:
    ns = {name: getattr(op, name) for name in dir(op) if not name.startswith("_")}
    ns.update({"df": df, "np": np, "pd": pd})
    for col in df.columns:
        ns[col] = df[col]
    return ns


def _eval_alpha_series(formula: str, df: pd.DataFrame) -> Optional[pd.Series]:
    try:
        ns = _build_namespace(df)
        exec(formula, ns)
        series = ns.get("alpha")
        if not isinstance(series, pd.Series):
            return None
        series = series.replace([np.inf, -np.inf], np.nan)
        return series
    except Exception:
        return None


def _signal_value_today(series: pd.Series) -> Optional[float]:
    if series is None or series.empty:
        return None

    mu = series.rolling(60, min_periods=20).mean()
    std = series.rolling(60, min_periods=20).std()
    z = (series - mu) / (std + 1e-9)
    if z.empty:
        return None

    latest = safe_float(z.dropna().iloc[-1]) if not z.dropna().empty else None
    return latest


def compute_ticker_signal(
    ticker: str,
    top_alphas: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    ticker = ticker.upper().strip()
    alphas = top_alphas if top_alphas is not None else load_alpha_definitions()

    base = {
        "enabled": False,
        "ticker": ticker,
        "side": "neutral",
        "signal_today": None,
        "score": None,
        "rank": None,
        "ic_oos": None,
        "sharpe_oos": None,
        "return_oos": None,
        "n_alphas": len(alphas),
        "top_alphas": alphas,
        "as_of": datetime.now().isoformat(),
    }

    if not alphas:
        base["error"] = "Thư viện alpha đang trống"
        return base

    df = load_ticker_frame(ticker)
    if df is None or df.empty:
        base["error"] = f"No market data for {ticker}"
        return base

    votes: List[Tuple[float, float]] = []
    used_alphas: List[Dict[str, Any]] = []

    for idx, alpha in enumerate(alphas):
        formula = alpha.get("formula") or ""
        ic_oos = safe_float(alpha.get("ic_oos"))
        if not formula or ic_oos is None:
            continue

        series = _eval_alpha_series(formula, df)
        sig = _signal_value_today(series) if series is not None else None
        if sig is None:
            continue

        votes.append((max(ic_oos, 1e-6), sig))
        used_alphas.append({
            "rank": idx + 1,
            "id": alpha.get("id", ""),
            "ic_oos": ic_oos,
            "sharpe_oos": safe_float(alpha.get("sharpe_oos")),
            "return_oos": safe_float(alpha.get("return_oos")),
            "signal_today": sig,
        })

    if not votes:
        base["error"] = "No valid alpha signal for this ticker"
        return base

    weight_sum = sum(w for w, _ in votes)
    composite = float(sum(w * s for w, s in votes) / (weight_sum + 1e-9))

    avg_ic = float(np.mean([a["ic_oos"] for a in alphas if safe_float(a.get("ic_oos")) is not None]))
    avg_sh = float(np.mean([v for v in [safe_float(a.get("sharpe_oos")) for a in alphas] if v is not None])) if any(safe_float(a.get("sharpe_oos")) is not None for a in alphas) else None
    avg_ret = float(np.mean([v for v in [safe_float(a.get("return_oos")) for a in alphas] if v is not None])) if any(safe_float(a.get("return_oos")) is not None for a in alphas) else None

    if composite >= LONG_THRESHOLD:
        side = "long"
    elif composite > SLIGHTLY_LONG_THRESHOLD:
        side = "slightly long"
    elif composite <= SHORT_THRESHOLD:
        side = "short"
    elif composite < SLIGHTLY_SHORT_THRESHOLD:
        side = "slightly short"
    else:
        side = "neutral"

    base.update({
        "enabled": True,
        "side": side,
        "signal_today": round(composite, 6),
        "score": round(composite, 6),
        "ic_oos": round(avg_ic, 6) if np.isfinite(avg_ic) else None,
        "sharpe_oos": round(avg_sh, 6) if avg_sh is not None and np.isfinite(avg_sh) else None,
        "return_oos": round(avg_ret, 6) if avg_ret is not None and np.isfinite(avg_ret) else None,
        "used_alphas": used_alphas,
    })
    return base
