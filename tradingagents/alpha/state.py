from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import pandas as pd

from tradingagents.alpha.engine.backtester import Backtester
from tradingagents.alpha.engine.expression import Node


@dataclass
class Workspace:
    """Dữ liệu nặng của một lần chạy; để ngoài State vì quá lớn."""
    backtester: Backtester
    # Lợi nhuận vượt trội (train + validation) của alpha trong thư viện và alpha đã chọn ở lần chạy này
    accepted: List[pd.Series] = field(default_factory=list)
    # Dạng chuẩn -> (công thức, lợi nhuận vượt trội trên train) của mọi alpha chạy được, để ghép
    pool: Dict[Node, Tuple[Node, pd.Series]] = field(default_factory=dict)


DATA_STORE: Dict[str, Workspace] = {}


@dataclass
class State:

    # ── Input ────────────────────────────────────────────────────────
    trading_idea: str = ""

    # ── Hypothesis (Ideation stage) ──────────────────────────────────
    hypothesis: str = ""
    reason: str = ""
    iteration: int = 0

    # ── Implementation stage ─────────────────────────────────────────
    seed_alphas: List[Dict[str, Any]] = field(default_factory=list)
    candidate_alphas: List[Dict[str, Any]] = field(default_factory=list)

    # ── Review stage ─────────────────────────────────────────────────
    evaluated_alphas: List[Dict[str, Any]] = field(default_factory=list)
    sota_alphas: List[Dict[str, Any]] = field(default_factory=list)
    analyst_summary: str = ""
    refinement_directions: str = ""
    analyst_weak_ids: List[str] = field(default_factory=list)

    # ── Loop control ─────────────────────────────────────────────────
    max_iterations: int = 3
    should_continue: bool = True

    # ── History ──────────────────────────────────────────────────────
    hypothesis_history: List[Dict[str, Any]] = field(default_factory=list)
    alpha_history: List[Dict[str, Any]] = field(default_factory=list)

    # ── Data reference ────────────────────────────────────────────────
    thread_id: str = ""
