"""
Tinh chỉnh công thức bằng tiến hoá, chỉ chấm trên train.

Điểm = IR sau phí − phạt độ dài − phạt trùng với alpha đã có. Cố ý chạy ít thế hệ: tìm lâu hơn làm
điểm train tăng nhưng kết quả ngoài mẫu giảm.
"""

import logging
import random
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from tradingagents.alpha.config import DEFAULT_CONFIG, PipelineConfig
from tradingagents.alpha.engine.backtester import information_ratio
from tradingagents.alpha.engine.expression import (
    FormulaError, Node, canonical, check, parse, render, replace_at, size, walk,
)

log = logging.getLogger(__name__)

WINDOWS = [5, 10, 20, 40, 60, 90, 120, 180, 250]

# Toán tử thay thế được cho nhau: cùng tham số và cùng cách đổi đơn vị
_FAMILIES = [
    ["ts_mean", "ts_median", "ts_decayed_linear"],
    ["ts_zscore_scale", "ts_maxmin_scale", "ts_rank"],
    ["ts_max", "ts_min"],
    ["ts_skew", "ts_kurt"],
]
_RETURNS = ["returns", "res_returns", "ind_returns"]
_DUPLICATE_PENALTY = 1.0


# ── Biến đổi ──────────────────────────────────────────────────────────

def flip_sign(node: Node) -> Node:
    return node[1] if isinstance(node, tuple) and node[0] == "neg" else ("neg", node)


def _mutate_window(node: Node, rng: random.Random) -> Optional[Node]:
    spots = [(path, value) for path, value in walk(node) if type(value) is int and value >= 2]
    if not spots:
        return None
    path, value = rng.choice(spots)
    nearest = min(range(len(WINDOWS)), key=lambda i: abs(WINDOWS[i] - value))
    return replace_at(node, path, WINDOWS[min(len(WINDOWS) - 1, max(0, nearest + rng.choice([-1, 1])))])


def _mutate_operator(node: Node, rng: random.Random) -> Optional[Node]:
    spots = [
        (path, n, family) for path, n in walk(node) if isinstance(n, tuple)
        for family in _FAMILIES if n[0] in family
    ]
    if not spots:
        return None
    path, n, family = rng.choice(spots)
    return replace_at(node, path, (rng.choice([f for f in family if f != n[0]]), *n[1:]))


def _mutate_returns(node: Node, rng: random.Random) -> Optional[Node]:
    spots = [(path, n) for path, n in walk(node) if n in _RETURNS]
    if not spots:
        return None
    path, n = rng.choice(spots)
    return replace_at(node, path, rng.choice([r for r in _RETURNS if r != n]))


def _mutate_wrap(node: Node, rng: random.Random) -> Node:
    return rng.choice([("grouped_demean", node), ("ts_ema", node, rng.choice([5, 10, 20]))])


def crossover(a: Node, b: Node, rng: random.Random) -> Optional[Node]:
    """Thay một nhánh của a bằng một nhánh của b; nhánh sai đơn vị sẽ bị loại khi kiểm tra."""
    spots = [path for path, n in walk(a) if isinstance(n, tuple)]
    donors = [n for _, n in walk(b) if isinstance(n, tuple)]
    if not spots or not donors:
        return None
    return replace_at(a, rng.choice(spots), rng.choice(donors))


def mutate(node: Node, rng: random.Random) -> Optional[Node]:
    choice = rng.choices(
        [_mutate_window, _mutate_operator, _mutate_returns, _mutate_wrap], weights=[5, 2, 2, 1]
    )[0]
    return choice(node, rng)


# ── Vòng tiến hoá ─────────────────────────────────────────────────────

class _Scorer:
    """Chấm điểm và nhớ các công thức đã thử. Tín hiệu lỗi hoặc toàn NaN nhận -inf."""

    def __init__(self, train_excess: Callable, known: Sequence[pd.Series], config: PipelineConfig):
        self._train_excess, self._known, self._config = train_excess, known, config
        self.seen: Dict[Node, Dict[str, Any]] = {}

    def __call__(self, node: Node) -> Dict[str, Any]:
        key = canonical(node)
        if key not in self.seen:
            self.seen[key] = self._score(node)
        return self.seen[key]

    def _score(self, node: Node) -> Dict[str, Any]:
        failed = {"node": node, "ir": float("nan"), "fitness": float("-inf"), "excess": None}
        try:
            check(node)
            excess = self._train_excess(node)
        except FormulaError:
            return failed
        except Exception:
            log.debug("Không chấm được %s", render(node), exc_info=True)
            return failed
        ir = information_ratio(excess) if excess is not None else float("nan")
        if not np.isfinite(ir):
            return failed
        fitness = ir - self._config.gp_complexity_penalty * size(node)
        if any(excess.corr(k) >= self._config.corr_threshold for k in self._known):
            fitness -= _DUPLICATE_PENALTY
        return {"node": node, "ir": ir, "fitness": fitness, "excess": excess}


def enhance_alpha(
    seeds: List[Dict[str, Any]],
    train_excess: Callable[[Node], Optional[pd.Series]],
    known: Sequence[pd.Series] = (),
    config: PipelineConfig = DEFAULT_CONFIG,
) -> List[Dict[str, Any]]:
    """
    Trả về một alpha cho mỗi seed: bản tốt hơn nếu tìm được, không thì chính seed (có thể đảo dấu).
      train_excess: công thức -> lợi nhuận vượt trội sau phí trên train (Backtester.train_excess)
      known:        lợi nhuận vượt trội của các alpha đã có, để không tìm lại thứ giống chúng
    """
    rng = random.Random(config.gp_seed)
    score = _Scorer(train_excess, known, config)

    roots: Dict[int, Dict[str, Any]] = {}
    for i, seed in enumerate(seeds):
        try:
            node = parse(seed.get("formula", ""))
            check(node)
        except FormulaError:
            continue                       # để backtest ghi lại lý do lỗi
        roots[i] = max(score(node), score(flip_sign(node)), key=lambda s: s["fitness"])

    population = [
        {**s, "origin": i} for i, s in roots.items() if np.isfinite(s["fitness"])
    ]
    for _ in range(config.gp_generations if population else 0):
        children = []
        for _ in range(config.gp_offspring):
            parent = _tournament(population, rng)
            node = None
            if rng.random() < config.gp_crossover_prob:
                node = crossover(parent["node"], _tournament(population, rng)["node"], rng)
            node = node or mutate(parent["node"], rng)
            if node is None or size(node) > config.gp_max_size or canonical(node) in score.seen:
                continue
            child = score(node)
            if np.isfinite(child["fitness"]):
                children.append({**child, "origin": parent["origin"]})
        population = _survivors(population + children, config.population_size)

    best: Dict[int, Dict[str, Any]] = {}
    for individual in population:
        current = best.get(individual["origin"])
        if current is None or individual["fitness"] > current["fitness"]:
            best[individual["origin"]] = individual

    results = []
    for i, seed in enumerate(seeds):
        result = dict(seed)
        root, winner = roots.get(i), best.get(i)
        if root is not None and np.isfinite(root["fitness"]):
            chosen = root
            if winner["ir"] - root["ir"] >= config.gp_min_gain:
                chosen = winner
                result["description"] = f"GP from {seed.get('id', '')}: {seed.get('description', '')}"
            result["formula"] = render(chosen["node"])
            result["ir_train"] = round(chosen["ir"], 3)
        results.append(result)
    return results


def _tournament(population: List[Dict[str, Any]], rng: random.Random) -> Dict[str, Any]:
    return max(rng.sample(population, min(3, len(population))), key=lambda x: x["fitness"])


def _survivors(individuals: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """Giữ đại diện tốt nhất của mỗi seed trước, phần còn lại theo điểm."""
    ranked = sorted(individuals, key=lambda x: x["fitness"], reverse=True)
    origins, first, rest = set(), [], []
    for individual in ranked:
        (rest if individual["origin"] in origins else first).append(individual)
        origins.add(individual["origin"])
    return (first + rest)[:max(limit, len(first))]
