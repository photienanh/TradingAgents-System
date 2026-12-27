"""Ghép nhiều alpha thành một công thức, trọng số chỉ học trên train."""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from tradingagents.alpha.config import DEFAULT_CONFIG, PipelineConfig
from tradingagents.alpha.engine.backtester import information_ratio
from tradingagents.alpha.engine.expression import Node

_SHRINKAGE = 0.5
_MIN_WEIGHT = 0.02


def mean_variance_weights(excess: pd.DataFrame) -> pd.Series:
    """
    Trọng số không âm tối đa lợi nhuận/rủi ro trên chuỗi đã chuẩn hoá biến động.
    Ma trận tương quan được co một nửa về đơn vị để không dồn vào vài alpha giống nhau.
    """
    scaled = excess / excess.std()
    covariance = (1 - _SHRINKAGE) * scaled.corr().to_numpy() + _SHRINKAGE * np.eye(scaled.shape[1])
    mean = scaled.mean().to_numpy()
    weights = np.maximum(mean, 0)
    step = 1 / np.linalg.eigvalsh(covariance)[-1]
    for _ in range(500):
        weights = np.maximum(weights + step * (mean - covariance @ weights), 0)
    total = weights.sum()
    return pd.Series(weights / total if total > 0 else weights, excess.columns)


def combine(
    pool: List[Tuple[Node, pd.Series]], config: PipelineConfig = DEFAULT_CONFIG
) -> Optional[Node]:
    """pool: [(công thức, lợi nhuận vượt trội trên train)]. None nếu không đủ hai alpha có ích."""
    scored = [(information_ratio(excess), node, excess) for node, excess in pool]
    useful = sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])[:config.combine_max]
    if len(useful) < 2:
        return None
    frame = pd.concat([excess for _, _, excess in useful], axis=1, keys=range(len(useful)))
    weights = mean_variance_weights(frame)
    weights = weights[weights >= _MIN_WEIGHT]
    if len(weights) < 2:
        return None
    weights = weights / weights.sum()
    terms = [("cwise_mul", round(float(w), 3), ("rank_centered", useful[i][1])) for i, w in weights.items()]
    combined = terms[0]
    for term in terms[1:]:
        combined = ("add", combined, term)
    return combined
