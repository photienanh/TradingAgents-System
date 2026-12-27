"""
Danh mục chỉ mua mà một alpha tạo ra, và lợi nhuận của nó so với rổ chia đều.

Trình tự thời gian: tín hiệu tính bằng giá đóng cửa ngày t, khớp lệnh ở giá đóng cửa t+1, hưởng lợi
suất từ t+2. Lệnh không khớp khi mã trần, sàn hoặc không có giao dịch.
"""

from typing import Tuple

import numpy as np
import pandas as pd

from tradingagents.alpha.config import DEFAULT_CONFIG, PipelineConfig
from tradingagents.alpha.engine.dataset import Panel


def benchmark_weights(panel: Panel) -> np.ndarray:
    """Rổ chia đều các mã trong nhóm thanh khoản."""
    members = panel.universe.to_numpy(dtype=float)
    return members / np.maximum(members.sum(axis=1, keepdims=True), 1)


def benchmark_returns(panel: Panel) -> pd.Series:
    """Lợi suất của rổ, trễ như danh mục nhưng không trừ phí."""
    weights = np.zeros_like(benchmark_weights(panel))
    weights[2:] = benchmark_weights(panel)[:-2]
    return pd.Series((weights * panel.returns.fillna(0).to_numpy()).sum(axis=1), panel.dates)


def target_weights(panel: Panel, ranks: pd.DataFrame, config: PipelineConfig = DEFAULT_CONFIG) -> np.ndarray:
    """
    Vùng đệm: mua khi vào nhóm đầu, chỉ bán khi rớt khỏi vùng giữ hoặc rời nhóm thanh khoản.
    ranks: thứ hạng (0, 1] từ Evaluator.signal.
    """
    values = np.nan_to_num(ranks.to_numpy(), nan=-1.0)
    members = panel.universe.sum(axis=1).to_numpy()
    weights = np.zeros_like(values)
    held = np.zeros(values.shape[1], dtype=bool)
    floor = 1 - config.exit_quantile
    for t in range(len(values)):
        if t % config.rebalance_days == 0 and values[t].max() > 0:
            keep = held & (values[t] > floor)
            free = max(0, int(round(config.entry_quantile * members[t])) - keep.sum())
            candidates = np.argsort(-np.where(keep, -1.0, values[t]), kind="stable")[:free]
            held = keep.copy()
            held[candidates[values[t, candidates] > floor]] = True
        weights[t] = held / max(1, held.sum())
    return weights


def simulate(
    panel: Panel, targets: np.ndarray, config: PipelineConfig = DEFAULT_CONFIG, cost: float = 1.0
) -> Tuple[pd.Series, pd.Series]:
    """
    Khớp dần về `targets` của phiên trước; tỷ trọng trôi theo giá giữa các lần khớp.
    Trả về (lợi suất sau phí, vòng quay một chiều). cost: hệ số nhân phí.
    """
    returns = panel.returns.fillna(0).to_numpy()
    weights = np.zeros(targets.shape[1])
    net, turnover = np.zeros(len(targets)), np.zeros(len(targets))
    for t in range(1, len(targets)):
        gross = weights @ returns[t]
        weights = weights * (1 + returns[t]) / (1 + gross)

        trade = targets[t - 1] - weights
        trade[(trade > 0) & ~panel.can_buy[t]] = 0
        trade[(trade < 0) & ~panel.can_sell[t]] = 0
        bought, sold = trade.clip(min=0).sum(), -trade.clip(max=0).sum()
        # Tiền mua chỉ có từ phần chưa đầu tư và phần vừa bán được.
        cash = max(0.0, 1 - weights.sum() + sold)
        if bought > cash:
            trade[trade > 0] *= cash / bought
            bought = cash
        weights = weights + trade
        net[t] = gross - cost * (config.buy_cost * bought + config.sell_cost * sold)
        turnover[t] = (bought + sold) / 2
    return pd.Series(net, panel.dates), pd.Series(turnover, panel.dates)


def tame_volatility(
    panel: Panel, targets: np.ndarray, benchmark: pd.Series, config: PipelineConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """
    Kéo danh mục về gần rổ khi biến động vượt trội cao hơn trung vị quá khứ của chính nó.
    Tỷ lệ được làm tròn 20% và chỉ đổi mỗi kỳ cơ cấu để không giao dịch lặt vặt.
    """
    window = config.excess_vol_window
    excess = simulate(panel, targets, config)[0] - benchmark
    volatility = excess.rolling(window, min_periods=window // 2).std()
    share = (volatility.expanding(250).median() / volatility).clip(upper=1).fillna(1)
    share = (share * 5).round() / 5
    share = share.where(np.arange(len(share)) % config.rebalance_days == 0).ffill().fillna(1)
    share = share.to_numpy()[:, None]
    return share * targets + (1 - share) * benchmark_weights(panel)


def build_portfolio(
    panel: Panel, ranks: pd.DataFrame, benchmark: pd.Series, config: PipelineConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """Tỷ trọng mục tiêu cuối cùng của mỗi phiên."""
    return tame_volatility(panel, target_weights(panel, ranks, config), benchmark, config)
