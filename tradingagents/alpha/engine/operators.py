"""
Tất cả operators cho alpha formulas. Mọi toán hạng là bảng ngày × mã (DataFrame).

- ts_*      : theo thời gian, từng mã riêng; chỉ nhìn về quá khứ.
- rank, ... : so sánh giữa các mã trong cùng một ngày.
- grouped_* : so sánh giữa các mã cùng ngành trong cùng một ngày.

Hai nhóm sau cần biết nhóm mã thanh khoản (`universe`) và ngành (`industry`); evaluator tự truyền vào.
Cửa sổ thời gian chấp nhận thiếu tối đa 20% số phiên.
"""
from typing import Callable, Optional

import numpy as np
import pandas as pd

Frame = pd.DataFrame

# Toán tử cần evaluator truyền thêm universe / industry
CROSS_SECTIONAL = {
    "rank", "cs_rank", "normed_rank", "rank_centered", "zscore_scale", "winsorize_scale", "scale",
    "normed_rank_diff",
}
GROUPED = {
    "indneutralize", "grouped_mean", "grouped_std", "grouped_max", "grouped_min", "grouped_sum",
    "grouped_demean", "grouped_zscore_scale", "grouped_winsorize_scale",
}


def _roll(x: Frame, window: int, least: int = 1):
    return x.rolling(window, min_periods=min(window, max(least, int(window * 0.8))))


def _clean(x: Frame) -> Frame:
    return x.replace([np.inf, -np.inf], np.nan)


def _weighted(x: Frame, weights: np.ndarray) -> Frame:
    """Tổng có trọng số trong cửa sổ; weights[-1] ứng với phiên hiện tại."""
    values = x.to_numpy(dtype=float)
    out = np.full_like(values, np.nan)
    n = len(weights)
    if len(values) >= n:
        total = np.zeros((len(values) - n + 1, values.shape[1]))
        for i, w in enumerate(weights):
            total += w * values[i:len(values) - n + 1 + i]
        out[n - 1:] = total
    return pd.DataFrame(out, x.index, x.columns)


def _arg_extreme(x: Frame, window: int, better: Callable) -> Frame:
    """Vị trí của cực trị trong cửa sổ: 0 = cũ nhất, window-1 = phiên hiện tại."""
    values = x.to_numpy(dtype=float)
    out = np.full_like(values, np.nan)
    if len(values) >= window:
        m = len(values) - window + 1
        best, position = values[:m].copy(), np.zeros((m, values.shape[1]))
        for i in range(1, window):
            current = values[i:m + i]
            hit = better(current, best)
            best = np.where(hit, current, best)
            position[hit] = i
        missing = np.isnan(values).astype(int).cumsum(axis=0)
        holes = missing[window - 1:] - np.vstack([np.zeros((1, values.shape[1]), int), missing[:m - 1]])
        position[holes > 0] = np.nan
        out[window - 1:] = position
    return pd.DataFrame(out, x.index, x.columns)


# ── Time-series ───────────────────────────────────────────────────────

def shift(series: Frame, period: int) -> Frame:
    return series.shift(period)

def delay(series: Frame, period: int) -> Frame:
    """Alias của shift — theo notation trong Kakushadze paper."""
    return series.shift(period)

def ts_corr(s1: Frame, s2: Frame, window: int) -> Frame:
    return _clean(_roll(s1, window, 3).corr(s2))

def correlation(s1: Frame, s2: Frame, window: int) -> Frame:
    """Alias ts_corr — theo Kakushadze."""
    return ts_corr(s1, s2, window)

def ts_cov(s1: Frame, s2: Frame, window: int) -> Frame:
    return _roll(s1, window, 3).cov(s2)

def covariance(s1: Frame, s2: Frame, window: int) -> Frame:
    """Alias ts_cov — theo Kakushadze."""
    return ts_cov(s1, s2, window)

def ts_mean(series: Frame, window: int) -> Frame:
    return _roll(series, window).mean()

def ts_std(series: Frame, window: int) -> Frame:
    return _roll(series, window, 2).std()

def stddev(series: Frame, window: int) -> Frame:
    """Alias ts_std — theo Kakushadze."""
    return ts_std(series, window)

def ts_sum(series: Frame, window: int) -> Frame:
    return _roll(series, window).sum()

def sum_op(series: Frame, window: int) -> Frame:
    """Alias ts_sum — theo Kakushadze (tránh xung đột với builtin sum)."""
    return ts_sum(series, window)

def ts_product(series: Frame, window: int) -> Frame:
    values = series.to_numpy(dtype=float)
    out = np.full_like(values, np.nan)
    if len(values) >= window:
        m = len(values) - window + 1
        total = np.ones((m, values.shape[1]))
        for i in range(window):
            total *= values[i:m + i]
        out[window - 1:] = total
    return pd.DataFrame(out, series.index, series.columns)

def product(series: Frame, window: int) -> Frame:
    """Alias ts_product."""
    return ts_product(series, window)

def ts_min(series: Frame, window: int) -> Frame:
    return _roll(series, window).min()

def ts_max(series: Frame, window: int) -> Frame:
    return _roll(series, window).max()

def ts_argmax(series: Frame, window: int) -> Frame:
    return _arg_extreme(series, window, np.greater)

def ts_argmin(series: Frame, window: int) -> Frame:
    return _arg_extreme(series, window, np.less)

def ts_argmaxmin_diff(series: Frame, window: int) -> Frame:
    return ts_argmax(series, window) - ts_argmin(series, window)

def ts_max_diff(series: Frame, window: int) -> Frame:
    return series - ts_max(series, window)

def ts_min_diff(series: Frame, window: int) -> Frame:
    return series - ts_min(series, window)

def ts_median(series: Frame, window: int) -> Frame:
    return _roll(series, window).median()

def ts_rank(series: Frame, window: int) -> Frame:
    """Hạng của giá trị hiện tại trong cửa sổ của chính mã đó, (0, 1]."""
    return _roll(series, window, 2).rank(pct=True)

def rank_ts(series: Frame, window: int = 250) -> Frame:
    """Alias của ts_rank."""
    return ts_rank(series, window)

def ts_zscore_scale(series: Frame, window: int) -> Frame:
    r = _roll(series, window, 2)
    return _clean((series - r.mean()) / r.std())

def ts_maxmin_scale(series: Frame, window: int) -> Frame:
    low, high = ts_min(series, window), ts_max(series, window)
    return _clean((series - low) / (high - low))

def ts_skew(series: Frame, window: int) -> Frame:
    return _roll(series, window, 3).skew()

def ts_kurt(series: Frame, window: int) -> Frame:
    return _roll(series, window, 4).kurt()

def ts_delta(series: Frame, period: int) -> Frame:
    return series.diff(period)

def delta(series: Frame, period: int) -> Frame:
    """Alias ts_delta — theo Kakushadze."""
    return series.diff(period)

def ts_delta_ratio(series: Frame, period: int) -> Frame:
    previous = series.shift(period)
    return _clean((series - previous) / previous.abs())

def ts_ir(series: Frame, window: int) -> Frame:
    """Trung bình / độ lệch chuẩn của chính chuỗi trong cửa sổ."""
    r = _roll(series, window, 2)
    return _clean(r.mean() / r.std())

def ts_decayed_linear(series: Frame, window: int) -> Frame:
    weights = np.arange(1, window + 1, dtype=float)
    return _weighted(series, weights / weights.sum())

def decay_linear(series: Frame, window: int) -> Frame:
    """Alias ts_decayed_linear — theo Kakushadze."""
    return ts_decayed_linear(series, window)

def ts_ema(series: Frame, span: int) -> Frame:
    return series.ewm(span=int(span), min_periods=max(1, int(span * 0.8))).mean()

def ts_percentile(series: Frame, window: int, pct: float = 0.5) -> Frame:
    return _roll(series, window).quantile(pct)

def ts_linear_reg(series: Frame, window: int) -> Frame:
    """Độ dốc hồi quy theo thời gian."""
    t = np.arange(window, dtype=float) - (window - 1) / 2
    return _weighted(series, t / (t ** 2).sum())


# ── Cross-sectional ───────────────────────────────────────────────────

def _in(series: Frame, universe: Optional[Frame]) -> Frame:
    return series if universe is None else series.where(universe)

def rank(series: Frame, *, universe=None) -> Frame:
    """Hạng giữa các mã trong ngày, (0, 1]."""
    return _in(series, universe).rank(axis=1, pct=True)

def cs_rank(series: Frame, *, universe=None) -> Frame:
    """Alias của rank."""
    return rank(series, universe=universe)

def normed_rank(series: Frame, *, universe=None) -> Frame:
    """Alias của rank."""
    return rank(series, universe=universe)

def rank_centered(series: Frame, *, universe=None) -> Frame:
    """Hạng giữa các mã, dời về [-0.5, 0.5]; mã thiếu dữ liệu nhận 0. Dùng khi cộng nhiều alpha."""
    return (rank(series, universe=universe) - 0.5).fillna(0.0)

def zscore_scale(series: Frame, *, universe=None) -> Frame:
    x = _in(series, universe)
    return _clean(x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0))

def winsorize_scale(series: Frame, limits: float = 0.05, *, universe=None) -> Frame:
    """Cắt đuôi ở hai phân vị rồi đưa về [-1, 1]."""
    x = _in(series, universe)
    low, high = x.quantile(limits, axis=1), x.quantile(1 - limits, axis=1)
    return _clean(x.clip(low, high, axis=0).sub(low, axis=0).div(high - low, axis=0) * 2 - 1)

def scale(series: Frame, a: float = 1.0, *, universe=None) -> Frame:
    """Chia cho tổng trị tuyệt đối trong ngày."""
    x = _in(series, universe)
    return _clean(x.div(x.abs().sum(axis=1), axis=0) * a)

def normed_rank_diff(s1: Frame, s2: Frame, *, universe=None) -> Frame:
    return rank(s1, universe=universe) - rank(s2, universe=universe)


# ── Group-wise (theo ngành) ───────────────────────────────────────────

def _by_industry(series: Frame, how: Callable, universe, industry) -> Frame:
    x = _in(series, universe)
    out = pd.DataFrame(np.nan, x.index, x.columns)
    for _, group in industry.groupby(industry):
        out[group.index] = how(x[group.index])
    return _clean(out.where(x.notna()))

def _spread(member: Frame, row: pd.Series) -> Frame:
    return pd.DataFrame({c: row for c in member.columns}, index=member.index)

def grouped_mean(series: Frame, *, universe=None, industry=None) -> Frame:
    return _by_industry(series, lambda x: _spread(x, x.mean(axis=1)), universe, industry)

def grouped_std(series: Frame, *, universe=None, industry=None) -> Frame:
    return _by_industry(series, lambda x: _spread(x, x.std(axis=1)), universe, industry)

def grouped_max(series: Frame, *, universe=None, industry=None) -> Frame:
    return _by_industry(series, lambda x: _spread(x, x.max(axis=1)), universe, industry)

def grouped_min(series: Frame, *, universe=None, industry=None) -> Frame:
    return _by_industry(series, lambda x: _spread(x, x.min(axis=1)), universe, industry)

def grouped_sum(series: Frame, *, universe=None, industry=None) -> Frame:
    return _by_industry(series, lambda x: _spread(x, x.sum(axis=1)), universe, industry)

def grouped_demean(series: Frame, *, universe=None, industry=None) -> Frame:
    return _by_industry(series, lambda x: x.sub(x.mean(axis=1), axis=0), universe, industry)

def indneutralize(series: Frame, *, universe=None, industry=None) -> Frame:
    """Alias grouped_demean — theo Kakushadze."""
    return grouped_demean(series, universe=universe, industry=industry)

def grouped_zscore_scale(series: Frame, *, universe=None, industry=None) -> Frame:
    return _by_industry(
        series, lambda x: x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0), universe, industry
    )

def grouped_winsorize_scale(series: Frame, limits: float = 0.05, *, universe=None, industry=None) -> Frame:
    return _by_industry(series, lambda x: winsorize_scale(x, limits), universe, industry)


# ── Element-wise ──────────────────────────────────────────────────────

def relu(series: Frame) -> Frame:
    return series.clip(lower=0)

def neg(series: Frame) -> Frame:
    return -series

def abso(series: Frame) -> Frame:
    return series.abs()

def abs_op(series: Frame) -> Frame:
    """Alias abso."""
    return series.abs()

def log(series: Frame) -> Frame:
    return np.log(series.where(series > 0))

def log1p(series: Frame) -> Frame:
    return np.log1p(series.where(series > -1))

def sign(series: Frame) -> Frame:
    return np.sign(series)

def pow_op(series: Frame, exp: float) -> Frame:
    return _clean(series.pow(exp))

def signed_power(series: Frame, exp: float) -> Frame:
    """SignedPower: sign(x) * |x|^exp."""
    return _clean(np.sign(series) * series.abs().pow(exp))

def pow_sign(series: Frame, exp: float) -> Frame:
    """Alias signed_power."""
    return signed_power(series, exp)

def round_op(series: Frame, decimals: int = 2) -> Frame:
    return series.round(decimals)

def add(s1, s2):
    return s1 + s2

def minus(s1, s2):
    return s1 - s2

def cwise_mul(s1, s2):
    return s1 * s2

def div(s1, s2):
    return _clean(s1 / s2) if isinstance(s2, pd.DataFrame) else s1 / s2

def _compare(s1, s2, how: Callable) -> Frame:
    hit = how(s1, s2).astype(float)
    for s in (s1, s2):
        if isinstance(s, pd.DataFrame):
            hit = hit.where(s.notna())
    return hit

def greater(s1, s2) -> Frame:
    return _compare(s1, s2, lambda a, b: a > b)

def less(s1, s2) -> Frame:
    return _compare(s1, s2, lambda a, b: a < b)

def cwise_max(s1: Frame, s2) -> Frame:
    return np.maximum(s1, s2)

def cwise_min(s1: Frame, s2) -> Frame:
    return np.minimum(s1, s2)

def tanh(series: Frame) -> Frame:
    return np.tanh(series)

def clip(series: Frame, lower=None, upper=None) -> Frame:
    return series.clip(lower=lower, upper=upper)
