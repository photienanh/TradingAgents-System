"""Bảng dữ liệu ngày × mã cho Alpha-GPT, dùng chung cho backtest và tín hiệu hằng ngày."""

import logging
from dataclasses import dataclass, replace
from typing import Dict, Optional

import numpy as np
import pandas as pd

from tradingagents.alpha.config import DEFAULT_CONFIG, PipelineConfig
from tradingagents.core.indicators import add_technical_indicators
from tradingagents.database.repositories import prices

log = logging.getLogger(__name__)

# Ngày có ít hơn tỷ lệ này số mã giao dịch được coi là ngày nghỉ bị lưu nhầm.
_MIN_TRADING_SHARE = 0.3
# Lợi suất lớn hơn mức này là lỗi điều chỉnh giá, không thể xảy ra trên HOSE.
_MAX_RETURN = 0.16

INDICATOR_FIELDS = (
    "vwap", "sma_5", "sma_20", "ema_10", "momentum_3", "momentum_10", "rsi_14",
    "macd", "macd_signal", "bb_upper", "bb_middle", "bb_lower", "adv20",
)


@dataclass
class Panel:
    fields: Dict[str, pd.DataFrame]   # tên trường -> bảng ngày × mã
    universe: pd.DataFrame            # True nếu mã thuộc nhóm thanh khoản trong ngày
    industry: pd.Series               # mã -> ngành
    can_buy: np.ndarray               # không kẹt trần và có giao dịch
    can_sell: np.ndarray

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.universe.index

    @property
    def returns(self) -> pd.DataFrame:
        return self.fields["returns"]

    def until(self, end) -> "Panel":
        """Phần dữ liệu tới hết ngày `end`."""
        n = int(self.dates.searchsorted(pd.Timestamp(end), side="right"))
        return replace(
            self,
            fields={k: v.iloc[:n] for k, v in self.fields.items()},
            universe=self.universe.iloc[:n],
            can_buy=self.can_buy[:n],
            can_sell=self.can_sell[:n],
        )


def _wide(frames: Dict[str, pd.DataFrame], column: str) -> pd.DataFrame:
    # Không dùng pivot/unstack: pandas 2.3 trên Python 3.14 trả nhãn ngày sai.
    return pd.concat({t: f[column] for t, f in frames.items()}, axis=1).sort_index()


def _residual_returns(
    returns: pd.DataFrame, universe: pd.DataFrame, industry: pd.Series
) -> Dict[str, pd.DataFrame]:
    """Lợi suất sau khi loại thị trường (beta 120 phiên), và loại thêm trung bình ngành."""
    known = universe.shift(1, fill_value=False)     # chỉ dùng nhóm mã đã biết từ hôm trước
    market = returns.where(known).mean(axis=1)
    beta = returns.rolling(120, min_periods=60).cov(market).div(
        market.rolling(120, min_periods=60).var(), axis=0
    )
    residual = returns - beta.shift(1).mul(market, axis=0)
    neutral = residual.copy()
    for _, group in industry.groupby(industry):
        members = residual[group.index].where(known[group.index])
        mean = members.mean(axis=1).where(members.count(axis=1) >= 4, 0)
        neutral[group.index] = residual[group.index].sub(mean, axis=0)
    return {"res_returns": residual, "ind_returns": neutral}


def build_panel(
    frames: Dict[str, pd.DataFrame],
    industry: Dict[str, Optional[str]],
    config: PipelineConfig = DEFAULT_CONFIG,
) -> Panel:
    """frames: {mã: OHLCV theo ngày, kèm `value` là giá trị khớp thật nếu có}."""
    traded = _wide(frames, "volume") > 0
    listed = _wide(frames, "close").notna()
    days = traded.index[traded.sum(axis=1) > _MIN_TRADING_SHARE * listed.sum(axis=1)]
    frames = {t: f.loc[f.index.isin(days)].astype(float) for t, f in frames.items()}
    frames = {t: f for t, f in frames.items() if len(f)}
    frames = {t: add_technical_indicators(f) for t, f in frames.items()}

    fields = {k: _wide(frames, k) for k in ("open", "high", "low", "close", "volume", *INDICATOR_FIELDS)}
    index = fields["close"].index
    if not (index.is_unique and index.is_monotonic_increasing):
        raise RuntimeError("Bảng giá có ngày trùng hoặc sai thứ tự")

    close, volume = fields["close"], fields["volume"]
    returns = close.pct_change(fill_method=None)
    returns = returns.mask(returns.abs() > _MAX_RETURN)
    fields["returns"] = returns
    # Mốc bắt đầu của OBV là tuỳ ý, nên cộng dồn trong cửa sổ cố định để không phụ thuộc độ dài lịch sử.
    fields["obv"] = (np.sign(returns) * volume).rolling(250, min_periods=60).sum()

    value = close * volume
    if all("value" in f for f in frames.values()):
        value = _wide(frames, "value").fillna(value)
    value = value.rolling(20, min_periods=15).mean()
    eligible = (
        (value >= config.min_adv)
        & close.shift(config.min_history_days).notna()
        & (volume > 0)
    )
    universe = eligible & (value.where(eligible).rank(axis=1, ascending=False) <= config.universe_size)

    industries = pd.Series(industry, dtype=object).reindex(close.columns)
    fields.update(_residual_returns(returns, universe, industries))
    has_trade = (volume > 0).to_numpy()
    fields["volume"] = volume.where(volume > 0)

    return Panel(
        fields=fields,
        universe=universe,
        industry=industries,
        can_buy=has_trade & ~(returns >= config.price_limit).to_numpy(),
        can_sell=has_trade & ~(returns <= -config.price_limit).to_numpy(),
    )


def load_panel(end=None, config: PipelineConfig = DEFAULT_CONFIG) -> Panel:
    """Đọc giá mọi mã từ database, bỏ mọi phiên sau ngày `end` để phân tích quá khứ không thấy tương lai."""
    raw = prices.load_prices()
    if end is not None:
        raw = raw[raw["time"] <= pd.Timestamp(end)]

    frames, industry = {}, {}
    for ticker, group in raw.groupby("ticker", sort=True):
        group = group.set_index("time")
        industry[str(ticker)] = group["industry"].iloc[-1]
        frames[str(ticker)] = group[["open", "high", "low", "close", "volume", "value"]]
    if not frames:
        raise RuntimeError(
            "Database chưa có dữ liệu giá. Hãy nạp dữ liệu bằng "
            "`python -m tradingagents.cli.import_data` trước khi chạy Alpha-GPT."
        )
    panel = build_panel(frames, industry, config)
    log.info("[Dataset] Đã nạp %d mã, %d phiên", panel.universe.shape[1], len(panel.dates))
    return panel
