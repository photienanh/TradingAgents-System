"""Dữ liệu nhiều mã cho Alpha-GPT: giá từ database kèm chỉ báo kỹ thuật và lợi suất tương lai."""

import logging
from typing import Dict, Tuple

import pandas as pd

from tradingagents.core.indicators import add_technical_indicators
from tradingagents.database.repositories import prices

log = logging.getLogger(__name__)


def load_multi_stock(
    min_history_days: int = 30, forward_horizon: int = 2
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Trả về:
      - dict {mã: DataFrame theo ngày, gồm OHLCV + industry + chỉ báo}
      - DataFrame lợi suất tương lai: index = ngày, cột = mã
    """
    by_ticker: Dict[str, pd.DataFrame] = {}
    for ticker, group in prices.load_prices().groupby("ticker", sort=True):
        if len(group) >= min_history_days:
            frame = group.drop(columns="ticker").set_index("time")
            by_ticker[str(ticker)] = add_technical_indicators(frame)

    if not by_ticker:
        raise RuntimeError(
            "Database chưa có dữ liệu giá. Hãy nạp dữ liệu bằng "
            "`python -m tradingagents.cli.import_data` trước khi chạy Alpha-GPT."
        )

    forward_return = pd.concat(
        [
            df["close"].pct_change(forward_horizon).shift(-forward_horizon).rename(ticker)
            for ticker, df in by_ticker.items()
        ],
        axis=1,
    )
    forward_return.index.name = "date"
    log.info("[Dataset] Đã nạp %d mã", len(by_ticker))
    return by_ticker, forward_return
