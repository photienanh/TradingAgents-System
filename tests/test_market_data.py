from datetime import datetime

import pandas as pd
import pytest

from tradingagents.alpha.signals import compute_ticker_signal
from tradingagents.database.repositories import prices
from tradingagents.datasources import market_data
from tradingagents.datasources.indicators import get_indicators

NOW = datetime(2026, 1, 9, 10)


def frame(days, close, volume=1000):
    df = pd.DataFrame({"time": pd.to_datetime(days), "close": close, "volume": volume})
    for column in ("open", "high", "low"):
        df[column] = df["close"]
    return df.astype({"close": float})


@pytest.fixture
def remote(monkeypatch):
    def use(df):
        monkeypatch.setattr(market_data, "_fetch_remote", lambda *a: df)
    return use


def stored(ticker="FPT"):
    df = prices.load_prices(ticker)
    return dict(zip(df["time"].dt.strftime("%m-%d"), df["close"]))


def test_appends_new_session(db, remote):
    prices.save_prices("FPT", frame(["2026-01-07", "2026-01-08"], [100, 101]))
    remote(frame(["2026-01-07", "2026-01-08", "2026-01-09"], [100, 101, 102]))
    result = market_data.refresh_ticker("FPT", now=NOW)
    assert (result["changed"], result["new_rows"]) == (True, 1)
    assert stored() == {"01-07": 100, "01-08": 101, "01-09": 102}


def test_rescales_old_prices_after_stock_split(db, remote):
    prices.save_prices("FPT", frame(["2026-01-05", "2026-01-07", "2026-01-08"], [90, 100, 100]))
    remote(frame(["2026-01-07", "2026-01-08", "2026-01-09"], [50, 50, 51], volume=2000))
    market_data.refresh_ticker("FPT", now=NOW)
    assert stored() == {"01-05": 45, "01-07": 50, "01-08": 50, "01-09": 51}
    assert prices.load_prices("FPT")["volume"].iloc[0] == 2000


def test_removes_holiday_rows_the_source_no_longer_returns(db, remote):
    history = frame(["2026-01-06", "2026-01-07", "2026-01-08"], [100, 100, 101])
    history["volume"] = [1000, 0, 1000]
    prices.save_prices("FPT", history)
    remote(frame(["2026-01-06", "2026-01-08", "2026-01-09"], [100, 101, 102]))
    market_data.refresh_ticker("FPT", now=NOW)
    assert "01-07" not in stored()


def test_skips_when_up_to_date_or_source_is_empty(db, remote):
    prices.save_prices("FPT", frame(["2026-01-09"], [100]))
    remote(pd.DataFrame())
    assert market_data.refresh_ticker("FPT", now=NOW)["attempted"] is False
    forced = market_data.refresh_ticker("FPT", now=NOW, force_refresh=True)
    assert (forced["attempted"], forced["changed"]) == (True, False)
    assert stored() == {"01-09": 100}


def test_indicators_and_signal_read_from_database(db):
    days = pd.bdate_range("2025-06-02", periods=120)
    prices.save_prices("FPT", frame(days, [100 + (i * 7) % 11 for i in range(120)]))

    text = get_indicators("FPT", "rsi_14", days[-1].strftime("%Y-%m-%d"), 5)
    assert f"{days[-1]:%Y-%m-%d}: " in text and "Không tìm thấy" not in text
    assert "Không tìm thấy" in get_indicators("XXX", "rsi_14", "2025-11-01", 5)

    alpha = {"id": "a", "formula": "alpha = df['close'] - df['sma_20']", "ic_oos": 0.05}
    signal = compute_ticker_signal("FPT", top_alphas=[alpha])
    assert signal["enabled"] and signal["signal_today"] is not None
    assert compute_ticker_signal("XXX", top_alphas=[alpha])["enabled"] is False
