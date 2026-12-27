from datetime import datetime

import pandas as pd
import pytest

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


def test_extend_history_adds_older_days_on_the_same_scale(db):
    days = pd.bdate_range("2025-01-01", periods=40)
    close = pd.Series([100 + (i * 7) % 11 for i in range(40)], dtype=float)
    prices.save_prices("FPT", frame(days[20:], (close[20:] / 2).to_numpy(), volume=2000))
    older = frame(days, close.to_numpy()).assign(value=7e9)

    assert market_data.extend_history("FPT", older) == 20
    merged = prices.load_prices("FPT")
    assert merged["close"].tolist() == (close / 2).tolist()
    assert set(merged["volume"]) == {2000}
    assert merged["value"].notna().tolist() == [True] * 20 + [False] * 20
    assert market_data.extend_history("FPT", older) == 0          # chạy lại không thêm gì


def test_extend_history_refuses_a_source_that_disagrees(db):
    days = pd.bdate_range("2025-01-01", periods=40)
    prices.save_prices("FPT", frame(days[20:], [100 + (i * 7) % 11 for i in range(20)]))
    other = frame(days, [100 + (i * 3) % 13 for i in range(40)]).assign(value=1e9)
    assert market_data.extend_history("FPT", other) == 0
    assert len(prices.load_prices("FPT")) == 20


def test_indicators_read_from_database(db):
    days = pd.bdate_range("2025-06-02", periods=120)
    prices.save_prices("FPT", frame(days, [100 + (i * 7) % 11 for i in range(120)]))

    text = get_indicators("FPT", "rsi_14", days[-1].strftime("%Y-%m-%d"), 5)
    assert f"{days[-1]:%Y-%m-%d}: " in text and "Không tìm thấy" not in text
    assert "Không tìm thấy" in get_indicators("XXX", "rsi_14", "2025-11-01", 5)


def test_backfill_retries_tickers_missing_from_a_batch(db, monkeypatch):
    from tradingagents.cli import backfill_prices

    days = pd.bdate_range("2025-01-01", periods=40)
    close = [100 + (i * 7) % 11 for i in range(40)]
    for ticker in ("FPT", "HPG"):
        prices.save_prices(ticker, frame(days[20:], close[20:]))
    asked = []

    def flaky(symbols, start, end):
        asked.append(sorted(symbols))
        older = frame(days, close).assign(value=1e9)
        return {s: older.iloc[:0] if s == "HPG" and len(asked) == 1 else older for s in symbols}

    monkeypatch.setattr(backfill_prices, "fetch_history_with_value", flaky)
    assert backfill_prices.backfill("2024-12-01") == 40
    assert asked == [["FPT", "HPG"], ["HPG"]]
