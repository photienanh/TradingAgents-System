"""Tín hiệu hằng ngày và báo cáo alpha đọc từ database."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tradingagents.agents.analysts import alpha_analyst
from tradingagents.alpha import signals
from tradingagents.alpha.config import DEFAULT_CONFIG
from tradingagents.alpha.engine.dataset import load_panel
from tradingagents.alpha.engine.expression import Evaluator, parse
from tradingagents.database.repositories import alphas, prices

ALPHA = {"id": "a", "formula": "alpha = ts_ir(df['returns'], 40)", "ir_val": 1.1, "excess_return": 0.08,
         "metric_version": 2, "description": "GP from s1: Xu hướng"}
CONFIG = replace(DEFAULT_CONFIG, universe_size=20)
DAYS = pd.bdate_range("2025-01-01", periods=150)


@pytest.fixture
def market(db):
    rng = np.random.default_rng(3)
    for i in range(25):
        close = 20_000 * np.cumprod(1 + rng.normal(0, 0.01, len(DAYS)))
        prices.save_prices(f"M{i:02d}", pd.DataFrame({
            "time": DAYS, "open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
            "volume": 1_000_000 - i * 10_000,
        }), industry=f"N{i % 3}")


def test_signal_equals_the_backtest_ranking_of_the_same_day(market):
    computed = signals.compute_market_signals(alphas=[ALPHA], config=CONFIG)
    ranks = Evaluator(load_panel(config=CONFIG)).signal(parse(ALPHA["formula"])).iloc[-1]
    enabled = {t: s for t, s in computed.items() if s["enabled"]}
    assert set(enabled) == set(ranks.dropna().index) and len(enabled) == 20
    for ticker, signal in enabled.items():
        assert signal["percentile"] == pytest.approx(ranks[ticker], abs=1e-4)
        assert signal["side"] == ("buy" if ranks[ticker] > 0.7 else "hold" if ranks[ticker] > 0.5 else "avoid")
        assert signal["as_of"][:10] == f"{DAYS[-1]:%Y-%m-%d}"
    outside = [s for s in computed.values() if not s["enabled"]]
    assert len(outside) == 5 and all(s["side"] == "neutral" and "thanh khoản" in s["reason"] for s in outside)


def test_past_trade_date_never_reads_later_prices(market):
    day = DAYS[100]
    before = signals.compute_market_signals(day.strftime("%Y-%m-%d"), [ALPHA], CONFIG)
    assert before["M01"]["as_of"][:10] == f"{day:%Y-%m-%d}"
    for ticker in prices.list_tickers():                      # làm hỏng mọi giá sau ngày đó
        frame = prices.load_prices(ticker)
        frame.loc[frame["time"] > day, ["open", "high", "low", "close"]] *= 3
        prices.save_prices(ticker, frame)
    assert signals.compute_market_signals(day.strftime("%Y-%m-%d"), [ALPHA], CONFIG) == before


def test_only_alphas_scored_with_the_current_metric_are_used(db):
    alphas.add_to_library(ALPHA)
    alphas.add_to_library({"id": "old", "formula": "alpha = ts_mean(df['returns'], 20)", "ic_oos": 0.05})
    alphas.add_to_library({**ALPHA, "id": "units", "formula": "alpha = rank(df['close'])"})
    loaded = signals.load_alpha_definitions()
    assert [(a["id"], a["description"]) for a in loaded] == [("a", "Xu hướng")]


def test_empty_library_and_unknown_ticker_give_a_reason(market):
    assert signals.compute_ticker_signal("m01", alphas=[])["reason"] == signals.EMPTY_LIBRARY
    unknown = signals.compute_ticker_signal("XXX", alphas=[ALPHA])
    assert not unknown["enabled"] and "XXX" in unknown["reason"]


def test_daily_update_saves_one_signal_per_ticker(market, monkeypatch):
    from tradingagents.services import daily_update

    alphas.add_to_library(ALPHA)
    monkeypatch.setattr(daily_update, "refresh_market_data_daily", lambda **_: {"completed": 25, "total": 25})
    assert daily_update.run_daily_update()["n_signals"] == 25
    stored = {s["ticker"]: s for s in alphas.latest_signals()}
    assert len(stored) == 25 and {s["side"] for s in stored.values()} == {"buy", "hold", "avoid"}
    assert stored["M00"]["ir_val"] == 1.1


def test_analyst_report_uses_the_trade_date_and_never_suggests_shorting(market):
    class BrokenLLM:
        def invoke(self, messages):
            self.messages = messages
            raise RuntimeError("hết hạn mức")

    alphas.add_to_library(ALPHA)
    llm = BrokenLLM()
    state = {"company_of_interest": "m03", "trade_date": f"{DAYS[100]:%Y-%m-%d}"}
    report = alpha_analyst.create_alpha_analyst(llm)(state)["quant_report"]
    assert f"phiên {DAYS[100]:%Y-%m-%d}" in report and "IR=+1.10" in report
    assert "bán khống" in llm.messages[0][1] and "alpha = ts_ir" in llm.messages[1][1]

    state["company_of_interest"] = "XXX"
    assert "Không có tín hiệu định lượng" in alpha_analyst.create_alpha_analyst(llm)(state)["quant_report"]
