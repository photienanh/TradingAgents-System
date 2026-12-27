"""Bộ tính công thức, danh mục, backtest và GP của Alpha-GPT trên dữ liệu giả, không cần database."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tradingagents.alpha.config import DEFAULT_CONFIG
from tradingagents.alpha.engine import portfolio
from tradingagents.alpha.engine.backtester import Backtester
from tradingagents.alpha.engine.combiner import combine
from tradingagents.alpha.engine.dataset import Panel, build_panel
from tradingagents.alpha.engine.expression import (
    _PARAMETERS, OPERATORS, Evaluator, check, parse, render,
)
from tradingagents.alpha.engine.gp_search import enhance_alpha
from tradingagents.alpha.engine.validators import normalize_formula, validate_formula
from tradingagents.alpha.knowledge.alpha_kb_data import ALPHA_KB

TICKERS = [f"T{i:02d}" for i in range(40)]
INDUSTRY = {t: f"N{i % 4}" for i, t in enumerate(TICKERS)}
CONFIG = replace(DEFAULT_CONFIG, universe_size=30, start_date="2012-01-01")


def make_frames(days=420, drift=None, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2012-01-02", periods=days)
    frames = {}
    for i, ticker in enumerate(TICKERS):
        steps = rng.normal(0 if drift is None else drift[i], 0.015, days).clip(-0.06, 0.06)
        close = 20_000 * np.cumprod(1 + steps)
        frames[ticker] = pd.DataFrame({
            "open": close * (1 + rng.normal(0, 0.004, days)), "high": close * 1.01, "low": close * 0.99,
            "close": close, "volume": rng.integers(200_000, 900_000, days).astype(float),
        }, index=index)
    return frames


@pytest.fixture(scope="module")
def frames():
    return make_frames()


@pytest.fixture(scope="module")
def panel(frames):
    return build_panel(frames, INDUSTRY, CONFIG)


def signal(panel, formula):
    node = parse(formula)
    check(node)
    return Evaluator(panel).signal(node)


def every_operator():
    """Một công thức hợp lệ cho từng toán tử."""
    for name in sorted(OPERATORS):
        arguments = []
        for p in _PARAMETERS[name]:
            if p.name in ("series", "s1", "s2"):
                arguments.append("df['returns']" if p.name != "s2" else "df['res_returns']")
            elif p.name in ("window", "period", "span"):
                arguments.append("12")
            elif p.default is p.empty:
                arguments.append("2")
        yield f"alpha = {name}({', '.join(arguments)})"


# ── Toán tử ───────────────────────────────────────────────────────────

def test_rank_compares_tickers_within_the_liquid_universe(panel):
    ranks = Evaluator(panel)(parse("alpha = rank(df['returns'])"))
    day = panel.dates[300]
    members = panel.universe.columns[panel.universe.loc[day]]
    assert len(members) == CONFIG.universe_size
    expected = panel.returns.loc[day, members].rank(pct=True)
    pd.testing.assert_series_equal(ranks.loc[day, members], expected, check_names=False)
    assert ranks.loc[day].drop(members).isna().all()


def test_grouped_operators_compare_within_industry(panel):
    demeaned = Evaluator(panel)(parse("alpha = indneutralize(df['returns'])"))
    day = panel.dates[300]
    members = panel.universe.columns[panel.universe.loc[day]]
    industry = panel.industry[members]
    returns = panel.returns.loc[day, members]
    expected = returns - returns.groupby(industry).transform("mean")
    np.testing.assert_allclose(demeaned.loc[day, members], expected)
    assert demeaned.loc[day, members].groupby(industry).mean().abs().max() < 1e-12


@pytest.fixture(scope="module")
def past(frames):
    return build_panel({t: f.iloc[:300] for t, f in frames.items()}, INDUSTRY, CONFIG)


@pytest.mark.parametrize("formula", list(every_operator()))
def test_future_data_never_changes_past_values(past, panel, formula):
    node = parse(formula)
    before, after = Evaluator(past)(node), Evaluator(panel)(node).iloc[:300]
    assert before.notna().any().any()
    np.testing.assert_allclose(before, after, rtol=1e-9, atol=1e-12)


@pytest.fixture(scope="module")
def rescaled(frames):
    """Chia tách, cổ tức về sau nhân toàn bộ giá/khối lượng cũ với một hằng số."""
    adjusted = {}
    for i, (ticker, frame) in enumerate(frames.items()):
        frame = frame.assign(value=frame["close"] * frame["volume"])   # giá trị khớp thật không đổi
        frame[["open", "high", "low", "close"]] *= 2.0 ** -(i % 4)
        frame["volume"] *= 2.0 ** (i % 3)
        adjusted[ticker] = frame
    return build_panel(adjusted, INDUSTRY, CONFIG)


def test_later_price_adjustments_do_not_change_the_universe(rescaled, panel):
    pd.testing.assert_frame_equal(rescaled.universe, panel.universe)


@pytest.mark.parametrize("alpha", ALPHA_KB, ids=lambda a: a["id"])
def test_later_price_adjustments_do_not_change_signals(rescaled, panel, alpha):
    np.testing.assert_allclose(
        signal(rescaled, alpha["formula"]), signal(panel, alpha["formula"]), atol=0.02,
    )


# ── Công thức ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("formula, reason", [
    ("", "rỗng"),
    ("alpha = shift(df['returns'], -1)", "tương lai"),
    ("alpha = ts_delta(df['returns'], 0)", "tương lai"),
    ("alpha = df['close'].shift(-1)", "method"),
    ("alpha = __import__('os').system('ls')", "method"),
    ("x = 1\nalpha = rank(df['returns'])", "một phép gán"),
    ("alpha = ts_mean(df['pe'], 20)", "field"),
    ("alpha = magic(df['returns'])", "operator"),
    ("alpha = rank(df['close'])", "giữa các mã"),
    ("alpha = df['close'] - df['sma_20']", "đơn vị"),
    ("alpha = add(df['close'], df['volume'])", "đơn vị"),
    ("alpha = add(df['close'], 5)", "đơn vị"),
])
def test_invalid_formulas_are_rejected_with_a_reason(formula, reason):
    valid, message = validate_formula(formula)
    assert not valid and reason in message


def test_formula_round_trip_and_normalisation():
    formula = "alpha = add(cwise_mul(0.4, rank(ts_ir(df['returns'], 60))), neg(ts_std(df['returns'], 20)))"
    assert render(parse(formula)) == formula
    assert normalize_formula("alpha = add(df['returns'], df['rsi_14'])") == normalize_formula(
        "alpha=add( df['rsi_14'],df['returns'] )")
    assert normalize_formula("alpha = delay(df['returns'], 5)") == normalize_formula("alpha = shift(df['returns'], 5)")


def test_guard_constants_fit_any_unit():
    assert validate_formula("alpha = div(df['volume'], add(ts_mean(df['volume'], 20), 1e-9))") == (True, "")


# ── Danh mục và phí ───────────────────────────────────────────────────

def small_panel(returns, can_buy=None, can_sell=None):
    returns = pd.DataFrame(returns, index=pd.bdate_range("2024-01-01", periods=len(returns)), dtype=float)
    everyone = np.ones(returns.shape, dtype=bool)
    return Panel(
        fields={"returns": returns}, universe=pd.DataFrame(everyone, returns.index, returns.columns),
        industry=pd.Series("N", returns.columns),
        can_buy=everyone if can_buy is None else np.array(can_buy),
        can_sell=everyone if can_sell is None else np.array(can_sell),
    )


def test_returns_and_costs_match_a_hand_computed_example():
    # Muốn giữ mã A từ phiên 0, chuyển sang B từ phiên 2.
    panel = small_panel([[0, 0], [0.05, 0.01], [0.02, 0], [-0.01, 0.03], [0.04, 0.02]])
    targets = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [0, 1]], dtype=float)
    net, turnover = portfolio.simulate(panel, targets)
    expected = [
        0,
        -0.0015,                       # mua A ở giá đóng cửa phiên 1, chưa hưởng +5% của phiên đó
        0.02,                          # hưởng lợi suất từ phiên 2
        -0.01 - 0.0025 - 0.0015,       # còn giữ A trong phiên 3, cuối phiên bán A mua B
        0.02,
    ]
    np.testing.assert_allclose(net, expected, atol=1e-15)
    np.testing.assert_allclose(turnover, [0, 0.5, 0, 1, 0], atol=1e-15)
    double = portfolio.simulate(panel, targets, cost=2.0)[0]
    np.testing.assert_allclose(net - double, [0, 0.0015, 0, 0.004, 0], atol=1e-15)


def test_orders_blocked_by_price_limits_are_not_filled():
    returns = [[0, 0], [0.069, 0], [0.069, 0], [0, 0], [0, 0]]
    can_buy = [[True, True], [False, True], [True, True], [True, True], [True, True]]
    net, _ = portfolio.simulate(small_panel(returns, can_buy=can_buy), np.array([[1.0, 0]] * 5))
    np.testing.assert_allclose(net, [0, 0, -0.0015, 0, 0], atol=1e-15)   # phiên 1 trần, phiên 2 mới mua được


def test_buffer_keeps_holdings_until_they_leave_the_exit_zone():
    panel = small_panel(np.zeros((3, 10)))
    config = replace(DEFAULT_CONFIG, rebalance_days=1)
    order = pd.DataFrame([np.arange(1, 11), np.arange(1, 11), np.arange(1, 11)], panel.dates) / 10
    order.iloc[1, [9, 5]] = [0.6, 1.0]     # mã 9 tụt xuống hạng 60%: vẫn giữ
    order.iloc[2, [9, 4]] = [0.5, 1.0]     # tụt xuống 50%: bán
    held = portfolio.target_weights(panel, order, config) > 0
    assert held[0].nonzero()[0].tolist() == [7, 8, 9]
    assert held[1].nonzero()[0].tolist() == [7, 8, 9]
    assert held[2].nonzero()[0].tolist() == [4, 7, 8]


# ── Backtest, GP, ghép alpha ──────────────────────────────────────────

@pytest.fixture(scope="module")
def trending():
    """Mỗi mã có xu hướng cố định, nên alpha xu hướng phải thắng rõ."""
    drift = np.linspace(-0.003, 0.003, len(TICKERS))
    return Backtester(build_panel(make_frames(1500, drift, seed=1), INDUSTRY, CONFIG), CONFIG)


TREND = "alpha = ts_ir(df['returns'], 120)"


def test_real_edge_passes_and_reversed_edge_fails(trending):
    good = trending.evaluate({"id": "a", "formula": TREND})
    assert (good["status"], good["test_passed"]) == ("OK", True)
    assert good["ir_val"] > 1 and good["ic_oos"] > 0 and good["metric_version"] == 2
    bad = trending.evaluate({"id": "b", "formula": "alpha = neg(ts_ir(df['returns'], 120))"})
    assert bad["status"] == "WEAK" and bad["excess_return"] < 0


def test_test_period_is_only_measured_after_passing_validation(trending):
    from tradingagents.alpha.agents.analyst_agent import _describe

    bad = trending.evaluate({"id": "b", "formula": "alpha = neg(ts_ir(df['returns'], 120))"})
    assert "ir_test" not in bad
    good = trending.evaluate({"id": "a", "formula": TREND, "description": ""})
    hidden = {**good, "ir_test": 77.77, "excess_return_test": 77.77, "max_drawdown_test": 77.77}
    assert _describe(hidden) == _describe(good)        # LLM không thấy kết quả test
    assert trending._train.panel.dates[-1] == trending.train_end
    assert trending._development.panel.dates[-1] == trending.val_end


def test_unusable_signals_report_an_error(trending):
    constant = trending.evaluate({"id": "c", "formula": "alpha = sign(add(abso(df['returns']), 1))"})
    assert constant["status"] == "EVAL_ERROR" and "mức khác nhau" in constant["error"]
    empty = trending.evaluate({"id": "d", "formula": "alpha = log(neg(abso(df['returns'])))"})
    assert empty["status"] == "EVAL_ERROR" and "có tín hiệu" in empty["error"]


def test_gp_flips_sign_tolerates_nan_and_is_reproducible(trending):
    seeds = [
        {"id": "reversed", "formula": "alpha = neg(ts_ir(df['returns'], 60))", "description": "x"},
        {"id": "all_nan", "formula": "alpha = log(neg(abso(df['returns'])))"},
        {"id": "invalid", "formula": "alpha = rank(df['close'])"},
    ]
    config = replace(CONFIG, gp_generations=1, gp_offspring=6)
    results = enhance_alpha(seeds, trending.train_excess, config=config)
    assert [r["id"] for r in results] == ["reversed", "all_nan", "invalid"]
    assert results[0]["ir_train"] > 1
    assert trending.evaluate(results[0])["status"] == "OK"
    assert [r["formula"] for r in results[1:]] == [s["formula"] for s in seeds[1:]]
    assert enhance_alpha(seeds, trending.train_excess, config=config) == results


def test_combined_alpha_is_a_valid_formula_weighted_on_train(trending):
    nodes = [parse(TREND), parse("alpha = ts_mean(df['ind_returns'], 90)"), parse("alpha = ts_skew(df['returns'], 60)")]
    combined = combine([(n, trending.train_excess(n)) for n in nodes], CONFIG)
    formula = render(combined)
    assert validate_formula(formula) == (True, "") and "rank_centered" in formula
    assert trending.evaluate({"id": "mix", "formula": formula})["ir_train"] > 1
    assert combine([(nodes[0], trending.train_excess(nodes[0]))], CONFIG) is None


def test_too_little_history_is_refused(panel):
    with pytest.raises(ValueError, match="Hãy nạp thêm"):
        Backtester(panel, CONFIG)


def test_pipeline_step_keeps_only_alphas_that_add_something_new(trending):
    from tradingagents.alpha.agents.backtest_agent import _run
    from tradingagents.alpha.state import State, Workspace

    workspace = Workspace(trending)
    candidates = [
        {"id": "trend", "formula": TREND},
        {"id": "same", "formula": "alpha = ts_ir(df['returns'], 110)"},
        {"id": "broken", "formula": "alpha = rank(df['volume'])"},
    ]
    first = _run(State(iteration=1, candidate_alphas=candidates), workspace)
    assert [a["status"] for a in first["evaluated_alphas"]] == ["OK", "OK", "EVAL_ERROR", "OK"]
    assert first["evaluated_alphas"][-1]["id"].endswith("combined")
    assert len(first["sota_alphas"]) == 1          # ba alpha gần như giống nhau: chỉ giữ một

    again = _run(State(iteration=2, candidate_alphas=candidates[:1], sota_alphas=first["sota_alphas"]), workspace)
    assert again["sota_alphas"] == first["sota_alphas"]
