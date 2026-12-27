"""
Chấm điểm alpha.

Lịch sử được chia theo thời gian thành ba phần:
  train       GP và trọng số ghép học ở đây
  validation  quyết định alpha có đạt ngưỡng không; LLM được thấy kết quả này
  test        chỉ được tính cho alpha đã qua validation, và không bao giờ đưa lại cho LLM

Mọi chỉ số đều sau phí và so với rổ chia đều nhóm mã thanh khoản:
  IR             lợi nhuận vượt trội / độ dao động của nó, theo năm
  excess_return  lợi nhuận vượt trội mỗi năm
  max_drawdown   sụt giảm sâu nhất so với rổ (số dương)
  positive_years tỷ lệ năm thắng rổ
"""

import logging
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from tradingagents.alpha.config import DEFAULT_CONFIG, METRIC_VERSION, PipelineConfig
from tradingagents.alpha.engine import portfolio
from tradingagents.alpha.engine.dataset import Panel
from tradingagents.alpha.engine.expression import Evaluator, FormulaError, Node, check, parse

log = logging.getLogger(__name__)

TRADING_DAYS = 252
_MIN_SESSIONS = 200          # mỗi phần phải có ít nhất ngần này phiên
_MIN_COVERAGE = 0.5          # tỷ lệ mã trong nhóm phải có tín hiệu
_MIN_DISTINCT = 10           # số mức tín hiệu khác nhau tối thiểu trong một ngày
_MIN_YEAR_SESSIONS = 60      # năm lẻ ngắn hơn không được tính vào tỷ lệ năm thắng


def information_ratio(excess: pd.Series) -> float:
    spread = excess.std()
    if len(excess) < 20 or not spread > 1e-12:
        return float("nan")
    return float(excess.mean() / spread * TRADING_DAYS ** 0.5)


def measure(net: pd.Series, benchmark: pd.Series) -> Dict[str, float]:
    excess = net - benchmark
    relative = ((1 + net) / (1 + benchmark)).cumprod()
    by_year = excess.groupby(excess.index.year)
    years = by_year.mean()[by_year.size() >= _MIN_YEAR_SESSIONS]
    return {
        "ir": information_ratio(excess),
        "excess_return": float(excess.mean() * TRADING_DAYS),
        "max_drawdown": float(1 - (relative / relative.cummax().clip(lower=1)).min()),
        "positive_years": float((years > 0).mean()) if len(years) else float("nan"),
    }


def rank_ic(panel: Panel, ranks: pd.DataFrame, horizon: int) -> pd.Series:
    """Tương quan hạng mỗi ngày giữa tín hiệu và lợi suất từ t+1 tới t+1+horizon."""
    close = panel.fields["close"]
    future = close.shift(-1 - horizon) / close.shift(-1) - 1
    both = ranks.notna() & future.notna()
    a = ranks.where(both).rank(axis=1)
    b = future.where(both).rank(axis=1)
    a, b = a.sub(a.mean(axis=1), axis=0), b.sub(b.mean(axis=1), axis=0)
    ic = (a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return ic.where(both.sum(axis=1) >= 20)


class _Segmented:
    """Dữ liệu tới một mốc thời gian, kèm bộ tính công thức và rổ so sánh."""

    def __init__(self, panel: Panel, config: PipelineConfig):
        self.panel, self.config = panel, config
        self.evaluator = Evaluator(panel)
        self.benchmark = portfolio.benchmark_returns(panel)

    def run(self, node: Node, costs: Tuple[float, ...] = (1.0,)):
        """Trả về (thứ hạng, danh sách lợi suất theo từng mức phí, vòng quay)."""
        ranks = self.evaluator.signal(node)
        targets = portfolio.build_portfolio(self.panel, ranks, self.benchmark, self.config)
        runs = [portfolio.simulate(self.panel, targets, self.config, cost) for cost in costs]
        return ranks, [net for net, _ in runs], runs[0][1]


class Backtester:
    def __init__(self, panel: Panel, config: PipelineConfig = DEFAULT_CONFIG):
        self.panel, self.config = panel, config
        dates = panel.dates[panel.dates >= pd.Timestamp(config.start_date)]
        # Bỏ đoạn đầu khi các cửa sổ dài chưa đủ dữ liệu
        warm = panel.dates[min(len(panel.dates) - 1, 250)]
        dates = dates[dates >= warm]
        n_train = int(len(dates) * config.train_ratio)
        n_val = int(len(dates) * config.val_ratio)
        if min(n_train, n_val, len(dates) - n_train - n_val) < _MIN_SESSIONS:
            raise ValueError(
                f"Chỉ có {len(dates)} phiên để chấm điểm, cần ít nhất"
                f" {int(_MIN_SESSIONS / min(config.val_ratio, 1 - config.train_ratio - config.val_ratio)) + 1}."
                " Hãy nạp thêm lịch sử giá."
            )
        self.start, self.train_end = dates[0], dates[n_train - 1]
        self.val_start, self.val_end = dates[n_train], dates[n_train + n_val - 1]
        self.test_start, self.test_end = dates[n_train + n_val], dates[-1]

    def describe(self) -> str:
        return (
            f"train {self.start:%d/%m/%Y}–{self.train_end:%d/%m/%Y}, "
            f"validation tới {self.val_end:%d/%m/%Y}, test tới {self.test_end:%d/%m/%Y}"
        )

    # Mỗi phần chỉ được dựng từ dữ liệu tới mốc của nó, nên không thể lỡ dùng dữ liệu về sau.
    @cached_property
    def _train(self) -> _Segmented:
        return _Segmented(self.panel.until(self.train_end), self.config)

    @cached_property
    def _development(self) -> _Segmented:
        return _Segmented(self.panel.until(self.val_end), self.config)

    @cached_property
    def _full(self) -> _Segmented:
        return _Segmented(self.panel, self.config)

    def _problem(self, ranks: pd.DataFrame, universe: pd.DataFrame) -> Optional[str]:
        ranks, universe = ranks.loc[self.start:], universe.loc[self.start:]
        coverage = ranks.count(axis=1).sum() / max(1, universe.sum(axis=1).sum())
        if coverage < _MIN_COVERAGE:
            return f"chỉ {coverage:.0%} mã có tín hiệu"
        distinct = ranks.iloc[::20].nunique(axis=1).median()
        if distinct < _MIN_DISTINCT:
            return f"tín hiệu chỉ có {distinct:.0f} mức khác nhau mỗi ngày, không xếp hạng được"
        return None

    def train_excess(self, node: Node) -> Optional[pd.Series]:
        """Lợi nhuận vượt trội sau phí trên train; None nếu tín hiệu không dùng được."""
        train = self._train
        ranks, (net,), _ = train.run(node)
        if self._problem(ranks, train.panel.universe):
            return None
        return (net - train.benchmark).loc[self.start:]

    def development_excess(self, node: Node) -> pd.Series:
        """Lợi nhuận vượt trội trên train + validation, để so tương quan giữa các alpha."""
        dev = self._development
        _, (net,), _ = dev.run(node)
        return (net - dev.benchmark).loc[self.start:]

    def evaluate(self, alpha: Dict[str, Any]) -> Dict[str, Any]:
        """
        Thêm chỉ số vào `alpha`. status:
          OK          đạt mọi ngưỡng trên validation (test_passed cho biết có đạt nốt trên test không)
          WEAK        chưa đạt, lý do ở weak_reason
          EVAL_ERROR  công thức không tính được, lý do ở error
        """
        result = {**alpha, "metric_version": METRIC_VERSION, "status": "EVAL_ERROR", "test_passed": False}
        try:
            node = parse(alpha.get("formula", ""))
            check(node)
        except FormulaError as exc:
            return {**result, "error": f"validation: {exc}"}

        dev = self._development
        try:
            ranks, (net, net_costly), turnover = dev.run(node, costs=(1.0, 2.0))
        except Exception as exc:
            log.debug("Không tính được %s", alpha.get("formula"), exc_info=True)
            return {**result, "error": f"runtime: {exc}"[:200]}
        problem = self._problem(ranks, dev.panel.universe)
        if problem:
            return {**result, "error": problem}

        train = measure(net.loc[self.start:self.train_end], dev.benchmark.loc[self.start:self.train_end])
        val_benchmark = dev.benchmark.loc[self.val_start:]
        val = measure(net.loc[self.val_start:], val_benchmark)
        costly = measure(net_costly.loc[self.val_start:], val_benchmark)
        ic = rank_ic(dev.panel, ranks, self.config.ic_horizon).loc[self.val_start:].mean()

        reasons = self._reasons(train, val, costly)
        result.update(
            status="WEAK" if reasons else "OK",
            ic_oos=_round(ic),
            ir_train=_round(train["ir"], 3),
            excess_return_train=_round(train["excess_return"]),
            ir_val=_round(val["ir"], 3),
            excess_return=_round(val["excess_return"]),
            max_drawdown=_round(val["max_drawdown"]),
            positive_years=_round(val["positive_years"], 2),
            excess_return_double_cost=_round(costly["excess_return"]),
            turnover=_round(turnover.loc[self.val_start:].mean()),
        )
        if reasons:
            result["weak_reason"] = "; ".join(reasons)
            return result
        return {**result, **self._test(node)}

    def _reasons(self, train: dict, val: dict, costly: dict) -> List[str]:
        c = self.config
        checks = [
            (val["ir"] >= c.min_ir, f"IR {val['ir']:+.2f} < {c.min_ir}"),
            (val["excess_return"] >= c.min_excess_return,
             f"vượt rổ {val['excess_return']:+.1%}/năm < {c.min_excess_return:.0%}"),
            (val["positive_years"] >= c.min_positive_years,
             f"chỉ {val['positive_years']:.0%} số năm thắng rổ"),
            (val["max_drawdown"] <= c.max_drawdown,
             f"sụt giảm {val['max_drawdown']:.0%} > {c.max_drawdown:.0%}"),
            (costly["excess_return"] > 0,
             f"phí gấp đôi thì còn {costly['excess_return']:+.1%}/năm"),
            (train["excess_return"] > 0, f"train chỉ {train['excess_return']:+.1%}/năm"),
        ]
        return [text for passed, text in checks if not passed]

    def _test(self, node: Node) -> Dict[str, Any]:
        _, (net,), _ = self._full.run(node)
        test = measure(net.loc[self.test_start:], self._full.benchmark.loc[self.test_start:])
        return {
            "ir_test": _round(test["ir"], 3),
            "excess_return_test": _round(test["excess_return"]),
            "max_drawdown_test": _round(test["max_drawdown"]),
            "test_passed": test["excess_return"] > 0,
        }


def _round(value: float, digits: int = 4) -> Optional[float]:
    return round(float(value), digits) if value is not None and np.isfinite(value) else None
