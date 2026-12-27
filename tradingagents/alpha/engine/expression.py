"""
Công thức alpha dưới dạng cây biểu thức: đọc, kiểm tra thứ nguyên, viết lại thành chuỗi và tính giá trị.

Nút của cây:
    "close"                      trường dữ liệu
    20, 0.5                      hằng số
    ("ts_mean", "close", 20)     phép toán

Kiểm tra thứ nguyên là bắt buộc. Giá và khối lượng trong database được điều chỉnh lùi theo cổ tức và
chia tách xảy ra VỀ SAU, nên so sánh mức giá giữa các mã là nhìn trước tương lai. Chỉ những đại lượng
không còn đơn vị giá hoặc số cổ phiếu mới được đem so giữa các mã.
"""

import ast
import inspect
from collections import OrderedDict
from typing import Dict, Iterator, List, Tuple, Union

import numpy as np
import pandas as pd

from tradingagents.alpha.engine import operators
from tradingagents.alpha.engine.dataset import Panel

Node = Union[str, int, float, tuple]
Dimension = Tuple[float, float]    # (bậc của giá, bậc của số cổ phiếu)

MAX_WINDOW = 250

_NONE: Dimension = (0, 0)
_PRICE: Dimension = (1, 0)
_SHARES: Dimension = (0, 1)

FIELDS: Dict[str, Dimension] = {
    **{name: _PRICE for name in (
        "open", "high", "low", "close", "vwap", "sma_5", "sma_20", "ema_10",
        "momentum_3", "momentum_10", "macd", "macd_signal", "bb_upper", "bb_middle", "bb_lower",
    )},
    "volume": _SHARES,
    "obv": _SHARES,
    "adv20": (1, 1),
    "returns": _NONE,
    "res_returns": _NONE,
    "ind_returns": _NONE,
    "rsi_14": _NONE,
}

OPERATORS = {
    name: function for name, function in vars(operators).items()
    if inspect.isfunction(function) and not name.startswith("_")
}
_PARAMETERS: Dict[str, List[inspect.Parameter]] = {
    name: [p for p in inspect.signature(f).parameters.values() if p.kind is not p.KEYWORD_ONLY]
    for name, f in OPERATORS.items()
}
_FRAME_PARAMETERS = {"series", "s1", "s2"}
_WINDOW_PARAMETERS = {"window", "period", "span"}

ALIASES = {
    "delay": "shift", "correlation": "ts_corr", "covariance": "ts_cov", "stddev": "ts_std",
    "sum_op": "ts_sum", "product": "ts_product", "rank_ts": "ts_rank", "delta": "ts_delta",
    "decay_linear": "ts_decayed_linear", "cs_rank": "rank", "normed_rank": "rank",
    "indneutralize": "grouped_demean", "abs_op": "abso", "pow_sign": "signed_power",
}

# Cách mỗi toán tử đổi thứ nguyên
_TWO_ARGUMENT = {"add", "minus", "cwise_mul", "div", "greater", "less", "cwise_max", "cwise_min"}
_SAME_UNITS = {"add", "minus", "cwise_max", "cwise_min", "greater", "less"}
_UNITLESS_RESULT = {
    "ts_corr", "ts_argmax", "ts_argmin", "ts_argmaxmin_diff", "ts_rank", "ts_zscore_scale",
    "ts_maxmin_scale", "ts_skew", "ts_kurt", "ts_delta_ratio", "ts_ir", "sign", "greater", "less",
}
_UNITLESS_INPUT = {
    *operators.CROSS_SECTIONAL, *operators.GROUPED,
    "log", "log1p", "tanh", "round_op", "clip", "ts_product",
}
# Hằng số nhỏ hơn mức này (ví dụ 1e-9 để tránh chia cho 0) cộng vào đại lượng nào cũng được.
_EPSILON = 1e-3

_BINARY = {ast.Add: "add", ast.Sub: "minus", ast.Mult: "cwise_mul", ast.Div: "div", ast.Pow: "pow_op"}


class FormulaError(ValueError):
    """Công thức sai cú pháp, dùng thứ không có trong danh sách, hoặc sai thứ nguyên."""


# ── Đọc và viết công thức ─────────────────────────────────────────────

def _number(node: ast.AST):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _number(node.operand)
        return None if value is None else -value
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    return None


def _convert(node: ast.AST) -> Node:
    value = _number(node)
    if value is not None:
        return value
    if isinstance(node, ast.Subscript):
        key = node.slice.value if isinstance(node.slice, ast.Constant) else None
        if not (isinstance(node.value, ast.Name) and node.value.id == "df" and isinstance(key, str)):
            raise FormulaError("chỉ được dùng [] ở dạng df['field']")
        if key.lower() not in FIELDS:
            raise FormulaError(f"field không hợp lệ: df['{key}']")
        return key.lower()
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return ("neg", _convert(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _call(_BINARY[type(node.op)], [node.left, node.right], [])
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return _call(node.func.id, node.args, node.keywords)
    if isinstance(node, (ast.Attribute, ast.Call)):
        raise FormulaError("không được gọi method hay thư viện, chỉ dùng operator trong danh sách")
    raise FormulaError(f"cú pháp không được phép: {type(node).__name__}")


def _call(name: str, args: list, keywords: list) -> Node:
    if name not in OPERATORS:
        raise FormulaError(f"operator không hợp lệ: '{name}'")
    parameters = _PARAMETERS[name]
    given = dict(zip([p.name for p in parameters], args))
    for keyword in keywords:
        if keyword.arg in given or keyword.arg not in {p.name for p in parameters}:
            raise FormulaError(f"tham số không hợp lệ của {name}(): {keyword.arg}")
        given[keyword.arg] = keyword.value
    if len(args) > len(parameters):
        raise FormulaError(f"{name}() nhận tối đa {len(parameters)} tham số, đang có {len(args)}")

    values: List[Node] = []
    for p in parameters:
        if p.name not in given:
            if p.default is p.empty:
                raise FormulaError(f"{name}() thiếu tham số '{p.name}'")
            values.append(p.default)
            continue
        argument = given[p.name]
        if p.name in _FRAME_PARAMETERS:
            value = _convert(argument)
            if isinstance(value, (int, float)) and name not in _TWO_ARGUMENT:
                raise FormulaError(f"tham số '{p.name}' của {name}() phải là dữ liệu, không phải số")
        else:
            value = _number(argument)
            if p.name in _WINDOW_PARAMETERS:
                if type(value) is not int or not 1 <= value <= MAX_WINDOW:
                    raise FormulaError(
                        f"{p.name} của {name}() phải là số nguyên từ 1 đến {MAX_WINDOW}"
                        " (số âm là dữ liệu tương lai)"
                    )
            elif value is None and not (isinstance(argument, ast.Constant) and argument.value is None):
                raise FormulaError(f"tham số '{p.name}' của {name}() phải là số")
        values.append(value)
    if not any(isinstance(v, (str, tuple)) for v in values):
        raise FormulaError(f"{name}() phải có ít nhất một toán hạng là dữ liệu")
    return (name, *values)


def parse(formula: str) -> Node:
    """Đọc chuỗi `alpha = ...`. Ném FormulaError nếu có gì ngoài danh sách cho phép."""
    if not formula or not formula.strip():
        raise FormulaError("formula rỗng")
    try:
        body = ast.parse(formula.strip()).body
    except SyntaxError as exc:
        raise FormulaError(f"sai cú pháp: {exc.msg}") from None
    if not (
        len(body) == 1 and isinstance(body[0], ast.Assign) and len(body[0].targets) == 1
        and isinstance(body[0].targets[0], ast.Name) and body[0].targets[0].id == "alpha"
    ):
        raise FormulaError("formula phải là đúng một phép gán 'alpha = ...'")
    node = _convert(body[0].value)
    if isinstance(node, (int, float)):
        raise FormulaError("formula là hằng số")
    return node


def _text(node: Node) -> str:
    if isinstance(node, str):
        return f"df['{node}']"
    if isinstance(node, tuple):
        arguments = list(node[1:])
        for p in reversed(_PARAMETERS[node[0]]):       # bỏ các tham số đang ở giá trị mặc định
            if p.default is p.empty or arguments[-1] != p.default:
                break
            arguments.pop()
        return f"{node[0]}({', '.join(_text(a) for a in arguments)})"
    return repr(node)


def render(node: Node) -> str:
    return f"alpha = {_text(node)}"


def canonical(node: Node) -> Node:
    """Đưa tên gọi khác và thứ tự toán hạng về một dạng để nhận ra công thức trùng."""
    if not isinstance(node, tuple):
        return float(node) if isinstance(node, (int, float)) else node
    name = ALIASES.get(node[0], node[0])
    arguments = [canonical(a) for a in node[1:]]
    if name in ("add", "cwise_mul"):
        arguments.sort(key=repr)
    return (name, *arguments)


def walk(node: Node, path: tuple = ()) -> Iterator[Tuple[tuple, Node]]:
    """Mọi nút kèm đường đi từ gốc."""
    yield path, node
    if isinstance(node, tuple):
        for i, child in enumerate(node[1:], 1):
            yield from walk(child, (*path, i))


def replace_at(node: Node, path: tuple, new: Node) -> Node:
    if not path:
        return new
    i = path[0]
    return (*node[:i], replace_at(node[i], path[1:], new), *node[i + 1:])


def size(node: Node) -> int:
    """Số phép toán."""
    return sum(isinstance(n, tuple) for _, n in walk(node))


# ── Thứ nguyên ────────────────────────────────────────────────────────

def _describe(d: Dimension) -> str:
    parts = [f"{unit}^{degree:g}" for unit, degree in zip(("giá", "khối lượng"), d) if degree]
    return " × ".join(parts) or "không đơn vị"


def dimension(node: Node) -> Dimension:
    """Thứ nguyên của biểu thức; ném FormulaError nếu cộng, so sánh khác đơn vị."""
    if isinstance(node, str):
        return FIELDS[node]
    if not isinstance(node, tuple):
        return _NONE
    name, arguments = node[0], node[1:]
    operands = [a for p, a in zip(_PARAMETERS[name], arguments) if p.name in _FRAME_PARAMETERS]
    # None: hằng số gần 0, hợp với mọi đơn vị
    units = [
        None if isinstance(a, (int, float)) and abs(a) <= _EPSILON else dimension(a) for a in operands
    ]

    if name in _SAME_UNITS:
        known = {u for u in units if u is not None}
        if len(known) > 1:
            raise FormulaError(
                f"{name}() trộn hai đơn vị khác nhau ({' và '.join(sorted(map(_describe, known)))})"
            )
        return _NONE if name in _UNITLESS_RESULT or not known else known.pop()

    units = [u or _NONE for u in units]
    if name in _UNITLESS_INPUT:
        for u in units:
            if u != _NONE:
                raise FormulaError(
                    f"{name}() nhận {_describe(u)}: giá/khối lượng đã điều chỉnh không so sánh được"
                    " giữa các mã. Hãy chia cho chính nó trong quá khứ, ví dụ"
                    " div(df['close'], ts_mean(df['close'], 60)) hoặc ts_delta_ratio(df['volume'], 20)"
                )
        return _NONE
    if name in _UNITLESS_RESULT:
        return _NONE
    if name in ("cwise_mul", "ts_cov", "covariance"):
        return (units[0][0] + units[1][0], units[0][1] + units[1][1])
    if name == "div":
        return (units[0][0] - units[1][0], units[0][1] - units[1][1])
    if name in ("pow_op", "signed_power", "pow_sign"):
        return (units[0][0] * arguments[1], units[0][1] * arguments[1])
    if ALIASES.get(name) in _UNITLESS_RESULT:
        return _NONE
    if name == "product" and units[0] != _NONE:
        raise FormulaError("product() chỉ nhận đại lượng không đơn vị")
    return units[0]


def check(node: Node) -> None:
    """Ném FormulaError nếu công thức không so sánh được giữa các mã."""
    if not any(isinstance(n, str) for _, n in walk(node)):
        raise FormulaError("formula không dùng dữ liệu nào")
    unit = dimension(node)
    if unit != _NONE:
        raise FormulaError(
            f"kết quả còn đơn vị {_describe(unit)} nên không so sánh được giữa các mã."
            " Hãy chuẩn hoá theo thời gian, ví dụ div(x, df['close']) hoặc ts_zscore_scale(x, 60)"
        )


# ── Tính giá trị ──────────────────────────────────────────────────────

class Evaluator:
    """Tính công thức trên một Panel, nhớ lại các biểu thức con dùng gần đây."""

    def __init__(self, panel: Panel, cache_size: int = 24):
        self.panel = panel
        self._cache: "OrderedDict[Node, pd.DataFrame]" = OrderedDict()
        self._cache_size = cache_size

    def __call__(self, node: Node) -> pd.DataFrame:
        if isinstance(node, str):
            return self.panel.fields[node]
        if not isinstance(node, tuple):
            return node
        if node in self._cache:
            self._cache.move_to_end(node)
            return self._cache[node]
        name = node[0]
        context = {}
        if name in operators.CROSS_SECTIONAL:
            context = {"universe": self.panel.universe}
        elif name in operators.GROUPED:
            context = {"universe": self.panel.universe, "industry": self.panel.industry}
        value = OPERATORS[name](*(self(a) for a in node[1:]), **context)
        self._cache[node] = value
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return value

    def signal(self, node: Node) -> pd.DataFrame:
        """Thứ hạng giữa các mã thanh khoản mỗi ngày, (0, 1]; NaN nếu ngoài nhóm hoặc thiếu dữ liệu."""
        return operators.rank(
            self(node).replace([np.inf, -np.inf], np.nan), universe=self.panel.universe
        )
