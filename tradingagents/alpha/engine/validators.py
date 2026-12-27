"""Kiểm tra và chuẩn hoá công thức alpha."""

from typing import Tuple

from tradingagents.alpha.engine.expression import FormulaError, canonical, check, parse


def validate_formula(formula: str) -> Tuple[bool, str]:
    """Returns: (is_valid, error_message)"""
    try:
        check(parse(formula))
    except FormulaError as exc:
        return False, str(exc)
    return True, ""


def normalize_formula(formula: str) -> str:
    """Dạng chuẩn để nhận ra hai công thức giống nhau."""
    try:
        return repr(canonical(parse(formula)))
    except FormulaError:
        return " ".join((formula or "").split()).lower()
