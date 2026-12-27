"""Lịch sử nghiên cứu, thư viện alpha, tín hiệu hằng ngày và kho tri thức RAG."""

from datetime import date
from typing import Any, Dict, Iterable, List, Optional, Sequence

from tradingagents.database.connection import connection, to_jsonb

# Thước đo phiên bản 2; ic_is, sharpe_oos, return_oos chỉ có ở alpha chấm bằng phiên bản 1
_SCORES = ("ir_train", "ir_val", "ir_test", "excess_return", "max_drawdown", "positive_years")
_METRICS = ("ic_is", "ic_oos", "sharpe_oos", "return_oos", "turnover", *_SCORES)
_LIBRARY_METRICS = ("ic_oos", "sharpe_oos", "return_oos", *_SCORES)
_CANDIDATE_FIELDS = {"id", "formula", "description", "status", "score", "metric_version", *_METRICS}


# ── Lịch sử nghiên cứu ────────────────────────────────────────────────

def save_iteration(
    thread_id: str,
    trading_idea: str,
    hypothesis: str,
    reason: str,
    iteration: int,
    candidates: Iterable[Dict[str, Any]],
    sota_ids: Iterable[str] = (),
    created_at: Any = None,
) -> int:
    """Lưu một vòng lặp gồm giả thuyết và mọi alpha đã backtest trong cùng transaction."""
    sota = set(sota_ids)
    with connection() as conn:
        hypothesis_id = conn.execute(
            "INSERT INTO alpha_hypotheses"
            " (thread_id, trading_idea, hypothesis, reason, iteration, created_at)"
            " VALUES (%s, %s, %s, %s, %s, COALESCE(%s, now())) RETURNING id",
            (thread_id, trading_idea, hypothesis, reason, iteration, created_at),
        ).fetchone()["id"]
        for alpha in candidates:
            details = {k: v for k, v in alpha.items() if k not in _CANDIDATE_FIELDS}
            conn.execute(
                "INSERT INTO alpha_candidates (hypothesis_id, alpha_id, formula, description,"
                f" status, metric_version, {', '.join(_METRICS)}, is_sota, details)"
                f" VALUES (%s, %s, %s, %s, %s, %s{', %s' * len(_METRICS)}, %s, %s)",
                (
                    hypothesis_id, alpha.get("id", ""), alpha.get("formula", ""),
                    alpha.get("description", ""), alpha.get("status"),
                    alpha.get("metric_version", 1), *(alpha.get(m) for m in _METRICS),
                    alpha.get("id") in sota, to_jsonb(details),
                ),
            )
    return hypothesis_id


# ── Thư viện alpha ────────────────────────────────────────────────────

def formula_key(formula: str) -> str:
    return " ".join(formula.split()).lower()


def list_library() -> List[Dict[str, Any]]:
    with connection() as conn:
        return conn.execute(
            "SELECT alpha_id AS id, formula, description, hypothesis, metric_version,"
            f" {', '.join(_LIBRARY_METRICS)}, saved_at FROM alpha_library ORDER BY id"
        ).fetchall()


def add_to_library(
    alpha: Dict[str, Any], hypothesis: str = "", saved_at: Any = None
) -> bool:
    """Trả về False nếu thiếu công thức hoặc công thức đã có trong thư viện."""
    formula = alpha.get("formula") or ""
    if not formula:
        return False
    with connection() as conn:
        cur = conn.execute(
            "INSERT INTO alpha_library (alpha_id, formula, formula_key, description,"
            f" hypothesis, metric_version, {', '.join(_LIBRARY_METRICS)}, saved_at)"
            f" VALUES (%s, %s, %s, %s, %s, %s{', %s' * len(_LIBRARY_METRICS)}, COALESCE(%s, now()))"
            " ON CONFLICT (formula_key) DO NOTHING",
            (
                alpha.get("id", ""), formula, formula_key(formula),
                alpha.get("description") or "", hypothesis,
                alpha.get("metric_version", 1), *(alpha.get(m) for m in _LIBRARY_METRICS), saved_at,
            ),
        )
        return cur.rowcount == 1


def delete_from_library(alpha_id: str) -> int:
    with connection() as conn:
        return conn.execute(
            "DELETE FROM alpha_library WHERE alpha_id = %s", (alpha_id,)
        ).rowcount


# ── Tín hiệu hằng ngày ────────────────────────────────────────────────

_SIGNAL_FIELDS = (
    "ticker", "enabled", "side", "signal_today", "percentile", "ir_val", "excess_return",
    "reason", "as_of",
)


def save_signals(signal_date: date, signals: Iterable[Dict[str, Any]]) -> None:
    """Thay toàn bộ tín hiệu của ngày `signal_date`."""
    with connection() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM alpha_signals WHERE signal_date = %s", (signal_date,))
        cur.executemany(
            f"INSERT INTO alpha_signals (signal_date, {', '.join(_SIGNAL_FIELDS)})"
            f" VALUES (%s{', %s' * len(_SIGNAL_FIELDS)})",
            [(signal_date, *(s.get(f) for f in _SIGNAL_FIELDS)) for s in signals],
        )


def latest_signals() -> List[Dict[str, Any]]:
    with connection() as conn:
        return conn.execute(
            f"SELECT {', '.join(_SIGNAL_FIELDS)} FROM alpha_signals"
            " WHERE signal_date = (SELECT max(signal_date) FROM alpha_signals) ORDER BY ticker"
        ).fetchall()


# ── Kho tri thức RAG ──────────────────────────────────────────────────

def knowledge_contents() -> List[str]:
    with connection() as conn:
        return [r["content"] for r in conn.execute("SELECT content FROM alpha_knowledge")]


def _vector(embedding: Sequence[float]) -> str:
    return "[" + ",".join(str(float(x)) for x in embedding) + "]"


def add_knowledge(content: str, alpha: Dict[str, Any], embedding: Sequence[float]) -> None:
    with connection() as conn:
        conn.execute(
            "INSERT INTO alpha_knowledge"
            " (content, alpha_id, formula, description, source, ic_oos, embedding)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s::vector) ON CONFLICT (content) DO NOTHING",
            (
                content, alpha.get("id", ""), alpha.get("formula", ""),
                alpha.get("description", ""), alpha.get("source", "kakushadze"),
                alpha.get("ic_oos"), _vector(embedding),
            ),
        )


def delete_knowledge(contents: List[str]) -> None:
    with connection() as conn:
        conn.execute("DELETE FROM alpha_knowledge WHERE content = ANY(%s)", (contents,))


def search_knowledge(embedding: Sequence[float], limit: Optional[int] = 5) -> List[Dict[str, Any]]:
    """Các alpha gần nhất theo khoảng cách cosine."""
    with connection() as conn:
        return conn.execute(
            "SELECT alpha_id AS id, formula, description, source, ic_oos"
            " FROM alpha_knowledge ORDER BY embedding <=> %s::vector LIMIT %s",
            (_vector(embedding), limit),
        ).fetchall()
