"""Lưu kết quả mỗi vòng lặp Alpha-GPT vào database."""

import logging
from typing import Any, Dict

from langchain_core.runnables import RunnableConfig

from tradingagents.alpha.state import State
from tradingagents.database.repositories import alphas as alphas_repo

log = logging.getLogger(__name__)


async def persist_agent(state: State, config: RunnableConfig) -> Dict[str, Any]:
    thread_id = config.get("configurable", {}).get("thread_id", "default")
    sota = state.sota_alphas or []

    try:
        hypothesis_id = alphas_repo.save_iteration(
            thread_id=thread_id,
            trading_idea=state.trading_idea,
            hypothesis=state.hypothesis,
            reason=state.reason,
            iteration=state.iteration,
            candidates=state.evaluated_alphas,
            sota_ids=[a.get("id") for a in sota],
        )
        log.info(
            "[Persist] Đã lưu vòng %s (hypothesis_id=%s, %d alpha đạt chuẩn)",
            state.iteration, hypothesis_id, len(sota),
        )
    except Exception as exc:
        log.error("[Persist] Lưu lịch sử thất bại: %s", exc)

    try:
        added = sum(alphas_repo.add_to_library(a, hypothesis=state.hypothesis) for a in sota)
        if sota:
            log.info("[Persist] Thư viện alpha: +%d alpha mới", added)
    except Exception as exc:
        log.error("[Persist] Lưu thư viện alpha thất bại: %s", exc)

    return {}
