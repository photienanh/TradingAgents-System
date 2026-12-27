import asyncio
import logging
from typing import Any, Dict

from langchain_core.runnables import RunnableConfig

from tradingagents.alpha.engine.gp_search import enhance_alpha
from tradingagents.alpha.state import DATA_STORE, State

log = logging.getLogger(__name__)


async def gp_agent(state: State, config: RunnableConfig) -> Dict[str, Any]:
    """Tinh chỉnh alpha seed trên train; alpha giống những gì đã có bị trừ điểm."""
    workspace = DATA_STORE[config["configurable"]["thread_id"]]
    backtester = workspace.backtester
    log.info("[GP] Tinh chỉnh %d seed trên train (tới %s)",
             len(state.seed_alphas), f"{backtester.train_end:%d/%m/%Y}")

    candidates = await asyncio.to_thread(
        enhance_alpha, state.seed_alphas, backtester.train_excess, workspace.accepted, backtester.config,
    )
    changed = sum(c.get("formula") != s.get("formula") for c, s in zip(candidates, state.seed_alphas))
    log.info("[GP] Xong: đổi %d/%d công thức", changed, len(candidates))
    return {"candidate_alphas": candidates}
