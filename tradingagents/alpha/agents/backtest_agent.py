import asyncio
import logging
from typing import Any, Dict, List

from langchain_core.runnables import RunnableConfig

from tradingagents.alpha.engine.combiner import combine
from tradingagents.alpha.engine.expression import canonical, parse, render
from tradingagents.alpha.state import DATA_STORE, State, Workspace

log = logging.getLogger(__name__)


def _percent(value, spec: str = "+.1%") -> str:
    return "N/A" if value is None else f"{value:{spec}}"


def _log_result(alpha: Dict[str, Any]) -> None:
    status = {"EVAL_ERROR": "ERR"}.get(alpha["status"], alpha["status"])
    if status == "ERR":
        log.info("  [ERR] %s — %s", alpha["id"], alpha.get("error", ""))
        return
    log.info("  [%s] %s: %s", status, alpha["id"], alpha["formula"])
    log.info(
        "      Validation: IR=%s - vượt rổ=%s/năm - sụt giảm=%s | train IR=%s",
        alpha["ir_val"], _percent(alpha["excess_return"]), _percent(alpha["max_drawdown"], ".1%"),
        alpha["ir_train"],
    )
    if status == "WEAK":
        log.info("      Weak reason: %s", alpha["weak_reason"])
    else:
        log.info(
            "      Test: IR=%s - vượt rổ=%s/năm → %s", alpha["ir_test"], _percent(alpha["excess_return_test"]),
            "đạt" if alpha["test_passed"] else "trượt, không lưu vào thư viện",
        )


def select_sota(evaluated: List[Dict[str, Any]], workspace: Workspace, limit: int) -> List[Dict[str, Any]]:
    """
    Alpha đạt ngưỡng trên validation, còn thắng rổ trên test, và không trùng với alpha đã có
    trong thư viện hoặc đã chọn ở vòng trước.
    """
    passed = [a for a in evaluated if a["status"] == "OK" and a["test_passed"]]
    passed.sort(key=lambda a: a["ir_val"], reverse=True)
    selected = []
    for alpha in passed:
        if len(selected) >= limit:
            break
        excess = workspace.backtester.development_excess(parse(alpha["formula"]))
        overlap = max((excess.corr(other) for other in workspace.accepted), default=0.0)
        if overlap >= workspace.backtester.config.corr_threshold:
            log.info("  Bỏ %s: tương quan %.2f với alpha đã có", alpha["id"], overlap)
            continue
        workspace.accepted.append(excess)
        selected.append(alpha)
    return selected


def _run(state: State, workspace: Workspace) -> Dict[str, Any]:
    backtester = workspace.backtester
    evaluated = []
    for alpha in state.candidate_alphas:
        result = backtester.evaluate(alpha)
        evaluated.append(result)
        _log_result(result)
        if result["status"] != "EVAL_ERROR":
            node = parse(result["formula"])
            excess = backtester.train_excess(node)
            if excess is not None:
                workspace.pool.setdefault(canonical(node), (node, excess))

    combined = combine(list(workspace.pool.values()), backtester.config)
    if combined is not None:
        result = backtester.evaluate({
            "id": f"thr:{state.thread_id} r{state.iteration}_combined",
            "description": f"Ghép các alpha tốt nhất trên train, tính tới vòng {state.iteration}",
            "formula": render(combined),
        })
        evaluated.append(result)
        _log_result(result)

    previous = state.sota_alphas or []
    sota = select_sota(evaluated, workspace, backtester.config.max_sota - len(previous))
    counts = {s: sum(a["status"] == s for a in evaluated) for s in ("OK", "WEAK", "EVAL_ERROR")}
    log.info("[Backtest] OK=%d WEAK=%d ERR=%d | %d alpha mới đạt chuẩn",
             counts["OK"], counts["WEAK"], counts["EVAL_ERROR"], len(sota))
    return {"evaluated_alphas": evaluated, "sota_alphas": [*previous, *sota]}


async def backtest_agent(state: State, config: RunnableConfig) -> Dict[str, Any]:
    """Chấm mọi ứng viên và bản ghép của chúng, rồi chọn alpha đạt chuẩn."""
    workspace = DATA_STORE[config["configurable"]["thread_id"]]
    return await asyncio.to_thread(_run, state, workspace)
