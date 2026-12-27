import json
import logging
from typing import Any, Dict
from langchain_core.runnables import RunnableConfig
from tradingagents.alpha.state import State
from tradingagents.alpha.prompts.analyst_prompts import ANALYST_SYSTEM_PROMPT, ANALYST_PROMPT
from tradingagents.alpha.config import DEFAULT_CONFIG
from tradingagents.llm.providers import build_llm

log = logging.getLogger(__name__)


_METRICS = (
    ("ir_val", "IR", "+.2f"), ("excess_return", "Vượt rổ", "+.1%"), ("max_drawdown", "Sụt giảm", ".0%"),
    ("turnover", "Vòng quay/phiên", ".1%"), ("ic_oos", "IC", "+.3f"), ("ir_train", "IR train", "+.2f"),
)


def _describe(alpha: Dict[str, Any]) -> str:
    """Kết quả train/validation của một alpha. Không bao giờ đưa kết quả test cho LLM."""
    if alpha.get("status") == "EVAL_ERROR":
        return f"- {alpha['id']} [EVAL_ERROR]: {alpha.get('error', '')}\n  formula: {alpha.get('formula', '')}"
    metrics = "  ".join(
        f"{label}={alpha[key]:{fmt}}" for key, label, fmt in _METRICS if alpha.get(key) is not None
    )
    lines = [
        f"- {alpha['id']} status={alpha['status']}", f"  {metrics}",
        f"  {alpha.get('description', '')[:100]}", f"  formula: {alpha.get('formula', '')}",
    ]
    if alpha.get("weak_reason"):
        lines.append(f"  Weak Reason: {alpha['weak_reason']}")
    return "\n".join(lines)


async def analyst_agent(state: State, config: RunnableConfig) -> Dict[str, Any]:
    llm = build_llm(temperature=0.3)

    ok_alphas   = [alpha for alpha in state.evaluated_alphas if alpha.get("status") == "OK"]
    weak_alphas = [alpha for alpha in state.evaluated_alphas if alpha.get("status") == "WEAK"]
    err_alphas  = [alpha for alpha in state.evaluated_alphas if alpha.get("status") == "EVAL_ERROR"]

    results_text = [_describe(alpha) for alpha in ok_alphas + weak_alphas + err_alphas]

    prompt = ANALYST_PROMPT.format(
        round_num=state.iteration,
        alpha_results="\n".join(results_text),
        n_ok=len(ok_alphas),
        n_weak=len(weak_alphas),
        n_err=len(err_alphas),
        n_total=len(state.evaluated_alphas),
    )

    try:
        response = await llm.ainvoke([
            {"role": "system", "content": ANALYST_SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ])
        content = response.content
        j_start = content.find("{")
        j_end   = content.rfind("}") + 1
        data = json.loads(content[j_start:j_end] if j_start >= 0 else content)
    except Exception as e:
        log.warning(f"[Analyst] LLM failed: {e}")
        data = {
            "overall_assessment": "Analysis unavailable",
            "alpha_analyses": [],
            "weak_alpha_ids": [a["id"] for a in weak_alphas + err_alphas],
            "refinement_directions": [],
            "round_summary": f"Round {state.iteration} completed",
        }

    round_summary = data.get("round_summary", "")
    weak_ids = data.get("weak_alpha_ids", [])
    data.pop("weak_alpha_ids", None)
    log.info(f"[Analyst Summary] Round {state.iteration}: {round_summary}")

    alpha_summary = ""
    for alpha in data.get("alpha_analyses", []):
        alpha_summary += f"Alpha id: {alpha.get('alpha_id', '?')}: {alpha.get('status', '?')} - Phân tích: {alpha.get('explanation', '')}\n"

    refinement_directions = ""
    for direction in data.get("refinement_directions", []):
        refinement_directions += f"   - {direction}\n"

    current_hyp = {
        "iteration":     state.iteration,
        "hypothesis":    state.hypothesis,
        "alpha_summary": alpha_summary,
        "round_summary": round_summary,
    }
    updated_history = list(state.hypothesis_history) + [current_hyp]

    should_continue = (
        state.iteration < state.max_iterations
        and len(state.sota_alphas or []) < DEFAULT_CONFIG.min_sota
    )

    return {
        "analyst_summary": data.get("overall_assessment", ""),
        "refinement_directions": refinement_directions,
        "analyst_weak_ids": weak_ids,
        "hypothesis_history": updated_history,
        "should_continue": should_continue,
    }
