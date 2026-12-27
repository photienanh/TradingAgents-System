import json
import logging
import random
from typing import Any, Dict, List
from langchain_core.runnables import RunnableConfig
from tradingagents.alpha.state import State
from tradingagents.alpha.prompts.alpha_prompts import (
    ALPHA_SYSTEM_PROMPT,
    ALPHA_INITIAL_PROMPT,
    ALPHA_ITERATION_PROMPT,
    OPERATOR_SIGNATURES,
    DATA_FIELDS_BLOCK,
)
from tradingagents.alpha.knowledge.retriever import retrieve_similar_alphas, load_alpha_kb
from tradingagents.alpha.config import DEFAULT_CONFIG
from tradingagents.llm.providers import build_llm

log = logging.getLogger(__name__)


def _get_fallback_alphas(n: int) -> List[Dict]:
    """Load fallback alphas từ knowledge base thay vì hardcode."""
    kb = load_alpha_kb()
    if not kb:
        return []
    sampled = random.sample(kb, min(n, len(kb)))
    # Đảm bảo format đúng cho pipeline
    result = []
    for a in sampled:
        result.append({
            "id": a.get("id", "fallback"),
            "description": a.get("description", ""),
            "formula": a.get("formula", ""),
        })
    return result


def _format_rag_examples(alphas: list) -> str:
    if not alphas:
        return ""
    lines = ["\n## Example alphas from knowledge base (for reference, không copy trực tiếp)\n"]
    for a in alphas:
        lines.append(
            f"- {a['id']}: {a.get('description', '')[:80]}\n"
            f"  formula: `{a.get('formula', '')}`"
        )
    return "\n".join(lines)


async def alpha_generator_agent(state: State, config: RunnableConfig) -> Dict[str, Any]:
    """Generate seed alphas từ hypothesis — output là formula strings."""
    llm = build_llm(temperature=0.5)
    is_first = not state.alpha_history

    # RAG: retrieve examples liên quan đến hypothesis
    query = state.hypothesis or state.trading_idea
    rag_alphas = retrieve_similar_alphas(query, top_k=DEFAULT_CONFIG.rag_top_k)
    rag_block = _format_rag_examples(rag_alphas)

    if is_first:
        prompt = ALPHA_INITIAL_PROMPT.format(
            hypothesis=state.hypothesis,
            num_factors=DEFAULT_CONFIG.num_seeds_initial,
            data_fields=DATA_FIELDS_BLOCK,
            operators=OPERATOR_SIGNATURES,
            rag_examples=rag_block,
        )
    else:
        weak_ids = set(state.analyst_weak_ids or [])
        if not weak_ids:
            weak_ids = {
                a["id"] for a in state.evaluated_alphas
                if a.get("status") in ("WEAK", "EVAL_ERROR")
            }

        # Dùng seed_alphas để lấy weak seeds — có description gốc, không bị GP overwrite
        weak_seeds = [a for a in (state.seed_alphas or []) if a.get("id") in weak_ids]
        good_seeds = [a for a in (state.seed_alphas or []) if a.get("id") not in weak_ids]

        # Bổ sung metrics từ evaluated_alphas vào weak_seeds để format đầy đủ
        eval_map = {a["id"]: a for a in state.evaluated_alphas}
        for a in weak_seeds:
            eval_data = eval_map.get(a["id"], {})
            for key in ("ir_train", "ir_val", "excess_return", "turnover", "weak_reason", "error"):
                a.setdefault(key, eval_data.get(key))

        weak_text = "\n".join(
            _format_alpha_for_prompt(a, show_reason=True) for a in weak_seeds
        ) or "Không có"
        good_text = "\n".join(
            _format_alpha_for_prompt(a, show_reason=False) for a in good_seeds
        ) or "Chưa có"

        num_to_generate = DEFAULT_CONFIG.num_seeds_refinement

        prompt = ALPHA_ITERATION_PROMPT.format(
            hypothesis=state.hypothesis,
            weak_alphas=weak_text,
            good_alphas=good_text,
            refinement_directions=state.refinement_directions or "",
            num_factors=num_to_generate,
            data_fields=DATA_FIELDS_BLOCK,
            operators=OPERATOR_SIGNATURES,
            rag_examples=rag_block,
        )

    try:
        response = await llm.ainvoke([
            {"role": "system", "content": ALPHA_SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ])
        content = response.content
        j_start = content.find("{")
        j_end   = content.rfind("}") + 1
        data    = json.loads(content[j_start:j_end] if j_start >= 0 else content)
        alphas  = data.get("alphas", [])
        log.info(f"[AlphaGenerator] Generated {len(alphas)} seed alphas")
    except Exception as e:
        log.warning(f"[AlphaGenerator] LLM failed: {e}, using fallbacks from KB")
        n = DEFAULT_CONFIG.num_seeds_initial if is_first else DEFAULT_CONFIG.num_seeds_refinement
        alphas = _get_fallback_alphas(n)

    # Force unique ID theo iteration để tránh trùng ID giữa các round
    # state.iteration đã được hypothesis_agent cập nhật trước đó
    iter_prefix = f"thr:{state.thread_id} r{state.iteration}"
    for i, a in enumerate(alphas):
        raw_id = a.get("id", f"alpha_{i+1}")
        if not raw_id.startswith(iter_prefix):
            a["id"] = f"{iter_prefix}_{raw_id}"

    updated_history = list(state.alpha_history) + [{
        "iteration": state.iteration,
        "count":     len(alphas),
    }]

    return {
        "seed_alphas":   alphas,
        "alpha_history": updated_history,
    }


def _format_alpha_for_prompt(a: dict, show_reason: bool) -> str:
    metrics = []
    for key, label, fmt in (
        ("ir_val", "IR", "+.2f"), ("excess_return", "vượt rổ/năm", "+.1%"),
        ("ir_train", "IR train", "+.2f"), ("turnover", "vòng quay/phiên", ".1%"),
    ):
        if a.get(key) is not None:
            metrics.append(f"{label}={a[key]:{fmt}}")

    line = f"- {a.get('id','?')}: {a.get('description','')[:80]}\n  {a.get('formula','')}"
    if metrics:
        line += f" | {' '.join(metrics)}"
    if show_reason and a.get("weak_reason"):
        line += f"\n  Lý do yếu: {a.get('weak_reason','')}"
    elif show_reason and a.get("error"):
        line += f"\n  Lỗi: {a.get('error','')}"
    return line
