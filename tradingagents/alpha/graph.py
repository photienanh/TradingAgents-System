"""Đồ thị LangGraph của Alpha-GPT."""

import asyncio
import logging
from typing import Literal

from langgraph.graph import StateGraph

from tradingagents.alpha.agents.alpha_generator_agent import alpha_generator_agent
from tradingagents.alpha.agents.analyst_agent import analyst_agent
from tradingagents.alpha.agents.backtest_agent import backtest_agent
from tradingagents.alpha.agents.gp_agent import gp_agent
from tradingagents.alpha.agents.hypothesis_agent import hypothesis_agent
from tradingagents.alpha.agents.persist_agent import persist_agent
from tradingagents.alpha.engine.backtester import Backtester
from tradingagents.alpha.engine.dataset import load_panel
from tradingagents.alpha.engine.expression import parse
from tradingagents.alpha.signals import load_alpha_definitions
from tradingagents.alpha.state import DATA_STORE, State, Workspace

log = logging.getLogger(__name__)


def _prepare_workspace() -> Workspace:
    backtester = Backtester(load_panel())
    log.info("[Dataset] %s", backtester.describe())
    library = [parse(a["formula"]) for a in load_alpha_definitions()]
    return Workspace(backtester, accepted=[backtester.development_excess(n) for n in library])


async def data_injector(state: State, config) -> dict:
    """Nạp dữ liệu giá một lần cho cả lần chạy."""
    thread_id = config["configurable"]["thread_id"]
    if thread_id not in DATA_STORE:
        DATA_STORE[thread_id] = await asyncio.to_thread(_prepare_workspace)
    return {"thread_id": thread_id}


def should_loop(state: State) -> Literal["hypothesis_generator", "__end__"]:
    if state.should_continue and state.iteration < state.max_iterations:
        log.info(f"[Router] Continue to iteration {state.iteration + 1}")
        return "hypothesis_generator"
    log.info(f"[Router] Pipeline complete after {state.iteration} iterations")
    return "__end__"


def create_graph():
    workflow = StateGraph(State)

    workflow.add_node("data_injector",        data_injector)
    workflow.add_node("hypothesis_generator", hypothesis_agent)
    workflow.add_node("alpha_generator",      alpha_generator_agent)
    workflow.add_node("gp_enhancement",       gp_agent)
    workflow.add_node("backtest",             backtest_agent)
    workflow.add_node("analyst",              analyst_agent)
    workflow.add_node("persist",              persist_agent)

    workflow.add_edge("__start__",            "data_injector")
    workflow.add_edge("data_injector",        "hypothesis_generator")
    workflow.add_edge("hypothesis_generator", "alpha_generator")
    workflow.add_edge("alpha_generator",      "gp_enhancement")
    workflow.add_edge("gp_enhancement",       "backtest")
    workflow.add_edge("backtest",             "analyst")
    workflow.add_edge("analyst",              "persist")

    workflow.add_conditional_edges(
        "persist",
        should_loop,
        {
            "hypothesis_generator": "hypothesis_generator",
            "__end__":              "__end__",
        },
    )

    graph = workflow.compile()
    graph.name = "Alpha-GPT Pipeline (Paper-aligned)"
    return graph


graph = create_graph()
