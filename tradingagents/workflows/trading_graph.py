import asyncio
from datetime import date
from typing import Dict, Any, Tuple, Optional, cast, Callable

from langgraph.prebuilt import ToolNode

from tradingagents.core.config import DEFAULT_CONFIG
from tradingagents.llm.providers import build_llm
from tradingagents.agents.state import AgentState, InvestDebateState, RiskDebateState
from tradingagents.core.config import set_config
from tradingagents.tools import (
    get_stock_data, get_indicators, get_market_context, get_fundamentals,
    get_balance_sheet, get_cashflow, get_income_statement,
    get_news, get_insider_transactions, get_global_news,
    get_f247_forum_posts, get_ticker_news,
)

from tradingagents.workflows.conditional_logic import ConditionalLogic
from tradingagents.workflows.setup import GraphSetup
from tradingagents.workflows.propagation import Propagator
from tradingagents.workflows.signal_processing import SignalProcessor


class TradingAgentsGraph:
    def __init__(
        self,
        selected_analysts=["market", "social", "news", "fundamentals"],
        debug=False,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.debug  = debug
        self.config = config or DEFAULT_CONFIG
        set_config(self.config)

        self.llm = build_llm(self.config.get("llm_provider"))

        self.tool_nodes = self._create_tool_nodes()
        self.conditional_logic = ConditionalLogic(
            max_debate_rounds=int(self.config.get("max_debate_rounds", 1) or 1),
            max_risk_discuss_rounds=int(self.config.get("max_risk_discuss_rounds", 1) or 1),
        )

        self.graph_setup = GraphSetup(
            self.llm,
            self.tool_nodes,
            self.conditional_logic,
        )

        self.propagator      = Propagator()
        self.signal_processor = SignalProcessor()

        self.ticker           = None

        self.graph = self.graph_setup.setup_graph(selected_analysts)

    def _create_tool_nodes(self) -> Dict[str, ToolNode]:
        return {
            "market":       ToolNode([get_stock_data, get_indicators, get_market_context]),
            "social":       ToolNode([get_f247_forum_posts, get_ticker_news]),
            "news":         ToolNode([get_news, get_global_news, get_insider_transactions]),
            "fundamentals": ToolNode([get_fundamentals, get_balance_sheet, get_cashflow, get_income_statement]),
        }

    def propagate(
        self,
        company_name,
        trade_date,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        trading_horizon: str = "short",
    ):
        self.ticker = company_name
        init_agent_state = self.propagator.create_initial_state(
            company_name,
            trade_date,
            trading_horizon=trading_horizon,
        )
        args = self.propagator.get_graph_args()

        should_stream = self.debug or progress_callback is not None
        if should_stream:
            final_state = None
            for chunk in self.graph.stream(cast(AgentState, init_agent_state), **args):
                final_state = chunk
                if progress_callback is not None:
                    try:
                        progress_callback(chunk)
                    except Exception as exc:
                        if isinstance(exc, asyncio.CancelledError):
                            raise
            if final_state is None:
                raise RuntimeError("Graph stream returned no state")
        else:
            final_state = self.graph.invoke(cast(AgentState, init_agent_state), **args)

        return final_state, self.process_signal(final_state["final_trade_decision"])

    def process_signal(self, full_signal):
        return self.signal_processor.process_signal(full_signal)
