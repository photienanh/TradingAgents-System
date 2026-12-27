"""Kiểu dữ liệu vào/ra của API phân tích."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from tradingagents.core.config import DEFAULT_CONFIG


class AnalysisRequest(BaseModel):
    ticker: str
    trading_horizon: Optional[str] = "short"
    analysts: Optional[List[str]] = ["market", "social", "news", "fundamentals"]
    research_depth: Optional[int] = 1
    llm_provider: Optional[str] = None  # None = LLM_PROVIDER trong .env
    max_debate_rounds: Optional[int] = 1
    data_vendors: Optional[Dict[str, str]] = Field(
        default_factory=lambda: DEFAULT_CONFIG["data_vendors"].copy()
    )


class AnalysisResponse(BaseModel):
    session_id: str
    status: str
    message: str


class AnalysisStatus(BaseModel):
    session_id: str
    status: str
    current_agent: Optional[str] = None
    agent_status: Dict[str, str]
    current_report: Optional[str] = None
    final_report: Optional[str] = None
    decision: Optional[Any] = None
    alpha_signal: Optional[Dict[str, Any]] = None
    messages: List[Dict[str, Any]] = []
    tool_calls: List[Dict[str, Any]] = []
    error: Optional[str] = None
    error_details: Optional[str] = None
