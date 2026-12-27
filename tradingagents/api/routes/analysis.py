"""API phân tích cổ phiếu: bắt đầu, theo dõi, huỷ và xoá phiên."""

import datetime
import logging
import traceback

from fastapi import APIRouter, BackgroundTasks
from fastapi.responses import JSONResponse

from tradingagents.api.schemas import AnalysisRequest, AnalysisResponse, AnalysisStatus
from tradingagents.core.config import DEFAULT_CONFIG
from tradingagents.llm.providers import get_provider_chain
from tradingagents.services.analysis_runner import run_trading_analysis
from tradingagents.services.daily_update import get_signal_for_ticker, trigger_if_needed
from tradingagents.services.session_manager import session_manager
from tradingagents.services.session_serialization import (
    SECTION_TITLES,
    rebuild_agent_status_from_final_state,
    rebuild_reports_from_final_state,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/api/analyze", response_model=AnalysisResponse)
async def start_analysis(request: AnalysisRequest, background_tasks: BackgroundTasks):
    try:
        get_provider_chain(request.llm_provider)
    except (ValueError, RuntimeError) as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})

    try:
        selected_analysts = request.analysts or ["market", "social", "news", "fundamentals"]
        session_id = f"{request.ticker}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

        trigger_if_needed()
        alpha_signal  = get_signal_for_ticker(request.ticker)
        analysis_date = datetime.datetime.now().strftime("%Y-%m-%d")

        config = DEFAULT_CONFIG.copy()
        config["llm_provider"]      = request.llm_provider
        config["max_debate_rounds"] = request.research_depth or request.max_debate_rounds
        config["data_vendors"]      = request.data_vendors

        session_manager.set(session_id, {
            "ticker":           request.ticker,
            "analysis_date":    analysis_date,
            "trading_horizon":  request.trading_horizon or "short", 
            "analysts":         selected_analysts,
            "alpha_signal":     alpha_signal,
            "status":           "initializing",
            "cancel_requested": False,
            "created_at":       datetime.datetime.now().isoformat(),
        })
        session_manager.save(session_id)

        background_tasks.add_task(
            run_trading_analysis,
            session_id, request.ticker, analysis_date, config,
            selected_analysts, alpha_signal,
            request.trading_horizon or "short",
        )
        return AnalysisResponse(
            session_id=session_id,
            status="started",
            message=f"Analysis started for {request.ticker}",
        )

    except Exception as e:
        logger.error("Lỗi start_analysis: %s", traceback.format_exc())
        return JSONResponse(status_code=500, content={"error": str(e), "details": traceback.format_exc()})


@router.get("/api/status/{session_id}", response_model=AnalysisStatus)
async def get_analysis_status(session_id: str):
    session = session_manager.get(session_id)
    if session is None:
        return JSONResponse(status_code=404, content={"error": "Session not found"})

    mb = session.get("message_buffer")
    if mb:
        return AnalysisStatus(
            session_id=session_id,
            status=session["status"],
            current_agent=mb.current_agent,
            agent_status=mb.agent_status,
            current_report=mb.current_report,
            final_report=mb.final_report,
            decision=session.get("decision"),
            alpha_signal=session.get("alpha_signal"),
            messages=list(mb.messages),
            tool_calls=list(mb.tool_calls),
            error=session.get("error"),
            error_details=session.get("error_details"),
        )

    final_state = session.get("final_state")
    rebuilt_current, rebuilt_final = rebuild_reports_from_final_state(final_state)
    loaded_agent_status = (
        session.get("agent_status")
        or rebuild_agent_status_from_final_state(final_state, str(session.get("status", "")))
    )
    return AnalysisStatus(
        session_id=session_id,
        status=session["status"],
        current_agent=session.get("current_agent"),
        agent_status=loaded_agent_status or {},
        current_report=session.get("current_report") or rebuilt_current,
        final_report=session.get("final_report") or rebuilt_final,
        decision=session.get("decision"),
        alpha_signal=session.get("alpha_signal"),
        messages=session.get("messages") or [],
        tool_calls=session.get("tool_calls") or [],
        error=session.get("error"),
        error_details=session.get("error_details"),
    )


@router.get("/api/sessions")
async def list_sessions():
    return {
        "sessions": [
            {
                "session_id":    sid,
                "ticker":        data.get("ticker"),
                "analysis_date": data.get("analysis_date"),
                "status":        data.get("status"),
                "created_at":    data.get("created_at"),
            }
            for sid, data in session_manager.all_items()
        ]
    }


@router.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    if session_manager.delete(session_id):
        return {"message": "Session deleted successfully"}
    return JSONResponse(status_code=404, content={"error": "Session not found"})


@router.post("/api/sessions/{session_id}/cancel")
async def cancel_session(session_id: str):
    session = session_manager.get(session_id)
    if session is None:
        return JSONResponse(status_code=404, content={"error": "Session not found"})
    status = str(session.get("status", ""))
    if status in {"completed", "error", "cancelled"}:
        return {"message": f"Session is already {status}", "status": status}
    session_manager.update(session_id, {"cancel_requested": True})
    session_manager.save(session_id)
    return {"message": "Cancellation requested", "status": session.get("status")}


@router.get("/api/config/section-titles")
async def get_section_titles():
    return {"section_titles": SECTION_TITLES}
