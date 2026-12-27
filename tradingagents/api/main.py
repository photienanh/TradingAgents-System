"""FastAPI entrypoint: uvicorn tradingagents.api.main:app"""

import datetime
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from tradingagents.api.routes import alpha, analysis, market, pages
from tradingagents.database.connection import close_pool, run_migrations
from tradingagents.datasources.vnstock_client import VNSTOCK_AVAILABLE, register_user
from tradingagents.llm.providers import resolve_provider
from tradingagents.services.daily_update import (
    get_status,
    init_alpha_manager,
    trigger_if_needed,
)
from tradingagents.services.session_manager import session_manager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)


def _init_vnstock_auth() -> None:
    if not VNSTOCK_AVAILABLE:
        logger.warning("vnstock chưa được cài: không có bảng giá, VN-Index và nguồn dự phòng.")
        return
    api_key = (os.getenv("VNSTOCK_API_KEY") or "").strip()
    if not api_key:
        logger.warning("VNSTOCK_API_KEY chưa được thiết lập; bỏ qua đăng nhập vnstock.")
        return
    try:
        register_user(api_key)
        logger.info("Đăng nhập vnstock thành công.")
    except Exception as exc:
        logger.warning("Đăng nhập vnstock thất bại: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("LLM provider: %s", resolve_provider())  # báo lỗi sớm nếu LLM_PROVIDER sai
    run_migrations()
    session_manager.load()
    _init_vnstock_auth()
    init_alpha_manager()
    logger.info("Alpha daily update: %s", trigger_if_needed())  # chạy nền
    yield
    close_pool()


app = FastAPI(
    title="TradingAgents API",
    description="Multi-Agents LLM Financial Trading Framework",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(pages.router)
app.include_router(analysis.router)
app.include_router(market.router)
app.include_router(alpha.router)
app.mount("/static", StaticFiles(directory=pages.WEB_DIR / "static"), name="static")


@app.get("/health")
def health_check():
    return {
        "status":         "healthy",
        "timestamp":      datetime.datetime.now().isoformat(),
        "alpha_pipeline": get_status(),
    }
