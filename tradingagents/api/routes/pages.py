"""Trang HTML."""

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from tradingagents.llm.providers import PROVIDERS, resolve_provider

WEB_DIR = Path(__file__).resolve().parents[2] / "web"

router = APIRouter()
templates = Jinja2Templates(directory=WEB_DIR / "templates")


@router.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"llm_providers": PROVIDERS.values(), "default_llm_provider": resolve_provider()},
    )


@router.get("/market", response_class=HTMLResponse)
async def market_page(request: Request):
    return templates.TemplateResponse(request=request, name="market_new.html")
