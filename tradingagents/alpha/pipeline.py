"""Chạy trọn một lượt Alpha-GPT."""

import datetime
import logging

from tradingagents.alpha.graph import graph
from tradingagents.alpha.state import DATA_STORE, State
from tradingagents.llm.providers import build_llm

log = logging.getLogger(__name__)


async def generate_trading_idea() -> str:
    llm = build_llm(temperature=0.9)
    prompt = """Bạn là chuyên gia phân tích định lượng thị trường chứng khoán Việt Nam (HOSE).

Đề xuất MỘT trading idea ngắn gọn (tối đa 15 từ) mô tả một hiện tượng giá/khối lượng quan sát được,
kéo dài 20–60 phiên và cho biết nên MUA nhóm cổ phiếu nào.

Danh mục chỉ mua, không bán khống, chịu phí giao dịch, nên tránh ý tưởng lướt sóng vài ngày.

Ràng buộc dữ liệu — chỉ được dùng: open, high, low, close, vwap, volume, adv20, obv, returns, sma_5, sma_20, ema_10, rsi_14, macd, macd_signal, bb_upper/middle/lower, momentum_3/10, lợi suất đã loại thị trường và ngành.
Không có: khối ngoại, fundamental, earnings, P/E, news, sentiment.

Ví dụ hợp lệ:
- Mua cổ phiếu tăng đều, ít giật, sau khi loại ảnh hưởng thị trường
- Mua cổ phiếu gần đỉnh một năm và mạnh hơn cả ngành
- Mua cổ phiếu ít biến động đang bị thị trường bỏ quên

Chỉ trả về tên idea, không giải thích."""
    response = await llm.ainvoke([{"role": "user", "content": prompt}])
    idea = response.content.strip()
    log.info(f"[Run] Auto-generated idea: {idea}")
    return idea


async def run_pipeline(idea: str = "", max_iterations: int = 3) -> dict:
    trading_idea = idea or await generate_trading_idea()
    thread_id = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log.info(f"[Run] Trading idea: {trading_idea}")
    log.info(f"[Run] Max iterations: {max_iterations}")

    try:
        return await graph.ainvoke(
            State(trading_idea=trading_idea, max_iterations=max_iterations),
            {"configurable": {"thread_id": thread_id}},
        )
    finally:
        DATA_STORE.pop(thread_id, None)  # vài trăm MB mỗi lần chạy
