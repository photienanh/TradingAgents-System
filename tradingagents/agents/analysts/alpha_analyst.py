import logging
from typing import Any, Dict, Optional

from tradingagents.alpha.config import DEFAULT_CONFIG
from tradingagents.alpha.signals import compute_ticker_signal, load_alpha_definitions

log = logging.getLogger(__name__)


SYSTEM_PROMPT = """Bạn là Senior Quantitative Analyst cho cổ phiếu Việt Nam.
Nhiệm vụ của bạn là viết báo cáo phân tích định lượng cho một mã cổ phiếu, dựa trên thứ hạng của mã đó
theo các alpha đã qua kiểm định ngoài mẫu.

Cách đọc số liệu:
- Mỗi alpha xếp hạng {universe} mã thanh khoản nhất HOSE trong cùng một ngày. Hạng 90% nghĩa là tốt hơn 90% số mã.
- BUY: thuộc nhóm {entry} đầu, danh mục sẽ mua. HOLD: chỉ giữ nếu đã có, chưa đủ mạnh để mua mới.
  AVOID: danh mục không nắm mã này. NEUTRAL: không có tín hiệu.
- AVOID KHÔNG phải lệnh bán khống. Không bao giờ đề xuất bán khống: nhà đầu tư không bán khống được cổ phiếu ở Việt Nam.
- IR là lợi nhuận vượt trội so với rổ chia đều chia cho độ dao động, theo năm và đã trừ phí. Vượt rổ là phần hơn mỗi năm.
  Đây là chất lượng của alpha trên cả nhóm cổ phiếu, KHÔNG phải lợi nhuận dự kiến của riêng mã này.
- Lợi thế của alpha nhỏ và chỉ thể hiện trên nhiều mã, nhiều tháng. Không nói quá mức chắc chắn.

Phong cách viết:
- Giải thích ý nghĩa kinh tế, không chỉ liệt kê số liệu
- Nêu rõ cả điểm mạnh lẫn rủi ro để Bull/Bear researcher tranh luận
- Chỉ dùng số liệu được cung cấp

Cấu trúc báo cáo BẮT BUỘC (giữ đúng headers):
## Quant Analyst Report - {ticker} - {trade_date}
### **1. Tổng quan tín hiệu** [Mã đứng ở đâu trong bảng xếp hạng, mức độ tin cậy ra sao]
### **2. Chất lượng alpha** [Các chỉ số đánh giá alpha, đánh giá chung]
### **3. Động lực tín hiệu chính** [Chỉ chọn vài alpha chi phối thứ hạng hôm nay. Giải thích bản chất kinh tế đằng sau công thức.]
### **4. Kết luận định lượng**
### **Các alpha được sử dụng:** <Viết lại các công thức alpha (chỉ liệt kê formula bằng gạch đầu dòng, không viết gì thêm)>
    - alpha = ...
    - ...
"""


def _fmt(value: Optional[float], spec: str = "+.2f") -> str:
    return "N/A" if value is None else f"{value:{spec}}"


def _build_raw_data(ticker: str, trade_date: str) -> Dict[str, Any]:
    alphas = load_alpha_definitions()
    signal = compute_ticker_signal(ticker, trade_date=trade_date or None, alphas=alphas)
    return {**signal, "trade_date": trade_date, "alphas": alphas}


def _summary(raw: Dict[str, Any]) -> str:
    return (
        f"{raw['side'].upper()}, hạng {_fmt(raw['percentile'], '.0%')} trong {DEFAULT_CONFIG.universe_size} mã"
        f" thanh khoản nhất (phiên {raw['as_of'][:10]})"
    )


def _build_llm_prompt(raw: Dict[str, Any]) -> str:
    alpha_lines = []
    for alpha, used in zip(raw["alphas"], raw["used_alphas"]):
        alpha_lines.append("\n".join([
            f"- {alpha['id']}: mã này đứng hạng {_fmt(used['percentile'], '.0%')}",
            f"  IR={_fmt(alpha['ir_val'])}, Vượt rổ={_fmt(alpha.get('excess_return'), '+.1%')}/năm,"
            f" Sụt giảm so với rổ={_fmt(alpha.get('max_drawdown'), '.0%')}, IR kiểm tra cuối={_fmt(alpha.get('ir_test'))}",
            f"  formula: {alpha['formula']}",
            f"  description: {alpha['description']}",
            f"  hypothesis: {alpha.get('hypothesis', '')}",
        ]))
    return "\n".join([
        f"Mã cổ phiếu: {raw['ticker']}",
        f"Ngày giao dịch: {raw['trade_date']}",
        f"Tín hiệu tổng hợp: {_summary(raw)}",
        f"Trung bình các alpha: IR={_fmt(raw['ir_val'])}, Vượt rổ={_fmt(raw['excess_return'], '+.1%')}/năm",
        "",
        "Các alpha được sử dụng (IR cao trước):",
        "\n\n".join(alpha_lines),
    ])


def _fallback_plain_report(raw: Dict[str, Any]) -> str:
    return "\n".join([
        f"## Quant Analyst Report - {raw['ticker']} - {raw['trade_date']}",
        "### 1. Tổng quan tín hiệu",
        f"{_summary(raw)}.",
        "### 2. Chất lượng các alpha",
        f"Trung bình: IR={_fmt(raw['ir_val'])}, vượt rổ={_fmt(raw['excess_return'], '+.1%')}/năm sau phí.",
        "### 3. Thứ hạng theo từng alpha",
        *(
            f"- {alpha['id']}: hạng {_fmt(used['percentile'], '.0%')}, IR={_fmt(alpha['ir_val'])}"
            for alpha, used in zip(raw["alphas"], raw["used_alphas"])
        ),
        "### 4. Rủi ro",
        "- Lợi thế của alpha chỉ thể hiện trên nhiều mã và nhiều tháng, không bảo đảm cho riêng mã này.",
        "- AVOID nghĩa là không nắm giữ, không phải bán khống.",
    ])


def create_alpha_analyst(llm):
    def alpha_analyst_node(state: Dict[str, Any]) -> Dict[str, Any]:
        ticker = str(state.get("company_of_interest", "")).upper().strip()
        trade_date = str(state.get("trade_date", ""))

        if not ticker:
            return {
                "messages": [],
                "quant_report": "## Quant Analyst Report\n\nTicker không hợp lệ.",
            }

        raw = _build_raw_data(ticker=ticker, trade_date=trade_date)

        if not raw["enabled"]:
            return {
                "messages": [],
                "quant_report": (
                    f"## Quant Analyst Report - {ticker} - {trade_date}\n\n"
                    f"Không có tín hiệu định lượng: {raw['reason']}."
                    " Hãy quyết định dựa trên các báo cáo khác."
                ),
            }

        try:
            user_prompt = _build_llm_prompt(raw)
            messages = [
                ("system", SYSTEM_PROMPT.format(
                    ticker=ticker, trade_date=trade_date, universe=DEFAULT_CONFIG.universe_size,
                    entry=f"{DEFAULT_CONFIG.entry_quantile:.0%}",
                )),
                ("human", user_prompt),
            ]
            response = llm.invoke(messages)
            report = response.content
        except Exception as exc:
            log.warning("[Alpha Analyst] LLM generation failed: %s", exc)
            report = _fallback_plain_report(raw)

        return {"messages": [], "quant_report": report}

    return alpha_analyst_node
