"""Chỉ báo kỹ thuật tính từ giá trong database, dùng chung cho mọi vendor."""

from typing import Annotated
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta

import pandas as pd

from tradingagents.datasources.market_data import load_ticker_frame


def get_indicators(
    symbol: Annotated[str, "ticker symbol of the company"],
    indicator: Annotated[str, "technical indicator to get the analysis and report of"],
    curr_date: Annotated[str, "The current trading date you are trading on, YYYY-mm-dd"],
    look_back_days: Annotated[int, "how many days to look back"],
) -> str:
    best_ind_params = {
        "sma_50": "50 SMA: Đường trung bình động 50 phiên, phản ánh xu hướng trung hạn.",
        "sma_200": "200 SMA: Đường trung bình động 200 phiên, phản ánh xu hướng dài hạn.",
        "ema_10": "10 EMA: Đường EMA 10 phiên, nhạy hơn với biến động giá ngắn hạn.",
        "macd": "MACD: Chỉ báo động lượng dựa trên chênh lệch giữa các đường EMA.",
        "macd_signal": "MACD Signal: Đường tín hiệu của MACD, dùng để xác nhận điểm giao cắt.",
        "macd_hist": "MACD Histogram: Chênh lệch giữa MACD và đường tín hiệu.",
        "rsi_14": "RSI: Chỉ báo sức mạnh tương đối, đánh giá trạng thái quá mua/quá bán.",
        "bb_middle": "Bollinger Middle: Đường giữa của Bollinger Bands (SMA 20).",
        "bb_upper": "Bollinger Upper Band: Dải trên Bollinger, thường cách đường giữa 2 độ lệch chuẩn.",
        "bb_lower": "Bollinger Lower Band: Dải dưới Bollinger, thường cách đường giữa 2 độ lệch chuẩn.",
        "atr_14": "ATR: Chỉ báo đo mức độ biến động giá trung bình 14 phiên.",
        "vwma_20": "VWMA: Đường trung bình động có trọng số theo khối lượng giao dịch 20 phiên.",
        "mfi_14": "MFI: Money Flow Index — chỉ báo động lượng dùng cả giá và khối lượng.",
    }

    if indicator not in best_ind_params:
        raise ValueError(
            f"Chỉ báo {indicator} chưa được hỗ trợ. Vui lòng chọn một trong: {list(best_ind_params.keys())}"
        )

    symbol = symbol.upper()
    end_date = curr_date
    curr_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    before = curr_date_dt - relativedelta(days=look_back_days)

    frame = load_ticker_frame(symbol)

    if frame is not None:
        series = frame[indicator]

        # Lọc theo khoảng thời gian
        mask = (series.index >= pd.Timestamp(before)) & (series.index <= pd.Timestamp(curr_date_dt))
        series_window = series[mask].sort_index(ascending=False)

        ind_string = ""
        for date_idx, value in series_window.items():
            date_str = date_idx.strftime("%Y-%m-%d")
            if pd.isna(value):
                ind_string += f"{date_str}: N/A\n"
            else:
                ind_string += f"{date_str}: {value}\n"

        # Điền các ngày không có giao dịch
        current_dt = curr_date_dt
        existing_dates = set(series_window.index.strftime("%Y-%m-%d"))
        while current_dt >= before:
            date_str = current_dt.strftime("%Y-%m-%d")
            if date_str not in existing_dates:
                ind_string += f"{date_str}: N/A: Không phải ngày giao dịch\n"
            current_dt -= timedelta(days=1)

        # Sort lại theo ngày giảm dần
        lines = [(l.split(":")[0], l) for l in ind_string.strip().split("\n") if l]
        lines.sort(key=lambda x: x[0], reverse=True)
        ind_string = "\n".join(l for _, l in lines) + "\n"

    else:
        ind_string = f"N/A: Không tìm thấy dữ liệu {indicator} cho {symbol}.\n"

    result_str = (
        f"## Giá trị {indicator} từ {before.strftime('%Y-%m-%d')} đến {end_date}:\n\n"
        + ind_string
        + "\n\n"
        + best_ind_params.get(indicator, "Không có mô tả cho chỉ báo này.")
    )

    return result_str
