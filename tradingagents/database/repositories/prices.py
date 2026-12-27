"""Bảng tickers và daily_prices."""

import io
from typing import Any, List, Optional, Sequence

import pandas as pd

from tradingagents.database.connection import connection

PRICE_COLUMNS = ["open", "high", "low", "close"]


def _query_frame(query: str, params: Sequence[Any] = ()) -> pd.DataFrame:
    """Đọc bằng COPY: nhanh và tốn ít bộ nhớ hơn nhiều so với lấy từng dòng."""
    buffer = io.BytesIO()
    with connection() as conn, conn.cursor() as cur:
        with cur.copy(f"COPY ({query}) TO STDOUT (FORMAT csv, HEADER)", params) as copy:
            for chunk in copy:
                buffer.write(chunk)
    buffer.seek(0)
    return pd.read_csv(
        buffer,
        parse_dates=["time"],
        dtype={"ticker": str, "industry": object},
        keep_default_na=False,   # tránh hiểu nhầm mã như "NA" là thiếu dữ liệu
        na_values={"industry": [""], "value": [""]},
        float_precision="round_trip",
    )


def list_tickers() -> List[str]:
    with connection() as conn:
        return [r["symbol"] for r in conn.execute("SELECT symbol FROM tickers ORDER BY symbol")]


def load_prices(symbol: Optional[str] = None) -> pd.DataFrame:
    """
    Cột: time, ticker, OHLCV, value, industry; sắp theo mã rồi ngày. symbol=None lấy mọi mã.
    value là giá trị khớp lệnh thật nếu nguồn có, không thì trống.
    """
    query = (
        "SELECT p.trade_date AS time, p.symbol AS ticker, p.open, p.high, p.low, p.close,"
        " p.volume, p.value, t.industry FROM daily_prices p JOIN tickers t USING (symbol)"
    )
    if symbol is None:
        return _query_frame(query + " ORDER BY p.symbol, p.trade_date")
    return _query_frame(query + " WHERE p.symbol = %s ORDER BY p.trade_date", (symbol.upper(),))


def save_prices(symbol: str, frame: pd.DataFrame, industry: Optional[str] = None) -> None:
    """
    Đưa lịch sử của một mã về đúng bằng `frame`; dòng không đổi thì không ghi lại.
    Cột `value` là tuỳ chọn: dòng không có value thì giữ value đã lưu.
    """
    symbol = symbol.upper()
    if "value" not in frame:
        frame = frame.assign(value=None)
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO tickers(symbol, industry) VALUES (%s, %s) ON CONFLICT (symbol)"
            " DO UPDATE SET industry = COALESCE(EXCLUDED.industry, tickers.industry)",
            (symbol, industry),
        )
        cur.execute(
            "CREATE TEMP TABLE incoming (LIKE daily_prices INCLUDING DEFAULTS) ON COMMIT DROP"
        )
        with cur.copy(
            "COPY incoming (symbol, trade_date, open, high, low, close, volume, value) FROM STDIN"
        ) as copy:
            for row in frame[["time", *PRICE_COLUMNS, "volume", "value"]].itertuples(index=False):
                copy.write_row((
                    symbol, row.time.date(), float(row.open), float(row.high),
                    float(row.low), float(row.close), int(row.volume),
                    None if pd.isna(row.value) else float(row.value),
                ))
        cur.execute(
            "DELETE FROM daily_prices p WHERE symbol = %s AND NOT EXISTS"
            " (SELECT 1 FROM incoming i WHERE i.trade_date = p.trade_date)",
            (symbol,),
        )
        cur.execute(
            "INSERT INTO daily_prices AS p SELECT * FROM incoming"
            " ON CONFLICT (symbol, trade_date) DO UPDATE SET open = EXCLUDED.open,"
            " high = EXCLUDED.high, low = EXCLUDED.low, close = EXCLUDED.close,"
            " volume = EXCLUDED.volume, value = COALESCE(EXCLUDED.value, p.value)"
            " WHERE (p.open, p.high, p.low, p.close, p.volume, p.value) IS DISTINCT FROM"
            " (EXCLUDED.open, EXCLUDED.high, EXCLUDED.low, EXCLUDED.close, EXCLUDED.volume,"
            " COALESCE(EXCLUDED.value, p.value))"
        )
