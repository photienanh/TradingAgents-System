from typing import Annotated, Optional
from datetime import datetime, timedelta
from functools import lru_cache
import logging

import pandas as pd
import yfinance as yf

from tradingagents.datasources import normalize
from tradingagents.datasources.utils import build_date_window

log = logging.getLogger(__name__)

_INDICES = ("VNINDEX", "VN30")  # Yahoo không có lịch sử hai chỉ số này
_LIQUID_SYMBOLS = ("FPT", "HPG", "SSI", "VCB")
HOURLY_HISTORY_DAYS = 700

_ATTRIBUTES = {
    ("income", "quarter"): "quarterly_income_stmt",
    ("income", "year"): "income_stmt",
    ("balance", "quarter"): "quarterly_balance_sheet",
    ("balance", "year"): "balance_sheet",
    ("cashflow", "quarter"): "quarterly_cashflow",
    ("cashflow", "year"): "cashflow",
}

# Chỉ ánh xạ chỉ tiêu có cùng định nghĩa với báo cáo tài chính Việt Nam.
# Yahoo không có tổng doanh thu tài chính, tổng chi phí tài chính nên để N/A.
_COMMON_INCOME = {
    "interest_expense": "Interest Expense",
    "pretax_profit": "Pretax Income",
    "net_profit": "Net Income Including Noncontrolling Interests",
    "parent_net_profit": "Net Income",
}
_COMPANY_INCOME = {
    "revenue": "Operating Revenue",
    "gross_profit": "Gross Profit",
    "sga_expense": "Operating Expense",
    "operating_profit": "Total Operating Income As Reported",
}
_BANK_INCOME = {
    "interest_income": "Interest Income",
    "net_interest_income": "Net Interest Income",
}
_COMMON_BALANCE = {
    "total_assets": "Total Assets",
    "total_liabilities": "Total Liabilities Net Minority Interest",
    "total_equity": "Total Equity Gross Minority Interest",
    "minority_equity": "Minority Interest",
    "retained_earnings": "Retained Earnings",
}
_COMPANY_BALANCE = {
    "current_assets": "Current Assets",
    "cash": "Cash And Cash Equivalents",
    "short_term_investments": "Other Short Term Investments",
    "trade_receivables": "Accounts Receivable",
    "inventory": "Inventory",
    "long_term_assets": "Total Non Current Assets",
    "current_liabilities": "Current Liabilities",
    "short_term_debt": "Current Debt And Capital Lease Obligation",
    "long_term_liabilities": "Total Non Current Liabilities Net Minority Interest",
    "long_term_debt": "Long Term Debt And Capital Lease Obligation",
}
_CASHFLOW = {
    "depreciation": "Depreciation And Amortization",
    "operating_cash_flow": "Operating Cash Flow",
    "capex": "Capital Expenditure",
    "investing_cash_flow": "Investing Cash Flow",
    "debt_issued": "Issuance Of Debt",
    "debt_repaid": "Repayment Of Debt",
    "dividends_paid": "Cash Dividends Paid",
    "financing_cash_flow": "Financing Cash Flow",
    "fx_effect": "Effect Of Exchange Rate Changes",
    "cash_begin": "Beginning Cash Position",
    "cash_end": "End Cash Position",
}


def _normalize_vn_ticker(symbol: str) -> str:
    ticker = symbol.strip().upper()
    return ticker if ticker.endswith(".VN") else f"{ticker}.VN"


def _display_ticker(symbol: str) -> str:
    return symbol.strip().upper().removesuffix(".VN")


def _mapping(kind: str, symbol: str) -> dict:
    if kind == "cashflow":
        return _CASHFLOW
    if kind == "income":
        if normalize.is_bank(symbol):
            return {**_COMMON_INCOME, **_BANK_INCOME}
        if normalize.is_non_bank_financial(symbol):
            return _COMMON_INCOME
        return {**_COMMON_INCOME, **_COMPANY_INCOME}
    if normalize.is_bank(symbol):
        return {**_COMMON_BALANCE, "cash": "Cash Financial"}
    return {**_COMMON_BALANCE, **_COMPANY_BALANCE}


def _load_statement(kind: str, symbol: str, freq: str) -> pd.DataFrame:
    raw = getattr(yf.Ticker(_normalize_vn_ticker(symbol)), _ATTRIBUTES[(kind, freq)])
    if raw is None or raw.empty:
        return normalize.normalize_statement(kind, symbol, freq, pd.DataFrame())
    data = pd.DataFrame({key: raw.loc[row] for key, row in _mapping(kind, symbol).items() if row in raw.index}).T
    dates = pd.to_datetime(raw.columns)
    data.columns = [f"{d.year}" if freq == "year" else f"{d.year}-Q{d.quarter}" for d in dates]
    return normalize.normalize_statement(kind, symbol, freq, data)


def _get_statement(kind: str, ticker: str, freq: str) -> str:
    symbol, freq = _display_ticker(ticker), normalize.normalize_freq(freq)
    try:
        data = _load_statement(kind, symbol, freq)
    except Exception as e:
        return f"Lỗi khi lấy {normalize.STATEMENT_TITLES[kind].lower()} cho {symbol}: {e}"
    return normalize.format_statement(kind, symbol, freq, data, "yfinance")


def _from_yahoo(raw: Optional[pd.DataFrame], start: str, end: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return normalize.normalize_ohlcv(None, start, end)
    return normalize.normalize_ohlcv(raw.rename_axis("time").reset_index(), start, end)


def _download(symbols: list[str], start: str, end: str, interval: str = "1d") -> dict[str, pd.DataFrame]:
    """Tải nhiều mã trong một lần. Trả về {mã: bảng thô của Yahoo}."""
    end_yf = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    tickers = {s: _normalize_vn_ticker(s) for s in symbols}
    raw = yf.download(
        list(tickers.values()), start=start, end=end_yf, interval=interval,
        multi_level_index=True, progress=False, auto_adjust=True,
    )
    if raw is None or raw.empty:
        return {}
    available = set(raw.columns.get_level_values(1))
    return {
        s: raw.xs(t, axis=1, level=1).dropna(subset=["Close"]) for s, t in tickers.items() if t in available
    }


def fetch_history_with_value(symbols: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """
    Lịch sử ngày của nhiều mã: OHLC điều chỉnh, volume, và value = giá chưa điều chỉnh × volume.
    Cột time, open, high, low, close, volume, value.
    """
    tickers = {s: _normalize_vn_ticker(s) for s in symbols}
    raw = yf.download(
        list(tickers.values()), start=start, end=end, multi_level_index=True, progress=False,
        auto_adjust=False,
    )
    if raw is None or raw.empty:
        return {}
    available = set(raw.columns.get_level_values(1))
    result = {}
    for symbol, ticker in tickers.items():
        if ticker not in available:
            continue
        table = raw.xs(ticker, axis=1, level=1).dropna()
        factor = table["Adj Close"] / table["Close"]
        result[symbol] = pd.DataFrame({
            "time": pd.DatetimeIndex(table.index).tz_localize(None).normalize(),
            **{c.lower(): (table[c] * factor).to_numpy() for c in ("Open", "High", "Low", "Close")},
            "volume": table["Volume"].to_numpy(),
            "value": (table["Close"] * table["Volume"]).to_numpy(),
        })
    return result


def _daily_from_hourly(raw: pd.DataFrame) -> pd.DataFrame:
    """Gộp nến giờ thành nến ngày theo giờ Việt Nam."""
    index = raw.index.tz_convert("Asia/Ho_Chi_Minh") if raw.index.tz is not None else raw.index
    days = index.tz_localize(None).normalize().rename("time")
    daily = raw.groupby(days).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    daily.columns = [c.lower() for c in daily.columns]
    return daily


def _fill_missing_sessions(daily: dict[str, pd.DataFrame], end: str) -> dict[str, pd.DataFrame]:
    """
    Yahoo đôi khi chưa cập nhật nến ngày: dòng đó có khối lượng 0 và chép lại giá đóng cửa hôm trước,
    trong khi nến giờ đã đủ. Dựng lại các phiên này từ nến giờ (Yahoo giữ nến giờ khoảng 2 năm).
    """
    oldest = pd.Timestamp.now().normalize() - pd.Timedelta(days=HOURLY_HISTORY_DAYS)
    gaps = {}
    for symbol, df in daily.items():
        # Một dạng lỗi khác: chép nguyên cả giá lẫn khối lượng của phiên trước.
        repeated = (df[["open", "high", "low", "close", "volume"]].diff() == 0).all(axis=1)
        dates = df.loc[((df["volume"] == 0) | repeated) & (df["time"] >= oldest), "time"]
        if not dates.empty:
            gaps[symbol] = dates
    if not gaps:
        return daily

    # Lùi thêm vài ngày để có phiên liền trước làm mốc điều chỉnh giá.
    start = max(min(d.min() for d in gaps.values()) - pd.Timedelta(days=12), oldest)
    try:
        hourly = _download(list(gaps), start.strftime("%Y-%m-%d"), end, interval="1h")
    except Exception as e:
        log.warning("Không lấy được nến giờ từ Yahoo: %s", e)
        return daily

    result = dict(daily)
    prices = ["open", "high", "low", "close"]
    for symbol, dates in gaps.items():
        if symbol not in hourly or hourly[symbol].empty:
            continue
        sessions = _daily_from_hourly(hourly[symbol])
        df = daily[symbol].set_index("time")
        for date in dates:
            if date not in sessions.index or sessions.loc[date, "volume"] <= 0:
                continue
            # Nến ngày đã điều chỉnh theo cổ tức, nến giờ thì chưa: quy về cùng thang bằng phiên liền trước.
            traded = df.index[(df["volume"] > 0) & (df.index < date)].intersection(sessions.index)
            factor = df.loc[traded[-1], "close"] / sessions.loc[traded[-1], "close"] if len(traded) else 1.0
            df.loc[date, prices] = (sessions.loc[date, prices] * factor).round(2)
            df.loc[date, "volume"] = int(sessions.loc[date, "volume"])
        result[symbol] = df.reset_index()
    return result


def fetch_many_ohlcv(
    symbols: list[str], start: str, end: str, keep_no_trade: bool = False
) -> dict[str, pd.DataFrame]:
    """
    Bảng giá chuẩn cho nhiều mã. Dòng khối lượng 0 còn lại sau khi dựng lại phiên thiếu là ngày nghỉ
    hoặc phiên không có giao dịch; keep_no_trade=True giữ loại thứ hai (dùng cho data/market_data).
    """
    daily = {s: _from_yahoo(raw, start, end) for s, raw in _download(symbols, start, end).items()}
    daily = _fill_missing_sessions({s: df for s, df in daily.items() if not df.empty}, end)
    if keep_no_trade and any((df["volume"] == 0).any() for df in daily.values()):
        sessions = get_trading_days(start, end)
        return {
            s: df[(df["volume"] > 0) | df["time"].isin(sessions)].reset_index(drop=True) for s, df in daily.items()
        }
    return {s: df[df["volume"] > 0].reset_index(drop=True) for s, df in daily.items()}


@lru_cache(maxsize=32)
def get_trading_days(start: str, end: str) -> frozenset:
    """Ngày có giao dịch, suy từ các mã thanh khoản cao nhất."""
    return frozenset(day for df in fetch_many_ohlcv(list(_LIQUID_SYMBOLS), start, end).values() for day in df["time"])


def fetch_ohlcv(symbol: str, start: str, end: str, keep_no_trade: bool = False) -> pd.DataFrame:
    symbol = _display_ticker(symbol)
    return fetch_many_ohlcv([symbol], start, end, keep_no_trade).get(symbol, normalize.normalize_ohlcv(None, start, end))


def get_YFin_data_online(
    symbol: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "Current date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "Number of days to look back"],
):
    if look_back_days < 0:
        return "look_back_days phải >= 0"
    _, _, start_date, end_date = build_date_window(curr_date, look_back_days)
    symbol = _display_ticker(symbol)
    return normalize.format_ohlcv(fetch_ohlcv(symbol, start_date, end_date), symbol, start_date, end_date)


def _fetch_indices(start: str, end: str) -> dict[str, pd.DataFrame]:
    """VN-Index, VN30-Index lấy từ vnstock; lỗi thì bỏ qua, phần còn lại của báo cáo vẫn dùng được."""
    result = {}
    for symbol in _INDICES:
        try:
            from tradingagents.datasources.vnstock_client import fetch_ohlcv as fetch_vnstock
            result[symbol] = fetch_vnstock(symbol, start, end)
        except (Exception, SystemExit) as e:
            log.warning("Không lấy được %s từ vnstock: %s", symbol, e)
    return result


def _fetch_many(symbols: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    stocks = fetch_many_ohlcv([s for s in symbols if s not in _INDICES], start, end)
    return {**_fetch_indices(start, end), **stocks} if stocks else {}


def get_market_context(
    ticker: Annotated[str, "ticker symbol đang phân tích"],
    curr_date: Annotated[str, "ngày tham chiếu YYYY-mm-dd"],
) -> str:
    return normalize.format_market_context(_display_ticker(ticker), curr_date, _fetch_many)


def get_balance_sheet(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "'annual' or 'quarterly'"] = "quarterly",
):
    return _get_statement("balance", ticker, freq)


def get_cashflow(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "'annual' or 'quarterly'"] = "quarterly",
):
    return _get_statement("cashflow", ticker, freq)


def get_income_statement(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "'annual' or 'quarterly'"] = "quarterly",
):
    return _get_statement("income", ticker, freq)


def get_insider_transactions(
    ticker: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[Optional[str], "chỉ lấy giao dịch đến hết ngày này, yyyy-mm-dd"] = None,
):
    try:
        ticker_obj = yf.Ticker(_normalize_vn_ticker(ticker))
        data = ticker_obj.insider_transactions
        if curr_date and data is not None and "Start Date" in data.columns:
            data = data[pd.to_datetime(data["Start Date"]) <= pd.Timestamp(curr_date)]

        if data is None or data.empty:
            return f"Không có dữ liệu giao dịch nội bộ cho mã '{ticker}'"

        csv_string = data.to_csv()
        header = f"# Dữ liệu giao dịch nội bộ cho {ticker.upper()}\n"
        header += f"# Dữ liệu được lấy vào lúc: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        return header + csv_string

    except Exception as e:
        return f"Lỗi khi lấy dữ liệu giao dịch nội bộ cho {ticker}: {str(e)}"


def get_fundamentals(
    ticker: Annotated[str, "ticker symbol of the company"],
):
    symbol = _display_ticker(ticker)
    try:
        info = yf.Ticker(_normalize_vn_ticker(symbol)).info or {}
        today = datetime.now()
        prices = fetch_ohlcv(
            symbol, (today - timedelta(days=370)).strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d")
        )
        income = _load_statement("income", symbol, "quarter")
        balance = _load_statement("balance", symbol, "quarter")
    except Exception as e:
        return f"Lỗi khi lấy dữ liệu cơ bản cho {symbol}: {e}"
    profile = {
        "name": info.get("longName") or info.get("shortName"),
        "exchange": info.get("fullExchangeName"),
        "business": info.get("longBusinessSummary"),
        "website": info.get("website"),
        "shares": info.get("sharesOutstanding"),
    }
    return normalize.format_fundamentals(symbol, profile, prices, income, balance, "yfinance")
