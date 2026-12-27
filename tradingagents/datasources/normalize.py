"""
Định dạng chung cho mọi nguồn dữ liệu (vnstock VCI/KBS, yfinance, CafeF).
Mỗi nguồn chỉ ánh xạ dữ liệu thô sang các khoá chuẩn ở đây; phần trình bày dùng chung.

Quy ước:
- Giá, báo cáo tài chính: đồng. Chỉ số thị trường: điểm.
- Kỳ báo cáo: "2026-Q3" (quý) hoặc "2025" (năm), mới nhất đứng trước.
- Kết quả kinh doanh: chi phí ghi số dương. Lưu chuyển tiền tệ: tiền vào dương, tiền ra âm.
- Chỉ tiêu nguồn không có, hoặc định nghĩa khác: "N/A".
"""

from datetime import datetime, timedelta
from typing import Callable, Iterable, Optional

import pandas as pd

from tradingagents.datasources.utils import (
    VN30_INDUSTRIES,
    VN30_SYMBOLS,
    classify_trend,
    day_change,
    filter_window,
    format_trend_block,
)

NA = "N/A"
OHLCV_COLUMNS = ["time", "open", "high", "low", "close", "volume"]
MAX_PERIODS = {"quarter": 8, "year": 5}

BANKS = {
    "ABB", "ACB", "BAB", "BID", "BVB", "CTG", "EIB", "HDB", "KLB", "LPB", "MBB", "MSB", "NAB", "NVB",
    "OCB", "PGB", "SGB", "SHB", "SSB", "STB", "TCB", "TPB", "VAB", "VBB", "VCB", "VIB", "VPB",
}
# Công ty chứng khoán và bảo hiểm: doanh thu, giá vốn của Yahoo tính khác báo cáo gốc nên không dùng.
SECURITIES_AND_INSURERS = {
    "AAS", "AGR", "APG", "APS", "BMS", "BSI", "BVS", "CTS", "DSC", "DSE", "EVS", "FTS", "HAC", "HCM",
    "IVS", "MBS", "ORS", "PSI", "SBS", "SHS", "SSI", "TCI", "TCX", "TVB", "TVS", "VCI", "VCK", "VDS",
    "VFS", "VIG", "VIX", "VND", "VPX", "VUA", "WSS",
    "ABI", "AIC", "BHI", "BIC", "BLI", "BMI", "BVH", "MIG", "PGI", "PRE", "PTI", "PVI", "VNR",
}

STATEMENT_TITLES = {
    "income": "Báo cáo kết quả kinh doanh",
    "balance": "Bảng cân đối kế toán",
    "cashflow": "Báo cáo lưu chuyển tiền tệ",
}

_PROFIT_ROWS = [
    ("pretax_profit", "Lợi nhuận trước thuế"),
    ("tax_expense", "Chi phí thuế TNDN"),
    ("net_profit", "Lợi nhuận sau thuế"),
    ("minority_profit", "LNST của cổ đông thiểu số"),
    ("parent_net_profit", "LNST của cổ đông công ty mẹ"),
]
_EQUITY_ROWS = [
    ("total_liabilities", "Tổng nợ phải trả"),
    ("total_equity", "Vốn chủ sở hữu (gồm cổ đông thiểu số)"),
    ("minority_equity", "Lợi ích cổ đông thiểu số"),
    ("parent_equity", "Vốn chủ sở hữu của cổ đông công ty mẹ"),
    ("retained_earnings", "Lợi nhuận chưa phân phối"),
]

ROWS = {
    ("income", False): [
        ("revenue", "Doanh thu thuần"),
        ("cost_of_revenue", "Giá vốn hàng bán"),
        ("gross_profit", "Lợi nhuận gộp"),
        ("financial_income", "Doanh thu tài chính"),
        ("financial_expense", "Chi phí tài chính"),
        ("interest_expense", "Chi phí lãi vay"),
        ("sga_expense", "Chi phí bán hàng và quản lý"),
        ("operating_profit", "Lợi nhuận thuần từ hoạt động kinh doanh"),
        *_PROFIT_ROWS,
    ],
    ("income", True): [
        ("interest_income", "Thu nhập lãi"),
        ("interest_expense", "Chi phí lãi"),
        ("net_interest_income", "Thu nhập lãi thuần"),
        ("net_fee_income", "Lãi thuần từ dịch vụ"),
        ("total_operating_income", "Tổng thu nhập hoạt động"),
        ("operating_expense", "Chi phí hoạt động"),
        ("pre_provision_profit", "Lợi nhuận trước dự phòng rủi ro tín dụng"),
        ("credit_provision", "Chi phí dự phòng rủi ro tín dụng"),
        *_PROFIT_ROWS,
    ],
    ("balance", False): [
        ("current_assets", "Tài sản ngắn hạn"),
        ("cash", "Tiền và tương đương tiền"),
        ("short_term_investments", "Đầu tư tài chính ngắn hạn"),
        ("trade_receivables", "Phải thu khách hàng ngắn hạn"),
        ("inventory", "Hàng tồn kho"),
        ("long_term_assets", "Tài sản dài hạn"),
        ("total_assets", "Tổng tài sản"),
        ("current_liabilities", "Nợ ngắn hạn"),
        ("short_term_debt", "Vay ngắn hạn"),
        ("long_term_liabilities", "Nợ dài hạn"),
        ("long_term_debt", "Vay dài hạn"),
        *_EQUITY_ROWS,
    ],
    ("balance", True): [
        ("cash", "Tiền mặt, vàng bạc, đá quý"),
        ("customer_loans", "Cho vay khách hàng (sau dự phòng)"),
        ("total_assets", "Tổng tài sản"),
        ("customer_deposits", "Tiền gửi của khách hàng"),
        *_EQUITY_ROWS,
    ],
    "cashflow": [
        ("depreciation", "Khấu hao"),
        ("operating_cash_flow", "Lưu chuyển tiền thuần từ hoạt động kinh doanh"),
        ("capex", "Tiền chi mua sắm, xây dựng tài sản cố định"),
        ("free_cash_flow", "Dòng tiền tự do"),
        ("investing_cash_flow", "Lưu chuyển tiền thuần từ hoạt động đầu tư"),
        ("debt_issued", "Tiền thu từ đi vay"),
        ("debt_repaid", "Tiền trả nợ gốc vay"),
        ("dividends_paid", "Cổ tức đã trả"),
        ("financing_cash_flow", "Lưu chuyển tiền thuần từ hoạt động tài chính"),
        ("net_change_in_cash", "Lưu chuyển tiền thuần trong kỳ"),
        ("fx_effect", "Ảnh hưởng của tỷ giá"),
        ("cash_begin", "Tiền đầu kỳ"),
        ("cash_end", "Tiền cuối kỳ"),
    ],
}


def is_bank(symbol: str) -> bool:
    return symbol.upper().removesuffix(".VN") in BANKS


def is_non_bank_financial(symbol: str) -> bool:
    return symbol.upper().removesuffix(".VN") in SECURITIES_AND_INSURERS


def normalize_freq(freq: str) -> str:
    """annual/yearly/year -> "year"; còn lại (quarterly, quarter, ...) -> "quarter"."""
    return "year" if (freq or "").strip().lower()[:1] in ("a", "y") else "quarter"


def timestamp_line() -> str:
    return f"# Dữ liệu được lấy vào lúc: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"


# ---------------------------------------------------------------- Giá

def normalize_ohlcv(df: Optional[pd.DataFrame], start: str, end: str) -> pd.DataFrame:
    """Đưa bảng giá về các cột time, open, high, low, close, volume trong [start, end]."""
    if df is None or df.empty:
        return pd.DataFrame(columns=OHLCV_COLUMNS)
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    df = df.rename(columns={"date": "time"})[OHLCV_COLUMNS]
    df["time"] = pd.to_datetime(df["time"])
    if df["time"].dt.tz is not None:
        df["time"] = df["time"].dt.tz_localize(None)
    df["time"] = df["time"].dt.normalize()
    df = df.dropna()
    df = df[(df["time"] >= pd.Timestamp(start)) & (df["time"] <= pd.Timestamp(end))]
    prices = ["open", "high", "low", "close"]
    df[prices] = df[prices].astype(float).round(2)
    df["volume"] = df["volume"].astype("int64")
    return df.drop_duplicates("time", keep="last").sort_values("time").reset_index(drop=True)


def format_ohlcv(df: pd.DataFrame, symbol: str, start: str, end: str) -> str:
    if df.empty:
        return f"Không có dữ liệu giá cho {symbol.upper()} từ {start} đến {end}."
    return (
        f"# Dữ liệu cổ phiếu cho {symbol.upper()} từ {start} đến {end}\n"
        f"# Tổng số bản ghi: {len(df)}\n"
        f"{timestamp_line()}\n\n"
        + df.to_csv(index=False, date_format="%Y-%m-%d")
    )


# ---------------------------------------------------------------- Báo cáo tài chính

def _statement_rows(kind: str, symbol: str) -> list:
    return ROWS["cashflow"] if kind == "cashflow" else ROWS[(kind, is_bank(symbol))]


def _derive(kind: str, data: pd.DataFrame) -> pd.DataFrame:
    """Tính các chỉ tiêu suy ra được, cùng một công thức cho mọi nguồn."""
    def row(key):
        if key not in data.index:
            data.loc[key] = float("nan")
        return data.loc[key]

    def fill(key, value):
        data.loc[key] = row(key).fillna(value)

    if kind == "income":
        fill("net_profit", row("parent_net_profit") + row("minority_profit"))
        data.loc["minority_profit"] = row("net_profit") - row("parent_net_profit")
        data.loc["tax_expense"] = row("pretax_profit") - row("net_profit")
        data.loc["cost_of_revenue"] = row("revenue") - row("gross_profit")
        fill("total_operating_income", row("pre_provision_profit") + row("operating_expense"))
    elif kind == "balance":
        data.loc["parent_equity"] = row("total_equity") - row("minority_equity").fillna(0)
    else:
        data.loc["free_cash_flow"] = row("operating_cash_flow") + row("capex")
        # VCI ghi nhầm dòng này cho ngân hàng, nên luôn tính từ tiền đầu kỳ và cuối kỳ.
        data.loc["net_change_in_cash"] = row("cash_end") - row("cash_begin") - row("fx_effect").fillna(0)
        fill(
            "financing_cash_flow",
            row("net_change_in_cash") - row("operating_cash_flow") - row("investing_cash_flow"),
        )
    return data


def normalize_statement(kind: str, symbol: str, freq: str, data: pd.DataFrame) -> pd.DataFrame:
    """data: index là khoá chuẩn, cột là kỳ báo cáo. Trả về đủ các dòng theo thứ tự chuẩn."""
    keys = [key for key, _ in _statement_rows(kind, symbol)]
    if data is None or data.empty:
        return pd.DataFrame(index=keys)
    data = _derive(kind, data.astype(float).copy()).reindex(keys)
    # Bỏ kỳ mà nguồn chỉ có vài số lẻ.
    filled = data.notna().sum()
    data = data.loc[:, (filled > 0) & (filled >= filled.max() / 2)]
    return data[sorted(data.columns, reverse=True)[: MAX_PERIODS[freq]]]


def format_statement(kind: str, symbol: str, freq: str, data: pd.DataFrame, source: str) -> str:
    symbol = symbol.upper().removesuffix(".VN")
    title = STATEMENT_TITLES[kind]
    freq_vn = "năm" if freq == "year" else "quý"
    if data.shape[1] == 0:
        return f"Không có dữ liệu {title.lower()} theo {freq_vn} cho mã '{symbol}'"
    note = "chi phí ghi số dương" if kind == "income" else "tiền vào dương, tiền ra âm" if kind == "cashflow" else ""
    lines = [
        f"# {title} của {symbol} theo {freq_vn}",
        f"# Đơn vị: đồng{f' ({note})' if note else ''} | Nguồn: {source}",
        timestamp_line(),
        "",
        ",".join(["Chỉ tiêu", *data.columns]),
    ]
    for key, label in _statement_rows(kind, symbol):
        cells = [NA if pd.isna(v) else f"{v:.0f}" for v in data.loc[key]]
        lines.append(",".join([f'"{label}"' if "," in label else label, *cells]))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- Chỉ số cơ bản

def _trailing(income: pd.DataFrame) -> tuple[Optional[pd.Series], str]:
    """Cộng 4 quý liên tiếp gần nhất; None nếu nguồn thiếu quý."""
    periods = list(income.columns[:4])
    if len(periods) < 4:
        return None, NA
    order = [int(p[:4]) * 4 + int(p[-1]) for p in periods]
    if order != list(range(order[0], order[0] - 4, -1)):
        return None, NA
    return income[periods].sum(axis=1, min_count=4), f"4 quý đến {periods[0]}"


def format_fundamentals(
    symbol: str,
    profile: dict,
    prices: pd.DataFrame,
    income: pd.DataFrame,
    balance: pd.DataFrame,
    source: str,
) -> str:
    """income, balance: bảng theo quý đã qua normalize_statement. Chỉ số được tính tại đây cho mọi nguồn."""
    symbol = symbol.upper().removesuffix(".VN")
    if income.shape[1] == 0 and balance.shape[1] == 0 and prices.empty:
        return f"Không có dữ liệu cơ bản cho mã '{symbol}'"

    def text(value):
        value = " ".join(str(value).split()) if value is not None and not pd.isna(value) else ""
        return value or NA

    def num(value, digits=2, suffix=""):
        return NA if value is None or pd.isna(value) else f"{value:,.{digits}f}{suffix}"

    def ratio(a, b, scale=1.0):
        if a is None or b is None or pd.isna(a) or pd.isna(b) or b <= 0:
            return None
        return a / b * scale

    shares = pd.to_numeric(profile.get("shares"), errors="coerce")
    price = prices["close"].iloc[-1] if not prices.empty else None
    price_date = f" ({prices['time'].iloc[-1]:%Y-%m-%d})" if not prices.empty else ""
    market_cap = price * shares if price is not None and pd.notna(shares) else None

    ttm, ttm_label = _trailing(income)
    get_ttm = (lambda key: ttm.get(key)) if ttm is not None else (lambda key: None)
    latest = balance.iloc[:, 0] if balance.shape[1] else pd.Series(dtype=float)
    bs_label = balance.columns[0] if balance.shape[1] else NA

    parent_profit = get_ttm("parent_net_profit")
    top_line = get_ttm("total_operating_income" if is_bank(symbol) else "revenue")
    recent = prices[prices["time"] > prices["time"].iloc[-1] - pd.Timedelta(days=365)] if not prices.empty else prices

    fields = [
        ("Tên công ty", text(profile.get("name"))),
        ("Mã", symbol),
        ("Sàn", text(profile.get("exchange"))),
        ("Mô hình kinh doanh", text(profile.get("business"))),
        ("Website", text(profile.get("website"))),
        ("Cổ phiếu lưu hành", num(shares, 0)),
        (f"Giá đóng cửa{price_date}", num(price, 0, " đồng")),
        ("Vốn hóa", num(market_cap, 0, " đồng")),
        ("Cao nhất 52 tuần", num(recent["high"].max() if not recent.empty else None, 0, " đồng")),
        ("Thấp nhất 52 tuần", num(recent["low"].min() if not recent.empty else None, 0, " đồng")),
        ("Khối lượng trung bình 20 phiên", num(prices["volume"].tail(20).mean() if not prices.empty else None, 0)),
        (f"EPS ({ttm_label})", num(ratio(parent_profit, shares), 0, " đồng")),
        (f"BVPS ({bs_label})", num(ratio(latest.get("parent_equity"), shares), 0, " đồng")),
        ("P/E", num(ratio(market_cap, parent_profit))),
        ("P/B", num(ratio(market_cap, latest.get("parent_equity")))),
        ("P/S", num(ratio(market_cap, top_line))),
        (f"Biên lợi nhuận gộp ({ttm_label})", num(ratio(get_ttm("gross_profit"), get_ttm("revenue"), 100), 2, "%")),
        (f"Biên lợi nhuận ròng ({ttm_label})", num(ratio(parent_profit, top_line, 100), 2, "%")),
        (f"ROE trên vốn cuối kỳ ({ttm_label})", num(ratio(parent_profit, latest.get("parent_equity"), 100), 2, "%")),
        (f"ROA trên tài sản cuối kỳ ({ttm_label})", num(ratio(get_ttm("net_profit"), latest.get("total_assets"), 100), 2, "%")),
        (f"Nợ phải trả/Vốn chủ sở hữu ({bs_label})", num(ratio(latest.get("total_liabilities"), latest.get("total_equity")))),
    ]
    return "\n".join([
        f"# Dữ liệu cơ bản cho {symbol}",
        f"# Nguồn: {source}",
        timestamp_line(),
        "",
        *[f"- {label}: {value}" for label, value in fields],
    ])


# ---------------------------------------------------------------- Tin tức

def format_news(symbol: str, start: str, end: str, items: Iterable[dict]) -> str:
    """items: dict có title, time (datetime hoặc None), source, link, summary."""
    items = list(items)
    lines = [
        f"## Tin tức cho {symbol}, từ {start} đến {end}",
        f"# Tổng số tin: {len(items)}",
        timestamp_line(),
        "",
    ]
    for item in items:
        time = item.get("time")
        lines += [
            f"### {item.get('title') or 'Không có tiêu đề'}",
            f"- Thời gian: {time:%Y-%m-%d %H:%M}" if time is not None and pd.notna(time) else f"- Thời gian: {NA}",
            f"- Nguồn: {item.get('source') or NA}",
            f"- Link: {item.get('link') or NA}",
            f"- Tóm tắt: {item.get('summary') or NA}",
            "",
        ]
    return "\n".join(lines)


# ---------------------------------------------------------------- Bối cảnh thị trường

def format_market_context(
    ticker: str,
    curr_date: str,
    fetch: Callable[[list[str], str, str], dict[str, pd.DataFrame]],
) -> str:
    """fetch(symbols, start, end) trả về {mã: bảng giá chuẩn}; mã không lấy được thì bỏ qua."""
    windows = (("7 ngày", 7), ("30 ngày", 30))
    ticker = ticker.upper().strip()
    ref_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    start = (ref_dt - timedelta(days=30)).strftime("%Y-%m-%d")
    symbols = list(dict.fromkeys(["VNINDEX", "VN30", ticker, *VN30_SYMBOLS]))
    data = {
        symbol: df.rename(columns={"time": "date"})
        for symbol, df in fetch(symbols, start, curr_date).items()
        if not df.empty
    }
    if not data:
        return f"Không có dữ liệu bối cảnh thị trường đến ngày {curr_date}."

    def trend(symbol: str, days: int) -> str:
        return classify_trend(filter_window(data[symbol], ref_dt, days)) if symbol in data else NA

    def breadth(members: list[str], days: int) -> dict:
        groups = {"tăng": [], "giảm": [], "đi ngang": [], "lỗi": []}
        for symbol in members:
            groups.get(trend(symbol, days), groups["lỗi"]).append(symbol)
        return groups

    def counts(groups: dict) -> str:
        return f"{len(groups['tăng'])} tăng / {len(groups['giảm'])} giảm / {len(groups['đi ngang'])} đi ngang"

    lines = [
        f"# Bối cảnh thị trường – ngày tham chiếu {curr_date}",
        f"# Dữ liệu crawl: {start} → {curr_date} | Phân tích: 7 ngày và 30 ngày",
        "",
    ]
    for i, (title, symbol) in enumerate(
        (("VN-Index", "VNINDEX"), ("VN30-Index", "VN30"), (f"Ticker {ticker}", ticker)), start=1
    ):
        lines.append(f"## {i}. {title}")
        if symbol not in data:
            lines += [f"  Không lấy được dữ liệu {symbol}.", ""]
            continue
        day = day_change(data[symbol], pd.Timestamp(ref_dt))
        if day["change_pct"] is not None:
            lines.append(
                f"  Ngày {day['date']}: mở cửa {day['open']:,.2f} | đóng cửa {day['close']:,.2f} | "
                f"thay đổi {day['change_pct']:+.2f}% → **{day['status']}**"
            )
        else:
            lines.append(f"  Ngày {day['date']}: {day['status']}")
        for label, days in windows:
            lines.append(format_trend_block(filter_window(data[symbol], ref_dt, days), f"Xu hướng {label:>7}"))
        lines.append("")

    lines.append("## 4. Breadth VN30")
    vn30 = {days: breadth(VN30_SYMBOLS, days) for _, days in windows}
    for label, days in windows:
        lines.append(f"\n  ### {label} (tổng {len(VN30_SYMBOLS)} mã)")
        for name in ("tăng", "giảm", "đi ngang"):
            members = vn30[days][name]
            lines.append(f"  {name.capitalize():<8}: {len(members):>3} mã – {', '.join(members) or '–'}")
        if vn30[days]["lỗi"]:
            lines.append(f"  Không đủ dữ liệu: {', '.join(vn30[days]['lỗi'])}")
    lines.append("")

    industry = next((name for name, members in VN30_INDUSTRIES.items() if ticker in members), None)
    peers = [s for s in VN30_INDUSTRIES.get(industry, []) if s != ticker]
    peer_groups = {days: breadth(peers, days) for _, days in windows}
    if peers:
        lines.append("## 5. Đánh giá cùng nhóm ngành (VN30)")
        lines.append(f"  Ngành: {industry} | Mã cùng ngành (không gồm {ticker}): {len(peers)} mã")
        for label, days in windows:
            lines.append(f"  {label}: {counts(peer_groups[days])}")
            for name in ("tăng", "giảm", "đi ngang"):
                if peer_groups[days][name]:
                    lines.append(f"    Mã {name}: {', '.join(peer_groups[days][name])}")
            if peer_groups[days]["lỗi"]:
                lines.append(f"    Không đủ dữ liệu: {', '.join(peer_groups[days]['lỗi'])}")
        lines.append("")

    lines.append("## Tóm tắt")
    for title, symbol in (("VN-Index", "VNINDEX"), ("VN30-Index", "VN30"), (ticker, ticker)):
        lines.append(f"  {title} – 7N: {trend(symbol, 7)} | 30N: {trend(symbol, 30)}")
    for _, days in windows:
        lines.append(f"  Breadth VN30 {days}N: {counts(vn30[days])}")
    if peers:
        for _, days in windows:
            lines.append(f"  Nhóm {industry} (không gồm {ticker}) {days}N: {counts(peer_groups[days])}")
    return "\n".join(lines)
