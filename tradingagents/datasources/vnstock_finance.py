from typing import Annotated
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import logging
import re

import pandas as pd

from tradingagents.datasources import normalize
from tradingagents.datasources.utils import build_date_window
from tradingagents.datasources.vnstock_client import (
    Company, Finance, Listing, RateLimitExceeded, fetch_ohlcv,
)

log = logging.getLogger(__name__)

_FINANCE_METHODS = {"income": "income_statement", "balance": "balance_sheet", "cashflow": "cash_flow"}

# khoá chuẩn -> (dấu, các nhóm item_id thử lần lượt; trong một nhóm thì cộng lại)
_VCI_ITEMS = {
    "income": {
        "revenue": (1, [["net_sales"], ["net_sales_from_insurance_business"]]),
        "gross_profit": (1, [["gross_profit"], ["gross_insurance_operating_profit"]]),
        "financial_income": (1, [["financial_income"]]),
        "financial_expense": (-1, [["financial_expenses"]]),
        "interest_expense": (-1, [["in_which_interest_expenses"], ["interest_and_similar_expenses"]]),
        "sga_expense": (-1, [
            ["selling_expenses", "general_and_admin_expenses"],
            ["selling_expenses", "general_and_administrative_expenses"],
        ]),
        "operating_profit": (1, [["operating_profit_loss"]]),
        "interest_income": (1, [["interest_and_similar_income"]]),
        "net_interest_income": (1, [["net_interest_income"]]),
        "net_fee_income": (1, [["net_fee_and_commission_income"]]),
        "total_operating_income": (1, [["total_operating_income"]]),
        "operating_expense": (-1, [["general_and_admin_expenses"]]),
        "pre_provision_profit": (1, [["net_operating_profit_before_allowance_for_credit_loss"]]),
        "credit_provision": (-1, [["provision_for_credit_losses"]]),
        "pretax_profit": (1, [["net_accounting_profit_loss_before_tax"], ["profit_before_tax"]]),
        "net_profit": (1, [["net_profit_loss_after_tax"]]),
        "minority_profit": (1, [["minority_interests"], ["minority_interest"]]),
        "parent_net_profit": (1, [
            ["attributable_to_parent_company"], ["net_profit_attributable_to_shareholders_of_the_group"],
        ]),
    },
    "balance": {
        "current_assets": (1, [["current_assets"]]),
        "cash": (1, [["cash_and_cash_equivalents"], ["cash_and_precious_metals"]]),
        "short_term_investments": (1, [["short_term_investments"]]),
        "trade_receivables": (1, [["trade_accounts_receivable"]]),
        "inventory": (1, [["inventories_net"], ["inventories"]]),
        "long_term_assets": (1, [["long_term_assets"]]),
        "total_assets": (1, [["total_assets"]]),
        "current_liabilities": (1, [["current_liabilities"]]),
        "short_term_debt": (1, [["short_term_borrowings"]]),
        "long_term_liabilities": (1, [["long_term_liabilities"], ["long_term_borrowings_and_liabilities"]]),
        "long_term_debt": (1, [["long_term_borrowings"]]),
        "customer_loans": (1, [["loans_and_advances_to_customers_net"]]),
        "customer_deposits": (1, [["deposits_from_customers"]]),
        "total_liabilities": (1, [["liabilities"], ["total_liabilities"]]),
        "total_equity": (1, [["owners_equity"]]),
        "minority_equity": (1, [["minority_interests"], ["minority_interest"]]),
        "retained_earnings": (1, [["undistributed_earnings"], ["retained_earnings"]]),
    },
    "cashflow": {
        "depreciation": (1, [["depreciation_and_amortization"]]),
        "operating_cash_flow": (1, [
            ["net_cash_inflows_outflows_from_operating_activities"], ["net_cash_from_operating_activities"],
        ]),
        "capex": (1, [["purchases_of_fixed_assets_and_other_long_term_assets"]]),
        "investing_cash_flow": (1, [
            ["net_cash_inflows_outflows_from_investing_activities"], ["net_cash_from_investing_activities"],
        ]),
        "debt_issued": (1, [["proceeds_from_loans"], ["proceeds_from_borrowings"]]),
        "debt_repaid": (1, [["repayment_of_loans"], ["repayment_of_borrowings"]]),
        "dividends_paid": (1, [["dividends_paid"]]),
        "financing_cash_flow": (1, [["net_cash_inflows_outflows_from_financing_activities"]]),
        "fx_effect": (1, [["effect_of_foreign_exchange_differences"]]),
        "cash_begin": (1, [["cash_and_cash_equivalents_at_the_beginning_of_period"]]),
        "cash_end": (1, [
            ["cash_and_cash_equivalents_at_the_end_of_period"], ["cash_and_cash_equivalents_at_end_of_the_period"],
        ]),
    },
}

# KBS ghi chi phí bằng số dương sẵn nên không cần đổi dấu. KBS không có bảng cân đối kế toán.
_KBS_ITEMS = {
    "income": {
        "revenue": (1, [["revenue"]]),
        "gross_profit": (1, [["gross_profit"]]),
        "financial_income": (1, [["financial_income"]]),
        "financial_expense": (1, [["finance_expenses"]]),
        "interest_expense": (1, [["of_which_interest_expense"], ["interest_expense_and_similar_expenses"]]),
        "sga_expense": (1, [["selling_expenses", "admin_expenses"]]),
        "operating_profit": (1, [["operating_profit"]]),
        "interest_income": (1, [["interest_income_and_similar_income"]]),
        "net_interest_income": (1, [["net_interest_income"]]),
        "net_fee_income": (1, [["net_fee_and_commission_income"]]),
        "operating_expense": (1, [["operating_expenses"]]),
        "pre_provision_profit": (1, [["operating_profit_before_provision_for_credit_losses"]]),
        "credit_provision": (1, [["provision_for_credit_losses"]]),
        "pretax_profit": (1, [["profit_before_tax"]]),
        "net_profit": (1, [["net_profit"]]),
        "minority_profit": (1, [["minority_interest"]]),
        "parent_net_profit": (1, [
            ["profit_after_tax_for_shareholders_of_parent_company"],
            ["net_profit_atttributable_to_the_equity_holders_of_the_bank"],  # KBS viết sai chính tả
        ]),
    },
    "balance": {},
    "cashflow": {
        "depreciation": (1, [["depreciation_of_fixed_assets_and_investment_properties"]]),
        "operating_cash_flow": (1, [["operating_cash_flow"]]),
        "capex": (1, [
            ["payment_for_fixed_assets_constructions_and_other_long_term_assets"], ["purchase_of_fixed_assets"],
        ]),
        "investing_cash_flow": (1, [["investing_cash_flow"]]),
        "debt_issued": (1, [["proceeds_from_borrowings"]]),
        "debt_repaid": (1, [["principal_repayments"]]),
        "dividends_paid": (1, [["dividends_paid_profits_distributed_to_owners"]]),
        "financing_cash_flow": (1, [["financing_cash_flow"]]),
        "fx_effect": (1, [["exchange_difference_due_to_re_valuation_of_ending_balances"]]),
        "cash_begin": (1, [["cash_and_cash_equivalents_at_beginning_of_the_period"]]),
        "cash_end": (1, [["cash_and_cash_equivalents_at_end_of_the_period"]]),
    },
}


def _map_items(raw: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Chuyển bảng thô (item_id + các cột kỳ) sang bảng khoá chuẩn x kỳ."""
    if raw is None or raw.empty or "item_id" not in raw.columns:
        return pd.DataFrame()
    period_cols = [c for c in raw.columns if re.fullmatch(r"\d{4}(-Q[1-4]|-Năm)?", str(c))]
    table = raw[period_cols].apply(pd.to_numeric, errors="coerce")
    table.columns = [str(c).removesuffix("-Năm") for c in period_cols]
    # item_id trùng: dòng đầu là dòng tổng. Riêng "revenue" của KBS, dòng sau mới là doanh thu thuần.
    rows = {}
    for item_id, (_, row) in zip(raw["item_id"], table.iterrows()):
        if item_id not in rows or item_id == "revenue":
            rows[item_id] = row

    data = {}
    for key, (sign, groups) in mapping.items():
        for group in groups:
            found = [rows[i] for i in group if i in rows]
            if len(found) == len(group):
                data[key] = sum(found) * sign
                break
    return pd.DataFrame(data).T


def _load_statement(kind: str, symbol: str, freq: str) -> tuple[pd.DataFrame, str]:
    """
    VCI trước. KBS chỉ dùng cho số liệu năm vì nhãn quý của KBS (qua vnstock 4.0.3) bị gán sai kỳ:
    cột "2026-Q3" thực chất là số của quý khác.
    """
    sources = [("VCI", _VCI_ITEMS)]
    if freq == "year" and _KBS_ITEMS[kind]:
        sources.append(("KBS", _KBS_ITEMS))

    data, error = pd.DataFrame(), None
    for source, items in sources:
        try:
            raw = getattr(Finance(symbol=symbol, source=source), _FINANCE_METHODS[kind])(period=freq)
            data = normalize.normalize_statement(kind, symbol, freq, _map_items(raw, items[kind]))
        except RateLimitExceeded:
            raise  # để route_to_vendor chuyển sang yfinance
        except Exception as e:
            log.warning("vnstock/%s lỗi khi lấy %s của %s: %s", source, kind, symbol, e)
            error = e
            continue
        if data.shape[1]:
            return data, f"vnstock/{source}"
    if error is not None:
        raise error
    return data, "vnstock"


def _get_statement(kind: str, symbol: str, freq: str) -> str:
    symbol, freq = symbol.upper().strip(), normalize.normalize_freq(freq)
    try:
        data, source = _load_statement(kind, symbol, freq)
    except RateLimitExceeded:
        raise
    except Exception as e:
        return f"Lỗi khi lấy {normalize.STATEMENT_TITLES[kind].lower()} cho {symbol}: {e}"
    return normalize.format_statement(kind, symbol, freq, data, source)


def get_stock_data(
    symbol: Annotated[str, "ticker symbol"],
    curr_date: Annotated[str, "current date for historical data, yyyy-mm-dd"],
    look_back_days: Annotated[int, "number of days to look back"],
):
    if look_back_days < 0:
        return "look_back_days phải >= 0"
    symbol = symbol.upper()
    _, _, start_date, end_date = build_date_window(curr_date, look_back_days)
    try:
        data = fetch_ohlcv(symbol, start_date, end_date)
    except ValueError:
        return f"Không tìm thấy mã cổ phiếu {symbol}."
    return normalize.format_ohlcv(data, symbol, start_date, end_date)


def _fetch_many(symbols: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    result = {}
    for symbol in symbols:
        try:
            result[symbol] = fetch_ohlcv(symbol, start, end)
        except RateLimitExceeded:
            raise  # để route_to_vendor chuyển sang yfinance
        except Exception as e:
            log.warning("[get_market_context] Lỗi khi lấy dữ liệu %s: %s", symbol, e)
    return result


def get_market_context(
    ticker: Annotated[str, "ticker symbol đang phân tích"],
    curr_date: Annotated[str, "ngày tham chiếu YYYY-mm-dd"],
) -> str:
    return normalize.format_market_context(ticker, curr_date, _fetch_many)


def get_balance_sheet(
    symbol: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "'annual' or 'quarterly'"] = "quarterly",
):
    return _get_statement("balance", symbol, freq)


def get_cashflow(
    symbol: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "'annual' or 'quarterly'"] = "quarterly",
):
    return _get_statement("cashflow", symbol, freq)


def get_income_statement(
    symbol: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "'annual' or 'quarterly'"] = "quarterly",
):
    return _get_statement("income", symbol, freq)


def _get_profile(symbol: str) -> dict:
    profile = {}
    try:
        overview = Company(symbol=symbol, source="KBS").overview()
        if overview is not None and not overview.empty:
            row = overview.iloc[0]
            profile = {
                "exchange": row.get("exchange"),
                "business": row.get("business_model"),
                "website": row.get("website"),
                "shares": row.get("outstanding_shares"),
            }
        listing = Listing(source="KBS").all_symbols()
        names = listing.loc[listing["symbol"].astype(str).str.upper() == symbol, "organ_name"]
        if not names.empty:
            profile["name"] = names.iloc[0]
    except RateLimitExceeded:
        raise
    except Exception as e:
        log.warning("Không lấy đủ thông tin công ty %s từ KBS: %s", symbol, e)
    return profile


def get_fundamentals(
    symbol: Annotated[str, "ticker symbol of the company"],
):
    symbol = symbol.upper().strip()
    try:
        today = datetime.now()
        prices = fetch_ohlcv(
            symbol, (today - timedelta(days=370)).strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d")
        )
        income, _ = _load_statement("income", symbol, "quarter")
        balance, _ = _load_statement("balance", symbol, "quarter")
        profile = _get_profile(symbol)
    except RateLimitExceeded:
        raise
    except Exception as e:
        return f"Lỗi khi lấy dữ liệu cơ bản cho {symbol}: {e}"
    return normalize.format_fundamentals(symbol, profile, prices, income, balance, "vnstock")


def _clean_news_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _pick_news_timestamp(df: pd.DataFrame) -> pd.Series:
    for col in ["public_date", "created_at", "updated_at"]:
        if col not in df.columns:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().any():
            ts = pd.to_datetime(numeric, unit="ms", errors="coerce")
            if ts.notna().any():
                return ts
        ts = pd.to_datetime(df[col], errors="coerce")
        if ts.notna().any():
            return ts
    return pd.to_datetime(pd.Series([None] * len(df)), errors="coerce")


def _vci_news(symbol: str) -> list[dict]:
    df = Company(symbol=symbol, source="VCI").news()
    if df is None or df.empty:
        return []
    return [
        {
            "title": _clean_news_text(row.get("news_title")),
            "time": time,
            "source": "vnstock/VCI",
            "link": _clean_news_text(row.get("news_source_link")),
            "summary": next(filter(None, (
                _clean_news_text(row.get(c)) for c in ("news_sub_title", "news_short_content", "news_full_content")
            )), ""),
        }
        for (_, row), time in zip(df.iterrows(), _pick_news_timestamp(df))
    ]


def _kbs_news(symbol: str) -> list[dict]:
    df = Company(symbol=symbol, source="KBS").news()
    if df is None or df.empty:
        return []
    return [
        {
            "title": _clean_news_text(row.get("title")),
            "time": pd.to_datetime(row.get("publish_time"), errors="coerce"),
            "source": "vnstock/KBS",
            "link": "",  # KBS chỉ trả đường dẫn tương đối, không rõ tên miền
            "summary": _clean_news_text(row.get("head")),
        }
        for _, row in df.iterrows()
    ]


def get_news(
    ticker: Annotated[str, "ticker symbol of the company"],
    curr_date: Annotated[str, "Current trading date in yyyy-mm-dd format"],
    look_back_days: Annotated[int, "Number of days to look back"] = 30,
) -> str:
    try:
        end_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    except ValueError:
        return "Định dạng ngày không hợp lệ. Vui lòng dùng yyyy-mm-dd."

    start_dt = end_dt - relativedelta(days=max(look_back_days, 30))
    symbol = ticker.upper().strip()

    items, errors = [], []
    for load in (_vci_news, _kbs_news):
        try:
            items += load(symbol)
        except Exception as e:
            errors.append(e)
    if len(errors) == 2:
        return f"Lỗi khi lấy tin tức vnstock cho {symbol}: {errors[0]}"

    unique = {}
    for item in items:
        if pd.notna(item["time"]) and start_dt <= item["time"] < end_dt + timedelta(days=1):
            if len(item["summary"]) > 600:
                item["summary"] = item["summary"][:600].rstrip() + "..."
            unique.setdefault(item["title"].lower(), item)
    start_date = start_dt.strftime("%Y-%m-%d")
    if not unique:
        return f"Không có tin tức cho mã '{symbol}' từ {start_date} đến {curr_date}."

    newest = sorted(unique.values(), key=lambda x: x["time"], reverse=True)[:30]
    return normalize.format_news(symbol, start_date, curr_date, newest)
