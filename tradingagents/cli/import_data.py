"""
Nạp dữ liệu từ file vào PostgreSQL: giá dạng CSV và dữ liệu của phiên bản cũ (SQLite/JSON).

    python -m tradingagents.cli.import_data --data-dir ./data [--sessions-db ./app/data/sessions.db]

Trong --data-dir, phần nào có thì nạp phần đó:
    market_data/*.csv        cột: time, ticker, open, high, low, close, volume, industry
    alphagpt.db              lịch sử Alpha-GPT cũ
    alpha_library.json       thư viện alpha cũ
    signals/alpha_signals.csv

File nguồn chỉ được đọc. Chạy lại không tạo dữ liệu trùng; mã đã có giá trong database
được bỏ qua trừ khi thêm --overwrite-prices.
"""

import argparse
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from tradingagents.database.connection import close_pool, connection, run_migrations
from tradingagents.database.repositories import alphas, app_state, prices, sessions

log = logging.getLogger("import_data")


def _read_sqlite(path: Path, query: str) -> List[Dict[str, Any]]:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(query)]
    finally:
        conn.close()


def import_prices(folder: Path, overwrite: bool) -> None:
    with connection() as conn:
        existing = {r["symbol"] for r in conn.execute("SELECT DISTINCT symbol FROM daily_prices")}
    imported = rows = skipped = 0
    for path in sorted(folder.glob("*.csv")):
        symbol = path.stem.upper()
        if symbol in existing and not overwrite:
            skipped += 1
            continue
        df = pd.read_csv(path, float_precision="round_trip").rename(columns=str.lower)
        df["time"] = pd.to_datetime(df["time"], errors="coerce").dt.normalize()
        df = df.dropna(subset=["time", *prices.PRICE_COLUMNS, "volume"])
        df = df.drop_duplicates("time", keep="last").sort_values("time")
        if df.empty:
            log.warning("Bỏ qua %s: không có dòng hợp lệ", path.name)
            continue
        industry = df["industry"].dropna() if "industry" in df else pd.Series(dtype=object)
        prices.save_prices(symbol, df, industry=None if industry.empty else str(industry.iloc[-1]))
        imported += 1
        rows += len(df)
    log.info("Giá: nạp %d mã (%d dòng), bỏ qua %d mã đã có", imported, rows, skipped)


def import_alpha_history(path: Path) -> None:
    with connection() as conn:
        done = {
            (r["thread_id"], r["iteration"])
            for r in conn.execute("SELECT thread_id, iteration FROM alpha_hypotheses")
        }
    candidates: Dict[int, List[Dict[str, Any]]] = {}
    sota: Dict[int, List[str]] = {}
    for row in _read_sqlite(
        path,
        "SELECT a.*, b.is_sota, b.extra_json FROM alphas a"
        " LEFT JOIN backtest_results b ON b.alpha_id = a.id ORDER BY a.id",
    ):
        hypothesis_id = row["hypothesis_id"]
        alpha = json.loads(row["extra_json"] or "{}")
        alpha.update({
            "id": row["alpha_id"],
            **{k: row[k] for k in ("formula", "description", "ic_is", "ic_oos",
                                   "sharpe_oos", "return_oos", "turnover")},
        })
        candidates.setdefault(hypothesis_id, []).append(alpha)
        if row["is_sota"]:
            sota.setdefault(hypothesis_id, []).append(row["alpha_id"])

    count = 0
    for h in _read_sqlite(path, "SELECT * FROM hypotheses ORDER BY id"):
        if (h["thread_id"], h["iteration"]) in done:
            continue
        alphas.save_iteration(
            h["thread_id"], h["trading_idea"], h["hypothesis"], h["reason"], h["iteration"],
            candidates.get(h["id"], []), sota.get(h["id"], []),
            created_at=f"{h['created_at']}+00",  # SQLite datetime('now') là giờ UTC
        )
        count += 1
    log.info("Lịch sử Alpha-GPT: nạp %d giả thuyết", count)


def import_library(path: Path) -> None:
    entries = json.loads(path.read_text(encoding="utf-8"))
    added = sum(
        alphas.add_to_library(a, a.get("hypothesis") or "", a.get("saved_at")) for a in entries
    )
    log.info("Thư viện alpha: nạp %d/%d", added, len(entries))


def import_signals(path: Path) -> None:
    df = pd.read_csv(path)
    if df.empty or alphas.latest_signals():
        log.info("Tín hiệu: bỏ qua (file trống hoặc database đã có)")
        return
    rows = df.astype(object).where(df.notna(), None).to_dict("records")
    alphas.save_signals(pd.to_datetime(df["as_of"]).max().date(), rows)
    log.info("Tín hiệu: nạp %d mã", len(rows))


def import_sessions(path: Path) -> None:
    existing = sessions.load_all()
    count = 0
    for row in _read_sqlite(path, "SELECT session_id, payload FROM analysis_sessions"):
        if row["session_id"] not in existing:
            sessions.save(row["session_id"], json.loads(row["payload"]))
            count += 1
    for row in _read_sqlite(path, "SELECT state_key, payload FROM app_state"):
        if app_state.get_state(row["state_key"]) is None:
            app_state.set_state(row["state_key"], json.loads(row["payload"]))
    log.info("Phiên phân tích: nạp %d", count)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--sessions-db", type=Path, default=Path("app/data/sessions.db"))
    parser.add_argument("--overwrite-prices", action="store_true",
                        help="Thay giá trong database bằng giá trong CSV")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    run_migrations()
    steps = [
        (args.data_dir / "market_data", lambda p: import_prices(p, args.overwrite_prices)),
        (args.data_dir / "alphagpt.db", import_alpha_history),
        (args.data_dir / "alpha_library.json", import_library),
        (args.data_dir / "signals" / "alpha_signals.csv", import_signals),
        (args.sessions_db, import_sessions),
    ]
    try:
        for path, step in steps:
            if path.exists():
                step(path)
            else:
                log.info("Không có %s, bỏ qua", path)
    finally:
        close_pool()


if __name__ == "__main__":
    main()
