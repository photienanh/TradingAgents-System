from datetime import date

import pandas as pd

from tradingagents.database.connection import connection, run_migrations
from tradingagents.database.repositories import alphas, app_state, prices, sessions


def price_frame(days, close=100.0, volume=1000):
    frame = pd.DataFrame({"time": pd.to_datetime(days)})
    for column in ("open", "high", "low", "close"):
        frame[column] = close
    frame["volume"] = volume
    return frame


def test_migrations_are_idempotent(db):
    run_migrations()
    with connection() as conn:
        rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
    assert [r["version"] for r in rows] == ["0001_initial", "0002_alpha_metrics"]


def test_save_prices_replaces_history_and_keeps_industry(db):
    prices.save_prices("fpt", price_frame(["2026-01-05", "2026-01-06"]), industry="Phần mềm")
    prices.save_prices("FPT", price_frame(["2026-01-06", "2026-01-07"], close=41846.11))

    stored = prices.load_prices("FPT")
    assert list(stored["time"].dt.strftime("%Y-%m-%d")) == ["2026-01-06", "2026-01-07"]
    assert set(stored["close"]) == {41846.11}
    assert set(stored["industry"]) == {"Phần mềm"}


def test_traded_value_survives_updates_without_it(db):
    first = price_frame(["2026-01-05", "2026-01-06"]).assign(value=[5e9, 6e9])
    prices.save_prices("FPT", first)
    prices.save_prices("FPT", price_frame(["2026-01-05", "2026-01-06", "2026-01-07"], close=90.0))
    stored = prices.load_prices("FPT")
    assert set(stored["close"]) == {90.0}
    assert stored["value"].iloc[:2].tolist() == [5e9, 6e9] and pd.isna(stored["value"].iloc[2])


def test_load_prices_for_unknown_ticker_is_empty(db):
    assert prices.load_prices("XXX").empty


def test_session_payload_with_nan_and_nul(db):
    payload = {"ticker": "HPG", "status": "completed", "created_at": "2026-01-05T09:00:00",
               "report": "tin\x00tức", "score": float("nan")}
    sessions.save("s1", payload)
    sessions.save("s1", {**payload, "status": "error"})

    stored = sessions.load_all()["s1"]
    assert (stored["status"], stored["report"], stored["score"]) == ("error", "tintức", None)
    sessions.delete("s1")
    assert sessions.load_all() == {}


def test_app_state(db):
    assert app_state.get_state("day") is None
    app_state.set_state("day", "2026-01-05")
    app_state.set_state("day", "2026-01-06")
    assert app_state.get_state("day") == "2026-01-06"


def test_library_rejects_duplicate_formula(db):
    assert alphas.add_to_library({"id": "a1", "formula": "alpha = rank(x)", "ic_oos": 0.03})
    assert not alphas.add_to_library({"id": "a2", "formula": "alpha =  RANK(x)"})
    assert not alphas.add_to_library({"id": "a3", "formula": ""})
    assert [a["id"] for a in alphas.list_library()] == ["a1"]
    assert alphas.delete_from_library("a1") == 1


def test_save_iteration_marks_sota(db):
    alphas.save_iteration(
        "t", "idea", "h", "r", 1,
        [{"id": "a", "formula": "f", "ir_val": 0.9, "metric_version": 2, "weak_reason": "x"},
         {"id": "b"}], ["a"],
    )
    with connection() as conn:
        rows = conn.execute(
            "SELECT alpha_id, is_sota, ir_val, metric_version, details FROM alpha_candidates ORDER BY id"
        ).fetchall()
    assert [(r["alpha_id"], r["is_sota"]) for r in rows] == [("a", True), ("b", False)]
    assert [(r["ir_val"], r["metric_version"]) for r in rows] == [(0.9, 2), (None, 1)]
    assert rows[0]["details"] == {"weak_reason": "x"}


def test_latest_signals_returns_newest_day_only(db):
    signal = {"ticker": "FPT", "enabled": True, "side": "buy", "signal_today": 1.0, "percentile": 1.0,
              "as_of": "2026-01-05T09:00:00"}
    alphas.save_signals(date(2026, 1, 5), [signal, {**signal, "ticker": "HPG"}])
    alphas.save_signals(date(2026, 1, 6), [{**signal, "side": "avoid"}])
    assert [(s["ticker"], s["side"]) for s in alphas.latest_signals()] == [("FPT", "avoid")]


def test_knowledge_sync_and_search(db, monkeypatch):
    from tradingagents.alpha.knowledge import retriever

    kb = [{"id": "x", "formula": "fx", "description": "x"},
          {"id": "y", "formula": "fy", "description": "y"}]

    def embed(texts):
        return [[1.0 if "fx" in t else 0.0, 1.0 if "fy" in t else 0.0] + [0.1] * 382
                for t in texts]

    monkeypatch.setattr(retriever, "ALPHA_KB", kb)
    monkeypatch.setattr(retriever, "_embed", embed)
    assert [a["id"] for a in retriever.retrieve_similar_alphas("fy", top_k=2)] == ["y", "x"]

    # Alpha mới trong thư viện được tìm thấy ngay; alpha đã bỏ thì biến mất
    alphas.add_to_library({"id": "lib", "formula": "fx fy"})
    monkeypatch.setattr(retriever, "ALPHA_KB", kb[:1])
    found = retriever.retrieve_similar_alphas("fx fy", top_k=5)
    assert [a["id"] for a in found] == ["lib", "x"]
