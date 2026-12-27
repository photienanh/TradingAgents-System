import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(db, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("VNSTOCK_API_KEY", "")
    from tradingagents.api import main
    from tradingagents.api.routes import analysis
    from tradingagents.services.session_manager import session_manager

    async def fake_analysis(session_id, *args):
        session_manager.update(session_id, {"status": "completed", "decision": "BUY"})
        session_manager.save(session_id)

    monkeypatch.setattr(main, "trigger_if_needed", lambda: None)
    monkeypatch.setattr(main, "close_pool", lambda: None)
    monkeypatch.setattr(analysis, "trigger_if_needed", lambda: None)
    monkeypatch.setattr(analysis, "run_trading_analysis", fake_analysis)
    session_manager._sessions.clear()
    with TestClient(main.app) as test_client:
        yield test_client


def test_pages_and_health(client):
    for path in ("/", "/market", "/static/js/app.js", "/api/alpha/library",
                 "/api/alpha/signals", "/api/alpha/status", "/api/config/section-titles"):
        assert client.get(path).status_code == 200, path
    assert client.get("/health").json()["status"] == "healthy"


def test_analysis_is_persisted_and_survives_restart(client):
    from tradingagents.services.session_manager import SessionManager

    session_id = client.post("/api/analyze", json={"ticker": "FPT"}).json()["session_id"]
    assert client.get(f"/api/status/{session_id}").json()["decision"] == "BUY"

    reloaded = SessionManager()
    reloaded.load()
    assert reloaded.get(session_id)["status"] == "completed"

    assert client.delete(f"/api/sessions/{session_id}").status_code == 200
    assert client.get(f"/api/status/{session_id}").status_code == 404
    reloaded = SessionManager()
    reloaded.load()
    assert reloaded.get(session_id) is None


def test_running_session_is_marked_interrupted_after_restart(db):
    from tradingagents.database.repositories import sessions
    from tradingagents.services.session_manager import SessionManager

    sessions.save("s", {"ticker": "FPT", "status": "running"})
    SessionManager().load()
    assert sessions.load_all()["s"]["status"] == "error"


def test_delete_unknown_alpha(client):
    assert client.delete("/api/alpha/library/khong-co").status_code == 404
