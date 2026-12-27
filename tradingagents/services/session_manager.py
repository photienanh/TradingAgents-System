"""Phiên phân tích: giữ trong bộ nhớ khi đang chạy, lưu xuống PostgreSQL khi gọi save()."""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

from tradingagents.database.repositories import sessions as sessions_repo
from tradingagents.services.session_serialization import build_persistable_session

logger = logging.getLogger(__name__)


class SessionManager:
    """Dict phiên phân tích an toàn với nhiều thread."""

    def __init__(self) -> None:
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()

    def load(self) -> None:
        """Nạp phiên đã lưu; phiên đang chạy dở lúc server tắt được đánh dấu lỗi."""
        for session_id, data in sessions_repo.load_all().items():
            interrupted = data.get("status") in {"initializing", "running"}
            if interrupted:
                data["status"] = "error"
                data["error"] = "Session interrupted because server restarted"
            with self._lock:
                self._sessions[session_id] = data
            if interrupted:
                self.save(session_id)

    def save(self, session_id: str) -> None:
        # Giữ lock để không ghi lại phiên vừa bị xoá ở thread khác.
        with self._lock:
            data = self._sessions.get(session_id)
            if data is not None:
                sessions_repo.save(session_id, build_persistable_session(data))

    def set(self, session_id: str, data: Dict[str, Any]) -> None:
        with self._lock:
            self._sessions[session_id] = data

    def get(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._sessions.get(session_id)

    def get_field(self, session_id: str, field: str, default: Any = None) -> Any:
        with self._lock:
            return self._sessions.get(session_id, {}).get(field, default)

    def update(self, session_id: str, updates: Dict[str, Any]) -> bool:
        """Cập nhật một phần session. Trả về False nếu session không tồn tại."""
        with self._lock:
            if session_id not in self._sessions:
                return False
            self._sessions[session_id].update(updates)
            return True

    def delete(self, session_id: str) -> bool:
        with self._lock:
            if session_id not in self._sessions:
                return False
            sessions_repo.delete(session_id)
            del self._sessions[session_id]
            return True

    def all_items(self) -> List[Tuple[str, Dict[str, Any]]]:
        with self._lock:
            return list(self._sessions.items())


session_manager = SessionManager()
