"""
Session Memory Manager.
Tracks conversation history per session in JSON files.
Files are created on first message and cleared after inactivity.
"""

import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

SESSION_DIR = Path("logs/sessions")
SESSION_DIR.mkdir(parents=True, exist_ok=True)
SESSION_TIMEOUT_MINUTES = 30  # clear session after 30 mins inactivity
MAX_HISTORY_TURNS = 10        # keep last 10 exchanges


class SessionMemory:
    """
    Manages conversation sessions.
    Each session has a JSON file storing conversation history.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._cleanup_thread = threading.Thread(
            target=self._cleanup_loop, daemon=True
        )
        self._cleanup_thread.start()
        logger.info("SessionMemory initialized")

    def get_or_create(self, session_id: Optional[str] = None) -> str:
        """Get existing session or create a new one. Returns session_id."""
        if not session_id:
            session_id = uuid.uuid4().hex[:16]

        session_path = self._get_path(session_id)

        with self._lock:
            if not session_path.exists():
                self._create_session(session_id, session_path)
                logger.info(f"New session created | session_id={session_id}")
            else:
                # Update last active time
                data = self._read(session_path)
                data["last_active"] = datetime.now().isoformat()
                self._write(session_path, data)

        return session_id

    def append(self, session_id: str, user_text: str, intent: str, confidence: float, bot_response: str):
        """Append a conversation turn to the session file."""
        session_path = self._get_path(session_id)

        with self._lock:
            if not session_path.exists():
                self._create_session(session_id, session_path)

            data = self._read(session_path)

            turn = {
                "turn": len(data["history"]) + 1,
                "timestamp": datetime.now().isoformat(),
                "user": user_text,
                "intent": intent,
                "confidence": round(confidence, 4),
                "bot": bot_response,
            }

            data["history"].append(turn)
            data["last_active"] = datetime.now().isoformat()
            data["turn_count"] = len(data["history"])

            # Keep only last N turns
            if len(data["history"]) > MAX_HISTORY_TURNS:
                data["history"] = data["history"][-MAX_HISTORY_TURNS:]

            self._write(session_path, data)
            logger.info(f"Session updated | session_id={session_id} | turn={turn['turn']} | intent={intent}")

    def get_history(self, session_id: str) -> List[Dict]:
        """Get conversation history for a session."""
        session_path = self._get_path(session_id)
        if not session_path.exists():
            return []
        data = self._read(session_path)
        return data.get("history", [])

    def get_context_summary(self, session_id: str) -> str:
        """
        Get a short text summary of recent conversation history.
        Used to give the response generator context.
        """
        history = self.get_history(session_id)
        if not history:
            return ""

        lines = []
        for turn in history[-3:]:  # last 3 turns only
            lines.append(f"User: {turn['user']}")
            lines.append(f"Bot: {turn['bot'][:100]}...")
        return "\n".join(lines)

    def clear_session(self, session_id: str):
        """Delete a session file."""
        session_path = self._get_path(session_id)
        with self._lock:
            if session_path.exists():
                session_path.unlink()
                logger.info(f"Session cleared | session_id={session_id}")

    def _create_session(self, session_id: str, path: Path):
        """Create a new empty session file."""
        data = {
            "session_id": session_id,
            "created_at": datetime.now().isoformat(),
            "last_active": datetime.now().isoformat(),
            "turn_count": 0,
            "history": [],
        }
        self._write(path, data)

    def _get_path(self, session_id: str) -> Path:
        return SESSION_DIR / f"{session_id}.json"

    def _read(self, path: Path) -> Dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write(self, path: Path, data: Dict):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _cleanup_loop(self):
        """Background thread — deletes inactive sessions every 5 minutes."""
        while True:
            time.sleep(300)  # check every 5 minutes
            self._cleanup_inactive()

    def _cleanup_inactive(self):
        """Delete sessions inactive for more than SESSION_TIMEOUT_MINUTES."""
        now = time.time()
        timeout_seconds = SESSION_TIMEOUT_MINUTES * 60

        for session_file in SESSION_DIR.glob("*.json"):
            try:
                modified = session_file.stat().st_mtime
                if now - modified > timeout_seconds:
                    session_file.unlink()
                    logger.info(f"Session expired and deleted | file={session_file.name}")
            except Exception as e:
                logger.warning(f"Session cleanup error: {e}")


# Singleton
_session_memory: Optional[SessionMemory] = None


def get_session_memory() -> SessionMemory:
    global _session_memory
    if _session_memory is None:
        _session_memory = SessionMemory()
    return _session_memory