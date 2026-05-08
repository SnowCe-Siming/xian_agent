"""SQLite-backed chat history store."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .config import DATA_DIR


@dataclass(frozen=True)
class MemoryMessage:
    id: int
    session_id: str
    role: str
    content: str
    created_at: str

    def to_dict(self) -> dict[str, str | int]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "role": self.role,
            "content": self.content,
            "created_at": self.created_at,
        }


class MemoryStore:
    """Persist complete chat messages for local long-term memory."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or DATA_DIR / "chat_history.sqlite3"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def add_message(self, session_id: str, role: str, content: str) -> int:
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (session_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, content, created_at),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def list_messages(self, session_id: str, limit: int = 50) -> list[MemoryMessage]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, session_id, role, content, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
        return list(reversed([_row_to_message(row) for row in rows]))

    def build_memory_context(self, session_id: str, limit: int = 12) -> str:
        messages = self.list_messages(session_id=session_id, limit=limit)
        if not messages:
            return "暂无历史对话。"
        lines = []
        for message in messages:
            role = "用户" if message.role == "user" else "助手"
            lines.append(f"[{message.created_at}] {role}：{message.content}")
        return "\n".join(lines)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_messages_created_at ON messages(created_at)")
            conn.commit()


def _row_to_message(row: sqlite3.Row) -> MemoryMessage:
    return MemoryMessage(
        id=int(row["id"]),
        session_id=str(row["session_id"]),
        role=str(row["role"]),
        content=str(row["content"]),
        created_at=str(row["created_at"]),
    )
