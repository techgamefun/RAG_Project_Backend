import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Connection, Engine, RowMapping, URL


class ConversationNotFound(KeyError):
    pass


class ConversationStore:
    def __init__(self, database_url: str | None, sqlite_path: Path) -> None:
        self.sqlite_path = sqlite_path
        if database_url:
            self.engine: Engine = create_engine(
                database_url,
                pool_pre_ping=True,
                hide_parameters=True,
            )
        else:
            self.engine = create_engine(
                URL.create("sqlite", database=str(sqlite_path)),
                connect_args={"check_same_thread": False},
                hide_parameters=True,
            )

    def initialize(self) -> None:
        if self.engine.dialect.name == "sqlite":
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with self.engine.begin() as connection:
            connection.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS conversations (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        message_count INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
            )
            connection.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS chat_messages (
                        id TEXT PRIMARY KEY,
                        conversation_id TEXT NOT NULL,
                        position INTEGER NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        sources TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (conversation_id)
                            REFERENCES conversations (id) ON DELETE CASCADE
                    )
                    """
                )
            )
        conversation_columns = {
            column["name"]
            for column in inspect(self.engine).get_columns("conversations")
        }
        message_columns = {
            column["name"]
            for column in inspect(self.engine).get_columns("chat_messages")
        }
        with self.engine.begin() as connection:
            if "message_count" not in conversation_columns:
                connection.execute(
                    text(
                        "ALTER TABLE conversations ADD COLUMN "
                        "message_count INTEGER NOT NULL DEFAULT 0"
                    )
                )
            if "position" not in message_columns:
                connection.execute(
                    text(
                        "ALTER TABLE chat_messages ADD COLUMN "
                        "position INTEGER NOT NULL DEFAULT 0"
                    )
                )
            connection.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation "
                    "ON chat_messages (conversation_id, position)"
                )
            )
            connection.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_conversations_updated "
                    "ON conversations (updated_at)"
                )
            )

    def close(self) -> None:
        self.engine.dispose()

    def list_conversations(self, limit: int, offset: int) -> list[dict[str, str]]:
        with self.engine.connect() as connection:
            rows = (
                connection.execute(
                    text(
                        """
                        SELECT id, title, created_at, updated_at
                        FROM conversations
                        ORDER BY updated_at DESC, id
                        LIMIT :limit OFFSET :offset
                        """
                    ),
                    {"limit": limit, "offset": offset},
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]

    def get_messages(
        self, conversation_id: str, limit: int | None = None
    ) -> list[dict[str, Any]]:
        with self.engine.connect() as connection:
            if not self._conversation_exists(connection, conversation_id):
                raise ConversationNotFound(conversation_id)
            query = """
                SELECT id, role, content, sources, created_at
                FROM chat_messages
                WHERE conversation_id = :conversation_id
                ORDER BY position DESC, created_at DESC, id DESC
            """
            values: dict[str, Any] = {"conversation_id": conversation_id}
            if limit is not None:
                query += " LIMIT :limit"
                values["limit"] = limit
            rows = connection.execute(text(query), values).mappings().all()
        return [self._message(row) for row in reversed(rows)]

    def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    text(
                        """
                        SELECT id, title, created_at, updated_at
                        FROM conversations WHERE id = :id
                        """
                    ),
                    {"id": conversation_id},
                )
                .mappings()
                .first()
            )
        if row is None:
            raise ConversationNotFound(conversation_id)
        return {
            **dict(row),
            "messages": self.get_messages(conversation_id),
        }

    def delete_conversation(self, conversation_id: str) -> None:
        with self.engine.begin() as connection:
            if not self._conversation_exists(connection, conversation_id):
                raise ConversationNotFound(conversation_id)
            connection.execute(
                text("DELETE FROM chat_messages WHERE conversation_id = :id"),
                {"id": conversation_id},
            )
            connection.execute(
                text("DELETE FROM conversations WHERE id = :id"),
                {"id": conversation_id},
            )

    def rename_conversation(self, conversation_id: str, title: str) -> dict[str, str]:
        with self.engine.begin() as connection:
            row = (
                connection.execute(
                    text(
                        """
                        UPDATE conversations
                        SET title = :title, updated_at = :updated_at
                        WHERE id = :id
                        RETURNING id, title, created_at, updated_at
                        """
                    ),
                    {
                        "id": conversation_id,
                        "title": title,
                        "updated_at": self._now(),
                    },
                )
                .mappings()
                .first()
            )
        if row is None:
            raise ConversationNotFound(conversation_id)
        return dict(row)

    def save_exchange(
        self,
        conversation_id: str | None,
        question: str,
        answer: str,
        sources: list[dict[str, Any]],
    ) -> str:
        user_created_at = self._now()
        assistant_created_at = (
            datetime.fromisoformat(user_created_at) + timedelta(microseconds=1)
        ).isoformat()
        active_id = conversation_id or str(uuid.uuid4())
        with self.engine.begin() as connection:
            if conversation_id is None:
                connection.execute(
                    text(
                        """
                        INSERT INTO conversations
                            (id, title, created_at, updated_at, message_count)
                        VALUES (:id, :title, :created_at, :updated_at, 0)
                        """
                    ),
                    {
                        "id": active_id,
                        "title": self._title(question),
                        "created_at": user_created_at,
                        "updated_at": user_created_at,
                    },
                )
            elif not self._conversation_exists(connection, active_id):
                raise ConversationNotFound(active_id)

            result = connection.execute(
                text(
                    """
                    UPDATE conversations
                    SET title = CASE WHEN title = 'New chat' THEN :title ELSE title END,
                        updated_at = :updated_at,
                        message_count = message_count + 2
                    WHERE id = :id
                    RETURNING message_count
                    """
                ),
                {
                    "id": active_id,
                    "title": self._title(question),
                    "updated_at": assistant_created_at,
                },
            )
            last_position = result.scalar_one()
            connection.execute(
                text(
                    """
                    INSERT INTO chat_messages
                        (id, conversation_id, position, role, content, sources, created_at)
                    VALUES
                        (:user_id, :conversation_id, :user_position, 'user',
                         :question, '[]', :user_created_at),
                        (:assistant_id, :conversation_id, :assistant_position,
                         'assistant', :answer, :sources, :assistant_created_at)
                    """
                ),
                {
                    "user_id": str(uuid.uuid4()),
                    "assistant_id": str(uuid.uuid4()),
                    "conversation_id": active_id,
                    "user_position": last_position - 1,
                    "assistant_position": last_position,
                    "question": question,
                    "answer": answer,
                    "sources": json.dumps(sources),
                    "user_created_at": user_created_at,
                    "assistant_created_at": assistant_created_at,
                },
            )
        return active_id

    @staticmethod
    def _conversation_exists(connection: Connection, conversation_id: str) -> bool:
        return (
            connection.execute(
                text("SELECT 1 FROM conversations WHERE id = :id"),
                {"id": conversation_id},
            ).first()
            is not None
        )

    @staticmethod
    def _message(row: RowMapping) -> dict[str, Any]:
        return {
            "id": row["id"],
            "role": row["role"],
            "content": row["content"],
            "sources": json.loads(row["sources"]),
            "created_at": row["created_at"],
        }

    @staticmethod
    def _title(question: str) -> str:
        title = " ".join(question.split())
        return title[:77] + "..." if len(title) > 80 else title

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
