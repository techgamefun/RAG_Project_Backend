from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import URL, Engine


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    filename: str
    content_type: str | None
    storage_backend: str
    storage_key: str
    status: str
    documents_indexed: int
    created_at: str
    updated_at: str
    error_message: str | None = None


class DocumentRegistry:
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
                    CREATE TABLE IF NOT EXISTS documents (
                        id TEXT PRIMARY KEY,
                        filename TEXT NOT NULL,
                        content_type TEXT,
                        file_path TEXT,
                        storage_backend TEXT NOT NULL DEFAULT 'local',
                        storage_key TEXT,
                        status TEXT NOT NULL,
                        documents_indexed INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        error_message TEXT
                    )
                    """
                )
            )
            connection.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_documents_created_at "
                    "ON documents (created_at)"
                )
            )
        columns = {
            column["name"] for column in inspect(self.engine).get_columns("documents")
        }
        with self.engine.begin() as connection:
            if "file_path" not in columns:
                connection.execute(
                    text("ALTER TABLE documents ADD COLUMN file_path TEXT")
                )
            if "storage_backend" not in columns:
                connection.execute(
                    text(
                        "ALTER TABLE documents ADD COLUMN "
                        "storage_backend TEXT NOT NULL DEFAULT 'local'"
                    )
                )
            if "storage_key" not in columns:
                connection.execute(
                    text("ALTER TABLE documents ADD COLUMN storage_key TEXT")
                )
            connection.execute(
                text(
                    """
                    UPDATE documents SET storage_key = file_path
                    WHERE storage_key IS NULL AND file_path IS NOT NULL
                    """
                )
            )

    def close(self) -> None:
        self.engine.dispose()

    def create(self, record: DocumentRecord) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO documents (
                        id, filename, content_type, file_path, storage_backend,
                        storage_key, status, documents_indexed, created_at,
                        updated_at, error_message
                    ) VALUES (
                        :id, :filename, :content_type, :file_path, :storage_backend,
                        :storage_key, :status, :documents_indexed, :created_at,
                        :updated_at, :error_message
                    )
                    """
                ),
                {
                    "id": record.id,
                    "filename": record.filename,
                    "content_type": record.content_type,
                    "file_path": record.storage_key,
                    "storage_backend": record.storage_backend,
                    "storage_key": record.storage_key,
                    "status": record.status,
                    "documents_indexed": record.documents_indexed,
                    "created_at": record.created_at,
                    "updated_at": record.updated_at,
                    "error_message": record.error_message,
                },
            )

    def get(self, document_id: str) -> DocumentRecord | None:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    text("SELECT * FROM documents WHERE id = :id"),
                    {"id": document_id},
                )
                .mappings()
                .first()
            )
        return self._record(row) if row else None

    def list(self, limit: int, offset: int) -> list[DocumentRecord]:
        with self.engine.connect() as connection:
            rows = (
                connection.execute(
                    text(
                        """
                        SELECT * FROM documents
                        ORDER BY created_at DESC, id
                        LIMIT :limit OFFSET :offset
                        """
                    ),
                    {"limit": limit, "offset": offset},
                )
                .mappings()
                .all()
            )
        return [self._record(row) for row in rows]

    def mark_ready(
        self, document_id: str, content_type: str | None, documents_indexed: int
    ) -> None:
        self._update(
            document_id,
            """
            UPDATE documents
            SET status = 'ready', content_type = :content_type,
                documents_indexed = :documents_indexed,
                error_message = NULL, updated_at = :updated_at
            WHERE id = :id
            """,
            {
                "id": document_id,
                "content_type": content_type,
                "documents_indexed": documents_indexed,
                "updated_at": self._now(),
            },
        )

    def mark_processing(self, document_id: str) -> bool:
        with self.engine.begin() as connection:
            result = connection.execute(
                text(
                    """
                    UPDATE documents
                    SET status = 'processing', documents_indexed = 0,
                        error_message = NULL, updated_at = :updated_at
                    WHERE id = :id AND status = 'failed'
                    """
                ),
                {"id": document_id, "updated_at": self._now()},
            )
        return result.rowcount == 1

    def mark_failed(self, document_id: str, error_message: str) -> None:
        self._update(
            document_id,
            """
            UPDATE documents
            SET status = 'failed', error_message = :error_message,
                updated_at = :updated_at
            WHERE id = :id
            """,
            {
                "id": document_id,
                "error_message": error_message[:1000],
                "updated_at": self._now(),
            },
        )

    def mark_deleting(self, document_id: str) -> None:
        self._update(
            document_id,
            """
            UPDATE documents
            SET status = 'deleting', updated_at = :updated_at
            WHERE id = :id
            """,
            {"id": document_id, "updated_at": self._now()},
        )

    def delete(self, document_id: str) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                text("DELETE FROM documents WHERE id = :id"),
                {"id": document_id},
            )

    def rename(self, document_id: str, filename: str) -> bool:
        with self.engine.begin() as connection:
            result = connection.execute(
                text(
                    """
                    UPDATE documents
                    SET filename = :filename, updated_at = :updated_at
                    WHERE id = :id AND status != 'deleting'
                    """
                ),
                {
                    "id": document_id,
                    "filename": filename,
                    "updated_at": self._now(),
                },
            )
        return result.rowcount == 1

    def _update(
        self, document_id: str, query: str, values: Mapping[str, Any]
    ) -> None:
        with self.engine.begin() as connection:
            result = connection.execute(text(query), values)
            if result.rowcount != 1:
                raise KeyError(f"Unknown document id: {document_id}")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _record(row: Mapping[str, Any]) -> DocumentRecord:
        return DocumentRecord(
            id=row["id"],
            filename=row["filename"],
            content_type=row["content_type"],
            storage_backend=row.get("storage_backend") or "local",
            storage_key=row.get("storage_key") or row.get("file_path") or "",
            status=row["status"],
            documents_indexed=row["documents_indexed"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            error_message=row["error_message"],
        )
