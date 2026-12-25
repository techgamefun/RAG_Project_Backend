import sqlite3
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.document_manager.errors import (
    DocumentNotRetryable,
    DocumentProcessingFailed,
    InvalidDocumentName,
    InvalidUpload,
    UploadTooLarge,
)
from app.document_manager.registry import DocumentRegistry
from app.document_manager.service import DocumentManager
from app.document_manager.settings import DocumentManagerSettings


class DocumentManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.settings = DocumentManagerSettings(
            data_dir=Path(self.temp_dir.name),
            max_upload_bytes=16,
        )
        self.deleted_ids = []

        def ingest(path, document_id, source_path):
            return {
                "filename": path.name,
                "content_type": "application/pdf",
                "documents_indexed": 2,
            }

        self.manager = DocumentManager(
            settings=self.settings,
            ingest=ingest,
            delete_index=self.deleted_ids.append,
        )
        self.manager.initialize()
        self.addCleanup(self.manager.close)

    def test_upload_lists_retrieves_and_deletes_document(self) -> None:
        record = self.manager.upload_document(
            r"..\incoming\report.pdf",
            "application/pdf",
            io.BytesIO(b"document bytes"),
        )

        self.assertEqual(record.filename, "report.pdf")
        self.assertEqual(record.status, "ready")
        self.assertEqual(record.documents_indexed, 2)
        self.assertEqual(record.storage_backend, "local")
        self.assertTrue(Path(record.storage_key).exists())
        self.assertEqual(self.manager.get_document(record.id), record)
        self.assertEqual(self.manager.list_documents(10, 0), [record])

        self.manager.delete_document(record.id)

        self.assertFalse(Path(record.storage_key).exists())
        self.assertEqual(self.deleted_ids, [record.id])
        self.assertEqual(self.manager.list_documents(10, 0), [])

    def test_rejects_empty_or_oversized_uploads(self) -> None:
        with self.assertRaises(InvalidUpload):
            self.manager.upload_document("empty.txt", None, io.BytesIO(b""))
        with self.assertRaises(UploadTooLarge):
            self.manager.upload_document("large.txt", None, io.BytesIO(b"x" * 17))
        self.assertEqual(self.manager.list_documents(10, 0), [])

    def test_failed_ingestion_remains_manageable(self) -> None:
        def fail_ingestion(path, document_id, source_path):
            raise RuntimeError("unsupported content")

        manager = DocumentManager(
            settings=self.settings,
            ingest=fail_ingestion,
            delete_index=self.deleted_ids.append,
        )
        self.addCleanup(manager.close)

        with self.assertRaises(DocumentProcessingFailed) as raised:
            manager.upload_document("bad.bin", None, io.BytesIO(b"content"))

        record = manager.get_document(raised.exception.document_id)
        self.assertEqual(record.status, "failed")
        self.assertTrue(Path(record.storage_key).exists())
        self.assertEqual(self.deleted_ids, [record.id])

    def test_retries_failed_ingestion_from_stored_file(self) -> None:
        def fail_ingestion(path, document_id, source_path):
            raise RuntimeError("temporary indexing failure")

        self.manager._ingest = fail_ingestion
        with self.assertRaises(DocumentProcessingFailed) as raised:
            self.manager.upload_document(
                "retry.pdf", "application/pdf", io.BytesIO(b"document bytes")
            )

        self.manager._ingest = lambda path, document_id, source_path: {
            "content_type": "application/pdf",
            "documents_indexed": 3,
        }
        retried = self.manager.retry_document(raised.exception.document_id)

        self.assertEqual(retried.status, "ready")
        self.assertEqual(retried.documents_indexed, 3)
        self.assertTrue(Path(retried.storage_key).exists())
        self.assertFalse(
            (self.settings.staging_dir / f"{retried.id}.pdf").exists()
        )

    def test_rejects_retry_for_non_failed_document(self) -> None:
        record = self.manager.upload_document(
            "ready.pdf", "application/pdf", io.BytesIO(b"document bytes")
        )

        with self.assertRaises(DocumentNotRetryable):
            self.manager.retry_document(record.id)

    def test_renames_document_without_changing_stored_content(self) -> None:
        record = self.manager.upload_document(
            "report.pdf", "application/pdf", io.BytesIO(b"document bytes")
        )

        renamed = self.manager.rename_document(record.id, "renamed.pdf")

        self.assertEqual(renamed.filename, "renamed.pdf")
        self.assertEqual(renamed.storage_key, record.storage_key)
        self.assertTrue(Path(record.storage_key).exists())
        self.assertEqual(self.manager.get_document(record.id).filename, "renamed.pdf")

    def test_rejects_unsafe_or_different_extension_when_renaming(self) -> None:
        record = self.manager.upload_document(
            "report.pdf", "application/pdf", io.BytesIO(b"document bytes")
        )

        for invalid_name in ("", "../renamed.pdf", "renamed.txt"):
            with self.subTest(filename=invalid_name):
                with self.assertRaises(InvalidDocumentName):
                    self.manager.rename_document(record.id, invalid_name)

    def test_failed_retry_remains_failed_and_can_be_retried_again(self) -> None:
        def fail_ingestion(path, document_id, source_path):
            raise RuntimeError("index still unavailable")

        self.manager._ingest = fail_ingestion
        with self.assertRaises(DocumentProcessingFailed) as raised:
            self.manager.upload_document(
                "retry-again.pdf", "application/pdf", io.BytesIO(b"document bytes")
            )

        with self.assertRaises(DocumentProcessingFailed):
            self.manager.retry_document(raised.exception.document_id)

        record = self.manager.get_document(raised.exception.document_id)
        self.assertEqual(record.status, "failed")
        self.assertTrue(Path(record.storage_key).exists())


class RegistryMigrationTests(unittest.TestCase):
    def test_migrates_existing_sqlite_file_path_records(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "legacy.sqlite3"
            connection = sqlite3.connect(database_path)
            connection.execute(
                """
                CREATE TABLE documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    content_type TEXT,
                    file_path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    documents_indexed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    error_message TEXT
                )
                """
            )
            connection.execute(
                """
                INSERT INTO documents (
                    id, filename, file_path, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                ("legacy-id", "old.pdf", "C:/data/uploads/old.pdf", "ready", "now", "now"),
            )
            connection.commit()
            connection.close()

            registry = DocumentRegistry(None, database_path)
            try:
                registry.initialize()
                record = registry.get("legacy-id")
                self.assertEqual(record.storage_backend, "local")
                self.assertEqual(record.storage_key, "C:/data/uploads/old.pdf")
            finally:
                registry.close()


class DocumentManagerSettingsTests(unittest.TestCase):
    @patch.dict(
        "os.environ",
        {
            "POSTGRESQL_DB": "postgresql://user:password@db.example:5432/rag",
            "B2_S3_ENDPOINT": "https://s3.example.test",
            "B2_KEY_ID": "test-key-id",
            "B2_APP_KEY": "test-app-key",
            "B2_REGION": "us-east-1",
            "B2_BUCKET_NAME": "test-bucket",
        },
        clear=True,
    )
    def test_selects_postgresql_and_b2_when_configured(self) -> None:
        settings = DocumentManagerSettings.from_env()

        self.assertEqual(
            settings.database_url,
            "postgresql+psycopg://user:password@db.example:5432/rag",
        )
        self.assertEqual(settings.storage_backend, "b2")
        self.assertEqual(settings.b2.bucket_name, "test-bucket")
        self.assertNotIn("Backend", settings.data_dir.parts)
        self.assertNotIn("data", settings.data_dir.parts)
        self.assertNotIn("test-app-key", repr(settings))


if __name__ == "__main__":
    unittest.main()
