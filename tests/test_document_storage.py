import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.document_manager.settings import B2Settings
from app.document_manager.storage import B2FileStorage, LocalFileStorage


class DocumentStorageTests(unittest.TestCase):
    def test_local_storage_copies_and_deletes_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "staging.pdf"
            source.write_bytes(b"document")
            storage = LocalFileStorage(root / "uploads")

            key = storage.store(source, "document-id", "report.pdf", "application/pdf")

            self.assertEqual(Path(key).read_bytes(), b"document")
            self.assertTrue(source.exists())
            storage.delete(key)
            self.assertFalse(Path(key).exists())

    @patch("boto3.client")
    def test_b2_storage_uploads_and_deletes_generated_object_key(
        self, client_factory
    ) -> None:
        client = client_factory.return_value
        settings = B2Settings(
            endpoint="https://s3.example.test",
            key_id="test-key-id",
            app_key="test-app-key",
            region="us-east-1",
            bucket_name="documents",
        )
        storage = B2FileStorage(settings)

        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "staging.pdf"
            source.write_bytes(b"document")
            key = storage.store(
                source,
                "document-id",
                "report.pdf",
                "application/pdf",
            )

        self.assertEqual(key, "documents/document-id/document-id.pdf")
        client.upload_file.assert_called_once()
        storage.delete(key)
        client.delete_object.assert_called_once_with(
            Bucket="documents",
            Key="documents/document-id/document-id.pdf",
        )


if __name__ == "__main__":
    unittest.main()
