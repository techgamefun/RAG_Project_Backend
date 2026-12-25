import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.dependencies import get_document_manager
from app.api.main import create_app
from app.document_manager.service import DocumentManager
from app.document_manager.settings import DocumentManagerSettings
from app.rag.service import EmptyIndexError


class DocumentApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.deleted_ids = []

        def ingest(path, document_id, source_path):
            return {
                "content_type": "application/pdf",
                "documents_indexed": 1,
            }

        self.manager = DocumentManager(
            settings=DocumentManagerSettings(data_dir=Path(self.temp_dir.name)),
            ingest=ingest,
            delete_index=self.deleted_ids.append,
        )
        self.app = create_app(manager_factory=lambda: self.manager)
        self.app.dependency_overrides[get_document_manager] = lambda: self.manager
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_upload_list_get_and_delete_document(self) -> None:
        uploaded = self.client.post(
            "/documents",
            files={"file": ("sample.pdf", b"sample content", "application/pdf")},
        )
        self.assertEqual(uploaded.status_code, 201)
        document = uploaded.json()
        self.assertEqual(document["status"], "ready")
        self.assertNotIn("file_path", document)
        self.assertEqual(
            self.client.post(f"/documents/{document['id']}/retry").status_code,
            409,
        )

        listed = self.client.get("/documents")
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json()["items"][0]["id"], document["id"])

        fetched = self.client.get(f"/documents/{document['id']}")
        self.assertEqual(fetched.status_code, 200)

        renamed = self.client.patch(
            f"/documents/{document['id']}",
            json={"filename": "renamed.pdf"},
        )
        self.assertEqual(renamed.status_code, 200)
        self.assertEqual(renamed.json()["filename"], "renamed.pdf")
        self.assertEqual(
            self.client.patch(
                f"/documents/{document['id']}",
                json={"filename": "renamed.txt"},
            ).status_code,
            400,
        )

        preview = self.client.get(f"/documents/{document['id']}/content")
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.content, b"sample content")
        self.assertEqual(preview.headers["content-type"], "application/pdf")
        self.assertTrue(preview.headers["content-disposition"].startswith("inline;"))
        self.assertIn(
            "filename*=UTF-8''renamed.pdf",
            preview.headers["content-disposition"],
        )

        download = self.client.get(
            f"/documents/{document['id']}/content?download=true"
        )
        self.assertEqual(download.status_code, 200)
        self.assertTrue(
            download.headers["content-disposition"].startswith("attachment;")
        )
        self.assertEqual(
            list(self.manager.settings.staging_dir.glob("preview-*")),
            [],
        )

        deleted = self.client.delete(f"/documents/{document['id']}")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json(), {"id": document["id"], "deleted": True})
        self.assertEqual(self.client.get(f"/documents/{document['id']}").status_code, 404)
        self.assertEqual(
            self.client.get(f"/documents/{document['id']}/content").status_code,
            404,
        )

    def test_upload_validation_and_missing_document(self) -> None:
        self.assertEqual(
            self.client.post(
                "/documents",
                files={"file": ("empty.txt", io.BytesIO(b""), "text/plain")},
            ).status_code,
            400,
        )
        self.assertEqual(self.client.get("/documents/not-found").status_code, 404)

    def test_unsupported_content_type_is_downloaded_not_rendered_inline(self) -> None:
        self.manager._ingest = lambda path, document_id, source_path: {
            "content_type": "text/html",
            "documents_indexed": 1,
        }
        uploaded = self.client.post(
            "/documents",
            files={"file": ("sample.html", b"<script>alert(1)</script>", "text/html")},
        )
        document_id = uploaded.json()["id"]

        response = self.client.get(f"/documents/{document_id}/content")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/octet-stream")
        self.assertTrue(
            response.headers["content-disposition"].startswith("attachment;")
        )
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertEqual(
            self.client.get(f"/documents/{document_id}/text-preview").status_code,
            415,
        )

    def test_text_preview_is_bounded_and_cleans_up_temporary_files(self) -> None:
        self.manager._ingest = lambda path, document_id, source_path: {
            "content_type": "text/plain",
            "documents_indexed": 1,
        }
        content = b"x" * (128 * 1024 + 10)
        uploaded = self.client.post(
            "/documents",
            files={"file": ("notes.txt", content, "text/plain")},
        )

        response = self.client.get(
            f"/documents/{uploaded.json()['id']}/text-preview"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["text"]), 128 * 1024)
        self.assertTrue(response.json()["truncated"])
        self.assertEqual(
            list(self.manager.settings.staging_dir.glob("preview-*")),
            [],
        )

    def test_processing_failure_returns_manageable_document_id(self) -> None:
        def fail_ingestion(path, document_id, source_path):
            raise RuntimeError("unsupported content")

        self.manager._ingest = fail_ingestion
        response = self.client.post(
            "/documents",
            files={"file": ("unsupported.bin", b"content", "application/octet-stream")},
        )

        self.assertEqual(response.status_code, 422)
        document_id = response.json()["detail"]["document_id"]
        record = self.client.get(f"/documents/{document_id}")
        self.assertEqual(record.status_code, 200)
        self.assertEqual(record.json()["status"], "failed")
        self.assertEqual(
            self.client.get(f"/documents/{document_id}/content").status_code,
            409,
        )

        failed_retry = self.client.post(f"/documents/{document_id}/retry")
        self.assertEqual(failed_retry.status_code, 422)
        self.assertEqual(
            failed_retry.json()["detail"]["document_id"],
            document_id,
        )
        self.assertEqual(
            self.client.get(f"/documents/{document_id}").json()["status"],
            "failed",
        )

        self.manager._ingest = lambda path, document_id, source_path: {
            "content_type": "application/pdf",
            "documents_indexed": 2,
        }
        retried = self.client.post(f"/documents/{document_id}/retry")
        self.assertEqual(retried.status_code, 200)
        self.assertEqual(retried.json()["status"], "ready")

        deleted = self.client.delete(f"/documents/{document_id}")
        self.assertEqual(deleted.status_code, 200)

    @patch("app.api.chat.query_index")
    def test_chat_endpoint_returns_answer_and_sources(self, query_index) -> None:
        query_index.return_value = {
            "answer": "The project launched in June.",
            "synthesized_answer": "The project launched in June.",
            "sources": [
                {
                    "text": "The project launched in June.",
                    "score": 0.9,
                    "metadata": {"source_path": "launch-notes.pdf"},
                }
            ],
        }

        response = self.client.post(
            "/chat",
            json={"question": "When did the project launch?"},
        )

        self.assertEqual(response.status_code, 200)
        conversation_id = response.json()["conversation_id"]
        self.assertEqual(
            response.json()["synthesized_answer"],
            "The project launched in June.",
        )
        self.assertEqual(
            response.json()["sources"][0]["metadata"]["source_path"],
            "launch-notes.pdf",
        )
        query_index.assert_called_once_with(
            "When did the project launch?",
            similarity_top_k=5,
            conversation_history=[],
        )

        saved = self.client.get(f"/conversations/{conversation_id}")
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(saved.json()["title"], "When did the project launch?")
        self.assertEqual(
            [message["role"] for message in saved.json()["messages"]],
            ["user", "assistant"],
        )
        self.assertEqual(
            saved.json()["messages"][1]["sources"][0]["text"],
            "The project launched in June.",
        )
        renamed = self.client.patch(
            f"/conversations/{conversation_id}",
            json={"title": "Project launch"},
        )
        self.assertEqual(renamed.status_code, 200)
        self.assertEqual(renamed.json()["title"], "Project launch")
        self.assertEqual(
            self.client.patch(
                f"/conversations/{conversation_id}",
                json={"title": "   "},
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.patch(
                "/conversations/missing",
                json={"title": "Missing"},
            ).status_code,
            404,
        )

        follow_up = self.client.post(
            "/chat",
            json={
                "question": "What about the budget?",
                "conversation_id": conversation_id,
            },
        )
        self.assertEqual(follow_up.status_code, 200)
        self.assertEqual(
            [item["content"] for item in query_index.call_args.kwargs["conversation_history"]],
            [
                "When did the project launch?",
                "The project launched in June.",
            ],
        )
        self.assertEqual(
            self.client.get("/conversations").json()["items"][0]["id"],
            conversation_id,
        )
        self.assertEqual(
            self.client.get(f"/conversations/{conversation_id}").json()["title"],
            "Project launch",
        )

        deleted = self.client.delete(f"/conversations/{conversation_id}")
        self.assertEqual(
            deleted.json(),
            {"id": conversation_id, "deleted": True},
        )
        self.assertEqual(self.client.get("/conversations").json()["items"], [])
        self.assertEqual(
            self.client.get(f"/conversations/{conversation_id}").status_code,
            404,
        )

    @patch("app.api.chat.query_index")
    def test_chat_rejects_an_unknown_conversation(self, query_index) -> None:
        response = self.client.post(
            "/chat",
            json={"question": "Continue", "conversation_id": "missing"},
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            self.client.delete("/conversations/missing").status_code,
            404,
        )
        query_index.assert_not_called()

    def test_chat_endpoint_rejects_blank_questions(self) -> None:
        response = self.client.post("/chat", json={"question": "   "})

        self.assertEqual(response.status_code, 422)

    @patch("app.api.chat.query_index", side_effect=EmptyIndexError("Index is empty."))
    def test_chat_endpoint_reports_an_empty_index(self, query_index) -> None:
        response = self.client.post("/chat", json={"question": "What is in my library?"})

        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json()["detail"], "Index is empty.")
        query_index.assert_called_once()


if __name__ == "__main__":
    unittest.main()
