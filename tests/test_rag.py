import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.rag import RagSettings
from app.rag.documents import build_document_payloads
from app.rag.storage import replace_source_documents


class DocumentPayloadTests(unittest.TestCase):
    def test_builds_typed_payloads_without_duplicating_full_text(self) -> None:
        payloads = build_document_payloads(
            {
                "filename": "report.pdf",
                "content_type": "application/pdf",
                "metadata": {"title": "Quarterly Results", "authors": ["A", "B"]},
                "text": "Full document text",
                "elements": [
                    {
                        "type": "Title",
                        "text": "Quarterly report",
                        "metadata": {"page_number": 1, "coordinates": [1, 2]},
                    },
                    {"type": "NarrativeText", "text": "Results improved.", "metadata": {}},
                ],
            },
            "C:\\docs\\report.pdf",
            "ingest-1",
        )

        self.assertEqual(len(payloads), 2)
        self.assertEqual(payloads[0]["metadata"]["element_type"], "Title")
        self.assertEqual(payloads[0]["metadata"]["element_page_number"], 1)
        self.assertEqual(payloads[0]["metadata"]["element_coordinates"], "[1, 2]")
        self.assertEqual(payloads[0]["metadata"]["document_title"], "Quarterly Results")
        self.assertEqual(payloads[0]["metadata"]["document_authors"], '["A", "B"]')
        self.assertEqual(payloads[1]["metadata"]["source_path"], "C:\\docs\\report.pdf")
        self.assertNotIn("Full document text", [payload["text"] for payload in payloads])

    def test_falls_back_to_full_text_when_elements_are_empty(self) -> None:
        payloads = build_document_payloads(
            {"filename": "notes.txt", "text": "Plain text", "elements": []},
            "C:\\docs\\notes.txt",
            "ingest-2",
        )

        self.assertEqual(len(payloads), 1)
        self.assertEqual(payloads[0]["text"], "Plain text")
        self.assertEqual(payloads[0]["metadata"]["element_type"], "Document")


class RagSettingsTests(unittest.TestCase):
    @patch.dict(
        "os.environ",
        {
            "CHROMA_PERSIST_DIR": "C:\\rag-data",
            "LLAMAINDEX_EMBED_MODEL": "local-model",
            "CHROMA_COLLECTION_NAME": "test-documents",
        },
        clear=True,
    )
    def test_reads_index_configuration_from_environment(self) -> None:
        settings = RagSettings.from_env()

        self.assertEqual(str(settings.persist_dir), "C:\\rag-data")
        self.assertEqual(settings.embedding_model, "local-model")
        self.assertEqual(settings.collection_name, "test-documents")


class _MemoryCollection:
    def __init__(self) -> None:
        self.records = {}

    def get(self, where, include=None):
        matching = {
            item_id: metadata
            for item_id, metadata in self.records.items()
            if all(metadata.get(key) == value for key, value in where.items())
        }
        result = {"ids": list(matching)}
        if include and "metadatas" in include:
            result["metadatas"] = list(matching.values())
        return result

    def delete(self, ids):
        for item_id in ids:
            self.records.pop(item_id, None)


class _MemoryIndex:
    def __init__(self, collection, fail=False) -> None:
        self.collection = collection
        self.fail = fail

    def insert(self, document):
        self.collection.records[document.id_] = document.metadata
        if self.fail:
            raise RuntimeError("insert failed")


class ReplaceSourceDocumentsTests(unittest.TestCase):
    def test_replaces_only_the_previous_version_of_the_same_source(self) -> None:
        collection = _MemoryCollection()
        collection.records = {
            "old": {"source_path": "report.pdf", "ingestion_id": "old-version"},
            "other": {"source_path": "other.pdf", "ingestion_id": "other-version"},
        }
        document = SimpleNamespace(
            id_="new",
            metadata={"source_path": "report.pdf", "ingestion_id": "new-version"},
        )

        replace_source_documents(
            _MemoryIndex(collection),
            collection,
            [document],
            "report.pdf",
            "new-version",
        )

        self.assertEqual(set(collection.records), {"new", "other"})

    def test_removes_partial_insert_if_ingestion_fails(self) -> None:
        collection = _MemoryCollection()
        collection.records = {
            "old": {"source_path": "report.pdf", "ingestion_id": "old-version"}
        }
        document = SimpleNamespace(
            id_="partial",
            metadata={"source_path": "report.pdf", "ingestion_id": "new-version"},
        )

        with self.assertRaisesRegex(RuntimeError, "insert failed"):
            replace_source_documents(
                _MemoryIndex(collection, fail=True),
                collection,
                [document],
                "report.pdf",
                "new-version",
            )

        self.assertEqual(set(collection.records), {"old"})


if __name__ == "__main__":
    unittest.main()
