import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.rag import RagSettings
from app.rag.documents import build_document_payloads, document_key, source_key
from app.rag.service import EmptyIndexError, query_index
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
            document_id="managed-document",
        )

        self.assertEqual(len(payloads), 2)
        self.assertEqual(payloads[0]["metadata"]["element_type"], "Title")
        self.assertEqual(
            payloads[0]["metadata"]["source_key"],
            source_key("C:\\docs\\report.pdf"),
        )
        self.assertEqual(payloads[0]["metadata"]["element_page_number"], 1)
        self.assertEqual(payloads[0]["metadata"]["element_coordinates"], "[1, 2]")
        self.assertEqual(payloads[0]["metadata"]["document_title"], "Quarterly Results")
        self.assertEqual(payloads[0]["metadata"]["document_authors"], '["A", "B"]')
        self.assertEqual(payloads[0]["metadata"]["document_id"], "managed-document")
        self.assertEqual(
            payloads[0]["metadata"]["document_key"],
            document_key("managed-document"),
        )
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
            "POSTGRESQL_DB": "postgresql://user:password@localhost:5432/testdb",
            "LLAMAINDEX_EMBED_MODEL": "local-model",
            "LLAMAINDEX_EMBED_DIM": "768",
            "PGVECTOR_TABLE_NAME": "test_documents",
        },
        clear=True,
    )
    def test_reads_index_configuration_from_environment(self) -> None:
        settings = RagSettings.from_env()

        self.assertEqual(
            settings.database_url,
            "postgresql+psycopg://user:password@localhost:5432/testdb",
        )
        self.assertEqual(settings.embedding_model, "local-model")
        self.assertEqual(settings.embedding_dimension, 768)
        self.assertEqual(settings.table_name, "test_documents")
        self.assertIsNone(settings.groq_api_key)
        self.assertEqual(settings.groq_model, "openai/gpt-oss-120b")
        self.assertIsNone(settings.tavily_api_key)
        self.assertEqual(settings.rag_max_context_chars, 12000)

    @patch.dict(
        "os.environ",
        {
            "POSTGRESQL_DB": "postgresql://user:password@localhost:5432/testdb",
            "TAVILY_API_KEY": "test-tavily-key",
        },
        clear=True,
    )
    def test_reads_tavily_api_key_from_environment(self) -> None:
        settings = RagSettings.from_env()

        self.assertEqual(settings.tavily_api_key, "test-tavily-key")
        self.assertNotIn("test-tavily-key", repr(settings))


class WebOnlyQueryTests(unittest.TestCase):
    def test_allows_web_search_when_index_has_no_matching_documents(self) -> None:
        settings = RagSettings(
            database_url="postgresql+psycopg://user:password@localhost/testdb",
            groq_api_key="test-groq-key",
            tavily_api_key="test-tavily-key",
        )
        empty_retriever = SimpleNamespace(retrieve=lambda query: [])
        empty_index = SimpleNamespace(
            as_retriever=lambda similarity_top_k: empty_retriever
        )
        web_source = {
            "text": "The current status is active.",
            "score": 0.9,
            "metadata": {
                "source_type": "web",
                "title": "Project status",
                "url": "https://example.com",
            },
        }
        with patch("app.rag.service.load_index", return_value=empty_index), patch(
            "app.rag.service.synthesize_answer_with_sources",
            return_value=("It is active.", [web_source]),
        ):
            result = query_index("Latest project status?", settings=settings)

        self.assertEqual(result["answer"], "It is active.")
        self.assertEqual(result["sources"], [web_source])

    def test_keeps_empty_index_error_when_web_search_is_not_configured(self) -> None:
        settings = RagSettings(
            database_url="postgresql+psycopg://user:password@localhost/testdb",
        )
        empty_index = SimpleNamespace(
            as_retriever=lambda similarity_top_k: SimpleNamespace(
                retrieve=lambda query: []
            )
        )
        with patch("app.rag.service.load_index", return_value=empty_index):
            with self.assertRaises(EmptyIndexError):
                query_index("Question?", settings=settings)


class _MemoryVectorStore:
    def __init__(self) -> None:
        self.records = {}

    def delete_nodes(self, filters):
        matching = []
        for item_id, metadata in self.records.items():
            matches = True
            for item_filter in filters.filters:
                actual = metadata.get(item_filter.key)
                expected = item_filter.value
                if item_filter.operator.name == "NE":
                    matches = matches and actual != expected
                else:
                    matches = matches and actual == expected
            if matches:
                matching.append(item_id)
        for item_id in matching:
            self.records.pop(item_id, None)


class _MemoryIndex:
    def __init__(self, vector_store, fail=False) -> None:
        self.vector_store = vector_store
        self.fail = fail

    def insert(self, document):
        self.vector_store.records[document.id_] = document.metadata
        if self.fail:
            raise RuntimeError("insert failed")


class ReplaceSourceDocumentsTests(unittest.TestCase):
    def test_replaces_only_the_previous_version_of_the_same_source(self) -> None:
        vector_store = _MemoryVectorStore()
        vector_store.records = {
            "old": {
                "source_key": source_key("report.pdf"),
                "ingestion_id": "old-version",
            },
            "other": {
                "source_key": source_key("other.pdf"),
                "ingestion_id": "other-version",
            },
        }
        document = SimpleNamespace(
            id_="new",
            metadata={"source_path": "report.pdf", "ingestion_id": "new-version"},
        )

        replace_source_documents(
            _MemoryIndex(vector_store),
            vector_store,
            [document],
            "report.pdf",
            "new-version",
        )

        self.assertEqual(set(vector_store.records), {"new", "other"})

    def test_removes_partial_insert_if_ingestion_fails(self) -> None:
        vector_store = _MemoryVectorStore()
        vector_store.records = {
            "old": {
                "source_key": source_key("report.pdf"),
                "ingestion_id": "old-version",
            }
        }
        document = SimpleNamespace(
            id_="partial",
            metadata={"source_path": "report.pdf", "ingestion_id": "new-version"},
        )

        with self.assertRaisesRegex(RuntimeError, "insert failed"):
            replace_source_documents(
                _MemoryIndex(vector_store, fail=True),
                vector_store,
                [document],
                "report.pdf",
                "new-version",
            )

        self.assertEqual(set(vector_store.records), {"old"})


if __name__ == "__main__":
    unittest.main()
