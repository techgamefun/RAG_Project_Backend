import uuid
from pathlib import Path
from typing import Any

from app.extraction import extract_document
from app.rag.config import RagSettings
from app.rag.documents import build_document_payloads, to_llama_documents
from app.rag.storage import get_storage, load_index, replace_source_documents


def ingest_file(
    file_path: str | Path, settings: RagSettings | None = None
) -> dict[str, Any]:
    path = Path(file_path)
    extracted = extract_document(path)
    source_path = str(path.resolve())
    ingestion_id = uuid.uuid4().hex
    payloads = build_document_payloads(extracted, source_path, ingestion_id)
    if not payloads:
        raise ValueError(f"No text could be extracted from {path}.")

    documents = to_llama_documents(payloads)
    active_settings = settings or RagSettings.from_env()
    index = load_index(active_settings)
    _, collection = get_storage(active_settings)
    replace_source_documents(index, collection, documents, source_path, ingestion_id)

    return {
        "filename": path.name,
        "source_path": source_path,
        "documents_indexed": len(documents),
    }


def query_index(
    question: str,
    similarity_top_k: int = 5,
    settings: RagSettings | None = None,
) -> dict[str, Any]:
    normalized_question = question.strip()
    if not normalized_question:
        raise ValueError("Question must not be empty.")
    if similarity_top_k < 1:
        raise ValueError("similarity_top_k must be at least 1.")

    active_settings = settings or RagSettings.from_env()
    _, collection = get_storage(active_settings)
    if collection.count() == 0:
        raise ValueError("The index is empty. Ingest a document before querying.")

    response = load_index(active_settings).as_query_engine(
        similarity_top_k=similarity_top_k
    ).query(normalized_question)
    sources = [
        {
            "text": source_node.node.get_content(),
            "score": source_node.score,
            "metadata": source_node.node.metadata,
        }
        for source_node in response.source_nodes
    ]
    return {"answer": str(response), "sources": sources}
