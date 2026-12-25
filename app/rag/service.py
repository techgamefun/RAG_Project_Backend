import uuid
from pathlib import Path
from typing import Any

from app.extraction import extract_document
from app.rag.config import RagSettings
from app.rag.documents import build_document_payloads, document_key, to_llama_documents
from app.rag.llm import synthesize_answer_with_sources
from app.rag.storage import get_storage, load_index, replace_source_documents


class EmptyIndexError(ValueError):
    pass


def ingest_file(
    file_path: str | Path,
    settings: RagSettings | None = None,
    document_id: str | None = None,
    source_path: str | None = None,
) -> dict[str, Any]:
    path = Path(file_path)
    extracted = extract_document(path)
    source_reference = source_path or str(path.resolve())
    ingestion_id = uuid.uuid4().hex
    payloads = build_document_payloads(
        extracted, source_reference, ingestion_id, document_id=document_id
    )
    if not payloads:
        raise ValueError(f"No text could be extracted from {path}.")
    documents = to_llama_documents(payloads)
    active_settings = settings or RagSettings.from_env()
    index = load_index(active_settings)
    vector_store = get_storage(active_settings)
    replace_source_documents(
        index, vector_store, documents, source_reference, ingestion_id
    )

    return {
        "filename": path.name,
        "source_path": source_reference,
        "content_type": extracted.get("content_type"),
        "documents_indexed": len(documents),
    }


def delete_document_index(
    document_id: str, settings: RagSettings | None = None
) -> None:
    active_settings = settings or RagSettings.from_env()
    from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters

    get_storage(active_settings).delete_nodes(
        filters=MetadataFilters(
            filters=[
                MetadataFilter(key="document_key", value=document_key(document_id))
            ]
        )
    )


def query_index(
    question: str,
    similarity_top_k: int = 5,
    settings: RagSettings | None = None,
    conversation_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    normalized_question = question.strip()
    if not normalized_question:
        raise ValueError("Question must not be empty.")
    if similarity_top_k < 1:
        raise ValueError("similarity_top_k must be at least 1.")

    active_settings = settings or RagSettings.from_env()
    history = conversation_history or []
    previous_questions = [
        item["content"]
        for item in history
        if item.get("role") == "user" and isinstance(item.get("content"), str)
    ][-4:]
    retrieval_query = "\n".join([*previous_questions, normalized_question])
    source_nodes = load_index(active_settings).as_retriever(
        similarity_top_k=similarity_top_k
    ).retrieve(retrieval_query)
    if not source_nodes and not active_settings.tavily_api_key:
        raise EmptyIndexError("The index is empty. Ingest a document before querying.")
    sources = [
        {
            "text": source_node.node.get_content(),
            "score": source_node.score,
            "metadata": source_node.node.metadata,
        }
        for source_node in source_nodes
    ]
    synthesized_answer, web_sources = synthesize_answer_with_sources(
        normalized_question,
        sources,
        active_settings,
        conversation_history=history,
    )
    sources.extend(web_sources)
    return {
        "answer": synthesized_answer,
        "sources": sources,
        "synthesized_answer": synthesized_answer,
    }
