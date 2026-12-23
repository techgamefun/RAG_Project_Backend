from functools import lru_cache
from pathlib import Path
from typing import Any

from app.rag.config import RagSettings


@lru_cache(maxsize=4)
def _embedding_model(model_name: str) -> Any:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=model_name)


@lru_cache(maxsize=4)
def _vector_store(persist_dir: str, collection_name: str) -> tuple[Any, Any]:
    import chromadb
    from llama_index.vector_stores.chroma import ChromaVectorStore

    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(name=collection_name)
    return ChromaVectorStore(chroma_collection=collection), collection


def get_storage(settings: RagSettings) -> tuple[Any, Any]:
    return _vector_store(str(settings.persist_dir), settings.collection_name)


def load_index(settings: RagSettings) -> Any:
    from llama_index.core import VectorStoreIndex

    vector_store, _ = get_storage(settings)
    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=_embedding_model(settings.embedding_model),
    )


def replace_source_documents(
    index: Any,
    collection: Any,
    documents: list[Any],
    source_path: str,
    ingestion_id: str,
) -> None:
    try:
        for document in documents:
            index.insert(document)

        previous = collection.get(
            where={"source_path": source_path},
            include=["metadatas"],
        )
        previous_ids = previous["ids"]
        previous_metadata = previous.get("metadatas") or []
        stale_ids = [
            node_id
            for position, node_id in enumerate(previous_ids)
            if position >= len(previous_metadata)
            or previous_metadata[position].get("ingestion_id") != ingestion_id
        ]
        if stale_ids:
            collection.delete(ids=stale_ids)
    except Exception as ingestion_error:
        try:
            inserted = collection.get(where={"ingestion_id": ingestion_id})
            if inserted["ids"]:
                collection.delete(ids=inserted["ids"])
        except Exception as rollback_error:
            raise RuntimeError(
                f"Document ingestion failed and rollback also failed: {rollback_error}"
            ) from ingestion_error
        raise
