from functools import lru_cache
from typing import Any

from app.rag.config import RagSettings
from app.rag.documents import source_key


@lru_cache(maxsize=4)
def _embedding_model(model_name: str) -> Any:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=model_name)


@lru_cache(maxsize=4)
def _vector_store(database_url: str, table_name: str, embedding_dimension: int) -> Any:
    from llama_index.vector_stores.postgres import PGVectorStore

    return PGVectorStore(
        connection_string=database_url,
        async_connection_string=database_url,
        table_name=table_name,
        embed_dim=embedding_dimension,
        initialization_fail_on_error=True,
    )


def get_storage(settings: RagSettings) -> Any:
    return _vector_store(
        settings.database_url, settings.table_name, settings.embedding_dimension
    )


def load_index(settings: RagSettings) -> Any:
    from llama_index.core import VectorStoreIndex

    return VectorStoreIndex.from_vector_store(
        vector_store=get_storage(settings),
        embed_model=_embedding_model(settings.embedding_model),
    )


def replace_source_documents(
    index: Any,
    vector_store: Any,
    documents: list[Any],
    source_path: str,
    ingestion_id: str,
) -> None:
    from llama_index.core.vector_stores.types import (
        FilterCondition,
        FilterOperator,
        MetadataFilter,
        MetadataFilters,
    )

    try:
        for document in documents:
            index.insert(document)

        vector_store.delete_nodes(
            filters=MetadataFilters(
                filters=[
                    MetadataFilter(
                        key="source_key",
                        value=source_key(source_path),
                    ),
                    MetadataFilter(
                        key="ingestion_id",
                        value=ingestion_id,
                        operator=FilterOperator.NE,
                    ),
                ],
                condition=FilterCondition.AND,
            )
        )
    except Exception as ingestion_error:
        try:
            vector_store.delete_nodes(
                filters=MetadataFilters(
                    filters=[
                        MetadataFilter(key="ingestion_id", value=ingestion_id)
                    ]
                )
            )
        except Exception as rollback_error:
            raise RuntimeError(
                f"Document ingestion failed and rollback also failed: {rollback_error}"
            ) from ingestion_error
        raise
