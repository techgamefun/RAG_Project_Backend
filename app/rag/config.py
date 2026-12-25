import os
import re
from dataclasses import dataclass, field

from sqlalchemy.engine import make_url


_DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
_DEFAULT_EMBEDDING_DIMENSION = 384
_DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
_DEFAULT_RAG_MAX_CONTEXT_CHARS = 12000
_DEFAULT_TABLE_NAME = "rag_documents"
_TABLE_NAME_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,62}\Z")


@dataclass(frozen=True)
class RagSettings:
    database_url: str = field(repr=False)
    embedding_model: str = _DEFAULT_EMBEDDING_MODEL
    embedding_dimension: int = _DEFAULT_EMBEDDING_DIMENSION
    table_name: str = _DEFAULT_TABLE_NAME
    groq_api_key: str | None = field(default=None, repr=False)
    groq_model: str = _DEFAULT_GROQ_MODEL
    tavily_api_key: str | None = field(default=None, repr=False)
    rag_max_context_chars: int = _DEFAULT_RAG_MAX_CONTEXT_CHARS

    @classmethod
    def from_env(cls) -> "RagSettings":
        configured_url = os.getenv("POSTGRESQL_DB")
        if not configured_url:
            raise ValueError(
                "POSTGRESQL_DB must be set to a PostgreSQL connection URL "
                "to use the pgvector index."
            )

        database_url = make_url(configured_url)
        if database_url.drivername in {"postgres", "postgresql"}:
            database_url = database_url.set(drivername="postgresql+psycopg")
        elif database_url.drivername != "postgresql+psycopg":
            raise ValueError(
                "POSTGRESQL_DB must use a PostgreSQL URL with the psycopg driver."
            )

        try:
            embedding_dimension = int(
                os.getenv("LLAMAINDEX_EMBED_DIM", str(_DEFAULT_EMBEDDING_DIMENSION))
            )
        except ValueError as error:
            raise ValueError(
                "LLAMAINDEX_EMBED_DIM must be a positive integer."
            ) from error
        if embedding_dimension < 1:
            raise ValueError("LLAMAINDEX_EMBED_DIM must be a positive integer.")

        try:
            rag_max_context_chars = int(
                os.getenv(
                    "RAG_MAX_CONTEXT_CHARS", str(_DEFAULT_RAG_MAX_CONTEXT_CHARS)
                )
            )
        except ValueError as error:
            raise ValueError(
                "RAG_MAX_CONTEXT_CHARS must be a positive integer."
            ) from error
        if rag_max_context_chars < 1:
            raise ValueError("RAG_MAX_CONTEXT_CHARS must be a positive integer.")

        table_name = os.getenv("PGVECTOR_TABLE_NAME", _DEFAULT_TABLE_NAME)
        if not _TABLE_NAME_PATTERN.fullmatch(table_name):
            raise ValueError(
                "PGVECTOR_TABLE_NAME must be a valid PostgreSQL identifier "
                "of at most 63 characters."
            )

        return cls(
            database_url=database_url.render_as_string(hide_password=False),
            embedding_model=os.getenv(
                "LLAMAINDEX_EMBED_MODEL", _DEFAULT_EMBEDDING_MODEL
            ),
            embedding_dimension=embedding_dimension,
            table_name=table_name,
            groq_api_key=os.getenv("GROQ_API_KEY") or None,
            groq_model=os.getenv("GROQ_MODEL", _DEFAULT_GROQ_MODEL),
            tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
            rag_max_context_chars=rag_max_context_chars,
        )
