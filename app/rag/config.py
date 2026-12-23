import os
from dataclasses import dataclass
from pathlib import Path


_BACKEND_DIR = Path(__file__).resolve().parents[2]
_DEFAULT_CHROMA_DIR = _BACKEND_DIR / "data" / "chroma"
_DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
_DEFAULT_COLLECTION_NAME = "rag_documents"


@dataclass(frozen=True)
class RagSettings:
    persist_dir: Path
    embedding_model: str = _DEFAULT_EMBEDDING_MODEL
    collection_name: str = _DEFAULT_COLLECTION_NAME

    @classmethod
    def from_env(cls) -> "RagSettings":
        configured_dir = os.getenv("CHROMA_PERSIST_DIR")
        persist_dir = (
            Path(configured_dir).expanduser()
            if configured_dir
            else _DEFAULT_CHROMA_DIR
        )
        return cls(
            persist_dir=persist_dir.resolve(),
            embedding_model=os.getenv(
                "LLAMAINDEX_EMBED_MODEL", _DEFAULT_EMBEDDING_MODEL
            ),
            collection_name=os.getenv(
                "CHROMA_COLLECTION_NAME", _DEFAULT_COLLECTION_NAME
            ),
        )
