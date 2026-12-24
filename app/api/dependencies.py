from functools import lru_cache

from app.document_manager.service import DocumentManager


@lru_cache(maxsize=1)
def get_document_manager() -> DocumentManager:
    return DocumentManager()
