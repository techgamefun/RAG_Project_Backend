from functools import lru_cache

from fastapi import Request

from app.conversations.store import ConversationStore
from app.document_manager.service import DocumentManager


@lru_cache(maxsize=1)
def get_document_manager() -> DocumentManager:
    return DocumentManager()


def get_conversation_store(request: Request) -> ConversationStore:
    return request.app.state.conversation_store
