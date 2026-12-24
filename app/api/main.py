from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.dependencies import get_document_manager
from app.api.documents import router as documents_router
from app.document_manager.service import DocumentManager


def create_app(
    manager_factory: Callable[[], DocumentManager] = get_document_manager,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        manager = manager_factory()
        manager.initialize()
        try:
            yield
        finally:
            manager.close()

    application = FastAPI(
        title="Document RAG API",
        description="Chat with and manage documents in the local RAG index.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.include_router(documents_router)
    application.include_router(chat_router)
    return application


app = create_app()
