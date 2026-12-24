from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.document_manager.registry import DocumentRecord


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    similarity_top_k: int = Field(default=5, ge=1)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("Question must not be empty.")
        return question


class ChatSource(BaseModel):
    text: str
    score: float | None
    metadata: dict[str, Any]


class ChatResponse(BaseModel):
    answer: str
    synthesized_answer: str
    sources: list[ChatSource]


class DocumentResponse(BaseModel):
    id: str
    filename: str
    content_type: str | None
    status: str
    documents_indexed: int
    created_at: str
    updated_at: str


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    limit: int
    offset: int


class DocumentDeletedResponse(BaseModel):
    id: str
    deleted: bool


def document_response(record: DocumentRecord) -> DocumentResponse:
    return DocumentResponse(
        id=record.id,
        filename=record.filename,
        content_type=record.content_type,
        status=record.status,
        documents_indexed=record.documents_indexed,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )
