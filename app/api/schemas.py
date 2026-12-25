from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.document_manager.registry import DocumentRecord


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    similarity_top_k: int = Field(default=5, ge=1)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=100)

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
    conversation_id: str
    answer: str
    synthesized_answer: str
    sources: list[ChatSource]


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class ConversationMessage(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    sources: list[ChatSource]
    created_at: str


class ConversationDetail(ConversationSummary):
    messages: list[ConversationMessage]


class ConversationListResponse(BaseModel):
    items: list[ConversationSummary]
    limit: int
    offset: int


class RenameConversationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=100)

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, title: str) -> str:
        title = title.strip()
        if not title:
            raise ValueError("Title must not be empty.")
        return title


class ConversationDeletedResponse(BaseModel):
    id: str
    deleted: bool


class RenameDocumentRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)

    @field_validator("filename")
    @classmethod
    def filename_must_not_be_blank(cls, filename: str) -> str:
        filename = filename.strip()
        if not filename:
            raise ValueError("Filename must not be empty.")
        return filename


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


class TextPreviewResponse(BaseModel):
    text: str
    truncated: bool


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
