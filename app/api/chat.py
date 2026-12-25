from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.dependencies import get_conversation_store
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationDeletedResponse,
    ConversationDetail,
    ConversationListResponse,
    ConversationSummary,
    RenameConversationRequest,
)
from app.conversations.store import ConversationNotFound, ConversationStore
from app.rag.service import EmptyIndexError, query_index


router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    store: ConversationStore = Depends(get_conversation_store),
) -> ChatResponse:
    try:
        history = (
            store.get_messages(request.conversation_id, limit=20)
            if request.conversation_id
            else []
        )
    except ConversationNotFound as error:
        raise HTTPException(status_code=404, detail="Conversation not found.") from error

    try:
        result = query_index(
            request.question,
            similarity_top_k=request.similarity_top_k,
            conversation_history=history,
        )
    except EmptyIndexError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    conversation_id = store.save_exchange(
        request.conversation_id,
        request.question,
        result["synthesized_answer"],
        result["sources"],
    )
    return ChatResponse(conversation_id=conversation_id, **result)


@router.get("/conversations", response_model=ConversationListResponse)
def list_conversations(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    store: ConversationStore = Depends(get_conversation_store),
) -> ConversationListResponse:
    return ConversationListResponse(
        items=store.list_conversations(limit=limit, offset=offset),
        limit=limit,
        offset=offset,
    )


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(
    conversation_id: str,
    store: ConversationStore = Depends(get_conversation_store),
) -> ConversationDetail:
    try:
        return ConversationDetail(**store.get_conversation(conversation_id))
    except ConversationNotFound as error:
        raise HTTPException(status_code=404, detail="Conversation not found.") from error


@router.patch("/conversations/{conversation_id}", response_model=ConversationSummary)
def rename_conversation(
    conversation_id: str,
    request: RenameConversationRequest,
    store: ConversationStore = Depends(get_conversation_store),
) -> ConversationSummary:
    try:
        return ConversationSummary(
            **store.rename_conversation(conversation_id, request.title)
        )
    except ConversationNotFound as error:
        raise HTTPException(status_code=404, detail="Conversation not found.") from error


@router.delete(
    "/conversations/{conversation_id}",
    response_model=ConversationDeletedResponse,
)
def delete_conversation(
    conversation_id: str,
    store: ConversationStore = Depends(get_conversation_store),
) -> ConversationDeletedResponse:
    try:
        store.delete_conversation(conversation_id)
    except ConversationNotFound as error:
        raise HTTPException(status_code=404, detail="Conversation not found.") from error
    return ConversationDeletedResponse(id=conversation_id, deleted=True)
