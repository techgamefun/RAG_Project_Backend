from fastapi import APIRouter, HTTPException

from app.api.schemas import ChatRequest, ChatResponse
from app.rag.service import EmptyIndexError, query_index


router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        result = query_index(
            request.question,
            similarity_top_k=request.similarity_top_k,
        )
    except EmptyIndexError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return ChatResponse(**result)
