from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from app.api.dependencies import get_document_manager
from app.api.schemas import (
    DocumentDeletedResponse,
    DocumentListResponse,
    DocumentResponse,
    document_response,
)
from app.document_manager.errors import (
    DocumentDeletionFailed,
    DocumentNotFound,
    DocumentNotRetryable,
    DocumentProcessingFailed,
    InvalidUpload,
    UploadTooLarge,
)
from app.document_manager.service import DocumentManager


router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
def upload_document(
    file: UploadFile = File(...),
    manager: DocumentManager = Depends(get_document_manager),
) -> DocumentResponse:
    try:
        record = manager.upload_document(file.filename, file.content_type, file.file)
    except InvalidUpload as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except UploadTooLarge as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except DocumentProcessingFailed as error:
        raise HTTPException(
            status_code=422,
            detail={
                "message": str(error),
                "document_id": error.document_id,
            },
        ) from error
    return document_response(record)


@router.get("", response_model=DocumentListResponse)
def list_documents(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    manager: DocumentManager = Depends(get_document_manager),
) -> DocumentListResponse:
    records = manager.list_documents(limit=limit, offset=offset)
    return DocumentListResponse(
        items=[document_response(record) for record in records],
        limit=limit,
        offset=offset,
    )


@router.post("/{document_id}/retry", response_model=DocumentResponse)
def retry_document(
    document_id: str,
    manager: DocumentManager = Depends(get_document_manager),
) -> DocumentResponse:
    try:
        record = manager.retry_document(document_id)
    except DocumentNotFound as error:
        raise HTTPException(status_code=404, detail="Document not found.") from error
    except DocumentNotRetryable as error:
        raise HTTPException(
            status_code=409,
            detail="Only failed documents can be retried.",
        ) from error
    except DocumentProcessingFailed as error:
        raise HTTPException(
            status_code=422,
            detail={
                "message": str(error),
                "document_id": error.document_id,
            },
        ) from error
    return document_response(record)


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: str,
    manager: DocumentManager = Depends(get_document_manager),
) -> DocumentResponse:
    try:
        record = manager.get_document(document_id)
    except DocumentNotFound as error:
        raise HTTPException(status_code=404, detail="Document not found.") from error
    return document_response(record)


@router.delete("/{document_id}", response_model=DocumentDeletedResponse)
def delete_document(
    document_id: str,
    manager: DocumentManager = Depends(get_document_manager),
) -> DocumentDeletedResponse:
    try:
        manager.delete_document(document_id)
    except DocumentNotFound as error:
        raise HTTPException(status_code=404, detail="Document not found.") from error
    except DocumentDeletionFailed as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return DocumentDeletedResponse(id=document_id, deleted=True)
