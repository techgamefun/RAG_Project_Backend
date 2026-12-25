from urllib.parse import quote

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from starlette.background import BackgroundTask
from starlette.responses import FileResponse

from app.api.dependencies import get_document_manager
from app.api.schemas import (
    DocumentDeletedResponse,
    DocumentListResponse,
    DocumentResponse,
    RenameDocumentRequest,
    TextPreviewResponse,
    document_response,
)
from app.document_manager.errors import (
    DocumentDeletionFailed,
    DocumentNotFound,
    DocumentNotReady,
    DocumentNotRenameable,
    DocumentNotRetryable,
    DocumentProcessingFailed,
    InvalidDocumentName,
    InvalidUpload,
    UploadTooLarge,
)
from app.document_manager.service import DocumentManager


router = APIRouter(prefix="/documents", tags=["documents"])
_PREVIEWABLE_CONTENT_TYPES = {
    "application/pdf",
    "image/gif",
    "image/jpeg",
    "image/png",
    "image/webp",
    "text/plain",
}
_TEXT_PREVIEW_MAX_BYTES = 128 * 1024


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


@router.patch("/{document_id}", response_model=DocumentResponse)
def rename_document(
    document_id: str,
    request: RenameDocumentRequest,
    manager: DocumentManager = Depends(get_document_manager),
) -> DocumentResponse:
    try:
        record = manager.rename_document(document_id, request.filename)
    except DocumentNotFound as error:
        raise HTTPException(status_code=404, detail="Document not found.") from error
    except InvalidDocumentName as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except DocumentNotRenameable as error:
        raise HTTPException(
            status_code=409,
            detail="A document being deleted cannot be renamed.",
        ) from error
    return document_response(record)


@router.get("/{document_id}/content")
def get_document_content(
    document_id: str,
    download: bool = Query(default=False),
    manager: DocumentManager = Depends(get_document_manager),
) -> FileResponse:
    try:
        record, path = manager.stage_document(document_id)
    except DocumentNotFound as error:
        raise HTTPException(status_code=404, detail="Document not found.") from error
    except DocumentNotReady as error:
        raise HTTPException(
            status_code=409, detail="Document is not ready to view."
        ) from error

    content_type = (record.content_type or "").split(";", 1)[0].strip().lower()
    is_previewable = content_type in _PREVIEWABLE_CONTENT_TYPES
    media_type = content_type if is_previewable else "application/octet-stream"
    disposition = "attachment" if download or not is_previewable else "inline"
    headers = {
        "Content-Disposition": (
            f"{disposition}; filename*=UTF-8''{quote(record.filename, safe='')}"
        ),
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "private, no-store",
    }
    return FileResponse(
        path,
        media_type=media_type,
        headers=headers,
        background=BackgroundTask(path.unlink, missing_ok=True),
    )


@router.get(
    "/{document_id}/text-preview",
    response_model=TextPreviewResponse,
)
def get_document_text_preview(
    document_id: str,
    manager: DocumentManager = Depends(get_document_manager),
) -> TextPreviewResponse:
    try:
        record, path = manager.stage_document(document_id)
    except DocumentNotFound as error:
        raise HTTPException(status_code=404, detail="Document not found.") from error
    except DocumentNotReady as error:
        raise HTTPException(
            status_code=409, detail="Document is not ready to view."
        ) from error

    content_type = (record.content_type or "").split(";", 1)[0].strip().lower()
    if content_type != "text/plain":
        path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=415, detail="Only plain-text documents have text previews."
        )

    try:
        with path.open("rb") as source:
            content = source.read(_TEXT_PREVIEW_MAX_BYTES + 1)
    finally:
        path.unlink(missing_ok=True)
    return TextPreviewResponse(
        text=content[:_TEXT_PREVIEW_MAX_BYTES].decode("utf-8", errors="replace"),
        truncated=len(content) > _TEXT_PREVIEW_MAX_BYTES,
    )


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
