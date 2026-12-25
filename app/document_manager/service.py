import logging
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Callable, Any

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
from app.document_manager.registry import DocumentRecord, DocumentRegistry
from app.document_manager.settings import DocumentManagerSettings
from app.document_manager.storage import DocumentFileStorage, create_file_storage
from app.rag.service import delete_document_index, ingest_file


logger = logging.getLogger(__name__)
_UPLOAD_CHUNK_SIZE = 1024 * 1024
_SAFE_EXTENSION = re.compile(r"\.[a-zA-Z0-9]{1,10}\Z")


class DocumentManager:
    def __init__(
        self,
        settings: DocumentManagerSettings | None = None,
        registry: DocumentRegistry | None = None,
        ingest: Callable[..., dict[str, Any]] = ingest_file,
        delete_index: Callable[[str], None] = delete_document_index,
        storage_factory: Callable[
            [str, DocumentManagerSettings], DocumentFileStorage
        ] = create_file_storage,
    ) -> None:
        self.settings = settings or DocumentManagerSettings.from_env()
        self.registry = registry or DocumentRegistry(
            self.settings.database_url, self.settings.registry_path
        )
        self._ingest = ingest
        self._delete_index = delete_index
        self._storage_factory = storage_factory
        self._storages: dict[str, DocumentFileStorage] = {}

    def initialize(self) -> None:
        self.settings.staging_dir.mkdir(parents=True, exist_ok=True)
        self.registry.initialize()
        self._storage_for(self.settings.storage_backend)

    def close(self) -> None:
        try:
            for storage in self._storages.values():
                storage.close()
        finally:
            self.registry.close()

    def list_documents(self, limit: int, offset: int) -> list[DocumentRecord]:
        return self.registry.list(limit=limit, offset=offset)

    def get_document(self, document_id: str) -> DocumentRecord:
        record = self.registry.get(document_id)
        if record is None:
            raise DocumentNotFound(document_id)
        return record

    def rename_document(self, document_id: str, filename: str) -> DocumentRecord:
        record = self.get_document(document_id)
        clean_filename = self._clean_renamed_filename(filename, record.filename)
        if record.status == "deleting":
            raise DocumentNotRenameable(document_id)
        if not self.registry.rename(document_id, clean_filename):
            current = self.registry.get(document_id)
            if current is None:
                raise DocumentNotFound(document_id)
            raise DocumentNotRenameable(document_id)
        return self.get_document(document_id)

    def stage_document(self, document_id: str) -> tuple[DocumentRecord, Path]:
        record = self.get_document(document_id)
        if record.status != "ready":
            raise DocumentNotReady(document_id)

        extension = Path(record.filename).suffix.lower()
        if extension and not _SAFE_EXTENSION.fullmatch(extension):
            extension = ""
        self.settings.staging_dir.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix="preview-",
            suffix=extension,
            dir=self.settings.staging_dir,
        )
        os.close(descriptor)
        temporary_path = Path(temporary_name)
        try:
            self._storage_for(record.storage_backend).download(
                record.storage_key, temporary_path
            )
        except Exception:
            self._remove_file(temporary_path)
            logger.exception("Could not stage document %s for preview", document_id)
            raise
        return record, temporary_path

    def upload_document(
        self, filename: str | None, content_type: str | None, stream: BinaryIO
    ) -> DocumentRecord:
        clean_filename = self._clean_filename(filename)
        document_id = str(uuid.uuid4())
        extension = Path(clean_filename).suffix.lower()
        if extension and not _SAFE_EXTENSION.fullmatch(extension):
            raise InvalidUpload("Filename has an unsupported extension.")

        staging_path = self.settings.staging_dir / f"{document_id}{extension}"
        self._save_upload(stream, staging_path)
        try:
            storage = self._storage_for(self.settings.storage_backend)
            storage_key = storage.store(
                staging_path,
                document_id,
                clean_filename,
                content_type,
            )
        except Exception:
            self._remove_file(staging_path)
            raise

        now = datetime.now(timezone.utc).isoformat()
        record = DocumentRecord(
            id=document_id,
            filename=clean_filename,
            content_type=content_type,
            storage_backend=storage.backend,
            storage_key=storage_key,
            status="processing",
            documents_indexed=0,
            created_at=now,
            updated_at=now,
        )
        try:
            self.registry.create(record)
        except Exception:
            try:
                storage.delete(storage_key)
            except Exception:
                logger.exception("Could not remove unregistered upload %s", document_id)
            self._remove_file(staging_path)
            raise

        try:
            self._process_staged_file(record, staging_path)
        finally:
            self._remove_file(staging_path)

        return self.get_document(document_id)

    def retry_document(self, document_id: str) -> DocumentRecord:
        record = self.get_document(document_id)
        if record.status != "failed" or not self.registry.mark_processing(document_id):
            raise DocumentNotRetryable(document_id)

        extension = Path(record.filename).suffix.lower()
        staging_path = self.settings.staging_dir / f"{document_id}{extension}"
        try:
            storage = self._storage_for(record.storage_backend)
            storage.download(record.storage_key, staging_path)
            self._process_staged_file(record, staging_path)
        except DocumentProcessingFailed:
            raise
        except Exception as error:
            logger.exception("Could not retry document processing for id %s", document_id)
            self._mark_failed(document_id, error)
            raise DocumentProcessingFailed(document_id) from error
        finally:
            self._remove_file(staging_path)

        return self.get_document(document_id)

    def _process_staged_file(
        self, record: DocumentRecord, staging_path: Path
    ) -> None:
        try:
            result = self._ingest(
                staging_path,
                document_id=record.id,
                source_path=f"document://{record.id}",
            )
            self.registry.mark_ready(
                record.id,
                result.get("content_type") or record.content_type,
                int(result["documents_indexed"]),
            )
        except Exception as error:
            logger.exception("Document processing failed for id %s", record.id)
            self._mark_failed(record.id, error)
            raise DocumentProcessingFailed(record.id) from error

    def _mark_failed(self, document_id: str, error: Exception) -> None:
        try:
            self._delete_index(document_id)
        except Exception:
            logger.exception("Index cleanup failed for document id %s", document_id)
        try:
            self.registry.mark_failed(document_id, str(error))
        except Exception:
            logger.exception("Could not save failed status for document id %s", document_id)

    def delete_document(self, document_id: str) -> None:
        record = self.get_document(document_id)
        try:
            self.registry.mark_deleting(document_id)
            self._delete_index(document_id)
            storage = self._storage_for(record.storage_backend)
            storage.delete(record.storage_key)
            self.registry.delete(document_id)
        except Exception as error:
            logger.exception("Document deletion failed for id %s", document_id)
            raise DocumentDeletionFailed(
                "Document deletion did not complete; retry the request."
            ) from error

    def _storage_for(self, backend: str) -> DocumentFileStorage:
        if backend not in self._storages:
            self._storages[backend] = self._storage_factory(backend, self.settings)
        return self._storages[backend]

    def _save_upload(self, stream: BinaryIO, destination: Path) -> None:
        self.settings.staging_dir.mkdir(parents=True, exist_ok=True)
        total_bytes = 0
        created = False
        try:
            with destination.open("xb") as output:
                created = True
                while True:
                    chunk = stream.read(_UPLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > self.settings.max_upload_bytes:
                        raise UploadTooLarge(
                            f"Upload exceeds the {self.settings.max_upload_bytes}-byte limit."
                        )
                    output.write(chunk)
        except Exception:
            if created:
                self._remove_file(destination)
            raise
        if total_bytes == 0:
            self._remove_file(destination)
            raise InvalidUpload("Uploaded file is empty.")

    @staticmethod
    def _clean_filename(filename: str | None) -> str:
        if not filename or not filename.strip():
            raise InvalidUpload("A filename is required.")
        clean_filename = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
        if clean_filename in {"", ".", ".."}:
            raise InvalidUpload("A valid filename is required.")
        return clean_filename

    @staticmethod
    def _clean_renamed_filename(filename: str, current_filename: str) -> str:
        clean_filename = filename.strip()
        if (
            not clean_filename
            or clean_filename in {".", ".."}
            or "/" in clean_filename
            or "\\" in clean_filename
            or len(clean_filename) > 255
        ):
            raise InvalidDocumentName("A valid filename of at most 255 characters is required.")
        if Path(clean_filename).suffix.lower() != Path(current_filename).suffix.lower():
            raise InvalidDocumentName("The document file extension cannot be changed.")
        return clean_filename

    @staticmethod
    def _remove_file(file_path: Path) -> None:
        if file_path.exists():
            file_path.unlink()
