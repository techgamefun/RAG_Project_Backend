class DocumentManagerError(Exception):
    pass


class InvalidUpload(DocumentManagerError):
    pass


class UploadTooLarge(DocumentManagerError):
    pass


class DocumentNotFound(DocumentManagerError):
    pass


class InvalidDocumentName(DocumentManagerError):
    pass


class DocumentNotReady(DocumentManagerError):
    pass


class DocumentNotRenameable(DocumentManagerError):
    pass


class DocumentNotRetryable(DocumentManagerError):
    pass


class DocumentProcessingFailed(DocumentManagerError):
    def __init__(self, document_id: str) -> None:
        super().__init__("The uploaded file could not be processed.")
        self.document_id = document_id


class DocumentDeletionFailed(DocumentManagerError):
    pass
