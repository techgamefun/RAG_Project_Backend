from pathlib import Path
from typing import Any

from app.extractors.docling import extract_with_docling as _extract_with_docling
from app.extractors.serialization import json_safe
from app.extractors.tika import extract_with_tika as _extract_with_tika
from app.extractors.unstructured import extract_elements as _extract_elements


_DOCLING_EXTENSIONS = {
    ".bmp",
    ".docx",
    ".jpeg",
    ".jpg",
    ".pdf",
    ".png",
    ".pptx",
    ".tif",
    ".tiff",
    ".xlsx",
}


def extract_document(file_path: str | Path) -> dict[str, Any]:
    """Extract universal text and metadata, typed elements, and layout-aware text."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a document file, received: {path}")

    tika_result = _extract_with_tika(path)
    metadata = json_safe(tika_result.get("metadata") or {})
    elements = _extract_elements(path)
    uses_docling = path.suffix.lower() in _DOCLING_EXTENSIONS

    if uses_docling:
        text = _extract_with_docling(path)
    else:
        text = tika_result.get("content") or ""

    tika_metadata = tika_result.get("metadata") or {}
    content_type = tika_metadata.get("Content-Type")
    if isinstance(content_type, list):
        content_type = content_type[0] if content_type else None

    return {
        "filename": path.name,
        "content_type": content_type,
        "text": text,
        "metadata": metadata,
        "elements": elements,
        "extractors": {
            "text": "docling" if uses_docling else "apache-tika",
            "metadata": "apache-tika",
            "elements": "unstructured",
        },
    }
