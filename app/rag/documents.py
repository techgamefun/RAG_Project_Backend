import hashlib
import json
from typing import Any, Mapping, TypedDict


class DocumentPayload(TypedDict):
    id: str
    text: str
    metadata: dict[str, str | int | float | bool]


def _metadata_key(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def source_key(source_path: str) -> str:
    return _metadata_key(source_path)


def document_key(document_id: str) -> str:
    return _metadata_key(document_id)


def _metadata_value(value: Any) -> str | int | float | bool:
    if isinstance(value, (str, int, float, bool)):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def build_document_payloads(
    extracted: Mapping[str, Any],
    source_path: str,
    ingestion_id: str,
    document_id: str | None = None,
) -> list[DocumentPayload]:
    common_metadata: dict[str, str | int | float | bool] = {
        "source_path": source_path,
        "source_key": source_key(source_path),
        "filename": str(extracted["filename"]),
        "content_type": str(extracted.get("content_type") or ""),
        "ingestion_id": ingestion_id,
    }
    if document_id is not None:
        common_metadata["document_id"] = document_id
        common_metadata["document_key"] = document_key(document_id)
    for key, value in (extracted.get("metadata") or {}).items():
        if value is not None:
            common_metadata[f"document_{key}"] = _metadata_value(value)

    payloads = []
    for position, element in enumerate(extracted.get("elements") or []):
        text = str(element.get("text") or "").strip()
        if not text:
            continue
        metadata = {
            **common_metadata,
            "element_type": str(element.get("type") or "Unknown"),
        }
        for key, value in (element.get("metadata") or {}).items():
            if value is not None:
                metadata[f"element_{key}"] = _metadata_value(value)
        payloads.append(
            {
                "id": f"{ingestion_id}:{position}",
                "text": text,
                "metadata": metadata,
            }
        )

    if not payloads:
        text = str(extracted.get("text") or "").strip()
        if text:
            payloads.append(
                {
                    "id": f"{ingestion_id}:0",
                    "text": text,
                    "metadata": {**common_metadata, "element_type": "Document"},
                }
            )
    return payloads


def to_llama_documents(payloads: list[DocumentPayload]) -> list[Any]:
    from llama_index.core import Document

    return [
        Document(id_=item["id"], text=item["text"], metadata=item["metadata"])
        for item in payloads
    ]
