from pathlib import Path


def extract_with_docling(path: Path) -> str:
    from docling.document_converter import DocumentConverter

    result = DocumentConverter().convert(str(path))
    return result.document.export_to_markdown()
