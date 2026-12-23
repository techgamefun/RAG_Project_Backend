from pathlib import Path
from typing import Any

from app.extractors.serialization import json_safe


def extract_elements(path: Path) -> list[dict[str, Any]]:
    from unstructured.partition.auto import partition

    elements = partition(filename=str(path))
    return [
        {
            "type": getattr(element, "category", element.__class__.__name__),
            "text": str(element),
            "metadata": json_safe(element.metadata.to_dict()),
        }
        for element in elements
    ]
