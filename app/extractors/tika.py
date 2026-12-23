from pathlib import Path
from typing import Any


def extract_with_tika(path: Path) -> dict[str, Any]:
    from tika import parser

    parsed = parser.from_file(str(path))
    status = parsed.get("status")
    if status is not None and status != 200:
        raise RuntimeError(f"Apache Tika failed to parse the document (status {status}).")
    return parsed
