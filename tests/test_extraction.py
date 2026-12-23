import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import extraction


class ExtractDocumentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

    def make_file(self, name: str) -> Path:
        path = Path(self.temp_dir.name) / name
        path.write_bytes(b"document")
        return path

    @patch("app.extraction._extract_elements", return_value=[{"type": "Title", "text": "Heading", "metadata": {}}])
    @patch(
        "app.extraction._extract_with_tika",
        return_value={
            "content": "Tika text",
            "metadata": {"Content-Type": ["text/plain"], "title": "Sample"},
        },
    )
    def test_uses_tika_text_for_regular_formats(self, _tika, _elements) -> None:
        result = extraction.extract_document(self.make_file("notes.txt"))

        self.assertEqual(result["text"], "Tika text")
        self.assertEqual(result["content_type"], "text/plain")
        self.assertEqual(result["metadata"]["title"], "Sample")
        self.assertEqual(result["extractors"]["text"], "apache-tika")
        self.assertEqual(result["extractors"]["elements"], "unstructured")

    @patch("app.extraction._extract_with_docling", return_value="# Scanned page")
    @patch("app.extraction._extract_elements", return_value=[])
    @patch(
        "app.extraction._extract_with_tika",
        return_value={"content": "Tika fallback", "metadata": {}},
    )
    def test_uses_docling_text_for_layout_formats(self, _tika, _elements, _docling) -> None:
        result = extraction.extract_document(self.make_file("scan.pdf"))

        self.assertEqual(result["text"], "# Scanned page")
        self.assertEqual(result["extractors"]["text"], "docling")

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            extraction.extract_document(Path(self.temp_dir.name) / "missing.pdf")


if __name__ == "__main__":
    unittest.main()
