import unittest
from unittest.mock import patch

from app.rag.web_search import search_web


class TavilySearchTests(unittest.TestCase):
    def test_normalizes_and_limits_search_results(self) -> None:
        results = [
            {
                "title": f"Result {index}",
                "url": f"https://example.com/{index}",
                "content": "x" * 2500,
                "score": 0.9,
            }
            for index in range(6)
        ]
        with patch("app.rag.web_search.httpx.post") as post:
            post.return_value.json.return_value = {"results": results}

            normalized = search_web("latest news", "test-key")

        self.assertEqual(len(normalized), 5)
        self.assertEqual(len(normalized[0]["content"]), 2000)
        self.assertEqual(normalized[0]["url"], "https://example.com/0")
        post.assert_called_once()
        self.assertEqual(post.call_args.kwargs["json"]["query"], "latest news")
        self.assertEqual(post.call_args.kwargs["json"]["api_key"], "test-key")

    def test_reports_invalid_search_results(self) -> None:
        with patch("app.rag.web_search.httpx.post") as post:
            post.return_value.json.return_value = {"results": [{"url": "missing"}]}

            with self.assertRaisesRegex(RuntimeError, "incomplete search result"):
                search_web("latest news", "test-key")
