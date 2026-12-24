import unittest
from types import SimpleNamespace
from unittest.mock import patch

import groq
import httpx

from app.rag.config import RagSettings
from app.rag.llm import synthesize_answer


class GroqSynthesisRetryTests(unittest.TestCase):
    def test_retries_a_503_then_returns_the_answer(self) -> None:
        settings = RagSettings(
            database_url="postgresql+psycopg://user:password@localhost/testdb",
            groq_api_key="test-key",
            rag_max_context_chars=5,
        )
        error = groq.APIStatusError(
            "service unavailable",
            response=httpx.Response(
                503,
                headers={"x-ratelimit-remaining-requests": "2"},
                request=httpx.Request(
                    "POST", "https://api.groq.com/openai/v1/chat/completions"
                ),
            ),
            body=None,
        )
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="Grounded answer"))
            ]
        )
        with patch("app.rag.llm.groq.Groq") as groq_client, patch(
            "app.rag.llm.time.sleep"
        ) as sleep, patch("app.rag.llm.random.uniform", return_value=0.25):
            groq_client.return_value.chat.completions.create.side_effect = [
                error,
                response,
            ]

            answer = synthesize_answer(
                "What happened?", [{"text": "The project launched."}], settings
            )

        self.assertEqual(answer, "Grounded answer")
        self.assertEqual(
            groq_client.return_value.chat.completions.create.call_count, 2
        )
        messages = groq_client.return_value.chat.completions.create.call_args.kwargs[
            "messages"
        ]
        self.assertIn("Context:\nThe p\n\nQuestion:", messages[1]["content"])
        sleep.assert_called_once_with(1.25)
