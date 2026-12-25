import unittest
from types import SimpleNamespace
from unittest.mock import patch

import groq
import httpx

from app.rag.config import RagSettings
from app.rag.llm import synthesize_answer, synthesize_answer_with_sources


class GroqSynthesisRetryTests(unittest.TestCase):
    def test_includes_recent_conversation_before_the_current_question(self) -> None:
        settings = RagSettings(
            database_url="postgresql+psycopg://user:password@localhost/testdb",
            groq_api_key="test-key",
        )
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="Follow-up answer"))
            ]
        )
        history = [
            {"role": "user", "content": "What happened in June?"},
            {"role": "assistant", "content": "The project launched."},
        ]
        with patch("app.rag.llm.groq.Groq") as groq_client:
            groq_client.return_value.chat.completions.create.return_value = response

            synthesize_answer("How about the budget?", [], settings, history)

        messages = groq_client.return_value.chat.completions.create.call_args.kwargs[
            "messages"
        ]
        self.assertEqual(
            messages[1:3],
            [
                {"role": "user", "content": "What happened in June?"},
                {"role": "assistant", "content": "The project launched."},
            ],
        )
        self.assertIn("Question:\nHow about the budget?", messages[3]["content"])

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

    def test_searches_web_when_groq_requests_the_search_tool(self) -> None:
        settings = RagSettings(
            database_url="postgresql+psycopg://user:password@localhost/testdb",
            groq_api_key="test-key",
            tavily_api_key="test-tavily-key",
        )
        search_call = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(
                name="tavily_search",
                arguments='{"query":"latest project status"}',
            ),
        )
        tool_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=None, tool_calls=[search_call])
                )
            ]
        )
        answer_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="The project is active [source](https://example.com).",
                        tool_calls=None,
                    )
                )
            ]
        )
        with patch("app.rag.llm.groq.Groq") as groq_client, patch(
            "app.rag.llm.search_web",
            return_value=[
                {
                    "title": "Project status",
                    "url": "https://example.com",
                    "content": "The project is active.",
                    "score": 0.9,
                }
            ],
        ) as search:
            groq_client.return_value.chat.completions.create.side_effect = [
                tool_response,
                answer_response,
            ]

            answer, sources = synthesize_answer_with_sources(
                "What is the latest project status?", [], settings
            )

        self.assertIn("active", answer)
        self.assertEqual(sources[0]["metadata"]["url"], "https://example.com")
        search.assert_called_once_with("latest project status", "test-tavily-key")
        self.assertEqual(
            groq_client.return_value.chat.completions.create.call_count, 2
        )
        final_messages = (
            groq_client.return_value.chat.completions.create.call_args.kwargs[
                "messages"
            ]
        )
        self.assertEqual(final_messages[-1]["role"], "tool")


class GroqSynthesisWithoutWebTests(unittest.TestCase):
    def test_does_not_enable_web_tools_without_a_tavily_key(self) -> None:
        settings = RagSettings(
            database_url="postgresql+psycopg://user:password@localhost/testdb",
            groq_api_key="test-key",
        )
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Grounded answer", tool_calls=None)
                )
            ]
        )
        with patch("app.rag.llm.groq.Groq") as groq_client:
            groq_client.return_value.chat.completions.create.return_value = response

            answer = synthesize_answer("What happened?", [], settings)

        self.assertEqual(answer, "Grounded answer")
        kwargs = groq_client.return_value.chat.completions.create.call_args.kwargs
        self.assertNotIn("tools", kwargs)
