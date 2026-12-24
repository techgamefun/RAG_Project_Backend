import logging
import random
import time
from typing import Any

import groq

from app.rag.config import RagSettings


_MAX_RETRIES = 2
_BASE_BACKOFF_SECONDS = 1.0
_LOGGER = logging.getLogger(__name__)


def synthesize_answer(
    question: str,
    chunks: list[dict[str, Any]],
    settings: RagSettings,
) -> str:
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY must be set to synthesize an answer.")

    context = "\n\n".join(str(chunk["text"]) for chunk in chunks)
    context = context[: settings.rag_max_context_chars]
    client = groq.Groq(api_key=settings.groq_api_key)

    for attempt in range(_MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=settings.groq_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Answer the question using only the supplied context. "
                            "If the context does not contain the answer, say so."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context}\n\nQuestion:\n{question}",
                    },
                ],
            )
        except groq.APIStatusError as error:
            if error.status_code not in {429, 503}:
                raise

            headers = {
                name: value
                for name, value in error.response.headers.items()
                if name.lower() == "retry-after"
                or name.lower().startswith("x-ratelimit-")
            }
            _LOGGER.warning(
                "Groq request failed for model %s with status %s; "
                "rate-limit headers: %s",
                settings.groq_model,
                error.status_code,
                headers,
            )
            if error.status_code not in {429, 503}:
                raise
            if attempt >= _MAX_RETRIES:
                raise

            delay = _BASE_BACKOFF_SECONDS * (2**attempt) + random.uniform(0, 1)
            time.sleep(delay)
            continue

        if not response.choices or response.choices[0].message.content is None:
            raise RuntimeError("Groq returned no synthesized answer.")
        return response.choices[0].message.content

    raise RuntimeError("Groq answer synthesis ended unexpectedly.")
