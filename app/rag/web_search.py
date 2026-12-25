from typing import Any

import httpx


_TAVILY_SEARCH_URL = "https://api.tavily.com/search"
_MAX_RESULTS = 5
_MAX_RESULT_CHARS = 2000
_REQUEST_TIMEOUT_SECONDS = 15.0


def search_web(query: str, api_key: str) -> list[dict[str, Any]]:
    response = httpx.post(
        _TAVILY_SEARCH_URL,
        json={
            "api_key": api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": _MAX_RESULTS,
            "include_answer": False,
        },
        timeout=_REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("Tavily returned an invalid search response.")
    results = payload.get("results")
    if not isinstance(results, list):
        raise RuntimeError("Tavily returned an invalid search response.")

    normalized_results: list[dict[str, Any]] = []
    for result in results[:_MAX_RESULTS]:
        if not isinstance(result, dict):
            raise RuntimeError("Tavily returned an invalid search result.")
        title = result.get("title")
        url = result.get("url")
        content = result.get("content")
        score = result.get("score")
        if not all(isinstance(value, str) for value in (title, url, content)):
            raise RuntimeError("Tavily returned an incomplete search result.")
        normalized_results.append(
            {
                "title": title,
                "url": url,
                "content": content[:_MAX_RESULT_CHARS],
                "score": score if isinstance(score, (float, int)) else None,
            }
        )
    return normalized_results
