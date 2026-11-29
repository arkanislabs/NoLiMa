"""
HTTP transport for the search-tool agent: a request cache under the agent's AsyncOpenAI client, plus a
per-episode log of the turns (one per 2xx response).

The cache record is exactly what the provider sees (endpoint, model and the full JSON body, no headers),
so an identical request, such as the first turn of every placement of a test, is sent once.
"""

import json
from contextvars import ContextVar
from typing import Optional

import httpx

from request_cache import RequestCache, request_key

AGENT_API_PROVIDER = "openrouter_agent"

# Passed through on a non-2xx response (never cached), so the OpenAI client's own retries wait as the provider asks
RETRY_HEADERS = ("retry-after", "retry-after-ms", "x-should-retry")

# Each episode sets a fresh list before running its agent; the transport appends one summary per 2xx response.
TURN_LOG: ContextVar[Optional[list]] = ContextVar("TURN_LOG", default=None)


def turn_summary(body: dict, request_hash: str, cache_hit: bool) -> dict:
    """The per-turn fields of an episode result, read from a chat completion body."""
    usage = body.get("usage") or {}
    choices = body.get("choices") or [{}]
    return {
        "request_hash": request_hash,
        "request_cache_hit": cache_hit,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cost": usage.get("cost"),
        "provider": body.get("provider"),
        "finish_reason": choices[0].get("finish_reason"),
    }


def _is_success(status: int) -> bool:
    return 200 <= status < 300


class CachingTransport(httpx.AsyncBaseTransport):
    def __init__(self, cache: Optional[RequestCache], inner: Optional[httpx.AsyncBaseTransport] = None) -> None:
        self.cache = cache
        self.inner = inner if inner is not None else httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = _json_body(request)
        if request.method != "POST" or body is None:
            return await self.inner.handle_async_request(request)

        record = {
            "api_provider": AGENT_API_PROVIDER,
            "api_url": str(request.url),
            "model": body.get("model"),
            "body": body,
        }

        async def send(_: dict) -> dict:
            response = await self.inner.handle_async_request(request)
            await response.aread()
            try:
                payload = json.loads(response.content)
            except ValueError:
                payload = {"raw": response.text}
            finish_reason = None
            if _is_success(response.status_code) and isinstance(payload, dict):
                finish_reason = ((payload.get("choices") or [{}])[0]).get("finish_reason")
            output = {"status": response.status_code, "body": payload, "finish_reason": finish_reason}
            if not _is_success(response.status_code):
                output["headers"] = {k: response.headers[k] for k in RETRY_HEADERS if k in response.headers}
            return output

        if self.cache is None:
            output, cache_hit = await send(record), False
        else:
            output, cache_hit = await self.cache.fetch(record, send)

        log = TURN_LOG.get()
        if log is not None and _is_success(output["status"]) and isinstance(output["body"], dict):
            log.append(turn_summary(output["body"], request_key(record), cache_hit))
        return httpx.Response(output["status"], json=output["body"], headers=output.get("headers"), request=request)


def _json_body(request: httpx.Request) -> Optional[dict]:
    try:
        body = json.loads(request.content)
    except ValueError:
        return None
    return body if isinstance(body, dict) else None
