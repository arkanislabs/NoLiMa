import asyncio
import contextvars
import glob
import os

import httpx

from agent_transport import TURN_LOG, CachingTransport, turn_summary
from request_cache import RequestCache

URL = "https://openrouter.ai/api/v1/chat/completions"
BODY = {"model": "deepseek/deepseek-v4", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.0}


def completion(cost=0.001, provider="Cloudflare"):
    return {
        "provider": provider,
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "hello"}}],
        "usage": {
            "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": cost,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 2},
        },
    }


def post(transport, body=BODY, headers=None):
    async def run():
        async with httpx.AsyncClient(transport=transport) as client:
            return await client.post(URL, json=body, headers=headers)
    return asyncio.run(run())


def test_post_is_cached_by_body(tmp_path):
    calls = []

    def h(request):
        calls.append(request)
        return httpx.Response(200, json=completion())

    transport = CachingTransport(RequestCache(str(tmp_path)), inner=httpx.MockTransport(h))
    first, second = post(transport), post(transport)
    assert len(calls) == 1
    assert first.json() == second.json() == completion()
    assert len(glob.glob(os.path.join(str(tmp_path), "deepseek_deepseek-v4", "*", "*.json"))) == 1


def test_key_ignores_headers_but_not_body(tmp_path):
    calls = []

    def h(request):
        calls.append(request)
        return httpx.Response(200, json=completion())

    transport = CachingTransport(RequestCache(str(tmp_path)), inner=httpx.MockTransport(h))
    post(transport, headers={"Authorization": "Bearer a"})
    post(transport, headers={"Authorization": "Bearer b"})
    assert len(calls) == 1
    post(transport, body={**BODY, "temperature": 0.7})
    assert len(calls) == 2


def test_errors_are_not_cached(tmp_path):
    responses = [httpx.Response(429, json={"error": "slow down"}), httpx.Response(200, json=completion())]
    calls = []

    def h(request):
        calls.append(request)
        return responses[len(calls) - 1]

    transport = CachingTransport(RequestCache(str(tmp_path)), inner=httpx.MockTransport(h))
    assert post(transport).status_code == 429
    assert post(transport).status_code == 200
    assert len(calls) == 2
    assert len(glob.glob(os.path.join(str(tmp_path), "*", "*", "*.json"))) == 1


def test_turn_log_records_each_response(tmp_path):
    transport = CachingTransport(RequestCache(str(tmp_path)),
                                 inner=httpx.MockTransport(lambda r: httpx.Response(200, json=completion(0.005))))
    log = []

    def episode():
        TURN_LOG.set(log)
        post(transport)
        post(transport)

    contextvars.copy_context().run(episode)
    assert [t["request_cache_hit"] for t in log] == [False, True]
    assert all(t["cost"] == 0.005 and t["provider"] == "Cloudflare" for t in log)
    assert log[0]["request_hash"] == log[1]["request_hash"]
    assert TURN_LOG.get() is None


def test_without_cache_every_post_is_sent_and_logged():
    calls = []

    def h(request):
        calls.append(request)
        return httpx.Response(200, json=completion())

    transport = CachingTransport(None, inner=httpx.MockTransport(h))
    log = []

    def episode():
        TURN_LOG.set(log)
        post(transport)
        post(transport)

    contextvars.copy_context().run(episode)
    assert len(calls) == 2
    assert [t["request_cache_hit"] for t in log] == [False, False]


def test_error_responses_are_not_logged_and_other_requests_pass_through(tmp_path):
    def h(request):
        if request.method == "GET":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(500, json={"error": "boom"})

    transport = CachingTransport(RequestCache(str(tmp_path)), inner=httpx.MockTransport(h))
    log = []

    def episode():
        TURN_LOG.set(log)
        assert post(transport).status_code == 500

        async def get():
            async with httpx.AsyncClient(transport=transport) as client:
                return await client.get(URL)
        assert asyncio.run(get()).json() == {"ok": True}

    contextvars.copy_context().run(episode)
    assert log == []


def test_turn_summary_handles_missing_usage_fields():
    summary = turn_summary({"choices": [{"finish_reason": "length"}], "usage": {"prompt_tokens": 3}}, "abc", False)
    assert summary == {
        "request_hash": "abc", "request_cache_hit": False, "prompt_tokens": 3, "completion_tokens": None,
        "total_tokens": None, "cached_tokens": None, "reasoning_tokens": None, "cost": None,
        "provider": None, "finish_reason": "length",
    }


def test_error_responses_keep_the_retry_headers(tmp_path):
    headers = {"retry-after": "2", "retry-after-ms": "1500", "x-should-retry": "true", "x-other": "dropped"}
    responses = [httpx.Response(429, json={"error": "slow down"}, headers=headers),
                 httpx.Response(200, json=completion(), headers=headers)]
    transport = CachingTransport(RequestCache(str(tmp_path)), inner=httpx.MockTransport(lambda r: responses.pop(0)))
    limited, ok = post(transport), post(transport)
    assert limited.status_code == 429
    assert {k: limited.headers.get(k) for k in headers} == {**headers, "x-other": None}
    assert ok.status_code == 200 and "retry-after" not in ok.headers   # a 2xx is the cached record, as replayed
