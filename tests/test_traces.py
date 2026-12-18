import json
from pathlib import Path

import numpy as np
import pytest

import request_cache
from async_api_connector import APIConnector
from conftest import SEARCH_RAG
from data.book_haystack import BookHaystack
from rag import RAGConfig
from request_cache import compact_request
from traces import TraceMismatch, rebuild_trace


@pytest.fixture
def episodes(make_tester, fake_embedder, search_model, tmp_path, monkeypatch):
    """Runs a search-mode test with long strings digested in the request cache; returns what rebuilding one needs
    and the request bodies the mock transport saw."""
    def run(inline_limit=50, rag=SEARCH_RAG):
        monkeypatch.setattr(request_cache, "INLINE_TEXT_LIMIT", inline_limit)
        model, bodies = search_model
        tester = make_tester(str(tmp_path / "run"), rag=rag, search_model=model)
        tester.evaluate()
        (result_file,) = (tmp_path / "run").iterdir()
        data = json.loads(result_file.read_text())
        haystack = BookHaystack(data["haystack_path"])
        encode, decode = tester.api_connector.encode, tester.api_connector.decode
        return data, str(tmp_path / "cache"), encode, decode, haystack, bodies
    return run


def cache_file(cache_dir, request_hash):
    (path,) = Path(cache_dir).rglob(f"{request_hash}.json")
    return path


def last_body(result, cache_dir, bodies):
    """The last request the model saw in an episode: the recorded body that the cache file stores as the same digest."""
    stored = json.loads(cache_file(cache_dir, result["turns"][-1]["request_hash"]).read_text())["request"]["body"]
    (body,) = [b for b in bodies if compact_request(b["messages"]) == stored["messages"]]
    return body


def test_rebuilt_trace_matches_what_the_model_saw(episodes):
    data, cache_dir, encode, decode, haystack, bodies = episodes()
    for i, result in enumerate(data["results"]):
        trace = rebuild_trace(data, i, cache_dir, encode, decode, haystack)
        seen = last_body(result, cache_dir, bodies)["messages"]
        assert [m for m in trace if m["role"] == "tool"] == [m for m in seen if m["role"] == "tool"]
        assert trace[:-1] == seen
        assert trace[-1] == {"role": "assistant", "content": result["response"]}
        assert all(len(m["content"]) > 50 for m in trace if m["role"] == "tool")   # they were digested in the cache


def test_inline_passages_are_rebuilt_too(episodes):
    data, cache_dir, encode, decode, haystack, bodies = episodes(inline_limit=2000)
    trace = rebuild_trace(data, 0, cache_dir, encode, decode, haystack)
    assert trace[:-1] == last_body(data["results"][0], cache_dir, bodies)["messages"]


def tamper(cache_dir, request_hash, edit):
    path = cache_file(cache_dir, request_hash)
    entry = json.loads(path.read_text())
    edit(entry["request"]["body"]["messages"])
    path.write_text(json.dumps(entry))


def test_a_wrong_passage_raises(episodes):
    data, cache_dir, encode, decode, haystack, _ = episodes()
    request_hash = data["results"][0]["turns"][-1]["request_hash"]
    tamper(cache_dir, request_hash, lambda messages: [m["content"].update(sha256="0" * 64)
                                                      for m in messages if isinstance(m.get("content"), dict)])
    with pytest.raises(TraceMismatch, match="sha256"):
        rebuild_trace(data, 0, cache_dir, encode, decode, haystack)


def test_an_inline_tool_result_that_no_search_returns_raises(episodes):
    data, cache_dir, encode, decode, haystack, _ = episodes(inline_limit=2000)

    def edit(messages):
        next(m for m in messages if m["role"] == "tool")["content"] += " tampered"
    tamper(cache_dir, data["results"][0]["turns"][-1]["request_hash"], edit)
    with pytest.raises(TraceMismatch):
        rebuild_trace(data, 0, cache_dir, encode, decode, haystack)


def test_a_digested_system_prompt_nobody_can_rebuild_raises(episodes):
    data, cache_dir, encode, decode, haystack, _ = episodes()
    data["system_prompt"] = "x" * 100
    request_hash = data["results"][0]["turns"][-1]["request_hash"]
    tamper(cache_dir, request_hash, lambda messages: messages.insert(0, {
        "role": "system", "content": {"sha256": "1" * 64, "chars": 100, "head": "", "tail": ""}}))
    with pytest.raises(TraceMismatch):
        rebuild_trace(data, 0, cache_dir, encode, decode, haystack)


def test_missing_cache_entry_raises(episodes):
    data, cache_dir, encode, decode, haystack, _ = episodes()
    request_hash = data["results"][0]["turns"][-1]["request_hash"]
    cache_file(cache_dir, request_hash).unlink()
    with pytest.raises(FileNotFoundError, match=request_hash):
        rebuild_trace(data, 0, cache_dir, encode, decode, haystack)


def test_whole_text_fallback_has_no_trace(episodes, monkeypatch):
    async def answer(self, request):   # the fallback sends a plain full-context request
        return {"response": "Yuki", "finish_reason": "stop"}
    monkeypatch.setattr(APIConnector, "_send", answer)
    data, cache_dir, encode, decode, haystack, _ = episodes(rag=RAGConfig(mode="tool", top_k=3))
    assert data["results"][0]["rag"]["fallback"] == "whole_text"
    with pytest.raises(ValueError, match="whole text"):
        rebuild_trace(data, 0, cache_dir, encode, decode, haystack)


def test_a_haystack_with_a_distractor_cannot_be_re_placed(episodes):
    data, cache_dir, encode, decode, haystack, _ = episodes()
    data["distractor"] = "Some distractor."
    with pytest.raises(ValueError, match="distractor"):
        rebuild_trace(data, 0, cache_dir, encode, decode, haystack)


def test_another_book_is_rejected(episodes, tmp_path):
    data, cache_dir, encode, decode, _, _ = episodes()
    other = tmp_path / "other.txt"
    other.write_text("Another book.\n" * 100)
    with pytest.raises(ValueError, match="haystack"):
        rebuild_trace(data, 0, cache_dir, encode, decode, BookHaystack(str(other)))


def test_rebuilding_leaves_numpys_global_generator_alone(episodes):
    data, cache_dir, encode, decode, haystack, _ = episodes()
    np.random.seed(7)
    expected = np.random.rand()
    np.random.seed(7)
    rebuild_trace(data, 0, cache_dir, encode, decode, haystack)
    assert np.random.rand() == expected
