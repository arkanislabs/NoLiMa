import asyncio
import json

import httpx
import numpy as np
import pytest
from pydantic_ai.exceptions import ModelAPIError

from rag import RAGConfig, build_index
from request_cache import RequestCache
from search_agent import (EMPTY_QUERY_RESULT, FULL_TEXT_SEARCH_TASK_TEMPLATE, PASSAGE_SEPARATOR, SEARCH_BUDGET_SPENT,
                          SEARCH_TASK_TEMPLATE, SearchSession, build_search_agent, build_search_model,
                          run_search_episode, search_model_settings, search_task_template)
from test_rag import CONFIG, FILLER, NEEDLE, decode, encode, keyword_embed

TEXT = FILLER + NEEDLE + "\n" + FILLER


class CountingEmbed:
    """keyword_embed that reports the texts it was given as usage, and counts its calls."""

    def __init__(self):
        self.calls = 0

    async def __call__(self, texts):
        self.calls += 1
        vectors, _ = await keyword_embed(texts)
        return vectors, {"texts_sent": len(texts), "cache_hits": 0, "tokens": 0, "cost": None}


def make_session(text=TEXT, config=CONFIG, embed=None):
    embed = embed or CountingEmbed()
    index = asyncio.run(build_index(text, config, encode, decode, embed))
    return SearchSession(index, NEEDLE, config, embed), embed


def test_search_returns_top_k_passages_in_rank_order():
    session, _ = make_session()
    result = asyncio.run(session.search("Helsinki"))
    blocks = result.split(PASSAGE_SEPARATOR)
    assert len(blocks) == CONFIG.top_k
    retrieved = session.log()["searches"][0]["retrieved"]
    for block, chunk_id in zip(blocks, retrieved):
        assert block == f"[passage {chunk_id}]\n{session.index.chunks[chunk_id]}"
    assert retrieved[0] in session.needle_chunks
    log = session.log()
    assert log["searches"][0]["needle_retrieved"] is True and log["needle_retrieved"] is True
    assert log["searches"][0]["query"] == "Helsinki"
    assert log["searches"][0]["needle_rank"]["dense"] == 1


def test_unranked_search_returns_every_chunk_in_document_order():
    config = RAGConfig(chunk_size=200, chunk_overlap=60, top_k=3)
    text = "x" * 150 + NEEDLE + "y" * 50   # 2 chunks <= top_k
    session, embed = make_session(text, config)
    result = asyncio.run(session.search("Helsinki"))
    assert len(session.index.chunks) == 2 and not session.index.ranked
    assert result == PASSAGE_SEPARATOR.join(f"[passage {i}]\n{c}" for i, c in enumerate(session.index.chunks))
    log = session.log()
    assert log["searches"][0]["retrieved"] == [0, 1] and log["ranked"] is False
    assert log["embedding"]["texts_sent"] == 0 and embed.calls == 0


def test_empty_query_is_answered_without_embedding():
    session, embed = make_session()
    calls_after_index = embed.calls
    assert asyncio.run(session.search("  ")) == EMPTY_QUERY_RESULT
    assert embed.calls == calls_after_index
    assert session.n_searches == 1
    search = session.log()["searches"][0]
    assert search["retrieved"] == [] and search["needle_retrieved"] is False
    assert set(search["needle_rank"].values()) == {None}
    assert search["embedding"]["texts_sent"] == 0


def test_calls_over_budget_are_refused():
    session, _ = make_session(config=RAGConfig(chunk_size=200, chunk_overlap=60, top_k=2, max_searches=2))
    assert session.budget_left == 2
    for _ in range(2):
        assert asyncio.run(session.search("Helsinki")) != SEARCH_BUDGET_SPENT
    assert asyncio.run(session.search("Helsinki")) == SEARCH_BUDGET_SPENT
    assert session.n_searches == 2 and session.budget_refusals == 1 and session.budget_left == 0
    log = session.log()
    assert len(log["searches"]) == 2 and log["n_searches"] == 2 and log["budget_refusals"] == 1


def test_log_sums_embedding_and_flags_first_search():
    session, _ = make_session()
    asyncio.run(session.search("zzz"))   # no signal: the needle chunk ranks last
    asyncio.run(session.search("Helsinki"))
    log = session.log()
    n_chunks = len(session.index.chunks)
    assert log["mode"] == "tool" and log["n_chunks"] == n_chunks and log["ranked"] is True
    assert log["needle_chunks"] == session.needle_chunks
    assert log["first_search_needle_retrieved"] is False and log["needle_retrieved"] is True
    assert log["embedding"]["texts_sent"] == n_chunks + 2
    assert log["context_tokens"] == sum(
        b - a for s in log["searches"] for a, b in (session.index.spans[i] for i in s["retrieved"]))


MODEL_CONFIG = {
    "model": "deepseek/deepseek-v4.1-flash-1017",
    "api_key": "test-key",
    "api_url": "https://openrouter.ai/api/v1",
    "api_provider": "vllm",
    "openrouter_provider": {"only": ["cloudflare"], "allow_fallbacks": False, "require_parameters": True},
    "openrouter_reasoning": {"enabled": False},
    "max_tokens": 192,
    "temperature": 0.0,
    "top_p": 1.0,
    "timeout": 200,
    "max_retries": 0,
}


def completion(content=None, calls=(), finish="stop", cost=0.001):
    """A chat completion that answers with `content` or calls `search` once per query in `calls`."""
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"id": f"call_{i}", "type": "function", "function": {"name": "search", "arguments": json.dumps({"query": q})}}
            for i, q in enumerate(calls)]
        finish = "tool_calls" if finish == "stop" else finish
    return {
        "id": "gen-1", "object": "chat.completion", "created": 0, "model": MODEL_CONFIG["model"], "provider": "Cloudflare",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110, "cost": cost,
                  "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0}},
    }


@pytest.fixture
def scripted_model(tmp_path):
    """build_search_model(...) over a MockTransport that serves the given completions in order and records bodies."""

    def make(responses, config=MODEL_CONFIG):
        script = list(responses)
        bodies = []

        def handler(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=script.pop(0))

        model = build_search_model(config, RequestCache(str(tmp_path / "cache")), inner_transport=httpx.MockTransport(handler))
        return model, bodies

    return make


def run_episode(model, config=CONFIG, system_prompt="You are a helpful assistant."):
    session, _ = make_session(config=config)
    agent = build_search_agent(model, system_prompt, config)
    prompt = SEARCH_TASK_TEMPLATE.format(max_searches=config.max_searches, question="Which character lives in Helsinki?")
    result = asyncio.run(run_search_episode(agent, search_model_settings(MODEL_CONFIG), session, prompt))
    return result, session


def test_episode_searches_then_answers(scripted_model):
    model, bodies = scripted_model([completion(calls=["Helsinki"]), completion("Yuki")])
    result, session = run_episode(model)
    assert result["response"] == "Yuki"
    assert result["n_turns"] == 2 and len(result["turns"]) == 2
    assert result["cost"] == pytest.approx(0.002)
    assert result["prompt_tokens"] == 200 and result["total_tokens"] == 220 and result["cached_tokens"] == 0
    assert result["finish_reason"] == "stop" and result["provider"] == "Cloudflare"
    assert result["request_cache_hit"] is False
    assert "rag" not in result
    assert [m["role"] for m in bodies[1]["messages"]] == ["system", "user", "assistant", "tool"]
    assert "[passage " in bodies[1]["messages"][3]["content"]
    first = bodies[0]
    assert first["tools"][0]["function"]["name"] == "search"
    assert first["max_tokens"] == 192 and first["seed"] == 43
    assert first["provider"] == MODEL_CONFIG["openrouter_provider"]
    assert first["reasoning"] == {"enabled": False}
    assert session.log()["searches"][0]["query"] == "Helsinki"


def test_answer_without_searching(scripted_model):
    model, bodies = scripted_model([completion("Yuki")])
    result, session = run_episode(model)
    assert result["response"] == "Yuki" and result["n_turns"] == 1
    assert session.log()["n_searches"] == 0


def test_parallel_calls_over_budget_then_tool_hidden(scripted_model):
    config = RAGConfig(chunk_size=200, chunk_overlap=60, top_k=2, max_searches=2)
    model, bodies = scripted_model([completion(calls=["a", "b", "c"]), completion("Yuki")])
    result, session = run_episode(model, config=config)
    assert result["response"] == "Yuki"
    assert session.n_searches == 2 and session.budget_refusals == 1
    assert "tools" in bodies[0] and "tools" not in bodies[1]


def test_cut_off_answer_scores_empty(scripted_model):
    model, bodies = scripted_model([completion(calls=["a"]), completion(None, finish="length")])
    result, _ = run_episode(model)
    assert result["response"] == ""
    assert result["finish_reason"] == "length" and "agent_error" not in result
    assert result["cost"] == pytest.approx(0.002) and result["n_turns"] == 2


def test_rerun_replays_from_cache(scripted_model):
    script = [completion(calls=["Helsinki"]), completion("Yuki")]
    model, bodies = scripted_model(script)
    first, first_session = run_episode(model)
    model, bodies = scripted_model(script)
    second, second_session = run_episode(model)
    assert bodies == []
    assert second["request_cache_hit"] is True and first["request_cache_hit"] is False
    assert second["response"] == first["response"] == "Yuki"
    queries = lambda s: [search["query"] for search in s.log()["searches"]]
    assert queries(second_session) == queries(first_session) == ["Helsinki"]


def test_non_openrouter_config_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        build_search_model({**MODEL_CONFIG, "api_url": "http://localhost:1/v1"}, RequestCache(str(tmp_path)))
    with pytest.raises(ValueError):
        build_search_model({**MODEL_CONFIG, "openai_thinking_model": True}, RequestCache(str(tmp_path)))


def test_empty_choices_raise_out_of_the_episode(scripted_model):
    # a 200 with no choices is a provider glitch (ModelAPIError), not a wrong answer: inject mode raises on it too
    model, _ = scripted_model([{**completion("Yuki"), "choices": []}])
    with pytest.raises(ModelAPIError):
        run_episode(model)


def test_tool_retries_exhausted_score_empty_with_agent_error(scripted_model):
    bad_call = completion(calls=["x"])   # calls `search` without its `query` argument
    bad_call["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = json.dumps({"q": "x"})
    model, _ = scripted_model([bad_call] * 5)
    result, session = run_episode(model)
    assert result["response"] == ""
    assert result["finish_reason"] == "agent_error" and "search" in result["agent_error"]
    assert session.n_searches == 0


def test_parallel_searches_are_logged_in_call_order_with_their_turn():
    class SlowFirstEmbed(CountingEmbed):
        async def __call__(self, texts):
            if texts == ["slow"]:
                await asyncio.sleep(0.02)   # the first call's embedding finishes after the second's
            return await super().__call__(texts)

    session, _ = make_session(embed=SlowFirstEmbed())

    async def parallel():
        return await asyncio.gather(session.search("slow", turn=1), session.search("Helsinki", turn=1))

    asyncio.run(parallel())
    searches = session.log()["searches"]
    assert [s["query"] for s in searches] == ["slow", "Helsinki"]
    assert [s["turn"] for s in searches] == [1, 1]
    assert session.log()["first_search_needle_retrieved"] is False


def test_episode_logs_the_turn_of_each_search(scripted_model):
    model, _ = scripted_model([completion(calls=["a", "b"]), completion(calls=["Helsinki"]), completion("Yuki")])
    result, session = run_episode(model)
    assert result["response"] == "Yuki"
    assert [(s["query"], s["turn"]) for s in session.log()["searches"]] == [("a", 1), ("b", 1), ("Helsinki", 2)]


def test_search_task_template_defaults_to_the_built_in_prompts():
    assert search_task_template(RAGConfig(mode="tool")) is SEARCH_TASK_TEMPLATE
    assert search_task_template(RAGConfig(mode="tool", full_text=True)) is FULL_TEXT_SEARCH_TASK_TEMPLATE
    assert search_task_template(RAGConfig(mode="tool", search_task_template="Q: {question}")) == "Q: {question}"


def test_memory_prompt_is_the_folds_insights_then_the_tests_recommended_runs_then_the_question(tmp_path):
    from conftest import MEMORY_TEST, write_fold
    from search_agent import memory_prompt
    from wikitrace.prompts import memory_block, render_recommendation
    from wikitrace.store import load_corpus
    write_fold(tmp_path / "0401")
    corpus = load_corpus(str(tmp_path / "0401"))
    episodes = {s.step_id: s for s in corpus.steps}
    prompt = memory_prompt(corpus, MEMORY_TEST, "THE QUESTION PROMPT")
    assert prompt == "\n\n".join([memory_block(corpus.insights),
                                  render_recommendation(["step-0003", "step-0017"], corpus.insights, episodes),
                                  "THE QUESTION PROMPT"])
    assert prompt.index('<insight id="insight-0001">') < prompt.index("<similar_past_runs>") < prompt.index("THE QUESTION")
    # the same prefix for every test of the fold, so the provider can cache it
    other = memory_prompt(corpus, MEMORY_TEST, "ANOTHER")
    assert other.split("<similar_past_runs>")[0] == prompt.split("<similar_past_runs>")[0]


def test_memory_prompt_of_a_test_without_recommendations_is_refused(tmp_path):
    from conftest import write_fold
    from search_agent import memory_prompt
    from wikitrace.store import load_corpus
    write_fold(tmp_path / "0401")
    with pytest.raises(ValueError, match="0401Inv_T09"):
        memory_prompt(load_corpus(str(tmp_path / "0401")), "0401Inv_T09_C01_onehop", "Q")
