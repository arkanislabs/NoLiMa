import dataclasses
import asyncio
import json
import re

import httpx

import numpy as np
import pytest
from tenacity import wait_none

import async_api_connector
import async_evaluate
from async_api_connector import APIConnector
from async_evaluate import NoLiMa_Tester, result_file_name
from conftest import CharTokenizer
from data.book_haystack import BookHaystack
from rag import RETRIEVERS, RAGConfig
from request_cache import RequestCache
from rag import FULL_TEXT_PASSAGES_HEADER
from search_agent import FULL_TEXT_SEARCH_TASK_TEMPLATE, SEARCH_TASK_TEMPLATE, build_search_model
from test_search_agent import completion

MODEL_CONFIG = {
    "model": "test/model",
    "api_key": "sk-test-secret",
    "api_url": "http://localhost:1/v1",
    "api_provider": "vllm",
    "max_tokens": 10,
    "temperature": 0.0,
    "top_p": 1.0,
    "timeout": 1,
    "max_retries": 0,
    "tokenizer_type": "tiktoken",
    "tokenizer_model": "char",
}

# Top-level keys of a result file
RESULT_KEYS = {"eval_name", "test_name", "model_name", "model_config_path", "retrieval_question", "needle", "gold_answers",
               "system_prompt", "use_default_system_prompt", "task_template", "haystack_path", "haystack_hash", "context_length",
               "character_set", "document_depth_percent_min", "document_depth_percent_max", "document_depth_percent_intervals",
               "shift", "static_depth", "metric", "result_dir", "log_placements_dir", "seed", "results", "model_config"}


@pytest.fixture
def make_tester(tmp_path, fake_tiktoken):
    configs_dir = tmp_path / "model_configs"
    configs_dir.mkdir()
    (configs_dir / "fake.json").write_text(json.dumps(MODEL_CONFIG))
    book = tmp_path / "book.txt"
    book.write_text("".join(f"Line {i} of the book.\n" for i in range(300)))
    # evaluate() uses asyncio.get_event_loop(); earlier tests' asyncio.run() leaves no current loop
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def make(results_dir, **overrides):
        kwargs = dict(
            model_name="fake",
            model_configs_dir=str(configs_dir),
            needle="Actually, {CHAR} lives next to the Kiasma museum.",
            haystack_path=str(book),
            results_dir=results_dir,
            retrieval_question="Which character has been to Helsinki?",
            character_set=json.dumps(["Yuki", "Stuart"]),
            system_prompt="",
            use_default_system_prompt=True,
            task_template="{haystack}\n\nQuestion: {question}",
            context_length=200,
            document_depth_percent_intervals=3,
            metric="contains",
            test_name="t",
            request_cache_dir=str(tmp_path / "cache"),
        )
        kwargs.update(overrides)
        return NoLiMa_Tester(**kwargs)

    yield make
    loop.close()
    asyncio.set_event_loop(None)


@pytest.fixture
def send_state():
    return {"sent": [], "fail_first": False}


@pytest.fixture
def sent(monkeypatch, send_state):
    async def fake_send(self, request):
        send_state["sent"].append(request)
        if send_state["fail_first"] and len(send_state["sent"]) == 1:
            raise RuntimeError("provider failed")
        await asyncio.sleep(0.01)  # like network latency: the failure arrives while other requests are in flight
        return {"response": "Yuki", "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2,
                "finish_reason": "stop", "cost": 0.001}

    monkeypatch.setattr(APIConnector, "_send", fake_send)
    return send_state["sent"]


@pytest.fixture
def fail_first_call(send_state):
    send_state["fail_first"] = True


def test_second_run_is_served_from_cache(make_tester, sent, tmp_path):
    first = make_tester(str(tmp_path / "run1")).evaluate()
    second = make_tester(str(tmp_path / "run2")).evaluate()
    assert len(sent) == 3
    assert [r["request_cache_hit"] for r in first] == [False] * 3
    assert [r["request_cache_hit"] for r in second] == [True] * 3
    assert [r["response"] for r in second] == [r["response"] for r in first]
    assert [r["request_hash"] for r in second] == [r["request_hash"] for r in first]
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 3
    (result_file,) = (tmp_path / "run2").iterdir()
    assert set(json.loads(result_file.read_text())) == RESULT_KEYS


def test_disabled_cache_sends_everything_and_writes_nothing(make_tester, sent, tmp_path):
    make_tester(str(tmp_path / "run1"), use_request_cache=False).evaluate()
    make_tester(str(tmp_path / "run2"), use_request_cache=False).evaluate()
    assert len(sent) == 6 and not (tmp_path / "cache").exists()


def test_failed_request_keeps_successful_responses_in_cache(make_tester, sent, fail_first_call, tmp_path):
    with pytest.raises(RuntimeError):
        make_tester(str(tmp_path / "run")).evaluate()
    assert list((tmp_path / "run").glob("*.json")) == []
    assert len(list((tmp_path / "cache").rglob("*.json"))) == 2
    make_tester(str(tmp_path / "run")).evaluate()  # resume into the same folder
    assert len(sent) == 4  # 3 first attempt + 1 retry of the failed one
    assert len(list((tmp_path / "run").glob("*.json"))) == 1


@pytest.fixture
def tokenizer_calls(monkeypatch):
    """Counts tokenizer loads and encode calls (only a haystack's book preparation encodes)."""
    calls = {"loads": 0, "encodes": 0}

    class CountingTokenizer(CharTokenizer):
        def encode(self, text):
            calls["encodes"] += 1
            return super().encode(text)

    def load(name):
        calls["loads"] += 1
        return CountingTokenizer()

    monkeypatch.setattr(async_api_connector.tiktoken, "get_encoding", load)
    return calls


def test_tests_sharing_a_connector_and_haystack_load_the_tokenizer_and_tokenize_the_book_once(
        make_tester, sent, tokenizer_calls, tmp_path):
    other_needle = "Actually, {CHAR} has seen the Kiasma museum."
    first = make_tester(str(tmp_path / "run1"))
    second = make_tester(str(tmp_path / "run2"), needle=other_needle,
                         api_connector=first.api_connector, haystack=first.haystack)
    first.evaluate()
    shared = second.evaluate()
    assert tokenizer_calls == {"loads": 1, "encodes": 1}
    # Same prompts as a test that shares nothing, so sharing never changes a cache key
    alone = make_tester(str(tmp_path / "run3"), needle=other_needle).evaluate()
    assert [r["request_hash"] for r in shared] == [r["request_hash"] for r in alone]
    assert [r["request_cache_hit"] for r in alone] == [True] * 3


def test_haystack_of_another_book_is_rejected(make_tester, tmp_path):
    other_book = tmp_path / "other_book.txt"
    other_book.write_text("Another book.\n" * 300)
    with pytest.raises(ValueError, match="other_book.txt"):
        make_tester(str(tmp_path / "run"), haystack=BookHaystack(str(other_book)))


def test_result_file_name():
    assert result_file_name("m", "t", "/data/rand_book_1.txt", 1000) == "m_book_t_rand_book_1_CL1000"
    assert result_file_name("m", "", "b.txt", 250) == "m_book_b_CL250"


def test_rerun_overwrites_the_result_file(make_tester, sent, tmp_path):
    make_tester(str(tmp_path / "run")).evaluate()
    second = make_tester(str(tmp_path / "run")).evaluate()
    assert len(sent) == 3
    assert [p.name for p in (tmp_path / "run").iterdir()] == ["fake_book_t_book_CL200.json"]
    saved = json.loads((tmp_path / "run" / "fake_book_t_book_CL200.json").read_text())
    assert saved["eval_name"] == "fake_book_t_book_CL200"
    assert [r["request_cache_hit"] for r in saved["results"]] == [r["request_cache_hit"] for r in second] == [True] * 3


def test_changed_model_config_runs_again(make_tester, sent, tmp_path):
    make_tester(str(tmp_path / "run")).evaluate()
    (tmp_path / "model_configs" / "fake.json").write_text(json.dumps({**MODEL_CONFIG, "max_tokens": 20}))
    make_tester(str(tmp_path / "run")).evaluate()
    assert len(sent) == 6 and {r["max_tokens"] for r in sent} == {10, 20}
    (result_file,) = (tmp_path / "run").iterdir()
    assert json.loads(result_file.read_text())["model_config"]["max_tokens"] == 20


def test_overwriting_results_from_other_settings_warns(make_tester, sent, tmp_path, capsys):
    make_tester(str(tmp_path / "run")).evaluate()
    make_tester(str(tmp_path / "run")).evaluate()
    assert "different settings" not in capsys.readouterr().out  # a plain re-run is expected to overwrite
    make_tester(str(tmp_path / "run"), needle="Actually, {CHAR} has seen the Kiasma museum.").evaluate()
    out = capsys.readouterr().out
    assert "Warning: overwriting" in out and "produced with different settings: needle." in out


class KiasmaEmbedder:
    logged_config = {"model": "fake/embedding"}

    async def embed(self, texts):
        vectors = np.array([[float("Kiasma" in t or "Helsinki" in t), 0.1] for t in texts])
        return vectors, {"texts_sent": len(texts), "cache_hits": 0, "tokens": 10 * len(texts), "cost": None}


@pytest.fixture
def fake_embedder(monkeypatch):
    monkeypatch.setattr(async_evaluate, "load_embedder", lambda *args, **kwargs: KiasmaEmbedder())


SMALL_RAG = RAGConfig(chunk_size=100, chunk_overlap=60, top_k=1)


def test_rag_prompts_hold_only_the_retrieved_chunks(make_tester, sent, fake_embedder, tmp_path):
    results = make_tester(str(tmp_path / "run"), rag=SMALL_RAG).evaluate()
    prompts = [request["messages"][-1]["content"] for request in sent]
    assert len(prompts) == 3 and all("Kiasma" in p and len(p) < 200 for p in prompts)   # full haystack alone is 200+
    assert all(r["rag"]["n_chunks"] > 1 and len(r["rag"]["retrieved"]) == 1 and r["rag"]["context_tokens"] <= 100
               and r["rag"]["embedding"]["texts_sent"] == r["rag"]["n_chunks"] + 1 for r in results)
    (result_file,) = (tmp_path / "run").iterdir()
    saved = json.loads(result_file.read_text())
    assert set(saved) == RESULT_KEYS | {"rag"}
    assert saved["rag"] == {"chunk_size": 100, "chunk_overlap": 60, "top_k": 1,
                            "embedding_model": "text_embedding_3_small_openrouter", "method": "hybrid",
                            "retriever": {"lexical": "bm25", "bm25_k1": 1.2, "bm25_b": 0.75, "rrf_k": 60},
                            "embedding_config": {"model": "fake/embedding"}}


def test_rag_that_retrieves_everything_reuses_full_context_requests(make_tester, sent, fake_embedder, tmp_path):
    make_tester(str(tmp_path / "full")).evaluate()
    results = make_tester(str(tmp_path / "rag"), rag=RAGConfig()).evaluate()   # 1000-token chunks > 200-token haystack
    assert len(sent) == 3 and all(r["request_cache_hit"] for r in results)


def test_changing_rag_settings_warns_on_overwrite(make_tester, sent, fake_embedder, tmp_path, capsys):
    make_tester(str(tmp_path / "run")).evaluate()
    make_tester(str(tmp_path / "run"), rag=SMALL_RAG).evaluate()
    assert "produced with different settings: rag." in capsys.readouterr().out


def test_a_changed_retrieval_method_warns_on_overwrite(make_tester, sent, fake_embedder, tmp_path, capsys, monkeypatch):
    make_tester(str(tmp_path / "run"), rag=SMALL_RAG).evaluate()
    monkeypatch.setattr(async_evaluate, "RETRIEVERS", {**RETRIEVERS, "hybrid": {**RETRIEVERS["hybrid"], "lexical": "tfidf"}})
    make_tester(str(tmp_path / "run"), rag=SMALL_RAG).evaluate()   # same settings, another method
    assert "produced with different settings: rag." in capsys.readouterr().out


def test_a_given_embedder_is_reused(make_tester, sent, monkeypatch, tmp_path):
    def must_not_load(*args, **kwargs):
        raise AssertionError("load_embedder was called")

    monkeypatch.setattr(async_evaluate, "load_embedder", must_not_load)
    embedder = KiasmaEmbedder()
    tester = make_tester(str(tmp_path / "run"), rag=SMALL_RAG, embedder=embedder)
    assert tester.embedder is embedder
    assert all(r["rag"]["needle_retrieved"] for r in tester.evaluate())


def test_a_bm25_run_loads_no_embedder(make_tester, sent, monkeypatch, tmp_path):
    def must_not_load(*args, **kwargs):
        raise AssertionError("load_embedder was called")

    monkeypatch.setattr(async_evaluate, "load_embedder", must_not_load)
    bm25 = RAGConfig(chunk_size=100, chunk_overlap=60, top_k=1, embedding_model=None, method="bm25")
    tester = make_tester(str(tmp_path / "run"), rag=bm25)
    assert tester.embedder is None
    results = tester.evaluate()
    assert all(set(r["rag"]["needle_rank"]) == {"bm25"} and r["rag"]["embedding"]["texts_sent"] == 0 for r in results)
    (result_file,) = (tmp_path / "run").iterdir()
    saved = json.loads(result_file.read_text())["rag"]
    assert saved["method"] == "bm25" and saved["retriever"] == RETRIEVERS["bm25"] and "embedding_config" not in saved


def test_a_dense_run_records_its_method(make_tester, sent, fake_embedder, tmp_path):
    dense = RAGConfig(chunk_size=100, chunk_overlap=60, top_k=1, method="dense")
    assert all(r["rag"]["needle_retrieved"] for r in make_tester(str(tmp_path / "run"), rag=dense).evaluate())
    (result_file,) = (tmp_path / "run").iterdir()
    saved = json.loads(result_file.read_text())["rag"]
    assert saved["method"] == "dense" and saved["retriever"] == {"similarity": "cosine"}
    assert saved["embedding_config"] == {"model": "fake/embedding"}


OPENROUTER_CONFIG = {**MODEL_CONFIG, "api_url": "https://openrouter.ai/api/v1"}
# 100-token chunks of the 200-token haystack: more chunks than top_k, so the model searches (fewer would give it the whole text)
SEARCH_RAG = RAGConfig(mode="tool", chunk_size=100, chunk_overlap=60, top_k=2)


@pytest.fixture
def search_model(tmp_path):
    """An OpenRouter model config for the tester, and a search model over a MockTransport that records request bodies.
    The script searches once, then answers with the passage ids the search returned."""
    (tmp_path / "model_configs" / "fake.json").write_text(json.dumps(OPENROUTER_CONFIG))
    bodies = []

    async def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        await asyncio.sleep(0.01)   # like network latency: the other placements send their first turn meanwhile
        tool_messages = [m for m in body["messages"] if m["role"] == "tool"]
        if not tool_messages:
            return httpx.Response(200, json=completion(calls=["Kiasma"]))
        ids = re.findall(r"\[passage (\d+)\]", tool_messages[-1]["content"])
        return httpx.Response(200, json=completion(f"Yuki, from passages {' '.join(ids)}"))

    model = build_search_model(OPENROUTER_CONFIG, RequestCache(str(tmp_path / "cache")),
                               inner_transport=httpx.MockTransport(handler))
    return model, bodies


def test_search_mode_result_file(make_tester, fake_embedder, search_model, tmp_path):
    model, bodies = search_model
    results = make_tester(str(tmp_path / "run"), rag=SEARCH_RAG, search_model=model).evaluate()
    assert len(results) == 3
    assert all(r["rag"]["mode"] == "tool" and r["rag"]["n_searches"] == 1 and len(r["turns"]) == r["n_turns"] == 2
               for r in results)
    assert [r["metric"] for r in results] == [int(r["selected_character"] in r["response"]) for r in results]
    (result_file,) = (tmp_path / "run").iterdir()
    saved = json.loads(result_file.read_text())
    assert saved["task_template"] == SEARCH_TASK_TEMPLATE
    assert saved["rag"] == {"chunk_size": 100, "chunk_overlap": 60, "top_k": 2,
                            "embedding_model": "text_embedding_3_small_openrouter", "method": "hybrid",
                            "mode": "tool", "max_searches": 10,
                            "retriever": {"lexical": "bm25", "bm25_k1": 1.2, "bm25_b": 0.75, "rrf_k": 60},
                            "embedding_config": {"model": "fake/embedding"}}
    assert not any("Line 150 of the book" in json.dumps(body) for body in bodies)
    first = bodies[0]["messages"]
    assert [m["role"] for m in first] == ["system", "user"]
    assert first[1]["content"] == SEARCH_TASK_TEMPLATE.format(max_searches=10, question="Which character has been to Helsinki?")


def test_search_episodes_share_the_first_turn_and_keep_their_own_logs(make_tester, fake_embedder, search_model, tmp_path):
    model, bodies = search_model
    rag = RAGConfig(mode="tool", chunk_size=100, chunk_overlap=60, top_k=1)
    results = make_tester(str(tmp_path / "run"), rag=rag, search_model=model).evaluate()
    first_turns = [body for body in bodies if not any(m["role"] == "tool" for m in body["messages"])]
    assert len(first_turns) == 1 and len(bodies) == 4
    assert [r["turns"][0]["request_cache_hit"] for r in results].count(False) == 1
    assert all(len(r["turns"]) == r["n_turns"] == 2 for r in results)
    retrieved = [r["rag"]["searches"][0]["retrieved"] for r in results]
    assert len({tuple(ids) for ids in retrieved}) == 3   # each depth finds the needle in another chunk
    assert [r["response"] for r in results] == [f"Yuki, from passages {' '.join(map(str, ids))}" for ids in retrieved]
    assert len({r["turns"][1]["request_hash"] for r in results}) == 3


def test_search_mode_gives_a_haystack_that_fits_in_top_k_the_whole_text_like_inject(
        make_tester, sent, fake_embedder, search_model, tmp_path):
    model, bodies = search_model
    make_tester(str(tmp_path / "full")).evaluate()
    rag = RAGConfig(mode="tool", top_k=3)   # 1000-token chunks: the 200-token haystack is one chunk
    results = make_tester(str(tmp_path / "tool"), rag=rag, search_model=model).evaluate()
    assert bodies == []   # the search tool was never used
    assert len(sent) == 3 and all(r["request_cache_hit"] for r in results)   # the full-context requests, from the cache
    assert all(r["rag"]["fallback"] == "whole_text" and r["rag"]["mode"] == "tool" and r["rag"]["n_searches"] == 0
               and r["rag"]["ranked"] is False for r in results)


CUSTOM_SEARCH_TEMPLATE = "Search up to {max_searches} times. Hint: think of linked concepts.\n\nQuestion: {question}"


def test_search_mode_sends_and_logs_a_configured_template(make_tester, fake_embedder, search_model, tmp_path):
    model, bodies = search_model
    rag = dataclasses.replace(SEARCH_RAG, search_task_template=CUSTOM_SEARCH_TEMPLATE)
    make_tester(str(tmp_path / "run"), rag=rag, search_model=model).evaluate()
    first_turns = [body["messages"] for body in bodies if not any(m["role"] == "tool" for m in body["messages"])]
    assert first_turns and all(m[1]["content"] == CUSTOM_SEARCH_TEMPLATE.format(
        max_searches=10, question="Which character has been to Helsinki?") for m in first_turns)
    (result_file,) = (tmp_path / "run").iterdir()
    saved = json.loads(result_file.read_text())
    assert saved["task_template"] == CUSTOM_SEARCH_TEMPLATE
    assert saved["rag"]["search_task_template"] == CUSTOM_SEARCH_TEMPLATE


def test_configured_search_template_is_not_used_when_the_haystack_fits_in_top_k(
        make_tester, sent, fake_embedder, search_model, tmp_path):
    model, bodies = search_model
    make_tester(str(tmp_path / "full")).evaluate()
    rag = RAGConfig(mode="tool", top_k=3, search_task_template=CUSTOM_SEARCH_TEMPLATE)   # the haystack is one chunk
    results = make_tester(str(tmp_path / "tool"), rag=rag, search_model=model).evaluate()
    assert bodies == [] and len(sent) == 3 and all(r["request_cache_hit"] for r in results)   # the full-context requests
    assert not any("Hint" in request["messages"][-1]["content"] for request in sent)


def test_tool_mode_fallback_sends_and_logs_the_runs_own_task_template(
        make_tester, sent, fake_embedder, search_model, tmp_path):
    # When the haystack fits in top_k chunks, the run's task_template is sent, so it is the one the file must show
    model, bodies = search_model
    hinted = "{haystack}\n\nHint: look closer.\n\nQuestion: {question}"
    make_tester(str(tmp_path / "full"), task_template=hinted).evaluate()
    rag = RAGConfig(mode="tool", top_k=3, search_task_template=CUSTOM_SEARCH_TEMPLATE)   # the haystack is one chunk
    results = make_tester(str(tmp_path / "tool"), task_template=hinted, rag=rag, search_model=model).evaluate()
    assert bodies == [] and len(sent) == 3 and all(r["request_cache_hit"] for r in results)
    (result_file,) = (tmp_path / "tool").iterdir()
    assert json.loads(result_file.read_text())["task_template"] == hinted

def test_full_text_rag_prompts_hold_the_whole_text_then_the_retrieved_chunks(make_tester, sent, fake_embedder, tmp_path):
    make_tester(str(tmp_path / "full")).evaluate()
    full_prompts = [request["messages"][-1]["content"] for request in sent]
    results = make_tester(str(tmp_path / "rag"), rag=dataclasses.replace(SMALL_RAG, full_text=True)).evaluate()
    prompts = [request["messages"][-1]["content"] for request in sent[3:]]
    assert len(prompts) == 3
    for full, prompt in zip(full_prompts, prompts):
        text = full.removesuffix("\n\nQuestion: Which character has been to Helsinki?")
        before, after = prompt.split(FULL_TEXT_PASSAGES_HEADER)
        assert before == text   # the whole haystack, as in full context
        assert "Kiasma" in after and len(after) < 200 and after.endswith("Question: Which character has been to Helsinki?")
    assert all(len(r["rag"]["retrieved"]) == 1 and "fallback" not in r["rag"] for r in results)
    (result_file,) = (tmp_path / "rag").iterdir()
    saved = json.loads(result_file.read_text())
    assert saved["rag"]["full_text"] is True and saved["task_template"] == "{haystack}\n\nQuestion: {question}"


def test_full_text_rag_that_retrieves_everything_sends_the_full_context_prompt(make_tester, sent, fake_embedder, tmp_path):
    make_tester(str(tmp_path / "full")).evaluate()
    results = make_tester(str(tmp_path / "rag"), rag=RAGConfig(full_text=True)).evaluate()   # one 1000-token chunk
    assert len(sent) == 3 and all(r["request_cache_hit"] for r in results)
    assert all(r["rag"]["fallback"] == "whole_text" for r in results)


def test_full_text_search_mode_puts_the_whole_text_in_the_prompt_and_offers_the_tool(
        make_tester, sent, fake_embedder, search_model, tmp_path):
    model, bodies = search_model
    make_tester(str(tmp_path / "full")).evaluate()
    texts = [request["messages"][-1]["content"].removesuffix("\n\nQuestion: Which character has been to Helsinki?")
             for request in sent]
    rag = dataclasses.replace(SEARCH_RAG, full_text=True)
    results = make_tester(str(tmp_path / "tool"), rag=rag, search_model=model).evaluate()
    assert all(r["rag"]["n_searches"] == 1 and r["n_turns"] == 2 for r in results)
    first_turns = [body["messages"] for body in bodies if not any(m["role"] == "tool" for m in body["messages"])]
    assert sorted(m[1]["content"] for m in first_turns) == sorted(
        FULL_TEXT_SEARCH_TASK_TEMPLATE.format(haystack=text, max_searches=10, question="Which character has been to Helsinki?")
        for text in texts)
    assert all(any(tool["function"]["name"] == "search" for tool in body["tools"]) for body in bodies)
    (result_file,) = (tmp_path / "tool").iterdir()
    saved = json.loads(result_file.read_text())
    assert saved["task_template"] == FULL_TEXT_SEARCH_TASK_TEMPLATE and saved["rag"]["full_text"] is True


def test_full_text_search_mode_can_answer_without_searching(make_tester, fake_embedder, tmp_path):
    (tmp_path / "model_configs" / "fake.json").write_text(json.dumps(OPENROUTER_CONFIG))

    async def handler(request):
        return httpx.Response(200, json=completion("Yuki"))

    model = build_search_model(OPENROUTER_CONFIG, RequestCache(str(tmp_path / "cache")),
                               inner_transport=httpx.MockTransport(handler))
    rag = dataclasses.replace(SEARCH_RAG, full_text=True)
    results = make_tester(str(tmp_path / "run"), rag=rag, search_model=model).evaluate()
    assert all(r["response"] == "Yuki" and r["n_turns"] == 1 and r["rag"]["n_searches"] == 0
               and r["rag"]["needle_retrieved"] is False and "fallback" not in r["rag"] for r in results)


def test_tests_run_concurrently_place_their_needles_as_sequential_ones(make_tester, sent, tmp_path):
    def testers(run):
        return [make_tester(str(tmp_path / run / str(seed)), seed=seed, test_name=f"t{seed}") for seed in (1, 2, 3)]

    sequential = [t.evaluate() for t in testers("seq")]
    n_sent = len(sent)
    loop = asyncio.get_event_loop()
    concurrent = loop.run_until_complete(asyncio.gather(*(t.evaluate_async() for t in testers("con"))))
    key = lambda results: [(r["selected_character"], r["placement_metadata"]) for r in results]
    assert [key(r) for r in concurrent] == [key(r) for r in sequential]
    assert len(sent) == n_sent   # the concurrent run's requests were identical, so all came from the cache


def test_inject_result_files_are_unchanged(make_tester, sent, fake_embedder, tmp_path):
    make_tester(str(tmp_path / "run"), rag=SMALL_RAG).evaluate()
    (result_file,) = (tmp_path / "run").iterdir()
    saved = json.loads(result_file.read_text())
    assert set(saved["rag"]) == {"chunk_size", "chunk_overlap", "top_k", "embedding_model", "method", "retriever",
                                 "embedding_config"}
    assert saved["task_template"] == "{haystack}\n\nQuestion: {question}"


def test_search_mode_rejects_non_openrouter_models(make_tester, fake_embedder, tmp_path):
    with pytest.raises(ValueError, match="OpenRouter"):
        make_tester(str(tmp_path / "run"), rag=SEARCH_RAG)


def test_rate_limited_search_episode_is_retried_with_a_fresh_session(make_tester, fake_embedder, monkeypatch, tmp_path):
    monkeypatch.setattr(async_evaluate, "SEARCH_RETRY_WAIT", wait_none())   # the policy's 1-20 s wait, shortened
    (tmp_path / "model_configs" / "fake.json").write_text(json.dumps(OPENROUTER_CONFIG))
    statuses = []

    async def handler(request):
        body = json.loads(request.content)
        await asyncio.sleep(0.01)
        tool_messages = [m for m in body["messages"] if m["role"] == "tool"]
        if tool_messages and 429 not in statuses:   # the first second turn is rate limited, once
            statuses.append(429)
            return httpx.Response(429, json={"error": {"message": "slow down", "code": 429}}, headers={"retry-after": "0"})
        statuses.append(200)
        return httpx.Response(200, json=completion(calls=["Kiasma"]) if not tool_messages else completion("Yuki"))

    model = build_search_model(OPENROUTER_CONFIG, RequestCache(str(tmp_path / "cache")),
                               inner_transport=httpx.MockTransport(handler))
    results = make_tester(str(tmp_path / "run"), rag=SEARCH_RAG, search_model=model).evaluate()
    assert statuses.count(429) == 1
    assert [r["response"] for r in results] == ["Yuki"] * 3
    # the retried episode's searches and budget start over: one search, as in the others
    assert all(r["rag"]["n_searches"] == 1 and len(r["rag"]["searches"]) == 1 and r["n_turns"] == 2 for r in results)
