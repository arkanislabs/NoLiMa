import dataclasses
import asyncio
import json

import httpx

import pytest
from tenacity import wait_none

import async_api_connector
import async_evaluate
from async_api_connector import APIConnector
from async_evaluate import result_file_name, sampled_depth_indices
from conftest import MEMORY_TEST, MODEL_CONFIG, OPENROUTER_CONFIG, SEARCH_RAG, CharTokenizer, KiasmaEmbedder, write_memory
from data.book_haystack import BookHaystack
from rag import RETRIEVERS, RAGConfig
from splits import Split
from request_cache import RequestCache
from rag import FULL_TEXT_PASSAGES_HEADER
from search_agent import FULL_TEXT_SEARCH_TASK_TEMPLATE, SEARCH_TASK_TEMPLATE, build_search_model
from test_search_agent import completion

# Top-level keys of a result file
RESULT_KEYS = {"eval_name", "test_name", "model_name", "model_config_path", "retrieval_question", "needle", "gold_answers",
               "system_prompt", "use_default_system_prompt", "task_template", "haystack_path", "haystack_hash", "context_length",
               "character_set", "document_depth_percent_min", "document_depth_percent_max", "document_depth_percent_intervals",
               "shift", "static_depth", "metric", "result_dir", "log_placements_dir", "seed", "results", "model_config"}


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

@pytest.fixture
def memory(tmp_path):
    """A memory root with a fold for each of 0401 and 0402 at the tester's length (200), and the RAG config that uses it."""
    write_memory(tmp_path / "memory", families=("0401", "0402"), tests=(MEMORY_TEST, "0402Inv_T01_C01_onehop"))
    return dataclasses.replace(SEARCH_RAG, memory=str(tmp_path / "memory"))


def first_turn_prompts(bodies):
    return [body["messages"][1]["content"] for body in bodies if not any(m["role"] == "tool" for m in body["messages"])]


def test_episode_prompt_starts_with_the_folds_insights(make_tester, fake_embedder, search_model, memory, tmp_path):
    from search_agent import memory_prompt
    from wikitrace.prompts import memory_block
    from wikitrace.store import load_corpus
    model, bodies = search_model
    make_tester(str(tmp_path / "run"), rag=memory, search_model=model, test_name=MEMORY_TEST).evaluate()
    corpus = load_corpus(str(tmp_path / "memory" / "CL200" / "0401"))
    search_prompt = SEARCH_TASK_TEMPLATE.format(max_searches=10, question="Which character has been to Helsinki?")
    (prompt,) = set(first_turn_prompts(bodies))
    assert prompt.startswith(memory_block(corpus.insights) + "\n\n<similar_past_runs>")
    assert prompt.endswith("\n\n" + search_prompt)
    assert prompt == memory_prompt(corpus, MEMORY_TEST, search_prompt)
    assert "step-0003 (success)" in prompt and "step-0017 (failure)" in prompt
    assert [m["role"] for m in bodies[0]["messages"]] == ["system", "user"]   # the system message is unchanged


def test_episode_uses_the_memory_without_its_family(make_tester, fake_embedder, search_model, memory, tmp_path):
    model, bodies = search_model
    results = make_tester(str(tmp_path / "run"), rag=memory, search_model=model, test_name=MEMORY_TEST).evaluate()
    (prompt,) = set(first_turn_prompts(bodies))
    assert "fold 0401" in prompt and "fold 0402" not in prompt
    (result_file,) = (tmp_path / "run").iterdir()
    from wikitrace.store import load_corpus
    rag = json.loads(result_file.read_text())["rag"]
    assert rag["memory"] == memory.memory and rag["memory_mode"] == "insights" and rag["max_reads"] == 5
    assert rag["memory_fold"] == "0401"
    assert rag["memory_fingerprint"] == load_corpus(str(tmp_path / "memory" / "CL200" / "0401")).fingerprint
    assert rag["memory_source"] == "src_run"
    assert all("memory_fold" not in r["rag"] for r in results)


def test_a_test_of_the_other_family_loads_the_other_fold(make_tester, fake_embedder, search_model, memory, tmp_path):
    model, bodies = search_model
    make_tester(str(tmp_path / "run"), rag=memory, search_model=model, test_name="0402Inv_T01_C01_onehop").evaluate()
    (prompt,) = set(first_turn_prompts(bodies))
    assert "fold 0402" in prompt and "fold 0401" not in prompt


def test_the_memory_is_loaded_once_per_tester(make_tester, fake_embedder, search_model, memory, tmp_path, monkeypatch):
    loads = []
    from wikitrace import store
    real = store.load_corpus
    monkeypatch.setattr(store, "load_corpus", lambda root: loads.append(root) or real(root))
    model, _ = search_model
    make_tester(str(tmp_path / "run"), rag=memory, search_model=model, test_name=MEMORY_TEST).evaluate()
    assert loads == [str(tmp_path / "memory" / "CL200" / "0401")]


def test_a_memory_that_saw_the_tests_family_is_refused(make_tester, fake_embedder, search_model, tmp_path):
    write_memory(tmp_path / "memory", meta_family="0402")   # a folder named 0401, built without 0402
    rag = dataclasses.replace(SEARCH_RAG, memory=str(tmp_path / "memory"))
    model, bodies = search_model
    with pytest.raises(ValueError, match="0402"):
        make_tester(str(tmp_path / "run"), rag=rag, search_model=model, test_name=MEMORY_TEST)
    assert bodies == []


def test_a_test_without_recommendations_in_the_fold_is_refused(make_tester, fake_embedder, search_model, tmp_path):
    write_memory(tmp_path / "memory", tests=("0401Inv_T09_C01_onehop",))
    rag = dataclasses.replace(SEARCH_RAG, memory=str(tmp_path / "memory"))
    with pytest.raises(ValueError, match=MEMORY_TEST):
        make_tester(str(tmp_path / "run"), rag=rag, search_model=search_model[0], test_name=MEMORY_TEST)


def test_the_wikitrace_memory_mode_is_not_available_yet(make_tester, fake_embedder, search_model, memory, tmp_path):
    rag = dataclasses.replace(memory, memory_mode="wikitrace")
    with pytest.raises(NotImplementedError, match="wikitrace"):
        make_tester(str(tmp_path / "run"), rag=rag, search_model=search_model[0], test_name=MEMORY_TEST)


def test_the_logged_task_template_holds_the_memory_block_and_a_recommendation_slot(
        make_tester, fake_embedder, search_model, memory, tmp_path):
    from wikitrace.prompts import MEMORY_BLOCK
    model, _ = search_model
    make_tester(str(tmp_path / "run"), rag=memory, search_model=model, test_name=MEMORY_TEST).evaluate()
    (result_file,) = (tmp_path / "run").iterdir()
    saved = json.loads(result_file.read_text())
    assert saved["task_template"] == MEMORY_BLOCK + "\n\n{recommended}\n\n" + SEARCH_TASK_TEMPLATE
    assert "{insights}" in saved["task_template"] and "insight-0001" not in saved["task_template"]


def test_whole_text_fallback_of_a_memory_run_is_the_full_context_request(
        make_tester, sent, fake_embedder, search_model, tmp_path):
    write_memory(tmp_path / "memory")
    model, bodies = search_model
    make_tester(str(tmp_path / "full"), test_name=MEMORY_TEST).evaluate()
    rag = RAGConfig(mode="tool", top_k=3, memory=str(tmp_path / "memory"))   # the haystack is one chunk
    results = make_tester(str(tmp_path / "tool"), rag=rag, search_model=model, test_name=MEMORY_TEST).evaluate()
    assert bodies == [] and len(sent) == 3 and all(r["request_cache_hit"] for r in results)
    assert not any("insight" in request["messages"][-1]["content"] for request in sent)
    (result_file,) = (tmp_path / "tool").iterdir()
    assert json.loads(result_file.read_text())["task_template"] == "{haystack}\n\nQuestion: {question}"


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


def test_sampled_run_keeps_the_full_runs_placements(make_tester, sent, tmp_path):
    # Many names, so a draw taken at the wrong moment cannot match the full run's by luck
    names = json.dumps([f"Name{i}" for i in range(20)])
    settings = dict(document_depth_percent_intervals=5, seed=7, character_set=names)
    full = make_tester(str(tmp_path / "full"), **settings).evaluate()
    sampled = make_tester(str(tmp_path / "sampled"), depth_sample=2, depth_sample_seed=3, **settings).evaluate()
    kept = sorted(sampled_depth_indices(5, 2, 3, 7, "t"))
    assert kept != [0, 1]   # a prefix would hide draws shifted by skipping early
    assert len(sampled) == 2
    for result, index in zip(sampled, kept):
        assert result["placement_metadata"] == full[index]["placement_metadata"]
        assert result["selected_character"] == full[index]["selected_character"]


def test_sampled_run_sends_only_the_kept_requests(make_tester, sent, tmp_path):
    make_tester(str(tmp_path / "sampled"), document_depth_percent_intervals=5, depth_sample=2).evaluate()
    assert len(sent) == 2


def test_sampled_depths_are_stable_and_differ_between_tests():
    assert sampled_depth_indices(26, 7, 0, 42, "a") == sampled_depth_indices(26, 7, 0, 42, "a")
    assert len(sampled_depth_indices(26, 7, 0, 42, "a")) == 7
    assert len({frozenset(sampled_depth_indices(26, 7, 0, seed, "a")) for seed in range(42, 52)}) > 1


def test_sampled_depths_differ_between_test_names_with_the_same_seed():
    assert any(sampled_depth_indices(26, 7, sample_seed, 42, "0401Inv_T15_C02_onehop")
               != sampled_depth_indices(26, 7, sample_seed, 42, "0401Inv_T15_C02_twohop") for sample_seed in range(10))


def test_sampled_depths_are_pinned():
    # Changing the formula changes every sampled run's depths, so it must not happen by accident
    assert sampled_depth_indices(26, 7, 0, 42, "0401Inv_T15_C02_onehop") == {7, 13, 15, 18, 20, 21, 23}


def test_sampling_is_recorded_only_when_set(make_tester, sent, tmp_path):
    make_tester(str(tmp_path / "sampled"), depth_sample=2, depth_sample_seed=5).evaluate()
    sampled = json.loads(next((tmp_path / "sampled").glob("*.json")).read_text())
    assert sampled["depth_sample"] == {"n": 2, "seed": 5}


def test_unsampled_result_files_are_unchanged(make_tester, sent, tmp_path):
    make_tester(str(tmp_path / "run")).evaluate()
    saved = json.loads(next((tmp_path / "run").glob("*.json")).read_text())
    assert "depth_sample" not in saved


@pytest.mark.parametrize("n", [0, 4])
def test_depth_sample_outside_the_depths_is_refused(make_tester, tmp_path, n):
    with pytest.raises(ValueError, match="depth_sample"):
        make_tester(str(tmp_path / "run"), depth_sample=n)


def a_split(*depths):
    return Split(name="s", sha256="abc", n_depths=3, test={"t": {"book.txt": list(depths)}})


def test_split_run_keeps_only_the_test_depths_with_the_full_runs_placements(make_tester, sent, tmp_path):
    names = json.dumps([f"Name{i}" for i in range(20)])
    settings = dict(document_depth_percent_intervals=5, seed=7, character_set=names)
    full = make_tester(str(tmp_path / "full"), **settings).evaluate()
    split = Split(name="s", sha256="abc", n_depths=5, test={"t": {"book.txt": [1, 3, 4]}})
    results = make_tester(str(tmp_path / "split"), split=split, **settings).evaluate()
    assert len(results) == 3
    for result, index in zip(results, [1, 3, 4]):
        assert result["placement_metadata"] == full[index]["placement_metadata"]
        assert result["selected_character"] == full[index]["selected_character"]


def test_split_and_depth_sample_cannot_be_combined(make_tester, tmp_path):
    with pytest.raises(ValueError, match="split"):
        make_tester(str(tmp_path / "run"), split=a_split(0), depth_sample=2)


def test_split_is_recorded_in_the_result_file(make_tester, sent, tmp_path):
    make_tester(str(tmp_path / "run"), split=a_split(0, 2)).evaluate()
    saved = json.loads(next((tmp_path / "run").glob("*.json")).read_text())
    assert saved["split"] == {"name": "s", "sha256": "abc", "part": "test"}


def test_without_split_the_result_file_is_unchanged(make_tester, sent, tmp_path):
    make_tester(str(tmp_path / "run")).evaluate()
    saved = json.loads(next((tmp_path / "run").glob("*.json")).read_text())
    assert "split" not in saved


def test_a_test_missing_from_the_split_fails_before_any_request(make_tester, sent, tmp_path):
    split = Split(name="s", sha256="abc", n_depths=3, test={"other": {"book.txt": [0]}})
    with pytest.raises(KeyError, match="'t'"):
        make_tester(str(tmp_path / "run"), split=split)
    assert sent == []


def test_a_split_made_for_another_depth_grid_is_refused(make_tester, tmp_path):
    split = Split(name="s", sha256="abc", n_depths=26, test={"t": {"book.txt": [0, 1]}})
    with pytest.raises(ValueError, match="26 depths.*has 3"):
        make_tester(str(tmp_path / "run"), split=split)


def test_memory_source_is_logged(make_tester, fake_embedder, search_model, memory, tmp_path):
    make_tester(str(tmp_path / "run"), rag=memory, search_model=search_model[0], test_name=MEMORY_TEST).evaluate()
    (result_file,) = (tmp_path / "run").iterdir()
    assert json.loads(result_file.read_text())["rag"]["memory_source"] == "src_run"


def test_a_run_uses_the_fold_of_its_own_length(make_tester, fake_embedder, search_model, tmp_path):
    write_memory(tmp_path / "short", lengths=(100, 200),
                 per_length={100: {"insight_note": " MarkerHundred."}, 200: {"insight_note": " MarkerTwoHundred."}})
    rag = dataclasses.replace(SEARCH_RAG, memory=str(tmp_path / "short"))
    model, bodies = search_model
    make_tester(str(tmp_path / "run"), rag=rag, search_model=model, test_name=MEMORY_TEST).evaluate()
    (prompt,) = set(first_turn_prompts(bodies))
    assert "MarkerTwoHundred" in prompt and "MarkerHundred" not in prompt
    (result_file,) = (tmp_path / "run").iterdir()
    from wikitrace.store import load_corpus
    fingerprints = [load_corpus(str(tmp_path / "short" / f"CL{n}" / "0401")).fingerprint for n in (100, 200)]
    assert fingerprints[0] != fingerprints[1]
    assert json.loads(result_file.read_text())["rag"]["memory_fingerprint"] == fingerprints[1]


def test_a_memory_without_the_runs_length_is_refused(make_tester, fake_embedder, search_model, tmp_path):
    write_memory(tmp_path / "memory", lengths=(100,))
    rag = dataclasses.replace(SEARCH_RAG, memory=str(tmp_path / "memory"))
    with pytest.raises(ValueError, match="200"):
        make_tester(str(tmp_path / "run"), rag=rag, search_model=search_model[0], test_name=MEMORY_TEST)


def test_a_memory_of_another_split_is_refused(make_tester, fake_embedder, search_model, tmp_path):
    write_memory(tmp_path / "memory", split=Split(name="s", sha256="other", n_depths=3, test={}))
    rag = dataclasses.replace(SEARCH_RAG, memory=str(tmp_path / "memory"))
    with pytest.raises(ValueError, match="split"):
        make_tester(str(tmp_path / "run"), rag=rag, search_model=search_model[0], test_name=MEMORY_TEST,
                    split=Split(name="s", sha256="abc", n_depths=3, test={"0401Inv_T04_C02_onehop": {"book.txt": [0]}}))


def test_a_memory_of_the_same_split_is_accepted(make_tester, fake_embedder, search_model, tmp_path):
    split = Split(name="s", sha256="abc", n_depths=3, test={MEMORY_TEST: {"book.txt": [0]}})
    write_memory(tmp_path / "memory", split=split)
    rag = dataclasses.replace(SEARCH_RAG, memory=str(tmp_path / "memory"))
    results = make_tester(str(tmp_path / "run"), rag=rag, search_model=search_model[0], test_name=MEMORY_TEST,
                          split=split).evaluate()
    assert len(results) == 1


def test_a_memory_without_a_split_is_refused_by_a_split_run(make_tester, fake_embedder, search_model, tmp_path):
    write_memory(tmp_path / "memory")
    rag = dataclasses.replace(SEARCH_RAG, memory=str(tmp_path / "memory"))
    with pytest.raises(ValueError, match="split"):
        make_tester(str(tmp_path / "run"), rag=rag, search_model=search_model[0], test_name=MEMORY_TEST,
                    split=Split(name="s", sha256="abc", n_depths=3, test={MEMORY_TEST: {"book.txt": [0]}}))


def test_a_memory_with_a_split_is_refused_by_a_run_without_one(make_tester, fake_embedder, search_model, tmp_path):
    write_memory(tmp_path / "memory", split=Split(name="s", sha256="abc", n_depths=3, test={}))
    rag = dataclasses.replace(SEARCH_RAG, memory=str(tmp_path / "memory"))
    with pytest.raises(ValueError, match="split"):
        make_tester(str(tmp_path / "run"), rag=rag, search_model=search_model[0], test_name=MEMORY_TEST)
