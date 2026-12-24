import asyncio
import json
import re

import httpx
import numpy as np
import pytest

import async_api_connector
import async_evaluate
from async_api_connector import APIConnector
from async_evaluate import NoLiMa_Tester
from rag import RAGConfig
from request_cache import RequestCache
from search_agent import build_search_model
from test_search_agent import completion


class CharTokenizer:
    """One token per character, so tests need no tokenizer download."""

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


@pytest.fixture
def fake_tiktoken(monkeypatch):
    monkeypatch.setattr(async_api_connector.tiktoken, "get_encoding", lambda name: CharTokenizer())


@pytest.fixture
def make_connector(fake_tiktoken):
    def make(cache=None):
        return APIConnector(
            api_key="sk-test-secret",
            api_url="http://localhost:1/v1",
            api_provider="vllm",
            model="test/model",
            cache=cache,
            tokenizer_type="tiktoken",
            tokenizer_model="char",
            max_retries=0,
            timeout=1,
        )

    return make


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


class KiasmaEmbedder:
    logged_config = {"model": "fake/embedding"}

    async def embed(self, texts):
        vectors = np.array([[float("Kiasma" in t or "Helsinki" in t), 0.1] for t in texts])
        return vectors, {"texts_sent": len(texts), "cache_hits": 0, "tokens": 10 * len(texts), "cost": None}


@pytest.fixture
def fake_embedder(monkeypatch):
    monkeypatch.setattr(async_evaluate, "load_embedder", lambda *args, **kwargs: KiasmaEmbedder())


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


MEMORY_TEST = "0401Inv_T04_C02_onehop"


def write_fold(root, held_out="0401", tests=(MEMORY_TEST,), meta_family=None, raw_answer="Yuki", compilation_note="",
               insight_note="", question="Which character has been to Dresden?"):
    """Writes a small WikiTrace fold at `root`: two runs of other families, one insight each, and the recommendations of
    `tests`. Its insight texts name the held-out family, so a prompt shows which fold it was built from. `raw_answer`,
    `compilation_note`, `insight_note` and `question` (of the first run, which a test is recommended) put text in the raw
    traces, a compilation, an insight and the recommended run."""
    from wikitrace.store import Insight, Step, write_corpus
    steps = [Step("step-0003", "0402Inv_T01_C01_onehop", "0402", question, True, 4000, "/r.json", 3),
             Step("step-0017", "0403Inv_T01_C01_onehop", "0403", "Which character has been to Frankfurt?", False, 4000, "/r.json", 17)]
    system = {"role": "system", "content": "You are helpful."}
    traces = {s.step_id: [system, {"role": "user", "content": s.question}, {"role": "assistant", "content": raw_answer}] for s in steps}
    insight = {"title": "Search the place", "guideline": "Query the place.", "applicability": "Where questions."}
    compilations = {
        "step-0003": {"title": "Found it", "description": "Searched." + compilation_note, "candidate_insights": [insight],
                      "key_decisions": [{"decision": "Searched", "support": "It matched"}]},
        "step-0017": {"title": "Missed it", "description": "Searched.", "candidate_insights": [insight],
                      "failure_causes": [{"decision": "Searched", "support": "It did not match"}]}}
    insights = [Insight("insight-0001", f"Search the place without {held_out}", f"Query the place; fold {held_out}.{insight_note}", "Where questions.", "step-0003", "success"),
                Insight("insight-0002", "Do not search the building", f"Skip it; fold {held_out}.", "Never.", "step-0017", "failure")]
    write_corpus(str(root), steps, traces, compilations, insights, {t: ["step-0003", "step-0017"] for t in tests},
                 {"held_out_family": meta_family or held_out})


def write_memory(root, lengths=(200,), families=("0401",), split=None, per_length=None, **fold):
    """Writes a memory root at `root`: a fold without each of `families` under `CL<length>/` for each of `lengths`, and the
    `memory.json` that lists them (built on `split`, a `Split`, if given). `fold` shapes every fold (see `write_fold`); `per_length` maps a length to fold arguments
    that replace `fold`'s for that length, so two lengths can differ.
    The tester's default context length is 200."""
    from wikitrace.store import MEMORY_FILE, length_folder, load_corpus
    entries = {}
    for length in lengths:
        for fam in families:
            write_fold(root / length_folder(length) / fam, fam, **{**fold, **(per_length or {}).get(length, {})})
        entries[str(length)] = {"folder": length_folder(length), "two_successes": [],
                                "families": {fam: load_corpus(str(root / length_folder(length) / fam)).fingerprint
                                             for fam in families}}
    manifest = {"name": "m", "source": "src_run", "split": None if split is None else {"name": split.name, "sha256": split.sha256},
                "per_test": 2, "seed": 0, "compiler": {}, "port_commit": "x", "lengths": entries}
    (root / MEMORY_FILE).write_text(json.dumps(manifest))
    return root
