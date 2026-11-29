import asyncio

import numpy as np

from rag import RAGConfig, build_index
from search_agent import EMPTY_QUERY_RESULT, PASSAGE_SEPARATOR, SEARCH_BUDGET_SPENT, SearchSession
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
