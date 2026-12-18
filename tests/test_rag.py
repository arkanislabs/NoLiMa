import asyncio
import math

import numpy as np
import pytest

from rag import (CHUNK_SEPARATOR, RAGConfig, bm25_scores, build_index, chunk_spans, merge_spans, needle_ranks,
                 ordinal_ranks, rank_chunks, retrieve_context, rrf_scores, tied_ranks)

encode = lambda text: [ord(c) for c in text]   # one token per character
decode = lambda tokens: "".join(map(chr, tokens))
USAGE = {"texts_sent": 0, "cache_hits": 0, "tokens": 0, "cost": None}


async def keyword_embed(texts):
    """Dense stand-in that 'knows' the Kiasma museum is in Helsinki."""
    return np.array([[float("Kiasma" in t or "Helsinki" in t), 0.1] for t in texts]), USAGE


def retrieve(text, config=None, decode=decode):
    return asyncio.run(retrieve_context(text, QUESTION, NEEDLE, config or CONFIG, encode, decode, keyword_embed))


FILLER = "".join(f"Line {i} of the old book.\n" for i in range(40))
NEEDLE = "Actually, Yuki lives next to the Kiasma museum."
QUESTION = "Which character has been to Helsinki?"
CONFIG = RAGConfig(chunk_size=200, chunk_overlap=60, top_k=2)


def test_chunk_spans():
    assert chunk_spans(2500, 1000, 200) == [(0, 1000), (800, 1800), (1600, 2500)]
    assert chunk_spans(1000, 1000, 200) == [(0, 1000)]
    assert chunk_spans(300, 1000, 200) == [(0, 300)]
    assert chunk_spans(0, 1000, 200) == []


@pytest.mark.parametrize("kwargs", [{"chunk_size": 0}, {"chunk_overlap": -1}, {"chunk_overlap": 1000}, {"top_k": 0},
                                    {"method": "tfidf"}, {"method": "dense", "embedding_model": None},
                                    {"method": "bm25"}])   # bm25 with the default embedding_model
def test_rag_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        RAGConfig(**kwargs)


def test_merge_spans():
    assert merge_spans([(1600, 2500), (0, 1000), (800, 1800)]) == [(0, 2500)]
    assert merge_spans([(20, 30), (0, 10)]) == [(0, 10), (20, 30)]
    assert merge_spans([(0, 10), (10, 20)]) == [(0, 20)]


def test_ranks_and_fusion():
    scores = np.array([0.0, 0.5, 0.0, 0.5])
    assert ordinal_ranks(scores).tolist() == [3, 1, 4, 2]
    assert tied_ranks(scores).tolist() == [3, 1, 3, 1]
    assert rrf_scores(np.array([1, 2]), np.array([2, 1])).tolist() == pytest.approx([1 / 61 + 1 / 62] * 2)


def test_bm25_scores():
    chunks = ["dog dog cat", "cat bird", "fish"]   # 3, 2 and 1 terms: avgdl = 2
    idf_dog = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    assert bm25_scores("Which dog was it?", chunks).tolist() == pytest.approx(
        [idf_dog * 2 * (1.2 + 1) / (2 + 1.2 * (1 - 0.75 + 0.75 * 3 / 2)), 0.0, 0.0])
    assert bm25_scores("Which one was it there?", chunks).tolist() == [0.0, 0.0, 0.0]   # stop words only
    in_every_chunk = bm25_scores("Which cat?", ["cat dog", "cat bird"])
    assert in_every_chunk[0] == in_every_chunk[1] > 0   # IDF stays positive, unlike ln((N - df + 0.5) / (df + 0.5))
    assert bm25_scores("Which dog?", ["the", "it is"]).tolist() == [0.0, 0.0]   # no chunk has a term


def test_retrieve_context_finds_the_needle_when_bm25_has_no_signal():
    text = FILLER + NEEDLE + "\n" + FILLER   # no question word in any chunk: all BM25 scores are 0
    context, info = retrieve(text)
    assert NEEDLE in context
    assert info["needle_retrieved"] is True
    assert info["needle_rank"]["dense"] == 1 and info["needle_rank"]["hybrid"] == 1
    assert info["n_chunks"] == len(chunk_spans(len(text), 200, 60)) and len(info["retrieved"]) == 2
    assert info["context_tokens"] <= 2 * 200 and info["embedding"] == USAGE


def test_context_is_the_original_text_when_every_chunk_is_retrieved():
    text = "Line one.\n" + NEEDLE + "\nLine two.\n"
    context, info = retrieve(text, decode=lambda tokens: decode(tokens).replace("\n", " "))   # lossy decode
    assert context == text and info["n_chunks"] == 1 and info["context_tokens"] == len(text)


def test_non_adjacent_chunks_are_joined_in_document_order():
    text = NEEDLE + "\n" + FILLER + "Helsinki is far.\n"   # dense hits in the first and the last chunk
    context, info = retrieve(text)
    assert info["retrieved"] == [info["n_chunks"] - 1, 0]   # last chunk also matches "helsinki" in BM25
    assert context.startswith(NEEDLE) and context.endswith("Helsinki is far.\n")
    assert context.count(CHUNK_SEPARATOR) == 1


def test_needle_across_a_chunk_boundary_is_whole_in_the_next_chunk():
    text = "x" * 180 + NEEDLE + "y" * 400   # chunk [0, 200) cuts the needle; chunk [140, 340) holds it whole
    _, info = retrieve(text)
    assert info["needle_chunks"] == [1]


def test_needle_missing_from_every_chunk_has_no_rank():
    _, info = retrieve(FILLER)
    assert info["needle_chunks"] == [] and info["needle_retrieved"] is False
    assert info["needle_rank"] == {"hybrid": None, "bm25": None, "dense": None}


def test_no_embedding_when_every_chunk_is_retrieved():
    async def must_not_embed(texts):
        raise AssertionError("embed was called")

    text = "x" * 100 + NEEDLE + "\n" + "y" * 150   # 299 tokens: chunks [0, 200) and [140, 299), top_k = 2
    context, info = asyncio.run(retrieve_context(text, QUESTION, NEEDLE, CONFIG, encode, decode, must_not_embed))
    assert context == text and info["n_chunks"] == 2 and info["ranked"] is False
    assert info["retrieved"] == [0, 1] and info["needle_retrieved"] is True
    assert info["needle_rank"] == {"hybrid": info["needle_chunks"][0] + 1, "bm25": info["needle_chunks"][0] + 1,
                                   "dense": info["needle_chunks"][0] + 1}
    assert info["embedding"] == {"texts_sent": 0, "cache_hits": 0, "tokens": 0, "cost": 0.0}
    assert retrieve(FILLER + NEEDLE + "\n" + FILLER)[1]["ranked"] is True


def test_encoding_in_a_thread_gives_the_same_result():
    import threading
    threads = []

    def tracking_encode(text):
        threads.append(threading.current_thread())
        return encode(text)

    text = FILLER + NEEDLE + "\n" + FILLER
    threaded = asyncio.run(retrieve_context(text, QUESTION, NEEDLE, CONFIG, tracking_encode, decode, keyword_embed,
                                            encode_in_thread=True))
    assert threaded == retrieve(text) and threads[0] is not threading.main_thread()


BM25 = RAGConfig(chunk_size=200, chunk_overlap=60, top_k=2, embedding_model=None, method="bm25")
DENSE = RAGConfig(chunk_size=200, chunk_overlap=60, top_k=2, method="dense")


async def must_not_embed(texts):
    raise AssertionError("embed was called")


def test_each_method_retrieves_by_its_own_ranking():
    # BM25 matches "character" and "been" in the filler, dense matches only the Kiasma needle
    text = "The character has been here.\n" + FILLER + NEEDLE + "\n" + FILLER + "Every character has been there.\n"
    _, hybrid = retrieve(text)
    _, dense = retrieve(text, DENSE)
    _, bm25 = asyncio.run(retrieve_context(text, QUESTION, NEEDLE, BM25, encode, decode, None))
    assert dense["needle_rank"] == hybrid["needle_rank"]   # all rankings are logged whichever method picks
    assert dense["needle_rank"]["dense"] == 1 and dense["needle_retrieved"] is True
    assert dense["retrieved"][0] in dense["needle_chunks"]
    assert bm25["needle_rank"]["bm25"] > 2 and bm25["needle_retrieved"] is False
    assert not set(bm25["retrieved"]) & set(bm25["needle_chunks"])


def test_bm25_never_embeds_and_logs_only_its_rank():
    text = FILLER + NEEDLE + "\n" + FILLER
    context, info = asyncio.run(retrieve_context(text, QUESTION, NEEDLE, BM25, encode, decode, must_not_embed))
    assert info["ranked"] is True and set(info["needle_rank"]) == {"bm25"}
    assert info["embedding"] == {"texts_sent": 0, "cache_hits": 0, "tokens": 0, "cost": 0.0}
    assert len(info["retrieved"]) == 2 and info["context_tokens"] <= 2 * 200


def test_dense_without_bm25_signal_matches_hybrid():
    text = FILLER + NEEDLE + "\n" + FILLER   # no question word in any chunk
    assert retrieve(text, DENSE)[0] == retrieve(text)[0]


def test_rag_config_mode():
    with pytest.raises(ValueError):
        RAGConfig(mode="agent")
    with pytest.raises(ValueError):
        RAGConfig(max_searches=0)
    assert "mode" not in RAGConfig().logged() and "max_searches" not in RAGConfig().logged()
    assert RAGConfig(mode="tool").logged()["max_searches"] == 10
    # full_text is logged only when set, so files from before it existed keep the same settings
    assert "full_text" not in RAGConfig().logged() and "full_text" not in RAGConfig(mode="tool").logged()
    assert RAGConfig(full_text=True).logged()["full_text"] is True


def test_search_task_template_is_logged_only_when_set():
    assert "search_task_template" not in RAGConfig(mode="tool").logged()
    assert RAGConfig(mode="tool", search_task_template="Q: {question}").logged()["search_task_template"] == "Q: {question}"


@pytest.mark.parametrize("kwargs", [dict(memory="m"),   # inject mode has no search tool to remember with
                                    dict(memory="m", mode="tool", full_text=True)])
def test_memory_needs_tool_mode_without_full_text(kwargs):
    with pytest.raises(ValueError):
        RAGConfig(**kwargs)


def test_memory_settings_logged_only_when_set():
    for key in ("memory", "memory_mode", "max_reads"):
        assert key not in RAGConfig(mode="tool").logged()
    logged = RAGConfig(mode="tool", memory="m").logged()
    assert (logged["memory"], logged["memory_mode"], logged["max_reads"]) == ("m", "insights", 5)


@pytest.mark.parametrize("kwargs", [dict(memory="m", memory_mode="graph"), dict(memory="m", max_reads=0),
                                    dict(memory_mode="wikitrace"), dict(max_reads=3)])   # the last two have no memory
def test_memory_settings_are_checked(kwargs):
    with pytest.raises(ValueError):
        RAGConfig(mode="tool", **kwargs)


def test_memory_modes_are_valid():
    assert RAGConfig(mode="tool", memory="m", memory_mode="wikitrace", max_reads=2).logged()["max_reads"] == 2


@pytest.mark.parametrize("kwargs", [dict(search_task_template="Q: {question}"),   # inject mode sends no search prompt
                                    dict(mode="tool", search_task_template="no question"),
                                    dict(mode="tool", search_task_template="{haystack} Q: {question}"),
                                    dict(mode="tool", full_text=True, search_task_template="Q: {question}")])
def test_search_task_template_must_fit_the_mode(kwargs):
    with pytest.raises(ValueError):
        RAGConfig(**kwargs)


def test_rank_chunks_matches_retrieve_context():
    text = FILLER + NEEDLE + "\n" + FILLER

    async def run():
        index = await build_index(text, CONFIG, encode, decode, keyword_embed)
        rankings, _ = await rank_chunks(index, QUESTION, CONFIG, keyword_embed)
        needle_chunks = [i for i, chunk in enumerate(index.chunks) if NEEDLE in chunk]
        return needle_ranks(rankings, needle_chunks)

    assert asyncio.run(run()) == retrieve(text)[1]["needle_rank"]


def test_index_embeds_chunks_once_and_queries_separately():
    text = FILLER + NEEDLE + "\n" + FILLER
    calls = []

    async def recording_embed(texts):
        calls.append(list(texts))
        return await keyword_embed(texts)

    async def run():
        index = await build_index(text, CONFIG, encode, decode, recording_embed)
        assert calls == [index.chunks]
        for query in ["first?", "second?"]:
            await rank_chunks(index, query, CONFIG, recording_embed)
        assert calls[1:] == [["first?"], ["second?"]]

    asyncio.run(run())


def test_unranked_index_embeds_nothing():
    async def fail(texts):
        raise AssertionError("embed called")

    async def run():
        index = await build_index("Short text.", CONFIG, encode, decode, fail)
        rankings, usage = await rank_chunks(index, QUESTION, CONFIG, fail)
        return index, rankings, usage

    index, rankings, usage = asyncio.run(run())
    assert index.ranked is False and index.vectors is None
    assert usage == {"texts_sent": 0, "cache_hits": 0, "tokens": 0, "cost": 0.0}
    assert rankings["dense"].tolist() == [1]
