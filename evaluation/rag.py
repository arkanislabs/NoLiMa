"""
Retriever for the RAG baseline: BM25 and dense embeddings, alone or fused with Reciprocal Rank Fusion.

A haystack is cut into overlapping windows of generator tokens. The windows are ranked against
the question by BM25 and by embedding cosine similarity, and the top-k windows of the configured
`method` become the context the generator sees: `hybrid` (both, fused), `bm25` (lexical only, no
embeddings) or `dense` (embeddings only). The retriever never learns where the needle is; the needle is
only used afterwards, to log where it ranked.
"""
import asyncio
import math
import dataclasses
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

RRF_K = 60
BM25_K1 = 1.2
BM25_B = 0.75
CHUNK_SEPARATOR = "\n\n[...]\n\n"
# full_text inject mode: the retrieved chunks follow the whole haystack in the test's {haystack} slot
FULL_TEXT_PASSAGES_HEADER = "\n\nThe passages of the book snippet above that best match the question:\n\n"
# Each method's scorers and constants as written to result files; change them together with the method.
RETRIEVERS = {
    "hybrid": {"lexical": "bm25", "bm25_k1": BM25_K1, "bm25_b": BM25_B, "rrf_k": RRF_K},
    "bm25": {"lexical": "bm25", "bm25_k1": BM25_K1, "bm25_b": BM25_B},
    "dense": {"similarity": "cosine"},
}
MEMORY_MODES = ("insights", "wikitrace")
DEFAULT_MEMORY_MODE = "insights"
DEFAULT_MAX_READS = 5


@dataclass(frozen=True)
class RAGConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 3
    embedding_model: Optional[str] = "text_embedding_3_small_openrouter"
    method: str = "hybrid"
    mode: str = "inject"   # "inject" puts the top-k chunks in the prompt; "tool" lets the model call search(query)
    max_searches: int = 10
    # The model also sees the whole haystack: inject mode adds the top-k chunks after it, tool mode offers the tool
    full_text: bool = False
    # Tool mode's prompt in place of the built-in one: {max_searches}, {question} and, with full_text, {haystack}
    search_task_template: Optional[str] = None
    # Tool mode with a memory: the root of the memories, one folder per needle family (see wikitrace/store.py). A test
    # uses the folder of its own family, which was built without any run of that family.
    memory: Optional[str] = None
    memory_mode: str = DEFAULT_MEMORY_MODE   # "insights": the fold's insights in the prompt; "wikitrace": the model also reads the corpus
    max_reads: int = DEFAULT_MAX_READS   # reads of the corpus per episode, for memory_mode "wikitrace"

    def logged(self) -> dict:
        """The settings as written to result files; the tool-only ones are left out in `inject` mode, and `full_text`
        unless it is set, so files from before it existed keep the same settings."""
        logged = dataclasses.asdict(self)
        if self.mode == "inject":
            del logged["mode"], logged["max_searches"]
        if not self.full_text:
            del logged["full_text"]
        if self.search_task_template is None:
            del logged["search_task_template"]
        if self.memory is None:
            del logged["memory"], logged["memory_mode"], logged["max_reads"]
        return logged

    @property
    def uses_embeddings(self) -> bool:
        return self.method != "bm25"

    def __post_init__(self):
        if self.method not in RETRIEVERS:
            raise ValueError(f"method must be one of {', '.join(RETRIEVERS)}, got {self.method!r}")
        if self.uses_embeddings and not self.embedding_model:
            raise ValueError(f"method {self.method!r} needs an embedding_model")
        if not self.uses_embeddings and self.embedding_model is not None:
            raise ValueError("method 'bm25' uses no embeddings: set embedding_model to null")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(f"chunk_overlap must be in [0, chunk_size), got {self.chunk_overlap}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.mode not in ("inject", "tool"):
            raise ValueError(f"mode must be 'inject' or 'tool', got {self.mode!r}")
        if self.max_searches < 1:
            raise ValueError(f"max_searches must be >= 1, got {self.max_searches}")
        if self.memory_mode not in MEMORY_MODES:
            raise ValueError(f"memory_mode must be one of {', '.join(MEMORY_MODES)}, got {self.memory_mode!r}")
        if self.max_reads < 1:
            raise ValueError(f"max_reads must be >= 1, got {self.max_reads}")
        if self.memory is None and (self.memory_mode, self.max_reads) != (DEFAULT_MEMORY_MODE, DEFAULT_MAX_READS):
            raise ValueError("memory_mode and max_reads need a memory")
        if self.memory is not None and (self.mode != "tool" or self.full_text):
            raise ValueError("memory needs mode 'tool' without full_text: it goes in the search tool's prompt")
        if self.search_task_template is not None:
            template = self.search_task_template
            if self.mode != "tool":
                raise ValueError("search_task_template needs mode 'tool': inject mode sends no search prompt")
            if "{question}" not in template:
                raise ValueError("search_task_template must contain {question}")
            if ("{haystack}" in template) != self.full_text:
                raise ValueError("search_task_template must contain {haystack} if and only if full_text is set")


def chunk_spans(n_tokens: int, chunk_size: int, chunk_overlap: int) -> list[tuple[int, int]]:
    """Token windows of `chunk_size`, one every `chunk_size - chunk_overlap`, up to the first that reaches the end."""
    spans = []
    start = 0
    while start < n_tokens:
        end = min(start + chunk_size, n_tokens)
        spans.append((start, end))
        if end >= n_tokens:
            break
        start += chunk_size - chunk_overlap
    return spans


def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort spans and merge those that overlap or touch."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def ordinal_ranks(scores: np.ndarray) -> np.ndarray:
    """1-based ranks, higher score first, ties broken by position."""
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def tied_ranks(scores: np.ndarray) -> np.ndarray:
    """1-based ranks, higher score first; equal scores share the best rank."""
    scores = np.asarray(scores, dtype=float)
    return np.array([1 + int(np.sum(scores > s)) for s in scores], dtype=int)


def rrf_scores(*ranks: np.ndarray) -> np.ndarray:
    """Reciprocal Rank Fusion: the sum over rankings of 1 / (RRF_K + rank)."""
    return sum(1.0 / (RRF_K + np.asarray(r, dtype=float)) for r in ranks)


def bm25_scores(question: str, chunks: list[str]) -> np.ndarray:
    """Okapi BM25 of each chunk for the question's distinct terms, with Lucene's non-negative IDF."""
    vectorizer = CountVectorizer(stop_words="english")
    try:
        counts = vectorizer.fit_transform(chunks).tocsc()
    except ValueError:  # no chunk has a term
        return np.zeros(len(chunks))
    vocabulary = vectorizer.vocabulary_
    terms = {t for t in vectorizer.build_analyzer()(question) if t in vocabulary}
    scores = np.zeros(len(chunks))
    if not terms:
        return scores
    doc_len = np.asarray(counts.sum(axis=1)).ravel()
    norm = BM25_K1 * (1 - BM25_B + BM25_B * doc_len / doc_len.mean())
    for term in terms:
        tf = counts[:, vocabulary[term]].toarray().ravel()
        df = np.count_nonzero(tf)
        idf = math.log(1 + (len(chunks) - df + 0.5) / (df + 0.5))
        scores += idf * tf * (BM25_K1 + 1) / (tf + norm)
    return scores


def _cosine(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine of `query` against each row of `matrix`; a zero vector scores 0."""
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    dots = matrix @ query
    return np.divide(dots, norms, out=np.zeros(len(matrix)), where=norms > 0)


def chunk_text(text: str, config: RAGConfig, encode: Callable, decode: Callable) -> tuple[list, list, list[str]]:
    """The tokens of `text`, its chunk spans and the decoded chunks."""
    tokens = encode(text)
    spans = chunk_spans(len(tokens), config.chunk_size, config.chunk_overlap)
    return tokens, spans, [decode(tokens[a:b]) for a, b in spans]


def _zero_usage() -> dict:
    return {"texts_sent": 0, "cache_hits": 0, "tokens": 0, "cost": 0.0}


def add_usage(a: dict, b: dict) -> dict:
    """Sum two embedding usages; the cost is None if either is unknown."""
    return {
        "texts_sent": a["texts_sent"] + b["texts_sent"],
        "cache_hits": a["cache_hits"] + b["cache_hits"],
        "tokens": a["tokens"] + b["tokens"],
        "cost": None if a["cost"] is None or b["cost"] is None else a["cost"] + b["cost"],
    }


@dataclass(frozen=True)
class ChunkIndex:
    """A haystack cut into chunks, with the chunk embeddings when they are needed to rank."""
    tokens: list
    spans: list[tuple[int, int]]
    chunks: list[str]
    vectors: Optional[np.ndarray]
    ranked: bool   # more chunks than top_k; otherwise every chunk is retrieved whatever the scores
    embedding: dict   # usage of embedding the chunks


async def build_index(text: str, config: RAGConfig, encode: Callable, decode: Callable, embed: Optional[Callable],
                      encode_in_thread: bool = False) -> ChunkIndex:
    """
    Chunk `text` and, if the chunks are to be ranked by embeddings, embed them. With `encode_in_thread`,
    tokenizing and chunking run in a worker thread, so that concurrent requests tokenize in parallel; only pass it
    for a thread-safe tokenizer that releases the GIL (`APIConnector.encode_in_thread`).
    """
    if encode_in_thread:
        tokens, spans, chunks = await asyncio.to_thread(chunk_text, text, config, encode, decode)
    else:
        tokens, spans, chunks = chunk_text(text, config, encode, decode)
    ranked = len(chunks) > config.top_k
    vectors, usage = None, _zero_usage()
    if config.uses_embeddings and ranked:
        vectors, usage = await embed(chunks)
        vectors = np.asarray(vectors, dtype=float)
    return ChunkIndex(tokens, spans, chunks, vectors, ranked, usage)


async def rank_chunks(index: ChunkIndex, query: str, config: RAGConfig,
                      embed: Optional[Callable]) -> tuple[dict[str, np.ndarray], dict]:
    """The rank of each chunk for `query` under every available ranking, and the usage of embedding the query."""
    usage = _zero_usage()
    if index.ranked:
        bm25 = bm25_scores(query, index.chunks)
        dense = None
        if config.uses_embeddings:
            query_vectors, usage = await embed([query])
            dense = _cosine(np.asarray(query_vectors, dtype=float)[0], index.vectors)
    else:
        # Every chunk is retrieved whatever the scores: skip the embedding request. Ranks are chunk positions,
        # all within top_k, so the needle counts as retrieved under every ranking, as it would after scoring.
        bm25 = np.zeros(len(index.chunks))
        dense = bm25 if config.uses_embeddings else None
    rankings = {}
    if dense is not None:
        rankings["hybrid"] = ordinal_ranks(rrf_scores(tied_ranks(bm25), tied_ranks(dense)))
    rankings["bm25"] = ordinal_ranks(bm25)
    if dense is not None:
        rankings["dense"] = ordinal_ranks(dense)
    return rankings, usage


def needle_ranks(rankings: dict[str, np.ndarray], needle_chunks: list[int]) -> dict[str, Optional[int]]:
    """The best rank of the chunks that hold the needle under each ranking; None if no chunk holds it."""
    return {name: int(min(r[needle_chunks])) if needle_chunks else None for name, r in rankings.items()}


async def retrieve_context(text: str, question: str, needle: str, config: RAGConfig,
                           encode: Callable, decode: Callable, embed: Optional[Callable],
                           encode_in_thread: bool = False) -> tuple[str, dict]:
    """
    Return the top-k chunks of `text` by `config.method` as context, and a log of the retrieval. `embed` is never
    called for `bm25` (pass None), and the log then has no hybrid or dense rank. With `encode_in_thread`,
    tokenizing and chunking run in a worker thread, so that concurrent requests tokenize in parallel; only pass it
    for a thread-safe tokenizer that releases the GIL (`APIConnector.encode_in_thread`).
    """
    index = await build_index(text, config, encode, decode, embed, encode_in_thread)
    tokens, spans, chunks = index.tokens, index.spans, index.chunks
    rankings, query_usage = await rank_chunks(index, question, config, embed)

    retrieved = [int(i) for i in np.argsort(rankings[config.method])[:config.top_k]]
    merged = merge_spans([spans[i] for i in retrieved])
    if merged == [(0, len(tokens))]:
        context = text
    else:
        context = CHUNK_SEPARATOR.join(decode(tokens[a:b]) for a, b in merged)

    needle_chunks = [i for i, chunk in enumerate(chunks) if needle in chunk]
    needle_rank = needle_ranks(rankings, needle_chunks)
    info = {
        "n_chunks": len(chunks),
        "ranked": index.ranked,
        "retrieved": retrieved,
        "needle_chunks": needle_chunks,
        "needle_rank": needle_rank,
        "needle_retrieved": needle_rank[config.method] is not None and needle_rank[config.method] <= config.top_k,
        "context_tokens": sum(b - a for a, b in merged),
        "embedding": add_usage(index.embedding, query_usage),
    }
    return context, info
