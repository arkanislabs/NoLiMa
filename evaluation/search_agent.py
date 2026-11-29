"""
The RAG search tool: a model asks for passages of a haystack with `search(query)` instead of receiving them in the
prompt. `SearchSession` is the state of one episode (one needle placement): the chunk index, the search budget and
the log of every search.
"""
from typing import Callable, Optional

from rag import ChunkIndex, RAGConfig, add_usage, needle_ranks, rank_chunks, _zero_usage

SEARCH_TASK_TEMPLATE = "You will answer a question about a book. You cannot read the book directly, but you can search it with the `search` tool, which returns the passages of the book that best match your query. You can search as many times as you need, up to {max_searches} searches.\n\nUse the information in the passages you find to answer the question. Your answer should be short and based on either explicitly stated facts or strong, logical inferences.\n\nQuestion: {question}\n\n Return only the final answer with no additional explanation or reasoning."
SEARCH_TOOL_DESCRIPTION = "Search the book. Returns the {top_k} passages that best match the query, best match first."
EMPTY_QUERY_RESULT = "Empty query: give a few words to search for."
SEARCH_BUDGET_SPENT = "No searches left. Answer the question with what you have found."
PASSAGE_SEPARATOR = "\n\n"


class SearchSession:
    def __init__(self, index: ChunkIndex, needle: str, config: RAGConfig, embed: Optional[Callable]):
        self.index = index
        self.config = config
        self.embed = embed
        self.needle_chunks = [i for i, chunk in enumerate(index.chunks) if needle in chunk]
        self.n_searches = 0
        self.budget_refusals = 0
        self.searches: list[dict] = []

    @property
    def budget_left(self) -> int:
        return self.config.max_searches - self.n_searches

    async def search(self, query: str) -> str:
        if self.budget_left <= 0:
            self.budget_refusals += 1
            return SEARCH_BUDGET_SPENT
        self.n_searches += 1   # an empty query counts too
        if not query.strip():
            self.searches.append({"query": query, "retrieved": [], "needle_retrieved": False, "embedding": _zero_usage(),
                                  "needle_rank": {name: None for name in self._ranking_names()}})
            return EMPTY_QUERY_RESULT
        rankings, usage = await rank_chunks(self.index, query, self.config, self.embed)
        if self.index.ranked:
            order = sorted(range(len(self.index.chunks)), key=lambda i: rankings[self.config.method][i])
            retrieved = order[:self.config.top_k]
        else:
            retrieved = list(range(len(self.index.chunks)))
        self.searches.append({
            "query": query,
            "retrieved": retrieved,
            "needle_rank": needle_ranks(rankings, self.needle_chunks),
            "needle_retrieved": any(i in self.needle_chunks for i in retrieved),
            "embedding": usage,
        })
        return PASSAGE_SEPARATOR.join(f"[passage {i}]\n{self.index.chunks[i]}" for i in retrieved)

    def _ranking_names(self) -> list[str]:
        """The rankings an executed search logs: `hybrid` and `dense` exist only for embedding methods."""
        names = ["hybrid"] if self.config.uses_embeddings else []
        names.append("bm25")
        if self.config.uses_embeddings:
            names.append("dense")
        return names

    def log(self) -> dict:
        embedding = self.index.embedding
        for search in self.searches:
            embedding = add_usage(embedding, search["embedding"])
        return {
            "mode": "tool",
            "n_chunks": len(self.index.chunks),
            "ranked": self.index.ranked,
            "needle_chunks": self.needle_chunks,
            "searches": self.searches,
            "n_searches": self.n_searches,
            "budget_refusals": self.budget_refusals,
            "needle_retrieved": any(s["needle_retrieved"] for s in self.searches),
            "first_search_needle_retrieved": bool(self.searches) and self.searches[0]["needle_retrieved"],
            "context_tokens": sum(b - a for s in self.searches for a, b in (self.index.spans[i] for i in s["retrieved"])),
            "embedding": embedding,
        }
