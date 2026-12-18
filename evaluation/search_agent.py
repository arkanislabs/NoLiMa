"""
The RAG search tool: a model asks for passages of a haystack with `search(query)` instead of receiving them in the
prompt. `SearchSession` is the state of one episode (one needle placement): the chunk index, the search budget and
the log of every search. `run_search_episode` runs one episode with a Pydantic AI agent on OpenRouter.
"""
import os
from typing import Callable, Optional

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")   # before importing pydantic_ai: the banner breaks the tqdm bar

import httpx
from openai import AsyncOpenAI
from pydantic_ai import Agent, RunContext, Tool, UnexpectedModelBehavior, UsageLimits
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.tools import ToolDefinition

from agent_transport import TURN_LOG, CachingTransport
from rag import ChunkIndex, RAGConfig, add_usage, needle_ranks, rank_chunks, _zero_usage
from request_cache import RequestCache

SEARCH_TASK_TEMPLATE = "You will answer a question about a book. You cannot read the book directly, but you can search it with the `search` tool, which returns the passages of the book that best match your query. You can search as many times as you need, up to {max_searches} searches.\n\nUse the information in the passages you find to answer the question. Your answer should be short and based on either explicitly stated facts or strong, logical inferences.\n\nQuestion: {question}\n\n Return only the final answer with no additional explanation or reasoning."
# full_text tool mode: the NoLiMa prompt with the whole haystack, plus a search tool the model may use or not
FULL_TEXT_SEARCH_TASK_TEMPLATE = "You will answer a question based on the following book snippet:\n\n{haystack}\n\nYou can also search the book snippet with the `search` tool, which returns the passages that best match your query. Searching is optional: use it only if it helps, up to {max_searches} searches.\n\nUse the information provided in the book snippet to answer the question. Your answer should be short and based on either explicitly stated facts or strong, logical inferences.\n\nQuestion: {question}\n\n Return only the final answer with no additional explanation or reasoning."
SEARCH_TOOL_DESCRIPTION = "Search the book. Returns the {top_k} passages that best match the query, best match first."
EMPTY_QUERY_RESULT = "Empty query: give a few words to search for."
SEARCH_BUDGET_SPENT = "No searches left. Answer the question with what you have found."
PASSAGE_SEPARATOR = "\n\n"
MEMORY_PROMPT_SEPARATOR = "\n\n"


def search_task_template(config: RAGConfig) -> str:
    """The prompt template of a tool-mode episode: the config's own, or the built-in one for its `full_text`."""
    if config.search_task_template is not None:
        return config.search_task_template
    return FULL_TEXT_SEARCH_TASK_TEMPLATE if config.full_text else SEARCH_TASK_TEMPLATE


def memory_prompt(corpus, test_name: str, question_prompt: str) -> str:
    """The first user message of a memory run: the fold's insights, which are the same for every test and so form the
    prefix the provider caches, then the past runs recommended for this test, then the unchanged question prompt."""
    from wikitrace.prompts import memory_block, render_recommendation   # wikitrace.prompts imports this module
    if test_name not in corpus.recommendations:
        raise ValueError(f"The memory under {corpus.root} has no recommendations for test {test_name}")
    episodes = {step.step_id: step for step in corpus.steps}
    recommended = render_recommendation(corpus.recommendations[test_name], corpus.insights, episodes)
    return MEMORY_PROMPT_SEPARATOR.join([memory_block(corpus.insights), recommended, question_prompt])


def memory_task_template(template: str) -> str:
    """`memory_prompt`'s text as a template, as result files log it: the insights, which are about 40K tokens, stay a
    `{insights}` slot in the memory block (recoverable from the file's memory_fold and memory_fingerprint)."""
    from wikitrace.prompts import MEMORY_BLOCK
    return MEMORY_PROMPT_SEPARATOR.join([MEMORY_BLOCK, "{recommended}", template])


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

    async def search(self, query: str, turn: Optional[int] = None) -> str:
        """`turn` is the 1-based model request whose response made the call, logged with the search."""
        if self.budget_left <= 0:
            self.budget_refusals += 1
            return SEARCH_BUDGET_SPENT
        self.n_searches += 1   # an empty query counts too
        # Parallel calls run concurrently: take the log slot now, so searches are logged in call order
        search = {"query": query, "turn": turn}
        self.searches.append(search)
        if not query.strip():
            search.update({"retrieved": [], "needle_retrieved": False, "embedding": _zero_usage(),
                           "needle_rank": {name: None for name in self._ranking_names()}})
            return EMPTY_QUERY_RESULT
        rankings, usage = await rank_chunks(self.index, query, self.config, self.embed)
        if self.index.ranked:
            order = sorted(range(len(self.index.chunks)), key=lambda i: rankings[self.config.method][i])
            retrieved = order[:self.config.top_k]
        else:
            retrieved = list(range(len(self.index.chunks)))
        search.update({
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


def build_search_model(model_config: dict, cache: Optional[RequestCache],
                       inner_transport: Optional[httpx.AsyncBaseTransport] = None) -> OpenRouterModel:
    """The agent's model: OpenRouter only, with the request cache under its HTTP client."""
    if "openrouter.ai" not in model_config["api_url"] or model_config.get("openai_thinking_model", False):
        raise ValueError("RAG tool mode needs an OpenRouter model config (\"openrouter.ai\" in api_url) "
                         "without openai_thinking_model")
    client = AsyncOpenAI(
        api_key=model_config["api_key"],
        base_url=model_config["api_url"],
        max_retries=model_config["max_retries"],
        timeout=model_config["timeout"],
        http_client=httpx.AsyncClient(transport=CachingTransport(cache, inner_transport)),
    )
    return OpenRouterModel(model_config["model"], provider=OpenRouterProvider(openai_client=client))


def search_model_settings(model_config: dict) -> OpenRouterModelSettings:
    """The same generation settings as `build_request` sends for an OpenAI-compatible provider."""
    settings = OpenRouterModelSettings(
        max_tokens=int(model_config["max_tokens"]),
        temperature=float(model_config["temperature"]),
        top_p=float(model_config["top_p"]),
        seed=43,
    )
    if "openrouter_provider" in model_config:
        settings["openrouter_provider"] = model_config["openrouter_provider"]
    if "openrouter_reasoning" in model_config:
        settings["openrouter_reasoning"] = model_config["openrouter_reasoning"]
    return settings


async def _search(ctx: RunContext[SearchSession], query: str) -> str:
    return await ctx.deps.search(query, turn=ctx.run_step)   # run_step: the model requests made so far


async def _hide_when_budget_spent(ctx: RunContext[SearchSession], tool_def: ToolDefinition) -> Optional[ToolDefinition]:
    """Leaves the tool out of the next request once the budget is spent, so the model has to answer."""
    return tool_def if ctx.deps.budget_left > 0 else None


def build_search_agent(model: OpenRouterModel, system_prompt: str, config: RAGConfig) -> Agent[SearchSession, str]:
    tool = Tool(_search, name="search", prepare=_hide_when_budget_spent,
                description=SEARCH_TOOL_DESCRIPTION.format(top_k=config.top_k))
    return Agent(model, deps_type=SearchSession, output_type=str, system_prompt=system_prompt or (), tools=[tool])


async def run_search_episode(agent: Agent[SearchSession, str], settings: OpenRouterModelSettings,
                             session: SearchSession, user_prompt: str) -> dict:
    """One needle placement: the agent's answer and its turns summed (the caller adds `rag`)."""
    turns: list[dict] = []
    token = TURN_LOG.set(turns)
    error = None
    try:
        try:
            run = await agent.run(user_prompt, deps=session, model_settings=settings,
                                  usage_limits=UsageLimits(request_limit=session.config.max_searches + 2))
            response = run.output
        except ModelAPIError:   # a provider failure, e.g. a 200 with no choices: raise it, as inject mode does
            raise
        except UnexpectedModelBehavior as e:   # e.g. an empty answer cut off at max_tokens, tool retries exhausted
            response, error = "", e
    finally:
        TURN_LOG.reset(token)

    def total(key: str) -> Optional[float]:
        values = [turn[key] for turn in turns]
        return None if any(v is None for v in values) else sum(values)

    last = turns[-1] if turns else {}
    result = {
        "response": response,
        "prompt_tokens": sum(turn["prompt_tokens"] or 0 for turn in turns),
        "completion_tokens": sum(turn["completion_tokens"] or 0 for turn in turns),
        "total_tokens": sum(turn["total_tokens"] or 0 for turn in turns),
        "cached_tokens": sum(turn["cached_tokens"] or 0 for turn in turns),
        "reasoning_tokens": total("reasoning_tokens"),
        "cost": total("cost"),
        "finish_reason": last.get("finish_reason"),
        "provider": last.get("provider"),
        "request_cache_hit": bool(turns) and all(turn["request_cache_hit"] for turn in turns),
        "n_turns": len(turns),
        "turns": turns,
    }
    if error is not None and result["finish_reason"] != "length":
        result["finish_reason"] = "agent_error"
        result["agent_error"] = str(error)
    return result
