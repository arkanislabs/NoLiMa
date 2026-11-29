# RAG as a Search Tool Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A second RAG mode for NoLiMa. In this mode the model under test never sees the haystack in its prompt. It gets a `search(query)` tool backed by the existing retriever and calls it as many or as few times as it wants (up to a cap) in a Pydantic AI tool-call loop before it answers. A `rag.mode` flag switches between the current prompt injection (`inject`, unchanged) and the new `tool` mode.

**Architecture:** The body of `retrieve_context` in `rag.py` is split into two functions: `build_index` chunks a haystack once per placement and embeds its chunks, and `rank_chunks` ranks those chunks for any query. Tool mode needs the ranked chunks themselves, but `retrieve_context` returns only the merged context string. `retrieve_context` is rebuilt on the two functions without changing its behaviour. `search_agent.py` holds the tool (`SearchSession`, plain Python), the Pydantic AI agent on `OpenRouterModel`, and one episode runner. `agent_transport.py` is an httpx transport under the agent's OpenAI client. It serves each chat-completion request from the existing `RequestCache`, keyed by the exact request body, and logs every turn's tokens, cost and backend. `NoLiMa_Tester` runs one episode per needle placement, in the coroutine where it now runs retrieval plus generation. `gather_results.py` adds a search-tool table.

**Tech Stack:** Python 3.12 (floor raised to 3.11), uv, `pydantic-ai-slim[openai]` 2.76 (`Agent`, `Tool(prepare=…)`, `UsageLimits`, `OpenRouterModel`, `OpenRouterProvider`), `openai` 3.60, `httpx` 0.27 (`AsyncBaseTransport`, `MockTransport` in tests), pytest.

**Spec:** No separate spec file. The request (2026-11-27), from the user and a colleague's Slack feedback on the RAG baseline (commit 4207a48; its plan, `docs/superpowers/plans/2026-11-23-rag-baseline.md`, was removed with this one's commit and is in git history):

> Am I reading this correctly and the model was just given the data? If so, this should be changed. Modern implementations have search/memory as a tool that the model can call as many or few times as it wants within the tool-call loop before giving the final response.

> […] instead of calling the API directly, you call the harness which calls the API + lets the model do the tool call loop to fetch data before returning its response […] Ask Claude to hook up your rag solution to it and give a flag to swap between the methods

> Can you add your search as a tool instead of prompt injection with top 3? - prepare a plan for implementiing this feedback

Harness choice (asked 2026-11-27; options were an own loop, wikitrace's Pi/Docker harness, mini-swe-agent): **"pidyantic ai"**, read as Pydantic AI.

## Verified before writing (2026-11-27)

- **DeepSeek V4.1 Flash 1017 on Cloudflare** (the only route the OpenRouter guardrail allows) returns OpenAI-style `tool_calls` with `require_parameters: true` and reasoning off. A Pydantic AI `OpenRouterModel` run against it worked end to end. The model searched 2 to 3 times with reformulated queries ("Helsinki", "Finland", "visited Helsinki character travel") and then answered. Every turn reported `provider_details.downstream_provider = "Cloudflare"` and a `cost`. All probes together cost about $0.0003.
- **Dependencies:** `pydantic-ai-slim[openai]>=2.76` needs `openai>=3.50,<4`, `tiktoken>=0.12` and Python ≥ 3.11. With the floor raised to 3.11, uv resolves `openai` 3.60.0, `tiktoken` 0.14.0 and `pydantic-ai-slim` 2.76.0 (pydantic 2.14.4, httpx stays 0.27.2). Every other pin is unchanged, and all 87 existing tests pass. Those tests mock the network, so Task 1 ends with a live check.
- **Pydantic AI behaviour** (offline, `httpx.MockTransport`):
  - A tool whose `prepare` returns `None` is left out of the next request, and the model then has to answer. Cloudflare accepted a request whose history has tool calls but no `tools`.
  - `prepare` runs once per turn, so **3 parallel calls in one turn all execute even with a budget of 2**: the budget must also be enforced inside `search`.
  - An empty answer with `finish_reason: "length"` raises `UnexpectedModelBehavior` ("Model token limit (192) exceeded…") instead of returning `""`.
  - `OpenAIChatModel` sends `max_completion_tokens`, while `OpenRouterModel` sends `max_tokens` (verified live), so tool mode uses `OpenRouterModel`.
  - Importing Pydantic AI prints a banner unless `PYDANTIC_AI_NO_BANNER=1`.

## Design decisions

- **Harness: Pydantic AI, one `Agent` per run, one `agent.run` per needle placement ("episode").** It sends the system prompt (the same rule as `build_messages`: the model config's default system prompt when non-empty, else the test's, else none) and `SEARCH_TASK_TEMPLATE` filled with the question. It has one tool, `search(query: str) -> str`. The loop ends when the model answers with text.
- **Only the OpenRouter path.** Tool mode requires a model config with `"openrouter.ai"` in `api_url` and no `openai_thinking_model`. Otherwise `NoLiMa_Tester` raises `ValueError`. Every run config that would use it is on OpenRouter, and only `OpenRouterModel` is verified live. Model settings map from the model config: `max_tokens`, `temperature`, `top_p`, `seed = 43` (as in `build_request`), `openrouter_provider` and `openrouter_reasoning`.
- **The tool is the existing retriever with the model's query instead of the question.** It uses the same chunks (`chunk_size`/`chunk_overlap` in generator tokens), the same `method` (`hybrid`, `bm25`, `dense`) and the same `top_k`. A search returns the `top_k` best chunks in rank order, each headed `[passage <chunk id>]` and joined with `"\n\n"`. Chunks are not merged, so a reader sees passage ids it can tell apart. This is why the retriever is split rather than called once per search: `retrieve_context` merges the top-k spans in document order and returns one string, so the tool can't get ranked, separately labelled chunks from it. The split also means a placement is tokenized and chunked once instead of once per search, and an episode's embedding usage counts the chunks once (`build_index`) plus one text per query (`rank_chunks`). Calling `retrieve_context` on every search would report every chunk as a cache hit again. The split saves almost no embedding cost: the embedding cache is keyed per text, so repeated calls would only send the new query anyway. While the haystack has no more chunks than `top_k` (250 to 2K with the defaults), every search returns all chunks in document order and nothing is embedded, the same rule as inject mode.
- **Search budget: `max_searches` (default 10), counted in executed `search` calls.** When the budget is spent, `prepare` hides the tool, so the next request has no `tools` and the model answers. A call over budget within one turn (parallel calls) gets `SEARCH_BUDGET_SPENT` and runs no retrieval. `UsageLimits(request_limit=max_searches + 2)` is a safety net that should never trigger: if it does, the run fails loudly. 10 bounds cost without steering a model that needs 2 to 4 searches.
- **Empty or whitespace query:** returns `EMPTY_QUERY_RESULT`, counts as a search, embeds nothing. The embeddings API rejects empty input, so without this guard the whole test would fail.
- **Request cache at the HTTP layer.** `CachingTransport` wraps the real transport of the agent's `AsyncOpenAI` client. The record for a POST is `{"api_provider": "openrouter_agent", "api_url": <full URL>, "model": body["model"], "body": <parsed JSON body>}`. That is exactly what the provider sees, so the existing rule "everything that decides the answer, no keys or timeouts" holds without depending on Pydantic AI internals. The cached value is `{"status", "body", "finish_reason": choices[0].finish_reason}`, so `should_cache` works unchanged, and non-2xx responses are never cached. Cached tool-call ids are replayed, so on a re-run every later turn's body is byte-identical, and the whole episode replays for free. **Consequence:** an episode's first request holds only the system prompt, question and tool definition, so it is identical for all placements of a test, across depths, haystacks and context lengths. It is sent once and then served from the cache (or de-duplicated in flight), so every placement of a test starts with the same first query. That is correct at temperature 0 and saves money.
- **Turn log via a `ContextVar`.** The transport appends one summary per 2xx response to `TURN_LOG`. Each episode sets a fresh list before `agent.run`, and `asyncio.gather` gives each placement its own context, so concurrent episodes keep separate logs.
- **Per-placement result** (keys at the top level as today, so `gather_results` and `cost_summary` keep working): `response` (final text, `""` on `UnexpectedModelBehavior`), `prompt_tokens`, `completion_tokens`, `total_tokens`, `cached_tokens`, `reasoning_tokens` and `cost`, each summed over turns (`cost`/`reasoning_tokens` `None` if any turn lacks them), `finish_reason` (last turn's, or `"agent_error"` with `agent_error: <message>` when Pydantic AI gave up and the last turn was not `"length"`), `provider` (last turn's), `request_cache_hit` (all turns were hits), `n_turns`, `turns` (each `{request_hash, request_cache_hit, prompt_tokens, completion_tokens, total_tokens, cached_tokens, reasoning_tokens, cost, provider, finish_reason}`) and `rag`. `current_cost` gains a branch for results with `turns`: the sum of non-hit turn costs. No transcript is stored. Passages are reconstructable from `rag.searches[*].retrieved`, and the request cache holds every request.
- **`rag` log in tool mode:** `{"mode": "tool", "n_chunks", "ranked", "needle_chunks", "searches": [{"query", "retrieved", "needle_rank", "needle_retrieved", "embedding"}], "n_searches", "budget_refusals", "needle_retrieved" (any search returned a needle chunk), "first_search_needle_retrieved", "context_tokens" (tokens of all passages returned), "embedding" (index + all queries, summed)}`. `needle_rank` per search covers the same rankings as inject mode. `EmbeddingTally` reads only `embedding` and `ranked`, so it works unchanged.
- **Prompt:** `SEARCH_TASK_TEMPLATE` (exact copy below) replaces the needle set's "book snippet" template, which has a `{haystack}` slot that cannot apply. Its instructions match the NoLiMa wording so scores stay comparable. The result file records it as `task_template`.
- **Inject mode stays byte-identical.** `RAGConfig` gains `mode` and `max_searches`. `RAGConfig.logged()` writes them to result files only in tool mode, so re-running an existing inject config raises no overwrite warning. `gather_results` treats a `rag` without `mode` as `inject`.
- **Results:** tool runs get their own `parent_results_dir` (`<model>_rag_tool_c<size>_k<top_k>`), so the report shows them as a separate run next to full context and inject RAG.
- **Expected cost** at DeepSeek V4.1 Flash prices measured in the probes (about $0.075/M uncached input, $0.30/M output): an episode with 3 sequential searches sends about 20K input tokens, roughly $0.0015. That is about $11 per context length (7,540 episodes) and less at 250 to 2K. The 10-search worst case is about $90 per length. The 32K smoke test in Task 8 measures the real number before anyone starts a full run.

## Global Constraints

- `rag.mode` defaults to `"inject"`. Without `mode: tool`, prompts, request-cache keys, embedding requests and result files stay exactly as they are now. Task 2 and Task 8 check this: re-running the existing RAG smoke configs sends 0 generations and 0 embedding tokens, and raises no overwrite warning.
- `requires-python = ">=3.11,<3.13"`, `openai>=3.50,<4`, `tiktoken>=0.12`, `pydantic-ai-slim[openai]>=2.76` (resolved 2026-11-27: 3.60.0, 0.14.0, 2.76.0). No other dependency changes.
- Defaults: `max_searches = 10`. Constants: `SEARCH_TASK_TEMPLATE`, `SEARCH_TOOL_DESCRIPTION`, `EMPTY_QUERY_RESULT`, `SEARCH_BUDGET_SPENT` and `PASSAGE_SEPARATOR = "\n\n"` in `search_agent.py`, plus `AGENT_API_PROVIDER = "openrouter_agent"` in `agent_transport.py`.
- `search_agent.py` sets `os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")` before importing `pydantic_ai`, so the banner never breaks the tqdm bar.
- Tests never touch the network. Chat goes through `CachingTransport(cache, inner=httpx.MockTransport(handler))` with scripted chat-completion JSON. Embeddings use the fake `embed` functions already in `tests/test_rag.py` and `tests/test_async_evaluate.py`.
- Do not edit `evaluation/run_tests.sh`. Full runs cost money, so the user starts them. Only the smoke tests in Task 8 run live.
- Commit messages follow the repo style (a plain imperative sentence, no `feat:` prefix) and end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

- **Parallel calls overrun the budget.** With `max_searches = 2`, the model emits 3 `search` calls in its first turn. Exactly 2 run retrieval, the third gets `SEARCH_BUDGET_SPENT` (`budget_refusals = 1`), and the next request has no `tools`. Test: Task 3 `test_calls_over_budget_are_refused`, and Task 5 `test_parallel_calls_over_budget_then_tool_hidden`.
- **The final answer is empty or cut off.** `finish_reason: "length"` with no content, before or after searching, must score 0 with `finish_reason == "length"`, keep the turns' cost, and not abort the test. Test: Task 5 `test_cut_off_answer_scores_empty`.
- **The model answers without searching.** One turn, `n_searches = 0`, `needle_retrieved = False`, scored normally. The report must not count it as "needle not in any chunk". Tests: Task 5 `test_answer_without_searching`, Task 7 `test_report_shows_search_tool_table`.
- **Concurrent episodes and identical first turns.** All 3 placements of a test send the same first request at once. It must go to the provider once (in-flight dedupe), and each episode's `turns` must hold only its own turns. Test: Task 6 `test_search_episodes_share_the_first_turn_and_keep_their_own_logs`.
- **Empty query.** `search("")` or `search("  ")` returns `EMPTY_QUERY_RESULT` without calling `embed`. Test: Task 3 `test_empty_query_is_answered_without_embedding`.

---

### Task 1: Upgrade the SDKs and add Pydantic AI

**Files:**
- Modify: `pyproject.toml`, `uv.lock`, `README.md` (the install section's Python note, if it names 3.10)

**Interfaces:**
- Produces: `pydantic_ai` importable; `openai` 3.60, `tiktoken` 0.14 in the project env.

- [ ] **Step 1: Edit `pyproject.toml`**: `requires-python = ">=3.11,<3.13"`, `"openai>=3.50,<4"`, `"tiktoken>=0.12"`, add `"pydantic-ai-slim[openai]>=2.76"` to `dependencies`.
- [ ] **Step 2: Lock and sync.** Run: `uv lock && make install`. Expected: `openai v3.60.0`, `tiktoken v0.14.0`, `pydantic-ai-slim v2.76.0`. `transformers`, `google-genai`, `langchain-*` and `httpx` unchanged.
- [ ] **Step 3: Run the suite.** Run: `make test`. Expected: 87 passed.
- [ ] **Step 4: Live check that the 3.x SDK still sends and that tokenization is unchanged.** From `evaluation/`:
  - Run `PYTHONPATH=../ TOKENIZERS_PARALLELISM=false uv run python -u run_tests.py --config run_config/smoke_test_rag_deepseek_v4.1_flash_1017_nothink_openrouter_32K.yaml`. Expected: `0 sent, 6 from the request cache` and `0 tokens sent` for embeddings, which proves prompts and chunk texts are byte-identical.
  - Then run the same config with `--use_request_cache false --parent_results_dir <scratchpad dir>`. Expected: 6 requests sent with a reported cost, a non-empty `response` and `provider: "Cloudflare"` in each result. That is under $0.01, and it proves `chat.completions.create` with `extra_body` and `usage.cost` work on `openai` 3.x.
- [ ] **Step 5: Commit** `pyproject.toml uv.lock README.md`: "Upgrade openai to 3.x and tiktoken, add pydantic-ai-slim".

### Task 2: Split the retriever into index and ranking, add `mode`

**Files:**
- Modify: `evaluation/rag.py`
- Test: `tests/test_rag.py`

**Why:** `retrieve_context` only returns merged context, but the tool needs the per-query rankings over a fixed set of chunks (see Design decisions). This task moves existing code around and adds no new retrieval logic.

**Interfaces:**
- Produces:
  - `RAGConfig.mode: str = "inject"` (`"inject" | "tool"`), `RAGConfig.max_searches: int = 10` (≥ 1), `RAGConfig.logged() -> dict` (`dataclasses.asdict` without `mode`/`max_searches` when `mode == "inject"`)
  - `@dataclass(frozen=True) class ChunkIndex: tokens: list; spans: list[tuple[int, int]]; chunks: list[str]; vectors: Optional[np.ndarray]; ranked: bool; embedding: dict`
  - `async def build_index(text, config, encode, decode, embed, encode_in_thread=False) -> ChunkIndex`: embeds the chunks only when `config.uses_embeddings and ranked`, where `ranked = len(chunks) > config.top_k`. `embedding` is zero usage (`{"texts_sent": 0, "cache_hits": 0, "tokens": 0, "cost": 0.0}`) otherwise.
  - `async def rank_chunks(index, query, config, embed) -> tuple[dict[str, np.ndarray], dict]`: the rankings dict exactly as `retrieve_context` builds it today (positional ranks when not ranked) and the usage of embedding `query` (zero usage when nothing is embedded).
  - `def needle_ranks(rankings, needle_chunks) -> dict[str, Optional[int]]`
  - `def add_usage(a: dict, b: dict) -> dict`: sums counts. `cost` is `None` if either is `None`.
  - `retrieve_context`: same signature, same return values, rebuilt on the above.

- [ ] **Step 1: Write the failing tests**:
  - `test_rag_config_mode`: `RAGConfig(mode="agent")` and `RAGConfig(max_searches=0)` raise `ValueError`. `RAGConfig().logged()` has no `mode` key. `RAGConfig(mode="tool").logged()["max_searches"] == 10`.
  - `test_rank_chunks_matches_retrieve_context`: for `FILLER`, the needle and `CONFIG`, `needle_ranks(rank_chunks(build_index(...), QUESTION, ...)[0], needle_chunks)` equals `retrieve(text)[1]["needle_rank"]`.
  - `test_index_embeds_chunks_once_and_queries_separately`: with a recording `embed`, `build_index` sends exactly the chunks, and each `rank_chunks` call sends exactly `[query]`.
  - `test_unranked_index_embeds_nothing`: a text that fits in `top_k` chunks gives `ranked is False`, `vectors is None`, and `embed` is never called by `build_index` or `rank_chunks`.
- [ ] **Step 2: Run** `uv run pytest tests/test_rag.py -v`. Expected: the new tests FAIL (`ImportError: build_index`).
- [ ] **Step 3: Implement** the interfaces above in `evaluation/rag.py`. `retrieve_context` becomes `build_index` → `rank_chunks(question)` → the existing span merge, with `info["embedding"] = add_usage(index.embedding, query_usage)`.
- [ ] **Step 4: Run** `make test`. Expected: all pass. The existing `test_rag.py` and `test_async_evaluate.py` RAG tests pass unmodified.
- [ ] **Step 5: Live no-op check.** Re-run `smoke_test_rag_deepseek_v4.1_flash_1017_nothink_openrouter_{1K,32K}.yaml`. Expected for both: `0 sent`, `0 tokens sent` for embeddings, and no "overwriting … different settings" warning.
- [ ] **Step 6: Commit**: "Split the RAG retriever into a chunk index and per-query ranking".

### Task 3: The search tool

**Files:**
- Create: `evaluation/search_agent.py` (this task: constants and `SearchSession` only; no Pydantic AI import yet)
- Test: `tests/test_search_agent.py`

**Interfaces:**
- Consumes: `ChunkIndex`, `rank_chunks`, `needle_ranks`, `add_usage`, `RAGConfig` (Task 2)
- Produces:
  - `class SearchSession: __init__(self, index: ChunkIndex, needle: str, config: RAGConfig, embed: Optional[Callable])`. Public attributes: `index`, `config`, `needle_chunks: list[int]`, `n_searches: int`, `budget_refusals: int`
  - `async def search(self, query: str) -> str`
  - `budget_left: int` (property): `config.max_searches - n_searches`
  - `def log(self) -> dict`: the tool-mode `rag` log from Design decisions
  - Exact copy:

```python
SEARCH_TASK_TEMPLATE = "You will answer a question about a book. You cannot read the book directly, but you can search it with the `search` tool, which returns the passages of the book that best match your query. You can search as many times as you need, up to {max_searches} searches.\n\nUse the information in the passages you find to answer the question. Your answer should be short and based on either explicitly stated facts or strong, logical inferences.\n\nQuestion: {question}\n\n Return only the final answer with no additional explanation or reasoning."
SEARCH_TOOL_DESCRIPTION = "Search the book. Returns the {top_k} passages that best match the query, best match first."
EMPTY_QUERY_RESULT = "Empty query: give a few words to search for."
SEARCH_BUDGET_SPENT = "No searches left. Answer the question with what you have found."
PASSAGE_SEPARATOR = "\n\n"
```

- [ ] **Step 1: Write the failing tests** (reuse `FILLER`, `NEEDLE`, `keyword_embed` and `CONFIG` from `tests/test_rag.py`; one token per character):
  - `test_search_returns_top_k_passages_in_rank_order`: `search("Helsinki")` returns `top_k` blocks starting `[passage <id>]\n`, the first being a needle chunk. The log records `retrieved` in that order and `needle_retrieved is True`.
  - `test_unranked_search_returns_every_chunk_in_document_order`: a haystack of ≤ `top_k` chunks gives every chunk in ascending id order, with `embedding.texts_sent == 0`.
  - `test_empty_query_is_answered_without_embedding`: `search("  ")` returns `EMPTY_QUERY_RESULT`, `embed` is not called, and `n_searches == 1`.
  - `test_calls_over_budget_are_refused`: with `max_searches=2`, the third `search` returns `SEARCH_BUDGET_SPENT`, `n_searches == 2`, `budget_refusals == 1`.
  - `test_log_sums_embedding_and_flags_first_search`: two searches, the needle found only by the second, give `first_search_needle_retrieved is False`, `needle_retrieved is True`, and `embedding.texts_sent == n_chunks + 2`.
- [ ] **Step 2: Run** `uv run pytest tests/test_search_agent.py -v`. Expected: FAIL (`ModuleNotFoundError: search_agent`).
- [ ] **Step 3: Implement** `SearchSession`. `needle_chunks` is computed once in `__init__` (`needle in chunk`, as in `retrieve_context`). `context_tokens` sums the span lengths of returned chunks.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit**: "Add the RAG search tool session".

### Task 4: Request-cached HTTP transport with a per-episode turn log

**Files:**
- Create: `evaluation/agent_transport.py`
- Modify: `evaluation/request_cache.py` (`current_cost`)
- Test: `tests/test_agent_transport.py`, `tests/test_request_cache.py`

**Interfaces:**
- Consumes: `RequestCache.fetch`, `request_key`, `should_cache`
- Produces:
  - `AGENT_API_PROVIDER = "openrouter_agent"`
  - `TURN_LOG: ContextVar[Optional[list]]` (default `None`)
  - `class CachingTransport(httpx.AsyncBaseTransport): __init__(self, cache: Optional[RequestCache], inner: Optional[httpx.AsyncBaseTransport] = None)`. `inner` defaults to `httpx.AsyncHTTPTransport()`. POSTs with a JSON body go through the cache. Anything else is passed to `inner` untouched. With `cache=None` (`use_request_cache: false`), every POST is sent, and 2xx responses are still logged, with `request_cache_hit: False`.
  - `def turn_summary(body: dict, request_hash: str, cache_hit: bool) -> dict`: the turn fields from Design decisions, read from `usage` (`cost`, `prompt_tokens_details.cached_tokens`, `completion_tokens_details.reasoning_tokens`), `provider` and `choices[0].finish_reason`.
  - `current_cost(result)`: if `"turns" in result`, the sum of `cost` over turns with `request_cache_hit` false, `None` if any of those is `None`. Otherwise unchanged.

- [ ] **Step 1: Write the failing tests**:
  - `test_post_is_cached_by_body`: two identical POSTs through an `httpx.AsyncClient(transport=CachingTransport(cache, inner=MockTransport(h)))` call `h` once. The second response has the same JSON. The cache file sits under `<cache>/<model slug>/`.
  - `test_key_ignores_headers_but_not_body`: a different `Authorization` header still hits, while a different `temperature` misses.
  - `test_errors_are_not_cached`: a 429 then a 200 for the same body calls `h` twice. The client sees the 429 status, and only the 200 is stored.
  - `test_turn_log_records_each_response`: inside a context where `TURN_LOG.set([])`, a miss and then a hit log two turns with `request_cache_hit` `False`/`True` and the reported `cost` and `provider`.
  - `test_current_cost_of_multi_turn_result` (in `test_request_cache.py`): turns `[hit 0.002, miss 0.001, miss 0.003]` give `0.004`, and a missed turn with `cost: None` gives `None`.
- [ ] **Step 2: Run** the tests. Expected: FAIL.
- [ ] **Step 3: Implement.** The cache record is `{"api_provider": AGENT_API_PROVIDER, "api_url": str(request.url), "model": body["model"], "body": body}`. The cached value is `{"status": int, "body": dict, "finish_reason": choices[0].finish_reason if 2xx else None}`. The transport returns `httpx.Response(status, json=body, request=request)`.
- [ ] **Step 4: Run** `make test`. Expected: all pass.
- [ ] **Step 5: Commit**: "Add a request-cached HTTP transport for agent runs".

### Task 5: The Pydantic AI episode

**Files:**
- Modify: `evaluation/search_agent.py`
- Test: `tests/test_search_agent.py`

**Interfaces:**
- Consumes: `SearchSession` (Task 3), `CachingTransport`, `TURN_LOG` (Task 4)
- Produces:
  - `def build_search_model(model_config: dict, cache: Optional[RequestCache], inner_transport: Optional[httpx.AsyncBaseTransport] = None) -> OpenRouterModel`: `OpenRouterProvider(openai_client=AsyncOpenAI(api_key, base_url=api_url, max_retries=model_config["max_retries"], timeout=model_config["timeout"], http_client=httpx.AsyncClient(transport=CachingTransport(cache, inner_transport))))`. Raises `ValueError` unless `"openrouter.ai" in api_url` and `openai_thinking_model` is not set.
  - `def search_model_settings(model_config: dict) -> OpenRouterModelSettings`: `max_tokens`, `temperature`, `top_p`, `seed=43`, and `openrouter_provider`/`openrouter_reasoning` when present.
  - `def build_search_agent(model: OpenRouterModel, system_prompt: str, config: RAGConfig) -> Agent[SearchSession, str]`: deps are the `SearchSession`. The tool is `Tool(search, prepare=<hide when deps.budget_left == 0>, description=SEARCH_TOOL_DESCRIPTION.format(top_k=config.top_k))`. An empty `system_prompt` means none.
  - `async def run_search_episode(agent, settings, session: SearchSession, user_prompt: str) -> dict`: the per-placement result from Design decisions, without `rag` (the tester adds `session.log()`).

- [ ] **Step 1: Write the failing tests.** Add a `scripted_model(responses)` fixture: `build_search_model(config, RequestCache(tmp), inner_transport=MockTransport(...))` that serves the given chat-completion dicts in order and records request bodies. Use a `completion(content=None, calls=(), finish="stop", cost=0.001)` helper as in the 2026-11-27 probe.
  - `test_episode_searches_then_answers`: script `[calls=["Helsinki"]]`, then `["Yuki"]`. Asserts: `response == "Yuki"`, `n_turns == 2`, `cost == 0.002`. The second body's messages are `system, user, assistant, tool`, and the tool message holds `[passage `. The first body has `tools[0].function.name == "search"`, `max_tokens`, `seed == 43`, and `provider == {"only": ["cloudflare"], …}`.
  - `test_answer_without_searching`: script `["Yuki"]` gives `n_turns == 1` and `session.log()["n_searches"] == 0`.
  - `test_parallel_calls_over_budget_then_tool_hidden`: `max_searches=2`, script `[calls=["a","b","c"]]` then `["Yuki"]`. Gives `n_searches == 2`, `budget_refusals == 1`, and the second body has no `"tools"` key.
  - `test_cut_off_answer_scores_empty`: script `[calls=["a"]]` then `[content=None, finish="length"]`. Gives `response == ""`, `finish_reason == "length"`, `cost == 0.002`, and no exception.
  - `test_rerun_replays_from_cache`: running the first test's episode twice on the same cache dir sends 0 requests the second time, gives `request_cache_hit is True`, and returns the same `response` and `rag.searches[*].query`.
  - `test_non_openrouter_config_is_rejected`: `api_url="http://localhost:1/v1"` raises `ValueError`.
- [ ] **Step 2: Run** `uv run pytest tests/test_search_agent.py -v`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** `run_search_episode` sets `TURN_LOG` to a fresh list, then runs `agent.run(user_prompt, deps=session, model_settings=settings, usage_limits=UsageLimits(request_limit=session.config.max_searches + 2))`. It catches `UnexpectedModelBehavior` only (not `UsageLimitExceeded`), then sums the turns and resets `TURN_LOG`.
- [ ] **Step 4: Run** `make test`. Expected: all pass.
- [ ] **Step 5: Commit**: "Run RAG search episodes with a Pydantic AI tool loop".

### Task 6: Wire tool mode into the tester and the runner

**Files:**
- Modify: `evaluation/async_evaluate.py`, `evaluation/run_tests.py`
- Test: `tests/test_async_evaluate.py`

**Interfaces:**
- Consumes: Tasks 2 to 5
- Produces:
  - `NoLiMa_Tester(..., search_model: Optional[OpenRouterModel] = None)`: in tool mode `self.search_model = search_model or build_search_model(self.model_config, <the connector's cache>)`, reused across tests like `embedder`.
  - `async def _generate_with_search(self, text, question, needle) -> dict`: returns `{**episode, "rag": session.log()}`.
  - In tool mode, `outputs["task_template"] = SEARCH_TASK_TEMPLATE` and `outputs["rag"] = {**self.rag.logged(), "retriever": …, "embedding_config": …}`. In inject mode, `outputs["rag"]` uses `logged()` (identical to today).
- [ ] **Step 1: Write the failing tests.** Use the existing `make_tester`. Switch the model config to an OpenRouter URL for these tests, and pass `search_model=build_search_model(cfg, cache, inner_transport=MockTransport(...))`.
  - `test_search_mode_result_file`: `rag=RAGConfig(mode="tool", chunk_size=200, chunk_overlap=60, top_k=2)`. Each result has `rag.mode == "tool"`, `turns` and `n_searches`. The file's `task_template` is `SEARCH_TASK_TEMPLATE`. No request body contains the haystack text (`"Line 150 of the book"` absent).
  - `test_search_episodes_share_the_first_turn_and_keep_their_own_logs`: with 3 placements and `MockTransport` counting bodies, the first-turn body reaches the handler once. Exactly one result's `turns[0].request_cache_hit` is `False`, and each result's `len(turns) == n_turns`. Make the scripted replies differ by placement after the first turn (e.g. key the second-turn reply on the tool message's passage ids), so a mixed-up log would show up.
  - `test_inject_result_files_are_unchanged`: an inject RAG result's `rag` keys equal `{"chunk_size", "chunk_overlap", "top_k", "embedding_model", "method", "retriever", "embedding_config"}`.
  - `test_search_mode_rejects_non_openrouter_models`: the default `MODEL_CONFIG` (`localhost`) with `mode="tool"` raises `ValueError`.
- [ ] **Step 2: Run** `uv run pytest tests/test_async_evaluate.py -v`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** In `evaluate()`, branch on `self.rag.mode`. In `run_tests.py`: pass and reuse `search_model` the way `embedder` is passed. The start line says `(RAG tool, <method>: up to <max_searches> searches of top <top_k> of <chunk_size>-token chunks, overlap <chunk_overlap>)` in tool mode.
- [ ] **Step 4: Run** `make test`. Expected: all pass.
- [ ] **Step 5: Commit**: "Add a tool mode to the RAG baseline: the model searches the haystack".

### Task 7: Report the search tool

**Files:**
- Modify: `evaluation/gather_results.py`
- Test: `tests/test_gather_results.py`

**Interfaces:**
- Consumes: the tool-mode result fields (Task 6)
- Produces:
  - In `summarize_runs`, tool-mode results (`rag.mode == "tool"`) fill `search_stats[length]` instead of `rag_stats`: `n`, `chunks`, `searches`, `hit_cap` (`n_searches == max_searches`), `found_any`, `found_first`, `found_correct`, `missed_correct`, `turns`, `embedding_tokens`, `embedding_costs`.
  - The report's RAG line adds `mode` and `max_searches` in tool mode.
  - A "### Search tool" table with columns: `Context length | Requests | Chunks / request | Searches / request | Hit search cap | Needle found (any search) | Needle in first search | Score when found | Score when not found | Embedding tokens | Embedding cost`.
  - The CSV gains `n_searches` (the sum per file).
- [ ] **Step 1: Write the failing test** `test_report_shows_search_tool_table`. It uses two tool-mode result files. One request found the needle on its second search, one never searched. Asserts: the table row shows `Searches / request` 1.0 (one request searched twice, the other not at all), `Needle found (any search)` 50.0 and `Needle in first search` 0.0. There is no "needle was not found whole in any chunk" warning, and the inject Retrieval table is absent for that run.
- [ ] **Step 2: Run** `uv run pytest tests/test_gather_results.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Inject-mode code stays as is. A `rag` without `mode` counts as `inject`.
- [ ] **Step 4: Run** `make test`. Expected: all pass.
- [ ] **Step 5: Commit**: "Report search-tool RAG runs".

### Task 8: Configs, docs and live smoke tests

**Files:**
- Create: `evaluation/run_config/smoke_test_rag_tool_deepseek_v4.1_flash_1017_nothink_openrouter_{1K,32K}.yaml` (copies of the `smoke_test_rag_*` configs with `mode: tool`, `max_searches: 10`, `method: hybrid` and `parent_results_dir: ./results/smoke_rag_tool_deepseek_v4.1_flash_1017_nothink_openrouter/CL<CL>/`)
- Create: `evaluation/run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_c1000_k3_{250,500,1K,2K,4K,8K,16K,32K}.yaml` (copies of the `_rag_c1000_k3_` configs with the same `rag` additions and `parent_results_dir: ./results/deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_c1000_k3/CL<CL>/`)
- Modify: `README.md` (the "RAG baseline" section: a `mode` paragraph covering the tool, the budget, the prompt, the turn log and the configs)

- [ ] **Step 1: Write the configs and the README paragraph.**
- [ ] **Step 2: Run** `make test`. Expected: all pass.
- [ ] **Step 3: Live smoke at 32K.** Run `smoke_test_rag_tool_…_32K.yaml` (6 episodes). Expected:
  - no errors, and every turn's `provider` is `"Cloudflare"`;
  - `n_searches` between 1 and 10;
  - the cost line printed;
  - `make gather-results` shows the Search tool table.
  Record cost per episode × 7,540 as the per-length estimate for the user.
- [ ] **Step 4: Re-run the same config.** Expected: `0 sent, 6 from the request cache`, `0 tokens sent` for embeddings, and identical `rag.searches[*].query`.
- [ ] **Step 5: Live smoke at 1K, then the inject no-op.** Run `smoke_test_rag_tool_…_1K.yaml`. Expected: `ranked: false`, 0 embedding tokens. Then re-run `smoke_test_rag_deepseek_…_1K.yaml` (inject). Expected: `0 sent`, no overwrite warning.
- [ ] **Step 6: Commit**: "Add search-tool RAG configs and docs".
- [ ] **Step 7: Hand off.** Report the measured smoke cost and the per-length estimate. The user starts the full `nolima_…_rag_tool_*` runs.
