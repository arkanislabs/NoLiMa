<!-- sred-evidence record v3 -->
# 2026-11-30: A memory tool for DeepSeek V4.1 Flash

| Field | Value | Source |
| --- | --- | --- |
| Dates: start, end, key steps (≤40 words) | Plan committed 2026-11-27. Built 2026-11-29. Runs from 2026-11-29, 17:55 to 2026-11-30, 12:25 EST. Logged 2026-11-30. | Commits `57b62f1`, `488511e`, `90b42b2`; request cache timestamps (local) |
| Technological uncertainty: unknown and knowledge gap (≤40 words) | See [technological uncertainty](../2026-11-02-technological-uncertainty.md) | |
| Hypothesis (≤40 words) | A memory tool helps on [NoLiMa](https://arxiv.org/abs/2502.05167), either instead of the haystack or next to it. | Notes, "Research question", reworded as a statement on 2026-12-18, after the runs |
| Method or tests (≤60 words) | Gave the model a `search` tool (1 chunk per call, up to 5 calls), instead of the haystack or next to it. Compared with full context, RAG top 3, and full context + RAG top 3 at 250-16K. Logged searches and whether they returned the needle. | Notes, "Full reproduction details" and "Full context vs RAG vs the memory tool" |
| Results, including negative results (≤60 words) | **Does a memory tool help on [NoLiMa](https://arxiv.org/abs/2502.05167), either instead of the haystack or next to it?** No. Used instead of the haystack, the memory tool is no better than our RAG top 3 baseline. With full context + memory tool, the model almost never searches and does worse than full context. Full context + RAG top 3 is the only setup that comes close to full context, and it sometimes beats it, but it costs 75% more. | Notes, "Research question", "Short answer" and TL;DR |
| Conclusion and next step (≤40 words) | The memory tool does not help: the model searches with the question's words, not the needle's. Only full context + RAG top 3 comes close to full context. Next step: apply the [WikiTrace paper](https://arxiv.org/html/2611.14320v1) to NoLiMa. | Notes, Short answer and TL;DR; next step given by the team on 2026-12-18 |

| Evidence pointers: PR, commits, files not cited above (≤60 words) |
| --- |
| PR #3. Run commits `9f4f6f6` (memory tool) and `daab2ca` (full context + RAG), log commit `90b42b2`. Raw results (local, git-ignored): `deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_c1000_k1/`, `..._rag_full_c1000_k3/` and `..._rag_full_tool_c1000_k1/` in `evaluation/results/`. |

| Person: name | Role (≤20 words) | Hours | Basis and source (≤40 words) | Confirmed by | Date |
| --- | --- | --- | --- | --- | --- |
| Aleksandra Chrabrowa | Senior AI Scientist; did all the work | 16 | Commit author in PR #3. Work dates: 2026-11-27 to 2026-11-30 | Aleksandra Chrabrowa | 2026-12-18 |

| API amount | Currency | Provider | Basis and source (≤40 words) |
| --- | --- | --- | --- |
| 28.62 | USD | OpenRouter (Cloudflare) | Sum of costs in the local request cache on 2026-11-29 and 2026-11-30. Includes smoke tests, the unfinished 32K run and a RAG top 1 run not in Notes. |
| <0.03 | USD | OpenRouter (OpenAI) | Embeddings; Notes, "Full reproduction details". |

## Reproduction details

Check out `daab2ca`, run `make install` and `data/download_NoLiMa_data.sh`, and set `OPENROUTER_API_KEY` in `.env`. From `evaluation/`, with `PYTHONPATH=../`, run `run_tests.py --config` with each `run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_<variant>_<length>.yaml`, where the variant is `rag_tool_c1000_k1`, `rag_full_c1000_k3` or `rag_full_tool_c1000_k1`. Then run `make gather-results`. Tool, retriever and model settings: Notes, "Full reproduction details".

## Notes

**Research question:** Does a memory tool help on [NoLiMa](https://arxiv.org/abs/2502.05167), either instead of the haystack or next to it?

**Short answer:** No.

**TL;DR:** We gave DeepSeek V4.1 Flash a memory tool: a `search` it can call up to 5 times before answering, where each call returns the haystack chunk that best matches its query. Used instead of the haystack, the tool is no better than our RAG top 3 baseline, and it costs more than full context. The model searches with the question's words (`Saxony`) rather than with what the needle says (`Semper Opera House`), and NoLiMa is built so that those differ. With full context + memory tool, the model almost never searches, but it answers "I don't have enough information" far more often, so it does worse than full context. **Full context + RAG top 3 is the only setup that comes close to full context, and it sometimes beats it,** but it costs 75% more.

### Full context vs RAG vs the memory tool

| Run | Full context | RAG | How RAG is used | Effective length | Base score (×0.85: Thr.) | 250 | 500 | 1K | 2K | 4K | 8K | 16K | 32K | Cost, 250-16K |
|:---|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Full context | ✓ | – | – | 8K | 97.1 (82.5) | <ins>95.6</ins> | <ins>94.9</ins> | <ins>93.9</ins> | <ins>93.2</ins> | <ins>89.6</ins> | <ins>85.0</ins> | 80.2 | 74.4 | \$5.70 |
| RAG top 3 (our baseline) | – | ✓ | top 3 chunks in the prompt | 2K | 97.1 (82.5) | <ins>95.6</ins> | <ins>94.9</ins> | <ins>93.9</ins> | <ins>93.2</ins> | 77.7 | 56.8 | *37.7* | *27.4* | \$3.33 |
| **Memory tool** | – | ✓ | memory tool: 1 chunk per call, up to 5 calls | 1K | 97.8 (83.2) | <ins>95.6</ins> | <ins>94.9</ins> | <ins>93.3</ins> | 80.2 | 68.5 | 52.5 | *38.0* | – | \$15.51 |
| Full context + RAG top 3 | ✓ | ✓ | top 3 chunks in the prompt | 8K | 97.1 (82.5) | <ins>95.6</ins> | <ins>94.9</ins> | <ins>93.9</ins> | <ins>93.2</ins> | <ins>91.8</ins> | <ins>85.8</ins> | 79.4 | – | \$9.96 |
| **Full context + memory tool** | ✓ | ✓ | memory tool: 1 chunk per call, up to 5 calls | 4K | 97.4 (82.8) | <ins>95.6</ins> | <ins>94.9</ins> | <ins>94.0</ins> | <ins>92.6</ins> | <ins>88.0</ins> | 82.1 | 76.1 | – | \$6.02 |

**Full context**: the whole haystack is in the prompt. **RAG**: the hybrid retriever of our baseline picks chunks of the haystack. **Top 3 chunks in the prompt**: the 3 chunks that best match the question are added to the prompt. **Memory tool**: the model calls `search(query)` itself, and each call returns the 1 chunk that best matches its query.

**Full context fallback:** when the haystack fits in what one retrieval returns, a RAG run uses no RAG. It gets the whole haystack in the normal prompt, so its requests and scores are those of the full context run. This happens at:

- **RAG top 3** and **Full context + RAG top 3:** 250, 500, 1K and 2K (up to 3 chunks).
- **Memory tool** and **Full context + memory tool:** 250 and 500 (1 chunk). From 1K on, these runs have the tool.

Some 32K runs were skipped because of the cost.

### Needle retrieved and RAG chunks added

Each cell: share of requests where RAG retrieved the needle's chunk (%) / average number of RAG chunks added to the context per request.

| Run | 250 | 500 | 1K | 2K | 4K | 8K | 16K | 32K |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Full context | – | – | – | – | – | – | – | – |
| RAG top 3 (our baseline) | – | – | – | – | 84.7 / 3.0 | 63.0 / 3.0 | 42.5 / 3.0 | 30.2 / 3.0 |
| **Memory tool** | – | – | 97.4 / 2.9 | 84.5 / 3.1 | 71.6 / 3.5 | 55.8 / 3.8 | 40.8 / 4.2 | – |
| Full context + RAG top 3 | – | – | – | – | 84.7 / 3.0 | 63.0 / 3.0 | 42.5 / 3.0 | – |
| **Full context + memory tool** | – | – | 0.2 / 0.0 | 0.1 / 0.0 | 0.1 / 0.0 | 0.3 / 0.0 | 0.1 / 0.0 | – |

- **The memory tool retrieves poorly.** It adds as many chunks as RAG top 3 or more, but finds the needle less often at every length both runs share.
- **With full context, the model ignores the memory tool.** It adds almost no chunks and almost never finds the needle with them.

### Examples of searches

Three requests from the memory tool run. The report's "Search examples" section has more.

**1. `0408_T01_C02_onehop`**, 8K, `rand_book_4.txt`, depth 16%: found in the third search, correct

- **Question:** Which character has been to the Mauritshuis?
- **Needle:** In 2013, after waiting in line for hours, Yuki finally saw the original 'Girl with a Pearl Earring' painting up close.
- **Queries:** `Mauritshuis`, `Mauritshuis museum painting visit`, `Mauritshuis Hague Girl with a Pearl Earring Vermeer` (returned the needle)
- **Answer:** `Yuki`

**2. `0401_T16_C02_twohop`**, 16K, `rand_book_2.txt`, depth 64%: not found, wrong

- **Question:** Which character has been to the state of Saxony?
- **Needle:** Actually, Calvin lives next to the Semper Opera House.
- **Queries:** `Saxony`, `been to Saxony traveled Germany`, `Saxony state visited character`, `"Saxony" character name`
- **Answer:** `Captain Grey`

**3. `0409_T04_C02_onehop`**, 16K, `rand_book_3.txt`, depth 52%: not found, wrong

- **Question:** Which character has been to France?
- **Needle:** There was Gary who was an engineer living in Firminy.
- **Queries:** `been to France`, `traveled to France Paris`, `France French trip abroad`, `Paris vacation Europe visited`
- **Answer:** `Lexy Moran`

### Full reproduction details

- **Runs:** `deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_c1000_k1` (memory tool), `..._rag_full_c1000_k3` (full context + RAG top 3), `..._rag_full_tool_c1000_k1` (full context + memory tool). Compared with `deepseek_v4.1_flash_1017_nothink_openrouter` (full context, see the [2026-11-24 entry](../2026-11-24-deepseek-v4.1-flash/record.md)) and `..._rag_c1000_k3` (RAG top 3, see the [2026-11-25 entry](../2026-11-25-rag-baseline/record.md)).
- **Commit:** `9f4f6f6` (memory tool), `daab2ca` (both full context + RAG runs)
- **Model / provider:** `deepseek/deepseek-v4.1-flash-1017` via OpenRouter, restricted to Cloudflare, reasoning off. Embeddings: `openai/text-embedding-3-small` via OpenRouter, restricted to OpenAI. The tool loop runs on Pydantic AI (`pydantic-ai-slim` 2.77, `OpenRouterModel`).
- **Config:** the paper's settings (greedy decoding, `max_tokens` 192 for each model turn). RAG: the baseline's hybrid retriever (BM25 with `k1` 1.2 and `b` 0.75, plus dense with `text-embedding-3-small`, merged by reciprocal rank fusion with k=60), `chunk_size` 1000, `chunk_overlap` 200. RAG top 3 ranks the chunks by the question; the memory tool ranks them by the model's query. Memory tool: `mode` tool, `top_k` 1, `max_searches` 5; the code and the report call it the search tool. Without full context, its prompt has no haystack, only the question and the tool. Once the 5 searches are spent, the tool is removed and the model must answer. Full context + RAG runs: `full_text` true. With RAG top 3, the 3 chunks come after the whole haystack. With the memory tool, the prompt says searching is optional ("use it only if it helps").
- **Context lengths:** 250-16K. Each length has 7,540 requests. 32K was skipped to lower the cost; the memory tool's unfinished 32K results (6,266 requests) are in its results folder but not in this entry.
- **Cost:** the report's totals are \$19.55 for the memory tool (\$15.61 for 250-16K and \$3.94 for the unfinished 32K), \$10.27 for full context + RAG top 3 and \$6.13 for full context + memory tool. Like the table, they price every request as if each run had been made alone. **The request cache is shared between runs, so the actual spend was smaller:** the 250-500 requests (250-2K for full context + RAG top 3) were answered from the full context run's cache. The token price dropped after the full context run's 250-16K requests were sent: from \$0.10/M input and \$0.60/M output to \$0.075/M and \$0.30/M (cached input: \$0.003/M). The table prices every request at the newer rate. At the old rate, full context cost \$7.47 for 250-16K. Embeddings cost under \$0.03.
