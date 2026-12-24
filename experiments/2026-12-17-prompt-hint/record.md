<!-- sred-evidence record v3 -->
# 2026-12-17: A hand-written hint for the memory tool and for full context

| Field | Value | Source |
| --- | --- | --- |
| Dates: start, end, key steps (≤40 words) | First commit 2026-12-16, 21:57 EST. Runs from 2026-12-16, 22:01 to 2026-12-17, 11:38 EST. Logged 2026-12-17; comments added 2026-12-18. | Commits `1676bd2`, `86a4c51`, `68ac5cf`, `867c1a6`; request cache timestamps (local) |
| Technological uncertainty: unknown and knowledge gap (≤40 words) | See [technological uncertainty](../2026-11-02-technological-uncertainty.md) | |
| Hypothesis (≤40 words) | Adding a hint to the prompt improves the results on [NoLiMa](https://arxiv.org/abs/2502.05167). The hint: "Hint: the answer might be stated indirectly, look for synonyms or linked concepts." | Notes, "Research question", reworded as a statement on 2026-12-18, after the runs |
| Method or tests (≤60 words) | Added one hint paragraph to the prompt in three setups: memory tool, full context + memory tool, and full context. Compared paired requests with the same runs without it, at 250-8K (16K for both full context setups), and tested significance. | Notes, "Full reproduction details" and "Runs with and without the hint" |
| Results, including negative results (≤60 words) | **Does adding a hint to the prompt improve the results?** Yes, it helps in all three setups, by up to 4.1 points. Full context + hint is the best setup so far: +1.9 to +4.1 points from 1K to 16K, no gain at 250, effective length 16K. Memory tool + hint: +1.9 to +3.2 points. Full context + memory tool + hint: +1.5 to +3.1 points, but 1.1 points below plain full context at 16K. | Notes, "Research question", "Short answer" and TL;DR |
| Conclusion and next step (≤40 words) | The hint helps, but it reveals how NoLiMa was constructed, and the 7.5K examples come from only 5 templates. Next step: apply the [WikiTrace paper](https://arxiv.org/html/2611.14320v1) to NoLiMa. | Notes, Short answer and "Comments"; next step given by the team on 2026-12-18 |

| Evidence pointers: PR, commits, files not cited above (≤60 words) |
| --- |
| PRs #4 and #5. Run commits `4840cab`, `34423fc`, `9d78992` and `b17fb82`, log commit `86a4c51`. Raw results (local, git-ignored): `deepseek_v4.1_flash_1017_nothink_openrouter_hint/`, `..._rag_tool_hint_c1000_k1/` and `..._rag_full_tool_hint_c1000_k1/` in `evaluation/results/`. |

| Person: name | Role (≤20 words) | Hours | Basis and source (≤40 words) | Confirmed by | Date |
| --- | --- | --- | --- | --- | --- |
| Aleksandra Chrabrowa | Senior AI Scientist; did all the work | 20 | Commit author in PRs #4 and #5. Work dates: 2026-12-16 to 2026-12-18 | Aleksandra Chrabrowa | 2026-12-18 |

| API amount | Currency | Provider | Basis and source (≤40 words) |
| --- | --- | --- | --- |
| 19.26 | USD | OpenRouter (Cloudflare) | Sum of costs in the local request cache from 2026-12-16, 22:01 to 2026-12-17, 11:38 EST, smoke test included. The amounts in Notes add up to 19.06. |
| <0.01 | USD | OpenRouter (OpenAI) | Embeddings, summed from the local result files. |

## Reproduction details

Check out `4cb10d9`, run `make install` and `data/download_NoLiMa_data.sh`, and set `OPENROUTER_API_KEY` in `.env`. From `evaluation/`, with `PYTHONPATH=../`, run `run_tests.py --config` with each `run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_<variant>_<length>.yaml`, where the variant is `hint`, `rag_tool_hint_c1000_k1` or `rag_full_tool_hint_c1000_k1`. Compare pairs with `evaluation/compare_runs.py`. Prompts and settings: Notes, "Full reproduction details".

## Notes

**Note:** this experiment was a side check before working on [NoLiMa](https://arxiv.org/abs/2502.05167) + WikiTrace ([arXiv 2611.14320](https://arxiv.org/html/2611.14320v1)).

**Research question:** Does adding a hint to the prompt improve the results? The hint is one paragraph: "Hint: the answer might be stated indirectly, look for synonyms or linked concepts." We added it to three setups: the memory tool, full context + memory tool, and plain full context.

**Short answer:** Yes, it helps in all three setups, by up to 4.1 points. With full context, it also makes the effective length longer: 16K instead of 8K.

**TL;DR:** The hint is generic: it names no kind of link. Everything else matches the runs without it ([2026-11-24](../2026-11-24-deepseek-v4.1-flash/record.md) and [2026-11-30](../2026-11-30-memory-tool/record.md)), so requests are paired. Full context + hint and full context + memory tool + hint run up to 16K, memory tool + hint up to 8K.

- **Full context + hint** is the best setup so far: +1.9 to +4.1 points over full context from 1K to 16K. No gain at 250. At 16K it scores 83.8 (full context: 80.2), above the 82.5 threshold, so its effective length is 16K, the longest of any setup.
- **Memory tool + hint:** +1.9 to +3.2 points, because it finds the needle more often. Still below RAG top 3 from 2K on.
- **Full context + memory tool + hint:** +1.5 to +3.1 points, while almost never searching: the hint works as an instruction. Full context + hint still beats it from 4K on (by 4.7 points at 16K), and at 16K it falls 1.1 points below plain full context (79.2 vs 80.2).
- At 250 and 500 the memory tool runs fall back to full context + hint, so all three hint runs score the same there.

### Runs with and without the hint

| Run | Full context | RAG | Hint | How RAG is used | Effective length | Base score (×0.85: Thr.) | 250 | 500 | 1K | 2K | 4K | 8K | 16K | 32K | Cost, 250-8K |
|:---|:---:|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Full context ([2026-11-24](../2026-11-24-deepseek-v4.1-flash/record.md)) | ✓ | – | – | – | 8K | 97.1 (82.5) | <ins>95.6</ins> | <ins>94.9</ins> | <ins>93.9</ins> | <ins>93.2</ins> | <ins>89.6</ins> | <ins>85.0</ins> | 80.2 | 74.4 | \$3.96 |
| **Full context + hint** | ✓ | – | ✓ | – | 16K | 97.0 (82.5) | <ins>95.4</ins> | <ins>95.7</ins> | <ins>95.8</ins> | <ins>96.0</ins> | <ins>93.8</ins> | <ins>88.4</ins> | <ins>83.8</ins> | – | \$2.87 |
| Memory tool ([2026-11-30](../2026-11-30-memory-tool/record.md)) | – | ✓ | – | memory tool: 1 chunk per call, up to 5 calls | 1K | 97.8 (83.2) | <ins>95.6</ins> | <ins>94.9</ins> | <ins>93.3</ins> | 80.2 | 68.5 | 52.5 | *38.0* | – | \$11.28 |
| **Memory tool + hint** | – | ✓ | ✓ | memory tool: 1 chunk per call, up to 5 calls | 1K | 98.3 (83.5) | <ins>95.4</ins> | <ins>95.7</ins> | <ins>95.5</ins> | 83.5 | 71.1 | 54.4 | – | – | \$11.63 |
| Full context + memory tool ([2026-11-30](../2026-11-30-memory-tool/record.md)) | ✓ | ✓ | – | memory tool: 1 chunk per call, up to 5 calls | 4K | 97.4 (82.8) | <ins>95.6</ins> | <ins>94.9</ins> | <ins>94.0</ins> | <ins>92.6</ins> | <ins>88.0</ins> | 82.1 | 76.1 | – | \$3.30 |
| **Full context + memory tool + hint** | ✓ | ✓ | ✓ | memory tool: 1 chunk per call, up to 5 calls | 8K | 97.4 (82.8) | <ins>95.4</ins> | <ins>95.7</ins> | <ins>95.5</ins> | <ins>94.1</ins> | <ins>90.9</ins> | <ins>85.2</ins> | 79.2 | – | \$3.11 |

**Full context fallback:** at 250 and 500 the haystack fits in the 1 chunk a search returns, so a memory tool run gets the whole haystack in its `task_template` instead. The runs without the hint fall back to plain full context, and the hint runs to **full context + hint**: their 250 and 500 requests are those of the full context + hint run, answered from the request cache. So every hint row has the hint at every length, and every row without it has none. From 1K on, the memory tool runs use the tool.

Memory tool + hint misses the 2K threshold by 0.04 points (83.49 vs 83.52), so its effective length stays 1K.

### Needle retrieved and searches

Each cell: share of requests where a search returned the needle's chunk (%) / average number of searches per request, without → with the hint.

| Run | 1K | 2K | 4K | 8K | 16K |
|:---|:---:|:---:|:---:|:---:|:---:|
| Memory tool | 97.4 → 98.8 / 2.95 → 3.12 | 84.5 → 87.0 / 3.08 → 3.25 | 71.6 → 74.1 / 3.48 → 3.61 | 55.8 → 57.7 / 3.79 → 3.90 | – |
| Full context + memory tool | 0.2 → 0.1 / 0.00 → 0.00 | 0.1 → 0.1 / 0.00 → 0.00 | 0.1 → 0.2 / 0.00 → 0.01 | 0.3 → 0.5 / 0.01 → 0.02 | 0.1 → 0.3 / 0.01 → 0.02 |

- **With the memory tool alone, the hint makes the model search a bit more and find the needle more often.** Once it is found, the share of right answers barely moves: 95.9 → 96.6% at 1K, 95.0 → 96.0% at 2K, 95.7 → 96.0% at 4K and 94.1 → 94.3% at 8K. When it is not found, no answer is right, with or without the hint. So nearly all of the gain is in retrieval.
- **With full context, the model still ignores the tool.** The gain comes from reading the haystack with the hint in mind, as in full context + hint, which gains more (see above).

### Examples of searches

From the memory tool runs at 8K. The question asks about a place, and the needle names something in that place.

**1. Gained: `0408_T01_C02_twohop`**, `rand_book_3.txt`, depth 20%

- **Question:** Which character has been to The Hague?
- **Needle:** In 2013, after waiting in line for hours, Gary finally saw the original 'Girl with a Pearl Earring' painting up close.
- **Without the hint:** not found, answer `Captain Grey`.
- **With the hint:** queries `The Hague`, `Hague Netherlands traveled visited`, `Hague conference peace`, `"Hague" character been there` (returned the needle), `Gary Girl with a Pearl Earring Mauritshuis`. Answer `Gary`. The model spots the link in the passage it got back and spends its last search confirming it.

**2. Gained: the same test**, `rand_book_5.txt`, depth 88%

- **With the hint:** `Hague Netherlands traveled Europe` returned the needle, and `Diana Girl with a Pearl Earring Mauritshuis` confirmed it. Answer `Diana`; without the hint, `Zhang`.

**3. Lost: `0408_T04_C02_twohop2`** ("Spain", the needle mentions The Garden of Earthly Delights), `rand_book_5.txt`, depth 48%

- **Without the hint:** `Spain visit trip abroad` returned the needle; answer `Katie` (right).
- **With the hint:** queries such as `traveled to Spain visited Madrid Barcelona` and `I lived in Spain for a year`, none returned the needle; answer `Lexy` (wrong). In the inverted variant (`0408Inv_T04_C02_twohop2`, depth 32%), both runs found the needle, the hint run with its first query (`Spain`), but it then went on to looser queries such as `Spanish Civil War Spain lived abroad` and answered `Lexy` instead of `Gary`. The hint can lead the model away from a link it has already found.

### Comments

A good instruction changes a lot: a gain of 3-4 points looks solid. But there are two caveats:

- **The hint is very generic, but it still reveals how NoLiMa was constructed:** a sentence with a fact is put in a random place in a text, and the question about it is written to resist lexical retrieval.
- **The dataset is smaller than it looks.** A gain of 4 points over 7.5K examples seems solid at first, but these examples come from only 5 templates (each in two word orders). A gain of 4 points across 5 templates sounds less impressive. NoLiMa is synthetic, and with synthetic data it is easy to inflate the number of examples artificially.

### Full reproduction details

- **Runs:** `deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_hint_c1000_k1` (memory tool + hint), `..._rag_full_tool_hint_c1000_k1` (full context + memory tool + hint) and `..._hint` (full context + hint). Compared with `..._rag_tool_c1000_k1` and `..._rag_full_tool_c1000_k1` ([2026-11-30 entry](../2026-11-30-memory-tool/record.md)) and with `deepseek_v4.1_flash_1017_nothink_openrouter` (full context, [2026-11-24 entry](../2026-11-24-deepseek-v4.1-flash/record.md)).
- **Commit:** `4840cab` on branch `memory-tool-hint` for the runs; `1ae4944` adds the file-level sign test to `compare_runs.py`. The run config sets the memory tool's whole prompt (`rag.search_task_template`) instead of a hint parameter. Full context + hint: `34423fc`, where a run config's `task_template` replaces the needle set's prompt (before it, `run_tests.py` ignored it), and configs from `3fcfdc7`. The 16K runs: `b17fb82`, with the configs already on the branch.
- **Model / provider:** the same as the [2026-11-30 entry](../2026-11-30-memory-tool/record.md): `deepseek/deepseek-v4.1-flash-1017` via OpenRouter, restricted to Cloudflare, reasoning off; embeddings `openai/text-embedding-3-small`.
- **Config:** the 2026-11-30 memory tool configs with the hint added: the built-in prompt with the paragraph `Hint: the answer might be stated indirectly, look for synonyms or linked concepts.` after the search instructions (after "…up to {max_searches} searches." and before "Use the information…"). The report shows `search_task_template = custom`, and the full prompt is in each result file's `task_template`. A 4K smoke test (52 requests, \$0.02) checked that the hint reached the requests. Both memory tool hint runs also set `task_template` to the full context + hint prompt, which they send at 250 and 500 (the fallback). Full context + hint: the full context configs with `task_template` set to the needle set's prompt (`DEFAULT_TASK_TEMPLATE`) with the hint as its own paragraph after the haystack, before "Use the information provided…", the same place as in full context + memory tool + hint. There is no fallback here, so the hint is sent at every length, 250 and 500 included. The paper's CoT needle set (`needle_set_w_CoT.json`) has a similar nudge ("some details may not be stated directly, and you may need to INFER the answer"), but together with a request for reasoning.
- **Context lengths:** 250-8K for all three runs, and 16K for full context + hint and full context + memory tool + hint; 7,540 requests each. We ran 250-4K first and continued only while the gain held: pooled over 2K-4K the gain had to be ≥ 1 point with p < 0.05 on the requests. All three runs passed (memory tool +2.9 points; full context + memory tool +2.2; full context + hint +3.5), and all would also pass the file-level test (277 / 135, 137 / 58 and 147 / 47 files, p < 0.001). The two 16K runs were added afterwards and ran in parallel, with a script that would have stopped them past \$8.50 of spend. No run went to 32K. Before each length, a script checked that the key had at least twice the length's baseline cost plus \$0.50 left, and stopped the run if its cost went past 1.5× the baseline's. Neither check fired.
- **Cost:** the reports price the runs at \$11.63 (memory tool + hint) and \$3.11 (full context + memory tool + hint), as if each run had been made alone. The requests actually sent cost \$8.43 and \$2.50. The rest came from the request cache: the 250-500 requests of the full context + hint run, and, for the memory tool, the first model turn, which holds no haystack and so is the same at every depth. Priced alone, memory tool + hint cost 2-9% more per length than the memory tool, as it searches more. Full context + memory tool + hint cost about the same as full context + memory tool. Full context + hint is priced at \$2.87 and cost \$2.71 (250-8K). Full context is priced at \$3.96 for the same lengths; we have not checked why the hint run is cheaper. At 16K, full context + hint is priced at \$2.84 and cost \$2.69; full context + memory tool + hint is priced at \$2.86 and cost \$2.71.
- **Incidents:** the full context + memory tool + hint run at 4K stopped at 30% with a connection error (`ModelConnectionError`). The rerun took its finished requests from the request cache. The two memory tool runs went partly in parallel without hitting rate limits. The first full context + hint attempt at 250 sent no hint, because `run_tests.py` ignored the run config's `task_template`: all its requests came from the request cache (\$0). We fixed that (`34423fc`), deleted those results and reran. The memory tool hint runs first fell back to plain full context at 250 and 500. For a fair comparison we then gave them the full context + hint prompt as `task_template` (`9d78992`) and reran 250 and 500: all requests came from the full context + hint run's cache (\$0), and the scores equal that run's (0 gained, 0 lost). Since `852dd2a`, a result file whose requests all fell back logs the prompt actually sent, not the memory tool's.
