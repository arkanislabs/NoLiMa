# WikiTrace Memory for the NoLiMa Memory Tool: Implementation Plan

> **Superseded in part (2026-12-24)** by `2026-12-24-train-test-split.md` and its spec, `../specs/2026-12-24-train-test-split-design.md`:
> - **Sampling:** C and D run the test depths of `evaluation/splits/depth10_seed0.json` (10 of 26 per test and haystack), not `depth_sample: 7`.
> - **Memory:** one memory per context length, built from that length's train depths only. Each test gets 1 right + 1 wrong run, or 2 right when it has no wrong one. The root is `results/memory/wikitrace_rag_tool_c1000_k1_split10/` (`CL<len>/<family>/` + `memory.json`). Task 5's 4K + 16K memory and Task 6's 7-depth smoke test are void.
> - **250 and 500** are still never run for C and D: they would only repeat A's whole-text requests. The report borrows A's 250/500 for their base score.
> - **Records:** each reviewed stage gets `experiments/<name>/record.md` (sred-evidence format), not an entry in `evaluation/results/experiment_log.md` (removed).
> - Tasks 7 and 8 below still hold, with these changes.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add two memory setups to the NoLiMa memory tool and measure them stage by stage against the memory-tool run, reporting gain and regression: **C, insights only** and **D, full WikiTrace with descent**.

**Architecture:**
- **Rebuild traces:** `traces.py` rebuilds episodes from result files and the request cache.
- **Build memory:** `build_memory.py` compiles a sample of past episodes into one memory per held-out needle family. It uses WikiTrace's prompts and file layout, ported into `evaluation/wikitrace/`.
- **C:** `RAGConfig.memory` adds the fold's lessons to the memory-tool prompt.
- **D:** `memory_mode: wikitrace` adds a `read` tool and the descend prompt.
- **Measure:** depth sampling cuts episodes to 7 of 26 depths. `compare_runs.py` pairs by placement and adds a bootstrap over test × haystack groups.

**Tech Stack:** Python, Pydantic AI tool loop, OpenRouter (DeepSeek V4.1 Flash, Cloudflare only), text-embedding-3-small, pytest via `make test`.

**Spec:** `docs/superpowers/specs/2026-12-16-wikitrace-memory-design.md`

## Global Constraints
- Memory tool only; no full-context setups.
- Baseline: `results/deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_c1000_k1`. It is never re-run.
- Memory-tool settings stay as in the baseline: `chunk_size` 1000, `chunk_overlap` 200, `top_k` 1, hybrid, `max_searches` 5.
- **Families:** the needle-set id without `Inv` (`0401Inv_T03_C02_onehop` → `0401`). Families: 0401, 0402, 0405, 0408, 0409.
- **Hold-out:** an episode uses only the memory built without its own family.
- **What the compiler sees:** level 2 only, i.e. the raw trace plus correct/wrong. Never the needle, the gold answer, `selected_character`, `needle_retrieved`, `needle_rank` or `needle_chunks`. Level 1 needs a later plan.
- **Port source:** github.com/yukyeongleee/wikitrace at `dc06570f2fc69e20d36fede62128a806e35edfcd`, Apache-2.0. Keep the notice and the commit.
- **Old runs unchanged:** with no new setting given, prompts, `RAGConfig.logged()`, result files and cache keys stay exactly as they are.
- **Spending:** one stage at a time. Every **GATE** stops for the user's review before any further API spend.
- **Excluded lengths:** 250 and 500 never; they fall back to the whole text.

## Review Focus
1. **A hidden draw from the global random generator** in depth sampling would shift the character names, breaking placements and cache hits. Test in Task 2.
2. **Privileged fields leaking into the memory**, raw or compiled. Test in Task 4.
3. **The held-out family's runs reachable through `read`**, via `..` or another fold's folder. Test in Task 6.
4. **A passage rebuilt wrong but written anyway.** Test in Task 1.
5. **Sampled vs full runs:** the base run's extra depths must be counted as expected, not reported as errors or dropped silently. Test in Task 3.

---

### Task 1: `traces.py`: rebuild an episode from the result file, the cache and the haystack

**Files:**
- Create: `evaluation/traces.py`
- Modify: `evaluation/rag.py`: rename `_chunk` → `chunk_text`; update its callers.
- Modify: `tests/conftest.py`: move `make_tester`, `fake_embedder` and `search_model` (with `SEARCH_RAG` and `OPENROUTER_CONFIG`) from `tests/test_async_evaluate.py`.
- Test: `tests/test_traces.py`

**Interfaces:**
- Produces: `rebuild_trace(data: dict, i: int, cache_dir: str, encode, decode, haystack: BookHaystack) -> list[dict]`.
  - `data` is a loaded result file; `i` indexes `data["results"]`.
  - Returns OpenAI-style messages: system, user, assistant tool calls, tool results with full passages, and a final `{"role": "assistant", "content": <response>}`.
- Produces: `class TraceMismatch(ValueError)`.

**How:**
- **Messages:** the last turn's `request_hash` gives the cache file `<cache_dir>/<model slug>/<hash[:2]>/<hash>.json`. Its `request.body.messages` holds every message but the final answer, which is in `results[i]["response"]`.
- **Passages:** re-place the needle with `haystack.generate_w_needle_placement`, using:
  - the needle with `{CHAR}` → `selected_character`
  - the depth from `placement_metadata`
  - `context_length`, `shift`, `static_depth` and `distractor` from `data`

  Then run `chunk_text`. For each search, the candidate tool result is `PASSAGE_SEPARATOR.join(f"[passage {j}]\n{chunks[j]}" for j in retrieved)`.
- **Replacing digests:** each digested content (`{"sha256", "chars", ...}`) is replaced by the candidate whose sha256 matches. No match → `TraceMismatch`. A missing cache file → `FileNotFoundError` naming the hash. A whole-text fallback episode → `ValueError` (no trace to rebuild).

- [ ] **Step 1:** Move the fixtures to `conftest.py`. Run `make test`; expected: all PASS, unchanged.
- [ ] **Step 2: Write the failing tests.** Set `request_cache.INLINE_TEXT_LIMIT` to 50 with monkeypatch so passages get digested. Run a search-mode tester (`make_tester`, `search_model`, `fake_embedder`, `SEARCH_RAG`). Then:
  - `test_rebuilt_trace_matches_what_the_model_saw`: the rebuilt tool messages equal the tool messages of the mock transport's last recorded body for that placement. The last message is the response.
  - `test_a_wrong_passage_raises`: tamper with one stored sha256 → `TraceMismatch`.
  - `test_missing_cache_entry_raises`: delete the cache file → `FileNotFoundError`.
  - `test_whole_text_fallback_has_no_trace`: → `ValueError`.
- [ ] **Step 3:** Run `uv run pytest tests/test_traces.py -v`; expected: FAIL.
- [ ] **Step 4:** Implement. Run the tests; expected: PASS. Then run `make test`.
- [ ] **Step 5: Real-data check (free, no API).** Rebuild 20 random episodes, at 2K and 16K, from the baseline run. Expected: no `TraceMismatch`. Print one trace for the user.
- [ ] **Step 6:** Commit: `Rebuild memory-tool episodes from result files and the request cache`.

### Task 2: Depth sampling

**Files:**
- Modify: `evaluation/async_evaluate.py` (`__init__`, depth loop ~line 334, `outputs`)
- Modify: `evaluation/run_tests.py` (args, progress total)
- Test: `tests/test_async_evaluate.py`, `tests/test_run_tests.py`

**Interfaces:**
- Produces: `NoLiMa_Tester(..., depth_sample: Optional[int] = None, depth_sample_seed: int = 0)`.
- Produces: `sampled_depth_indices(n_depths: int, n_keep: int, sample_seed: int, test_seed: int, test_name: str) -> set[int]`, using `np.random.default_rng([sample_seed, test_seed, zlib.crc32(test_name.encode("utf-8"))]).choice(n_depths, n_keep, replace=False)`.
- `outputs["depth_sample"] = {"n": n, "seed": s}`, written only when set.
- Config keys: `depth_sample`, `depth_sample_seed`.

- [ ] **Step 1: Write the failing tests:**
  - `test_sampled_run_keeps_the_full_runs_placements`: a full run and a `depth_sample=2` run give the full run's results at the kept indices, with equal `placement_metadata` and `selected_character`. Exactly 2 results.
  - `test_sampled_depths_are_stable_and_differ_between_tests`: same arguments → same set; another `test_seed` → a different set for at least one of 10 seeds tried.
  - `test_unsampled_result_files_are_unchanged`: no `depth_sample` key in the file.
  - `test_progress_total_counts_sampled_episodes` (run_tests).
- [ ] **Step 2:** Run them; expected: FAIL.
- [ ] **Step 3:** Implement. The skip check goes after `placement_output` is computed, so the global draws stay identical.
- [ ] **Step 4:** Run `make test`; expected: PASS.
- [ ] **Step 5:** Commit: `Sample needle depths per test and haystack`.

### Task 3: `compare_runs.py`: pair by placement, add a group bootstrap

**Files:**
- Modify: `evaluation/compare_runs.py` (`paired_requests`, `_row`, CLI table)
- Test: `tests/test_compare_runs.py`

**Interfaces:**
- **Pairing:** pairs on `(file key, placement_metadata["depth"])`.
  - Same depth but different `placement_metadata` or `selected_character` → `ValueError`.
  - Requests on one side only are counted, not raised: new row fields `unmatched_base` and `unmatched_new`.
- Produces: `cluster_bootstrap_ci(pairs_by_group: dict[str, list[tuple[dict, dict]]], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]`. It gives the 95% CI of new − base accuracy in points, resampling whole files (test × haystack). The row gains `diff_ci`.

- [ ] **Step 1: Write the failing tests:**
  - `test_sampled_run_pairs_with_a_full_run`: new has 2 of 4 depths → `n_paired == 2`, `unmatched_base == 2`, no error.
  - Update `test_mismatched_placements_raise` to use the same depth with a different `token_depth`.
  - `test_cluster_bootstrap_ci`: identical runs → `(0.0, 0.0)`; new all correct, base all wrong → `(100.0, 100.0)`.
- [ ] **Step 2:** Run them; expected: FAIL. Then implement and run `make test`.
- [ ] **Step 3:** Commit: `Pair runs by placement and add a bootstrap over test and haystack`.

### Task 4: Port WikiTrace's memory format and compiler prompts

**Files:**
- Create: `evaluation/wikitrace/__init__.py`
- Create: `evaluation/wikitrace/NOTICE.md`: Apache-2.0 attribution, source URL, commit, and the list of ported files.
- Create: `evaluation/wikitrace/prompts.py`: the success and failure compiler system prompts, the user prompt, the insight format, `MEMORY_BLOCK` and `DESCEND_BLOCK`, as plain `str.format` templates (jinja2 is not a dependency).
- Create: `evaluation/wikitrace/store.py`
- Test: `tests/test_wikitrace_store.py`

**Prompt adaptation (from `compiler/success|failure.system.j2`, `_user.j2`, `_shared.j2`):**
- `task_kind` = "answering questions about a book by searching it"; `solver_prompt` = `SEARCH_TASK_TEMPLATE`.
- Drop the `confidence`, `memory` and `cited_memory_documents` branches.
- The "do not copy ids/values" note names character names and passage numbers.
- The insight JSON fields are unchanged: `title`, `guideline`, `applicability`.

**Interfaces:**
- Produces: `family(test_name: str) -> str`.
- Produces dataclasses:
  - `Step(step_id: str, test_name: str, family: str, question: str, outcome: bool, length: int, source: str, index: int)`, where `source` is the result file path.
  - `Insight(insight_id, title, guideline, applicability, source_step, outcome)`.
- Produces: `write_corpus(root: str, steps, traces: dict[str, list[dict]], compilations: dict[str, dict], insights: list[Insight], recommendations: dict[str, list[str]], meta: dict) -> None`. It writes WikiTrace's layout:
  - `raw/step-NNNN/{trace.jsonl, metadata.md}`
  - `compilation/step-NNNN.md`
  - `insight/insight-NNNN.md`
  - `_index.md` per layer
  - `recommendations.json`
  - `corpus.json`, holding `meta` plus a `fingerprint`: sha256 over all files written.
- Produces: `load_corpus(root: str) -> Corpus`, with `insights`, `recommendations` and `fingerprint`, and `read(path) -> str`.

- [ ] **Step 1: Write the failing tests:**
  - `test_family`: covers `0401Inv_…` → `0401` and `0409_T04_C02_onehop` → `0409`.
  - `test_corpus_round_trip`.
  - `test_no_privileged_fields_in_corpus`: write a corpus from a step whose result has needle "Semper Opera House" and `selected_character` "Calvin", where Calvin is not in the trace. Expected: neither string appears in any written file, and neither do `needle_retrieved` or `needle_rank`.
  - `test_metadata_md_has_question_and_outcome_only`.
- [ ] **Step 2:** Run them; expected: FAIL. Then implement and run `make test`.
- [ ] **Step 3:** Commit: `Port WikiTrace's memory format and compiler prompts`.

### Task 5: `build_memory.py`: compile once, write one memory per held-out family

**Files:**
- Create: `evaluation/build_memory.py` (CLI)
- Create: `evaluation/model_configs/deepseek_v4.1_flash_1017_think_compiler_openrouter.json`: the thinking config plus `openrouter_provider` restricted to Cloudflare, and `max_tokens` 8192.
- Test: `tests/test_build_memory.py`

**Interfaces:**
- CLI: `uv run python evaluation/build_memory.py --source <run dir> --name <memory name> --lengths 4000 16000 --per-test 2 --seed 0 --compiler <model config> --out evaluation/results/memory/`
- Produces: `select_steps(source_dir, lengths, per_test, seed) -> list[Step]`. For each test it takes `per_test` tool episodes, alternating success and failure where both exist, seeded, spread over the lengths. Fallback episodes are excluded.
- Produces: `async compile_step(step, trace, connector) -> dict`, through `APIConnector.generate_response`, so it is cached. On unparsable JSON it raises, naming the step. Returns the compilation and at most 3 insights.
- Produces: `recommend(test_question, fold_steps, embed) -> list[str]`: the 3 steps whose question embedding is nearest by cosine. Embedding cache: `text_embedding_3_small_openrouter`.
- **Order of work:** every selected step is compiled once. Then for each of the 5 families, `write_corpus(<out>/<name>/<family>/, steps not of that family, ...)` writes that fold, with recommendations for every test of the held-out family. Output name: `wikitrace_rag_tool_c1000_k1_label`.

- [ ] **Step 1: Write the failing tests** (fake connector and fake embedder):
  - `test_select_steps_balances_outcomes_and_skips_fallbacks`.
  - `test_fold_never_contains_its_own_family`: no `step` of family X under `<name>/X/`, in any layer or in `recommendations.json`.
  - `test_each_step_is_compiled_once_across_folds`.
  - `test_more_than_three_insights_are_cut_to_three`.
  - `test_unparsable_compiler_output_raises_with_the_step`.
- [ ] **Step 2:** Run them; expected: FAIL. Then implement and run `make test`.
- [ ] **Step 3: Probe (≈\$0.01).** Compile 1 step with the compiler config. Check that Cloudflare returns reasoning and that the content parses as JSON. If not, report and propose a fallback (nothink config + "JSON only" instruction).
- [ ] **GATE A:** show the user the probe compilation and the expected build size (steps, insights, tokens per fold). Get their choice of `--lengths` and `--per-test`. Proposed: 4000 16000, 2, i.e. 116 steps for about \$0.20.
- [ ] **Step 4:** Build the memory. Report the insights per fold and the tokens per fold's insight block.
- [ ] **Step 5:** Commit: `Build WikiTrace memory from memory-tool runs`.

### Task 6: Setup C: insights in the memory-tool prompt

**Files:**
- Modify: `evaluation/rag.py` (`RAGConfig`)
- Modify: `evaluation/search_agent.py`: `memory_prompt`
- Modify: `evaluation/async_evaluate.py` (`_generate_with_search`, `_logged_task_template`, outputs)
- Modify: `evaluation/gather_results.py`: RAG settings line
- Test: `tests/test_rag.py`, `tests/test_search_agent.py`, `tests/test_async_evaluate.py`, `tests/test_gather_results.py`

**Interfaces:**
- **New `RAGConfig` fields:**
  - `memory: Optional[str] = None`: the memory root, holding one folder per family.
  - `memory_mode: str = "insights"`: `insights` or `wikitrace`.
  - `max_reads: int = 5`.
  - All are logged only when `memory` is set, and need `mode == "tool"` and not `full_text`; otherwise `ValueError`.
- Produces: `memory_prompt(corpus: Corpus, test_name: str, question_prompt: str) -> str` = `MEMORY_BLOCK` (all insights, fold-wide, first, so the provider caches the prefix) + the 3 recommended runs with their insight ids + `question_prompt`.
- **Tester:** loads `load_corpus(os.path.join(memory, family(test_name)))` once per test.
  - Result-file `rag` gains `memory_fold` and `memory_fingerprint`.
  - `task_template` logs the prompt template with the memory block.
- **Report:** `` `memory` = <name> (insights|wikitrace) ``.

- [ ] **Step 1: Write the failing tests:**
  - `test_memory_needs_tool_mode_without_full_text`.
  - `test_memory_settings_logged_only_when_set`.
  - `test_episode_prompt_starts_with_the_folds_insights`: the first user message begins with the fold's insight block, then the recommended runs, then the unchanged search prompt.
  - `test_episode_uses_the_memory_without_its_family`: a 0401 test loads `<memory>/0401/`.
  - `test_report_shows_the_memory`.
- [ ] **Step 2:** Run them; expected: FAIL. Then implement and run `make test`.
- [ ] **Step 3:** Run configs `nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_wikitrace_insights_c1000_k1_{1K,2K,4K,8K,16K,32K}.yaml`. They are copies of the baseline configs plus `memory`, `memory_mode: insights`, `depth_sample: 7`, `depth_sample_seed: 0`, and their own `parent_results_dir`. Add `test_insights_configs_differ_from_the_memory_tool_only_by_memory_and_sampling` in `tests/test_run_configs.py`.
- [ ] **Step 4: Smoke test (≈\$0.05):** 1 haystack × 2 tests at 4K, with `depth_sample: 7`. Check:
  - the prompt holds the right fold's insights
  - no `agent_error`
  - `cached_tokens` > 0 from the second turn on
  - the count of `finish_reason == "length"` at `max_tokens` 192 is no higher than the baseline's
- [ ] **Step 4b: Name-leak check in `compare_runs.py`.** Add `memory_name_answers`: the number of wrong answers that name a character found in the fold's memory files but in none of the episode's retrieved passages. Test: `test_memory_name_answers_counts_names_seen_only_in_memory`.
- [ ] **GATE B:** show the user the measured tokens and cost per episode. The deferred prompt-cost decision must be made before the pilot.
- [ ] **Step 5: Pilot.** 4K sampled (2,030 episodes), then `compare_runs.py <baseline> <insights run> --lengths 4000`.
- [ ] **GATE C:** the user reviews C's results.
- [ ] **Step 6:** Commit: `Add setup C: WikiTrace insights in the memory tool's prompt`.

### Task 7: Setup D: the `read` tool, the descend prompt, descent logging

**Files:**
- Modify: `evaluation/search_agent.py`: `SearchSession.read`, the `read` tool, the request limit
- Modify: `evaluation/wikitrace/prompts.py`: `DESCEND_BLOCK`
- Modify: `evaluation/gather_results.py`: descent table
- Test: `tests/test_search_agent.py`, `tests/test_gather_results.py`

**Descend prompt:** adapted from `descend.j2`'s generic branch:
- `bash`/`grep` → the `read` tool with corpus-relative paths
- "costs no game steps" → "does not use up your searches"
- first action → "your first search"
- `fact_example` → "which words the passage that answered used"
- drop the `/work/tools` lines
- keep the three memory rules
- **GATE D:** the user approves the prompt text before any run.

**Interfaces:**
- Produces: `SearchSession(..., corpus: Optional[Corpus] = None)` and `async read(path: str, turn) -> str`.
  - Paths are relative to the fold root, for example `compilation/step-0003.md`, `raw/step-0003/trace.jsonl`, `insight/_index.md`.
  - `..`, absolute paths or a missing file return an error string and count as a read.
  - Over `max_reads` returns `READ_BUDGET_SPENT`, and the tool is hidden as `search` is.
- **Request limit:** `max_searches + max_reads + 2` when the corpus is given.
- **`log()` gains:**
  - `reads: [{path, level (insight|compilation|raw|index|invalid), turn, source_step, source_outcome}]`
  - `n_reads`
  - `descended`: any compilation or raw read
  - `first_read_before_first_search`
- **Report:** per run and length:
  - descent rate (% of episodes with `descended`)
  - reads per episode
  - level mix
  - accuracy and needle-found rate when descending vs not, labeled "confounded: the model chooses when to descend"

- [ ] **Step 1: Write the failing tests:**
  - `test_read_returns_the_file`.
  - `test_read_cannot_leave_the_fold`: `../0402/insight/_index.md` and an absolute path → error string.
  - `test_reads_over_budget_are_refused_then_tool_hidden`.
  - `test_reads_do_not_use_up_searches`.
  - `test_log_records_descent_levels`.
  - `test_report_descent_table`.
- [ ] **Step 2:** Run them; expected: FAIL. Then implement and run `make test`.
- [ ] **Step 3:** Run configs `..._rag_tool_wikitrace_full_c1000_k1_<len>.yaml`, the same as Task 6's with `memory_mode: wikitrace`, plus their config test.
- [ ] **Step 4: Smoke test** at 4K (1 haystack × 2 tests), then a **descent pilot**: 4K, `depth_sample: 7`, 1 haystack, all 58 tests. Report the descent rate.
- [ ] **GATE E:** the user decides what to do if the descent rate is near 0. That was agreed before the pilot, per the spec.
- [ ] **Step 5:** 4K sampled, then `compare_runs.py` against both the baseline and C.
- [ ] **GATE F:** the user reviews D's results.
- [ ] **Step 6:** Commit: `Add setup D: WikiTrace read tool and descent logging`.

### Task 8: Further lengths and the experiment log
- [ ] **One length at a time** (2K, 8K, 16K; 1K as a check), for C and D, sampled. Each length → `compare_runs.py` → **GATE** before the next.
- [ ] **Experiment log:** one entry per reviewed stage in `evaluation/results/experiment_log.md`, in its suggested format. Include:
  - gain, regression and the bootstrap CI
  - descent tables
  - the memory name and fingerprint
  - the sampling seed, and that results cover 7 of 26 depths
- [ ] **Commit after each entry.**
