# Plan: WikiTrace memory for the NoLiMa memory tool (draft for review)

## Decided
- Two new setups, on the memory tool only: **C insights only** (lessons + 3 similar past runs in the prompt) and **D full WikiTrace** (C + a `read` tool + the descend prompt). No full context.
- Baseline: the existing memory-tool run (A). Whether the hint run (B) joins is your call once it finishes.
- Ground rules: hold out one needle family at a time (5 memories); report gain and regression; build from existing logs.
- One stage at a time: you review the results before each next stage.

## Stages
1. **`evaluation/traces.py`:** `rebuild_trace(result_file, i)` puts each episode back together from the result file, the request cache and the haystack. It re-places the needle and re-chunks the haystack to restore each passage, checks every passage against the cache fingerprint, and stops on a mismatch.
2. **Depth sampling:** a `depth_sample` config key. A seeded `default_rng([sample_seed, self.seed, zlib.crc32(test_name.encode("utf-8"))])` keeps 7 of the 26 depths per test and haystack. The check sits after the needle is placed and never touches numpy's global generator, so placements and cache hits stay the same.
3. **`compare_runs.py` pairs by placement, not list position,** so a sampled run pairs with a full baseline.
4. **`evaluation/build_memory.py`:** port WikiTrace's compiler prompts, insight format, file layout and 3-similar-runs choice, with Apache-2.0 notice and pinned commit. Calls go through our OpenRouter path and request cache. Output: `evaluation/results/memory/<name>/<held-out family>/{raw,compilation,insight}/` plus indexes. Rebuilt traces are written only to `raw/` of the runs compiled. A flag sets what the compiler sees: level 1 (raw trace) or level 2 (raw trace + correct/wrong label).
5. **C:** add the lessons to the memory-tool prompt. The runner picks the memory from the test's family; the memory's name and fingerprint go into result files. Smoke test, then one sampled length → **review**.
6. **D:** add the `read(path)` tool and the adapted descend prompt (no bash; reads cost no searches). Log every read: path, level, turn, source run's outcome. Report: descent rate per length, reads per episode, level mix, results with vs without descent (confounded). Smoke test, then a descent-rate pilot → **review**.
7. Further lengths and sampled runs, one at a time, each → **review**.
8. An experiment log entry per stage.

## Deferred (to discuss later)
- Level 1 vs level 2 (likely both, eventually).
- Memory size: which past runs and how many per fold; near-duplicate lessons.
- Prompt cost: the lessons block resent every turn; put it before the question so the provider caches it.

## Other things to consider
- **p-values:** McNemar assumes independent placements, but placements of one test and haystack move together. Add a bootstrap that resamples whole test × haystack groups.
- **Turn budget:** `request_limit` is `max_searches + 2`, and reads in D would use up those turns. Give reads their own `max_reads`.
- **Name leakage:** raw traces contain character names, and all tests draw from the same name list. Check whether D answers with a name it read in memory but never retrieved from the book.
- **Compiler model:** the paper uses the agent's model with high reasoning. Do we use the thinking config, and does Cloudflare (our only DeepSeek provider) support it, and JSON output?
- **Long answers:** `max_tokens` is 192 per turn. Watch for answers cut off once the lessons are in the prompt.
- **Near-zero descent:** decide before the D pilot what a descent rate near 0 means: report it, or push harder in the prompt.
- **Which lengths:** run 250/500 never (they don't use the tool) and 1K only as a check (needle found 97%). Main comparisons from 2K up.
