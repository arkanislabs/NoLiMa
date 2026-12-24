# WikiTrace memory: where the work stands (2026-12-24)

## Update 2026-12-24: train/test split
Plan: `docs/superpowers/plans/2026-12-24-train-test-split.md`. Spec: `docs/superpowers/specs/2026-12-24-train-test-split-design.md`. It supersedes the sampling and memory parts below.

- **Done (code, no API):**
  - The split `evaluation/splits/depth10_seed0.json`: 10 of 26 depths per test and haystack are the test set.
  - The runner's `split:`.
  - `build_memory.py --split`: one memory per length from the train depths, with `memory.json`.
  - `memory_for`: each run gets the fold of its length and family, checked against the split.
  - The C configs use the split. 32K takes two configs, books 1-4 and `_book5` (the 9 tests A has for `rand_book_5`), which together cover A's 241 files at 32K.
  - The report has a "Test split" section for every run. C and D borrow A's 250/500 for their base score.
  - `compare_runs.py --split`.
- **A on the test set:** 1K 93.7, 2K 80.2, 4K 68.6, 8K 52.5, 16K 38.7, 32K 29.8.
- **2 right runs instead of right + wrong:** 13 tests at 1K and 3 at 2K, because they have no wrong train run.
- **Void:** the 4K + 16K memory (`wikitrace_rag_tool_c1000_k1_label`, only in ../NoLiMa-2) and the 7-depth smoke test of C.
- **Next, GATE G (user):**
  - build `results/memory/wikitrace_rag_tool_c1000_k1_split10` (696 compilations, about $0.60) with the command in `build_memory.py`'s docstring;
  - then a smoke test of C at 4K (1 haystack × 2 tests, about $0.02);
  - then GATE B (the 4K pilot of C).
- **Records:** go in `experiments/<name>/record.md`.

## Before 2026-12-24

Plan: `docs/superpowers/plans/2026-12-16-wikitrace-memory.md`. Spec: `docs/superpowers/specs/2026-12-16-wikitrace-memory-design.md`.
Full decision record (rulings, review rounds, deferred minor findings): `2026-12-16-wikitrace-memory-ledger.md` next to this file.
Branch `wikitrace-memory`, pushed to origin. `memory-tool-hint` must not change.

## Done
| Plan task | What | Commits |
|---|---|---|
| 1 | `evaluation/traces.py`: rebuild an episode's trace from result file + request cache + haystack (40 real episodes, 0 mismatches) | a6b4152 |
| 2 | `depth_sample` / `depth_sample_seed`: 7 of 26 depths per test and haystack, seeded with the test name too (290 distinct sets at 4K) | dbae007, fbcab0a, 47563b9 |
| 3 | `compare_runs.py` pairs on (file, depth), file-level bootstrap CI | a477297 |
| 4 | `evaluation/wikitrace/` (Apache-2.0 port, pinned commit `dc06570f`): prompts, corpus store, safe `read` | 9238306, 42d664f |
| 5 | `evaluation/build_memory.py` (run with `PYTHONPATH=.` from the repo root) | 445ac4d, 363dd70, 7456f15 |
| 6 code | Setup C: `rag.memory`, `memory_mode: insights`; configs `*_rag_tool_wikitrace_insights_c1000_k1_{1K..32K}.yaml`; `compare_runs.py` column "names seen only in memory" (`--haystack-dir`) | 1fefdad, a21ea46 |

Every task passed review. `make test`: 305 passed.

## Built and run (not in git: `evaluation/results/` is ignored)
- **Memory:** `evaluation/results/memory/wikitrace_rag_tool_c1000_k1_label/` (19 MB), from the baseline `deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_c1000_k1` at 4K and 16K, `--per-test 2 --seed 0`, level 2 (trace + right/wrong). 116 runs, 345 insights, $0.10. One fold per held-out family: 0401 (92 runs, 274 insights, 33.0K tokens), 0402 (100, 298, 36.2K), 0405 (100, 298, 36.0K), 0408 (80, 237, 28.7K), 0409 (92, 273, 32.9K). Checked: no held-out runs, names or needles in a fold; no privileged fields; no insight names its run's true character.
- **Smoke test of C:** `evaluation/results/smoke_wikitrace_insights_4K/` (rand_book_1, tests 0401Inv_T17_C02_onehop and 0402Inv_T01_C02_onehop, 4K, 7 depths). 13/14 right, same as baseline; 0 errors, 0 cut-offs; placements equal the baseline's; 40 searches vs 28. Spent $0.013.
- **Cost model (GATE B):** the first call (about 35K tokens) is identical for all depths, books and lengths of a test, so it is sent once per test (about $0.0026); later calls are 96% provider-cached (about $0.0002). 4K pilot estimate: $2-3; stop if over $5.

## Known risks for C's results
- 67 of 345 insights say "only answer from explicit evidence" (48 from failed runs); NoLiMa's needles are indirect.
- In 54 of the 58 wrong runs the search never found the needle; the compiler cannot see that and often blames reasoning.
- Some insights contradict each other (guess vs abstain; infer from a landmark vs explicit only).
- "Which character has been to France?" is in both 0408 and 0409, so each of those folds holds the other's runs of it.

## Next
1. **GATE B (open):** the user has not yet approved the 4K pilot of C. User decision: always run on the 7-depth subset, never the full 26-depth grid.
2. Pilot: from `evaluation/`, `PYTHONPATH=../ TOKENIZERS_PARALLELISM=false uv run python -u run_tests.py --config run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_wikitrace_insights_c1000_k1_4K.yaml`, then from the repo root `PYTHONPATH=. uv run python evaluation/compare_runs.py <baseline>/ <insights run>/ --lengths 4000 --haystack-dir data/haystack/rand_shuffle` → **GATE C**.
3. Task 7 (setup D, `read` tool; GATE D: user approves the DESCEND prompt text first), Task 8 (other lengths, one gate each, experiment log + SR&ED record), final whole-branch review.

## Moving to another checkout
- Copy the ignored data the configs need: `evaluation/results/memory/` (required for C and D). Optional: `evaluation/results/smoke_wikitrace_insights_4K/`, and the request cache entries (150 files: compiler calls and the smoke test; merge without overwriting, e.g. `rsync -a --ignore-existing`).
- In this checkout the haystacks, needle set and baseline came from `../NoLiMa`; in a checkout that has them, the configs' relative paths work as written.
- The branch starts from `939eb49` and contains the unsquashed `memory-tool-hint` commits; `main` has them squashed as #4, so rebasing onto `main` will need care.
- Scripts used for the checks (probe, memory checks, smoke check) lived in a temporary folder that has since been cleared; their checks are listed above.
