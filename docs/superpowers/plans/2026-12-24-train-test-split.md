# Train/Test Split for the WikiTrace Memory: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score setups C and D only on a fixed test set of 10 of the 26 depths, built only from train examples with one memory per context length, and report every earlier run on that test set too.

**Architecture:**
- **Split:** a committed split file, made by `evaluation/make_split.py` and read through `evaluation/splits.py`, is the only definition of test and train.
- **Runner:** runs the test depths (`split:`).
- **`build_memory.py`:** builds `<root>/CL<len>/<family>/` from the train depths, with a `memory.json` manifest.
- **Memory lookup:** `wikitrace/store.memory_for` gives a test its fold.
- **Report:** `evaluation/split_metrics.py` filters result files to the test set for the report and `compare_runs.py`.

**Tech Stack:** Python 3, numpy, pytest via `make test`, jsonargparse YAML run configs.

**Spec:** `docs/superpowers/specs/2026-12-24-train-test-split-design.md` (extends `docs/superpowers/specs/2026-12-16-wikitrace-memory-design.md`).

## Global Constraints
- **Split:** 10 test depths of 26, seed 0, per test × haystack file. The file is `evaluation/splits/depth10_seed0.json`.
- **Draw:** `np.random.default_rng([seed, zlib.crc32(test_name.encode("utf-8")), zlib.crc32(haystack_file.encode("utf-8"))]).choice(26, 10, replace=False)`.
- **Baseline A:** `results/deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_c1000_k1`, never re-run.
- **Memory:** 2 runs per test, 1 right + 1 wrong by `metric`. With no wrong train example: 2 right. Any other shortfall: `ValueError`.
- **Lengths:** one memory per length, 1000 2000 4000 8000 16000 32000, never borrowing across lengths. No 250/500 runs for C/D.
- **Base score of a memory run:** per test, the best of A's 250/500 and the run's own 1K, averaged over tests.
- **Old runs unchanged:** without `split:`, prompts, result files and cache keys stay as they are. `depth_sample` keeps working.
- **No API spend** before the GATE at the end. Tests use fakes.
- **Records:** results go to `experiments/<name>/record.md` (sred-evidence format), never to `experiment_log.md`.

## Review Focus
1. **A sampled draw that touches numpy's global generator** would shift the character names. The split is only read in the runner, after placement (Task 3).
2. **Depth matching:** depths in result files are floats (`0.12`). Map them to an index with `np.linspace(min, max, intervals) / 100` and `np.isclose`, never with `==` or `round` (Task 2).
3. **A memory built on another split, or another length,** used by a run (Task 5).
4. **A test with no train example of either outcome,** or fewer than 2, silently getting a smaller memory (Task 4).
5. **The base borrowed from A:** it uses only 250/500, never A's 1K, and only when the run has no 250/500 of its own (Task 6).

---

### Task 1 (controller, no subagent): merge `main`
- [ ] `git merge main`. In the 7 conflicting code and test files, take the branch side: main's code equals `68ac5cf`, an ancestor of the branch. Delete `evaluation/results/experiment_log.md`, as main did (its content is in `experiments/`).
- [ ] `make test` → 305 passed. Commit the merge.

### Task 2: the split file and `splits.py`

**Files:**
- Create: `evaluation/splits.py`, `evaluation/make_split.py`, `evaluation/splits/depth10_seed0.json`
- Test: `tests/test_splits.py`

**Interfaces (produces):**
- `test_names(needle_set: list[dict]) -> list[str]`: `<id>_<test_id>_<question_type>`, in the order `run_tests.py` builds them.
- `make_split(test_names: list[str], haystack_files: list[str], n_depths: int = 26, n_test: int = 10, seed: int = 0) -> dict` returns `{"name": f"depth{n_test}_seed{seed}", "n_depths", "n_test", "seed", "test": {test: {haystack_file: [sorted indices]}}}`.
- `@dataclass(frozen=True) class Split: name: str; sha256: str; n_depths: int; test: dict`. It has:
  - `test_depths(test_name, haystack_file) -> set[int]`, which raises `KeyError` naming both if they're absent;
  - `is_test(test_name, haystack_file, depth_index) -> bool`.
- `load_split(path: str) -> Split`: `sha256` is taken over the file's bytes.
- `depth_index(data: dict, res: dict) -> int`: the index of `res["placement_metadata"]["depth"]` in `np.linspace(data["document_depth_percent_min"], data["document_depth_percent_max"], data["document_depth_percent_intervals"]) / 100`, by `np.isclose`. Raises `ValueError` if there are no matches or several.
- `make_split.py` CLI: `--needle-set data/needlesets/needle_set.json --haystack-dir data/haystack/rand_shuffle --n-test 10 --seed 0 --out evaluation/splits/depth10_seed0.json`. It refuses to overwrite a different file. It prints the counts and, if `--source <run dir>` is given, per length:
  - test examples;
  - A's accuracy on them;
  - tests with no wrong train example.

- [ ] **Step 1: failing tests**
  - `test_test_names_match_run_tests`: the names from the real needle set equal those `run_tests.py` builds. Build them the same way, or call into it if it's factored.
  - `test_split_draws_10_of_26_per_test_and_haystack`: each has 10 distinct indices in `[0, 26)`.
  - `test_split_is_deterministic_and_independent_of_order`: shuffling the input lists gives an equal dict.
  - `test_split_does_not_touch_the_global_numpy_state`.
  - `test_load_split_hash_and_lookups`, including the `KeyError` for an unknown haystack.
  - `test_depth_index_maps_float_depths`: `0.12` → 3 for 26 intervals over 0–100; a depth off the grid → `ValueError`.
- [ ] **Step 2:** implement, `make test`.
- [ ] **Step 3:** run the CLI with `--source evaluation/results/deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_c1000_k1`. Commit the split file and note the printed table in the commit message.
- [ ] **Step 4: commit** `Add a fixed train/test split of the needle depths`.

### Task 3: the runner runs the test depths

**Files:**
- Modify: `evaluation/run_tests.py` (new `--split` arg, passed to the tester), `evaluation/async_evaluate.py` (`NoLiMa_Tester(..., split: Optional[Split] = None)`)
- Test: `tests/test_async_evaluate.py`, `tests/test_run_tests.py`

**Interfaces:**
- Consumes: `load_split` and `Split.test_depths` (Task 2).
- Produces:
  - `run_tests.py --split <path>`: relative to `evaluation/`, like the other config paths. It loads once and passes the `Split`.
  - Result files gain `"split": {"name", "sha256", "part": "test"}`.
  - `split` together with `depth_sample` → `ValueError`.
  - A test or haystack missing from the split → the `KeyError` from `test_depths`, raised before any request.

- [ ] **Step 1: failing tests**
  - `test_split_run_keeps_only_the_test_depths_with_the_full_runs_placements`: results equal the full run's at those indices, character included.
  - `test_split_and_depth_sample_cannot_be_combined`.
  - `test_split_is_recorded_in_the_result_file`.
  - `test_without_split_the_result_file_is_unchanged`.
- [ ] **Step 2:** implement. Keep the check after the placement, where `kept_depths` is used now, and take the indices from `split.test_depths(test_name, basename(haystack_path))`. Then `make test`.
- [ ] **Step 3: commit** `Run only the test depths of a split`.

### Task 4: one memory per length, from train only

**Files:**
- Modify: `evaluation/build_memory.py`
- Test: `tests/test_build_memory.py`

**Interfaces:**
- Consumes: `load_split`, `Split.is_test` and `depth_index` (Task 2).
- Produces:
  - `select_steps(source_dir, lengths, per_test, seed, split: Optional[Split] = None)`. With a split, it drops test-depth episodes.
  - `build_memory_root(source_dir, name, out_dir, lengths, per_test, seed, connector, embed, haystack_dir, trace_cache_dir, compiler_meta, split, usage=None) -> str`, which:
    - calls `build` once per length into `<out>/<name>/CL<len>/` (`CL1K`, `CL2K`, `CL4K`, `CL8K`, `CL16K`, `CL32K`, like result folders);
    - then writes `<out>/<name>/memory.json`:
      ```
      {"name", "source": <run folder name>, "split": {"name", "sha256"}, "per_test", "seed", "compiler", "port_commit",
       "lengths": {"<len>": {"folder": "CL<len>", "families": {fam: fingerprint}, "two_successes": [tests]}}}
      ```
  - CLI: `--split` is required with more than one length, and each length is built from itself only. Usage line:
    ```
    PYTHONPATH=. uv run python evaluation/build_memory.py --source evaluation/results/deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_c1000_k1 --name wikitrace_rag_tool_c1000_k1_split10 --lengths 1000 2000 4000 8000 16000 32000 --per-test 2 --seed 0 --split evaluation/splits/depth10_seed0.json --compiler deepseek_v4.1_flash_1017_think_compiler_openrouter
    ```
  - Selection with a single length: 1 right + 1 wrong. If there's no wrong, 2 right, and the test is listed in `two_successes`. Fewer than 2 episodes, or no right one → `ValueError` naming the test and length.
  - Nothing is written until every length has compiled. The existing rule (compile everything, then write) applies across lengths.

- [ ] **Step 1: failing tests**
  - `test_memory_never_holds_a_test_depth`.
  - `test_each_length_is_built_from_itself_only`.
  - `test_two_successes_when_a_test_has_no_failure_at_that_length` (listed in `memory.json`).
  - `test_a_test_without_two_train_episodes_or_any_success_is_refused`.
  - `test_memory_json_records_split_source_and_fold_fingerprints`.
  - The existing `select_steps` tests still pass without a split.
- [ ] **Step 2:** implement, `make test`.
- [ ] **Step 3: commit** `Build one memory per length from the train depths`.

### Task 5: runs use the fold of their length, family and split

**Files:**
- Modify: `evaluation/wikitrace/store.py`, `evaluation/async_evaluate.py` (`_load_memory`), the six `evaluation/run_config/*_rag_tool_wikitrace_insights_c1000_k1_{1K,2K,4K,8K,16K,32K}.yaml`, `README.md`
- Test: `tests/test_wikitrace_store.py`, `tests/test_async_evaluate.py`, `tests/test_run_configs.py`

**Interfaces:**
- Consumes: `memory.json` (Task 4) and `Split` (Task 2).
- Produces:
  - `memory_for(root: str, test_name: str, context_length: int) -> Corpus` in `store.py`. It raises `ValueError` if:
    - there's no `memory.json`;
    - the length is missing;
    - `held_out_family` is not the test's family;
    - the fingerprint differs from `memory.json`'s;
    - the test has no recommendations.
  - `memory_manifest(root: str) -> dict`.
  - The tester calls `memory_for(rag.memory, test_name, context_length)`. If `split` is given, it refuses a memory whose `memory.json["split"]["sha256"]` differs.
  - A memory without a split is refused once the run has one, and a run without a split is refused for a memory that has one.
  - Result files' `rag` gains `memory_source` (`memory.json["source"]`) next to `memory_fold` and `memory_fingerprint`.
- **Configs:**
  - Replace `depth_sample` and `depth_sample_seed` with `split: "./splits/depth10_seed0.json"`.
  - Use `memory: "./results/memory/wikitrace_rag_tool_c1000_k1_split10"`.
  - At 32K, add `haystack_files` with books 1–4, with a comment that A has no `rand_book_5` at 32K.
  - Update the header comments.
  - Update `test_insights_configs_differ_from_the_memory_tool_only_by_memory_and_sampling` to these values.
- **README:** the `depth_sample` and `memory` paragraphs describe `split`, the per-length root and `memory.json`.

- [ ] **Step 1: failing tests**
  - `test_memory_for_returns_the_fold_of_the_length_without_the_family`.
  - `test_memory_for_refuses_a_missing_length_and_a_changed_fold`.
  - `test_a_memory_of_another_split_is_refused`.
  - `test_memory_source_is_logged`.
  - Adapt the tests' `memory` fixture to write a `memory.json` root.
- [ ] **Step 2:** implement, `make test`.
- [ ] **Step 3: commit** `Pick each test's fold by length and family, checked against the split`.

### Task 6: test-set metrics in the report and in `compare_runs.py`

**Files:**
- Create: `evaluation/split_metrics.py`
- Modify: `evaluation/gather_results.py`, `evaluation/compare_runs.py`, `Makefile` (help text only)
- Test: `tests/test_split_metrics.py`, `tests/test_gather_results.py`, `tests/test_compare_runs.py`

**Interfaces:**
- Consumes: `load_split`, `Split.is_test` and `depth_index` (Task 2).
- Produces:
  - `filter_to_test(loaded: list[tuple[str, dict]], split: Split) -> list[tuple[str, dict]]`: copies of the files with only the test-depth results. It drops files whose test or haystack isn't in the split, and files left empty.
  - `split_metrics.py` CLI: `python evaluation/split_metrics.py [results_dirs] --split evaluation/splits/depth10_seed0.json`. It prints the test-split summary table.
  - In `gather_results.py`:
    - `summary_table(summaries) -> list[str]`, taken out of `build_report`.
    - `summarize_runs` borrows the base: a run with no 250/500 results whose files carry `rag.memory_source` takes that run's per-test scores at 250 and 500 (never its 1K). The run's summary gets `base_from: <run>`. The report footnotes it, and `base_lengths_present` counts the borrowed lengths.
    - `build_report(..., test_summaries: Optional[dict] = None, split: Optional[Split] = None)`. Sections in order:
      - `## Summary (all depths)`, the existing table and notes;
      - `## Test split (<n_test> of <n_depths> depths, <split name>)`, the same table on `filter_to_test`;
      - then cost and runs as now.
    - `--split`, default `evaluation/splits/depth10_seed0.json` when it exists, `--no-split` to skip.
  - `compare_runs.py --split <path>` filters both runs before pairing.

- [ ] **Step 1: failing tests**
  - `test_filter_to_test_keeps_only_test_depths`.
  - `test_filter_to_test_drops_files_outside_the_split`.
  - `test_report_has_a_test_split_section_with_every_run`.
  - `test_memory_run_borrows_only_250_and_500_from_its_source`.
  - `test_a_run_with_its_own_250_does_not_borrow`.
  - `test_compare_runs_split_restricts_pairs`.
  - The existing report tests pass with `## Summary` renamed.
- [ ] **Step 2:** implement, `make test`.
- [ ] **Step 3:** run `make gather-results`. It's free and only reads files. Check that the new section lists all 16 runs and that A's test-split row matches Task 2's printed accuracies.
- [ ] **Step 4: commit** `Report every run on the test split`.

### Task 7 (controller): docs, then GATE
- [ ] In `docs/superpowers/plans/2026-12-16-wikitrace-memory.md`, add a note at the top:
  - this plan supersedes sampling and memory building;
  - C's 7-depth smoke test is void;
  - 250/500 are not run, and the reason;
  - records go to `experiments/<name>/record.md`.
- [ ] Update `docs/superpowers/status/2026-12-16-wikitrace-memory-status.md`. Commit.
- [ ] **GATE G (user):** show what will be spent: build the memories (about 696 compilations, about $0.60), then a smoke test of C at 4K (1 haystack × 2 tests, about $0.02). Nothing is spent before the user says yes.
