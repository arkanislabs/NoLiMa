# SDD ledger copy (from .superpowers/sdd/2026-12-16-wikitrace-memory/progress.md, 2026-12-23)

Copied so the work can continue in another checkout: the original is git-ignored. Paths under /private/tmp scratchpad no longer exist (cleared).

# SDD ledger — plan: docs/superpowers/plans/2026-12-16-wikitrace-memory.md
Spec: docs/superpowers/specs/2026-12-16-wikitrace-memory-design.md. Branch memory-tool-hint, start 3842b9e, 180 tests passing.
Results, request cache, haystacks: only in ../NoLiMa (evaluation/results, data/). Treat as READ-ONLY.
WikiTrace source at pinned commit: /private/tmp/claude-502/s/675178469832/scratchpad/wikitrace_src (read, never run).

## Pre-flight
| Pair | Interface | Finding |
|---|---|---|
| 1-5 | rebuild_trace -> traces for compile | ok; cache dir for traces is ../NoLiMa, connector cache is separate |
| 1-6 | rebuild_trace -> retrieved passages for memory_name_answers (4b) | ok, needs haystack + cache at compare time |
| 1,2,6 | tests/conftest.py, test_async_evaluate.py | sequential, ok |
| 2-3 | sampled result files -> pairing by depth | ok |
| 2-6 | depth_sample keys in configs | ok |
| 3-6 | compare_runs row gains memory_name_answers | ok |
| 4-5 | write_corpus/Step/Insight | ok |
| 4-6 | Corpus, MEMORY_BLOCK | ok |
| 4-7 | Corpus.read; plan puts its escape tests in Task 7, Review Focus says Task 6 | Ruling 3 |
| 6-7 | RAGConfig.memory_mode/max_reads | ok |
| Task | Self-consistency |
|---|---|
| 1 | ok. Distractor runs draw from global RNG on re-placement; baseline has none -> raise ValueError |
| 2 | formula seeds on test_seed = base+family+haystack_no: Ruling 4 |
| 3 | existing table test pins column order: Ruling 5 |
| 4 | fingerprint is inside corpus.json, which it covers: Ruling 6 |
| 5 | recommend() is sync but embed is async: Ruling 7 |
| 6,7,8 | GATES stop for the user |

Ruling 1: work in place on memory-tool-hint, no worktree — run data/.env are git-ignored in checkouts; user committed the plan here — if wrong: commits are moved to another branch.
Ruling 2: the plan's GATES are honoured as stops, over the skill's "never pause" — the plan and spec are the user's own instructions, about spending — cost: waiting.
Ruling 3: Corpus.read is made safe in Task 4 (absolute, '..', symlink escape -> ValueError; missing -> FileNotFoundError), Task 7 turns these into error strings — security belongs with the reader — cost if wrong: nil.
Ruling 4: keep the plan's seed formula. Tests of one family + haystack share a seed, and families overlap: only 13 distinct depth sets over 290 files. Raise with the user before the pilot — cost if wrong: one-line change, before any run.
Ruling 5: new compare_runs columns go after the existing ones — keeps the pinned table text.
Ruling 6: fingerprint = sha256 over relative path + bytes of every file written except corpus.json, plus canonical JSON of meta.
Ruling 7: recommend() is async.

## Tasks
Task 1: implemented a6b4152, implementer afb17a2993ec00111, in review
Task 1: complete (commits 3842b9e..a6b4152, review clean; real-data check 40 episodes, 0 mismatches; token_count ⚠️ resolved: placement never calls token_count_func)
Task 1: minor (deferred): cache entry found by glob, not model slug; not noted in docstring
Task 1: minor (deferred): {CHAR} replacement duplicated from the tester; conftest imports completion from test_search_agent
Task 1: note for user: one test run sent a request to OpenRouter with a fake test key (401); test since patched
Task 2: implemented dbae007, implementer a03c549904c9ba831, in review
Task 2: review: 1 Important (placement test can pass by chance, 2 names) -> fix round 1 sent to a03c549904c9ba831 (fix base dbae007)
Task 2: minor (deferred): README says the sample "differs between tests and haystacks"; tests sharing a seed share depths. Correct with the seed decision (Ruling 4)
Task 2: minor (deferred): async_evaluate.py's own CLI has no --depth_sample; one blank line before depths_kept; no direct test that global numpy state is untouched
Task 2: fix round 1/5 (1 addressed, 0 open; commits dbae007..fbcab0a)
Task 2: complete (commits a6b4152..fbcab0a, review clean)
Task 3: implemented a477297, implementer a3d873d28bda58791, in review
Task 3: complete (commits fbcab0a..a477297, review clean)
Task 3: minor (deferred): direct cluster_bootstrap_ci test with unequal group sizes (1 gained pair vs 9 unchanged: high end 50)
Task 3: minor (deferred): _row builds file_change and by_file separately; unmatched_new never asserted above 0; docstring line over 120 chars
Task 4 Ruling 8: DESCEND_BLOCK is drafted in Task 4 (plan lists it there) from Task 7's rules, unused until Task 7; its text still needs GATE D.
Task 4 Ruling 9: failure prompt's "The environment did not report the task done. It may have completed most of it..." is false for a scored answer; reworded to say the answer was scored wrong. Show the user at GATE A — cost if wrong: recompile (~$0.20).
Task 4 Ruling 10: test names, result paths, lengths are kept out of model-readable files (metadata.md, indexes); only corpus.json/recommendations.json hold test names, and read() refuses these two.
Task 4: implemented 9238306, implementer ac12c7318ccaa226c, in review
Task 4: review: 1 Important (read() serves CORPUS.JSON etc. on case-insensitive FS, reproduced) -> fix round 1 sent to ac12c7318ccaa226c, allow-list of the three layers (fix base 9238306)
Task 4: minor -> carried into Task 5: validate compiler JSON before write_corpus, so a bad reply cannot leave a half-written fold
Task 4: minor (deferred): "4000" is a weak forbidden string in test_no_privileged_fields_in_corpus; _fingerprint follows symlinks
Task 4: fix round 1/5 (1 addressed, 0 open; commits 9238306..42d664f)
Task 4: complete (commits a477297..42d664f, review clean; probed 15 paths)
Task 5 Ruling 11: implementer writes code only, with no API call; the controller runs the probe after the review — spending comes after review.
Task 5 Ruling 12: step and insight ids are numbered over the whole selection and kept in every fold, so one compilation has one name everywhere.
Task 5 Ruling 13: each test's success/failure is assigned to lengths at random (seeded), so outcome is not confounded with length.
Task 5 Ruling 14: compile call must pass add_default_system_prompt=False, else the connector drops the compiler prompt.
Task 5: code implemented 445ac4d, implementer a831024155f7557a7, in review (probe/build not run)
Task 5: review: 2 Important (embeddings inside the write loop -> partial memory; tests without usable episodes silently lack recommendations) -> fix round 1 sent to a831024155f7557a7 (fix base 445ac4d), plus stricter hold-out test
Task 5: minor (deferred): gather_results given a memory folder itself as RESULTS_DIR still walks it; recommend re-embeds fold questions per test (cached); compile_all drops tracebacks of non-compilation errors; main() untested
Task 5: fix round 1/5 (4 addressed, 0 open; commits 445ac4d..363dd70)
Task 5: code complete (commits 42d664f..363dd70, review clean). Probe next, then GATE A
Task 5: probe done (step-0001, 0401 failure, 4K): Cloudflare, 640 reasoning tokens, valid JSON, 3 insights, $0.00082. Result: scratchpad/probe_result.json. STOPPED AT GATE A: user picks --lengths and --per-test.
GATE A note: probe insight "require an explicit character-location link" contradicts NoLiMa's indirect needles; may cause regressions.
GATE A: user chose 4000 16000, per_test 2, and the test name in the sampling seed. The build call was then rejected before it ran; not built, seed not changed.
User: branch renamed. All work (3842b9e..363dd70) is now on wikitrace-memory; memory-tool-hint is back at origin (68ac5cf) and must not change. Supersedes Ruling 1.
GATE A passed (user: yes to build + seed change). Build running (log: scratchpad/build.log). Seed change sent to a03c549904c9ba831, fix base 363dd70. Supersedes Ruling 4.
Build attempt 1 failed at import (no 'data' package without PYTHONPATH; $0). Attempt 2 runs with PYTHONPATH=. 
Task 5: to fix: build_memory.py's documented usage fails without PYTHONPATH; pytest's pythonpath hid it. Same for any CLI importing data/ (compare_runs in Task 6 step 4b will import traces -> data).
Task 2 follow-up: seed change 47563b9 (290 distinct sets of 290; depth coverage 66-92), in review. PYTHONPATH fix sent to a831024155f7557a7 (fix base 47563b9)
Task 2 follow-up: complete (363dd70..47563b9, review clean; README note now true). Minor (deferred): line ~150 chars in sampled_depth_indices
Task 5 follow-up: 7456f15 documented command (docstring + subprocess test), 265 passed; controller read the diff, include it in the Task 6 review package
Task 6 Ruling 15: task_template logs the template with {insights}/{recommended} slots, not the 40K-token block: 290 files x ~160 KB per length otherwise; the block is recoverable from memory_fold + memory_fingerprint — cost if wrong: one-line change.
Task 6 Ruling 16: memory_mode wikitrace is accepted by RAGConfig but the tester raises NotImplementedError until Task 7, so no D run silently runs as C.
Task 6 Ruling 17: tester checks corpus.meta.held_out_family == the test's family and that recommendations exist, else ValueError.
Task 6 Ruling 18: memory_name_answers uses the data's character_set names and passages re-chunked from the placement; needs tokenizer + haystack, so it is computed only for runs with a memory.
Run note: use the sibling's haystack DIRECTORY itself (os.listdir order sets haystack_no and so the seeds).
Task 6 code steps 1-3 and 4b dispatched (base 7456f15); no API.
Task 5 Step 4: memory built: evaluation/results/memory/wikitrace_rag_tool_c1000_k1_label, 116 steps, 345 insights, $0.1028 total. Folds: 0401 92/274/32964 tok, 0402 100/298/36155, 0405 100/298/36042, 0408 80/237/28743, 0409 92/273/32939 (steps/insights/block tokens). Check script scratchpad/check_memory.py: no held-out ids, names or needles, no privileged fields, no insight names its run's true character.
Findings for GATE B/C: 67 of 345 insights match "explicit/direct evidence only" wording (48 from failures); wrong runs had the needle retrieved in only 4 of 58; insights contradict each other (make a best effort vs abstain; infer from landmarks vs explicit only); 0408 and 0409 share the question "Which character has been to France?" (only shared one of 24).
Task 5: complete (42d664f..7456f15 + build)
Task 6: code implemented 1fefdad, implementer a90c28a91a7f45585, in review (package 47563b9..1fefdad incl. 7456f15)
Memory fingerprints and name confirmed; Task 6 review running (a15984cdbc63fcc6b); preparing smoke check meanwhile
Task 6 review (a15984cdbc63fcc6b, opus): Approved, spec ✅; 1 Important (plan-mandated): memory_name_answers searches raw/compilation, which a C model never sees. Minors 1-5 in its report. Smoke test started after the review (scratchpad/smoke.sh, check_smoke.py).
Task 6 Ruling 19: memory_name_answers departs from the plan's "fold's memory files" for memory_mode insights: it searches only the text that episode's model was shown (memory block + the test's recommended runs); wikitrace keeps the whole fold. Why: the column exists to show leaks from memory, and raw traces hold all 10 names in every fold while the C prompts hold none, so the plan's version would call a guess a leak — cost if wrong: one function, offline, re-runnable on saved results.
Task 6: minor (deferred): gather_results no warning when one memory_fold has several fingerprints; folds checked one tester at a time and loaded on the event loop (~0.2 s each); shared-prefix test uses one test name; traces._candidates cannot rebuild memory runs; "40K-token" wording too high (29-36K)
Task 6: fix round 1 sent to a90c28a91a7f45585, fix base 1fefdad
Task 6 Step 4 smoke: 14 episodes, really spent $0.0121 + $0.0013 embeddings; logged (as if nothing shared) $0.0438, $0.0031/episode. 13/14 right, same as baseline; 0 errors, 0 length cut-offs, 0 placement mismatches, all Cloudflare, folds+fingerprints ok. Searches 40 vs 28 in baseline. First turn 35.2K tokens, ~0% provider-cached, but byte-identical across depths, books AND lengths for a test: sent once (34 requests sent for 46 turns); 58 distinct at 4K in the baseline. Later turns 96.4% provider-cached, ~$0.00022 each. check_smoke.py's $6.35 pilot figure ignores the sharing.
GATE B: reached, waiting for the user's decision on the 4K pilot
Task 6: fix round 1 committed a21ea46 (305 passed, no warnings), in scoped re-review; GATE B question to the user still open, no pilot started
Task 6: fix round 1/5 (1 addressed, 0 open; commits 1fefdad..a21ea46), re-review clean
Task 6: code complete (7456f15..a21ea46). WAITING at GATE B for the user's answer on the 4K pilot (est. $2-3, stop at $5). Nothing else is running.
USER DECISION (2026-12-18): always run on the smaller subset (depth_sample 7 of 26, seed 0); never propose or run the full 26-depth grid for new setups. Pilot start not yet confirmed (the reply to "shall I start" was "no, i make a decision to always run on a smaller subset").
