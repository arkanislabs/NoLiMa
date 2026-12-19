<!-- sred-evidence record v3 -->
# 2026-11-20: Reproducing GPT-4o mini from the paper

| Field | Value | Source |
| --- | --- | --- |
| Dates: start, end, key steps (≤40 words) | Setup from 2026-11-19. Runs on 2026-11-20, 21:36-23:06 EST, including the 1K re-run. Logged 2026-11-23. | Commits `7593c4e`, `b7a7eb4`, `73b9d22`; request cache timestamps (local) |
| Technological uncertainty: unknown and knowledge gap (≤40 words) | See [technological uncertainty](../2026-11-02-technological-uncertainty.md) | |
| Hypothesis (≤40 words) | We can reproduce the benchmark results of the [NoLiMa paper](https://arxiv.org/abs/2502.05167) exactly. The paper tests how well LLMs find a fact in a long text when the question shares almost no words with it. | Notes, "Research question", reworded as a statement on 2026-12-18, after the runs |
| Method or tests (≤60 words) | Ran GPT-4o mini through OpenRouter with the paper's settings, needle set and haystacks, at 250-4K. Compared scores with the paper's Table 3. Re-sent all 1K requests with the request cache off to measure run-to-run noise. | Notes, "Full reproduction details" and "How much of the gap is LLM variance" |
| Results, including negative results (≤60 words) | **Can we reproduce the benchmark exactly?** No. We can run the benchmark end to end with the paper's settings and data. The results don't match exactly, though: our 4K score is 1.4 points below the paper's, and the gap keeps growing with context length. Run-to-run noise explains little of it. The likely cause is on OpenAI's side, which we can't control. | Notes, "Research question", "Short answer" and TL;DR |
| Conclusion and next step (≤40 words) | Exact scores can't be reproduced; the effective length can probably be trusted. Most likely cause: OpenAI's serving setup changed. Next step: test DeepSeek V4.1 Flash ([2026-11-24](../2026-11-24-deepseek-v4.1-flash/record.md)). | Notes, "Possible reasons" and "Conclusion"; next step: the next experiment in `experiments/` |

| Evidence pointers: PR, commits, files not cited above (≤60 words) |
| --- |
| PR #1. Run commit `b7a7eb4`, log commit `73b9d22`. Raw results (local, git-ignored): `gpt_4o_mini_openrouter/` and `gpt_4o_mini_openrouter_rerun1/` in `evaluation/results/`. |

| Person: name | Role (≤20 words) | Hours | Basis and source (≤40 words) | Confirmed by | Date |
| --- | --- | --- | --- | --- | --- |
| Aleksandra Chrabrowa | Senior AI Scientist; did all the work | 20 | Commit author in PR #1. Work dates: 2026-11-19 to 2026-11-23 | Aleksandra Chrabrowa | 2026-12-18 |

| API amount | Currency | Provider | Basis and source (≤40 words) |
| --- | --- | --- | --- |
| 7.70 | USD | OpenRouter (OpenAI) | Sum of costs in the local request caches: 6.74 + 0.96 for the re-run. The 7.02 in Notes also prices requests answered from the cache. |

## Reproduction details

Check out `b7a7eb4`, run `make install` and `data/download_NoLiMa_data.sh`, and set `OPENROUTER_API_KEY` in `.env`. Run `evaluation/run_tests.sh`, then `make gather-results`. For the noise check, run 1K again with an empty request cache. Model, sampling settings and provider pin: Notes, "Full reproduction details".

## Notes

**Research question:** Can we reproduce the benchmark exactly?

**Short answer:** No.

**TL;DR:** We can run the benchmark end to end with the paper's settings and data. The results don't match exactly, though: our 4K score is 1.4 points below the paper's, and the gap keeps growing with context length. Run-to-run noise explains little of it. The likely cause is on OpenAI's side, which we can't control.

### The paper

[NoLiMa: Long-Context Evaluation Beyond Literal Matching](https://arxiv.org/abs/2502.05167) (ICML 2025) is a benchmark for long-context LLMs. It hides one sentence with a fact (the needle) in a long text (the haystack) and asks a question about it. The question and the needle share almost no words, so the model has to link them by meaning instead of matching words. The paper tested 12 LLMs that claim to support at least 128K tokens, and most of them got much worse as the text got longer.

### Paper vs ours

| Source | Claimed length | Effective length | Base score (×0.85: Thr.) | 250 | 500 | 1K | 2K | 4K | 8K | 16K | 32K |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Paper, [Table 3](https://arxiv.org/html/2502.05167v3#A3) | 128K | ≪1K | 84.8 (72.1) | n/r | n/r | 67.7 | 58.2 | 44.2 | 32.6 | 20.6 | 13.7 |
| Ours, `report.md` | 128K | 500 (<1K by the paper's rule) | 85.3 (72.5) | 83.4 | 82.3 | 67.2 | 57.4 | 42.8 | – | – | – |

### Differences

- **Scores:** The gap is spread evenly across the one-hop and two-hop subsets (paper Tables 11 and 12), and no single test or category accounts for it.
- **Effective length (500 vs ≪1K):** this is a reporting difference, not a different result. `gather_results.py` lets 250 and 500 count as the effective length and uses `>=` for the threshold.
- **Model snapshot:** the paper pins `gpt-4o-mini-20240718` (Appendix B, Table 8). We used the unpinned alias, because our OpenRouter guardrail blocks the pinned slug.
- **Endpoint and date:** the paper's results date from early 2025. Ours were run in November 2026 through OpenRouter to OpenAI.

The data can't explain the gap. The paper describes the dataset thoroughly, and we used the official needle set and haystacks from Hugging Face, which haven't changed since 2025-02-07. The prompt template, seeding and needle placement code are unchanged from the authors' code. The scoring rule ("any returned answer containing the correct name") and the base score computation match §4.3. All requests ended with `finish_reason: stop`, so none were cut off.

### How much of the gap is LLM variance

To measure noise, we re-sent all 7,540 identical requests at 1K with the request cache off and compared them pair by pair with the original run:

| | |
|:---|:---|
| Accuracy | 67.16 → 67.31 (+0.15 points) |

That is +0.15 points of noise vs a 0.5-point gap to the paper at 1K.

This re-run ran on the same day on the same serving setups, so it measures sampling noise only, not drift over time.

### Possible reasons

1. **OpenAI's serving setup has changed since the paper's run (most likely).** About 1.5 years passed between the two runs. Even within a single run, our responses carry 35 different `system_fingerprint` values, and pinning a snapshot doesn't pin the serving setup. This fits the pattern we see: slightly better at short contexts, increasingly worse at long ones.
2. **A different endpoint.** The authors probably ran OpenAI models through Azure OpenAI. Their GPT-4o and GPT-4.1 configs in this repo (`model_configs/gpt_4o_20241120.json`, `model_configs/gpt_4.1_20250414.json`) use `api_provider: azure-openai`. We used OpenAI through OpenRouter.
3. **The unpinned alias instead of the pinned snapshot (unlikely).** `gpt-4o-mini-2024-07-18` is the only GPT-4o mini snapshot and OpenAI's default for the alias, so both probably serve the same weights. We couldn't test this, because our OpenRouter guardrail blocks the pinned slug.

### Conclusion

We can't reproduce the paper's scores exactly, so its numbers aren't comparable with ours to the decimal point. The effective length can probably be trusted, though: ours is below 1K, as in the paper, and our scores are at most 1.4 points off at the lengths we ran, much less than the gaps between neighbouring effective-length buckets.

### Full reproduction details

- **Run:** `gpt_4o_mini_openrouter`, plus `gpt_4o_mini_openrouter_rerun1` (a 1K re-run the same evening to measure noise)
- **Commit:** `b7a7eb4`
- **Model / provider:** `openai/gpt-4o-mini` (unpinned alias) via OpenRouter, restricted to OpenAI (`only: ["openai"]`, no fallbacks).
- **Config:** the paper's settings: greedy decoding (`temperature` 0, `top_p` 1), `max_tokens` 192, `o200k_base` tokenizer
- **Context lengths:** 250-4K. Each length has 7,540 requests (5 haystacks × 58 tests × 26 placements). 8K to 32K were not run to reduce spending.
- **Cost:** \$7.02 + 1K re-run cost another \$0.96.
