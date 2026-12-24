<!-- sred-evidence record v3 -->
# 2026-11-24: DeepSeek V4.1 Flash vs the paper's models

| Field | Value | Source |
| --- | --- | --- |
| Dates: start, end, key steps (≤40 words) | Configs and first runs on 2026-11-23. Runs finished 2026-11-24, 11:38 EST (32K last). Logged 2026-11-24. | Commits `6868248`, `f39cff0`, `fe87c85`; request cache timestamps (local) |
| Technological uncertainty: unknown and knowledge gap (≤40 words) | See [technological uncertainty](../2026-11-02-technological-uncertainty.md) | |
| Hypothesis (≤40 words) | Recent work at the big LLM labs has moved the needle since the [NoLiMa paper](https://arxiv.org/abs/2502.05167): newer models have a longer effective context length. | Notes, "Research question", reworded as a statement on 2026-12-18, after the runs |
| Method or tests (≤60 words) | Ran DeepSeek V4.1 Flash with thinking off at 250-32K, 7,540 requests per length, with the paper's settings. Compared its effective length with published scores for GPT-4.1, GPT-4o and Gemini 2.5 Flash. | Notes, "Full reproduction details" and "Ours vs selected models from the paper" |
| Results, including negative results (≤60 words) | **Has the needle moved?** Yes. DeepSeek V4.1 Flash, a cheap light model, has an effective length of 8K with thinking off. That matches GPT-4o, the best model in Table 3 of the [NoLiMa paper](https://arxiv.org/abs/2502.05167). The light model from the authors' later GitHub update, Gemini 2.5 Flash without thinking, reached only 2K. GPT-4.1 (16K) still leads. | Notes, "Research question", "Short answer" and TL;DR |
| Conclusion and next step (≤40 words) | It matches GPT-4o's effective length; GPT-4.1 still leads. Published scores are not exactly comparable with ours. Next step: a RAG baseline ([2026-11-25](../2026-11-25-rag-baseline/record.md)). | Notes, TL;DR and the table footnote; next step: the next experiment in `experiments/` |

| Evidence pointers: PR, commits, files not cited above (≤60 words) |
| --- |
| PR #1. Run commits `d932a45` (250-16K) and `2d0bc17` (32K), log commits `f39cff0` and `fe87c85`. Raw results (local, git-ignored): `evaluation/results/deepseek_v4.1_flash_1017_nothink_openrouter/`. |

| Person: name | Role (≤20 words) | Hours | Basis and source (≤40 words) | Confirmed by | Date |
| --- | --- | --- | --- | --- | --- |
| Aleksandra Chrabrowa | Senior AI Scientist; did all the work | 8 | Commit author in PR #1. Work dates: 2026-11-23 to 2026-11-24 | Aleksandra Chrabrowa | 2026-12-18 |

| API amount | Currency | Provider | Basis and source (≤40 words) |
| --- | --- | --- | --- |
| 12.14 | USD | OpenRouter (Cloudflare) | Sum of costs in the local request cache up to 2026-11-24, 11:38 EST, smoke tests included. The 12.90 in Notes also prices requests answered from the cache. |

## Reproduction details

Check out `2d0bc17`, run `make install` and `data/download_NoLiMa_data.sh`, and set `OPENROUTER_API_KEY` in `.env`. From `evaluation/`, with `PYTHONPATH=../`, run `run_tests.py --config` with each `run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_<length>.yaml`, then `make gather-results`. Model, sampling settings and provider pin: Notes, "Full reproduction details".

## Notes

**Research question:** Has the needle moved?

**Short answer:** Yes.

**TL;DR:** DeepSeek V4.1 Flash, a cheap light model, has an effective length of 8K with thinking off. That matches GPT-4o, the best model in Table 3 of the [NoLiMa paper](https://arxiv.org/abs/2502.05167). The light model from the authors' later GitHub update, Gemini 2.5 Flash without thinking, reached only 2K. GPT-4.1 (16K) still leads.

### Ours vs selected models from the paper

| Model | Claimed length | Effective length | Base score (×0.85: Thr.) | 250 | 500 | 1K | 2K | 4K | 8K | 16K | 32K | Cost |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| GPT-4.1\* ([GitHub](https://github.com/adobe-research/NoLiMa/tree/main)) | 1M | 16K | 97.0 (82.5) | n/r | n/r | <ins>95.6</ins> | <ins>95.2</ins> | <ins>91.7</ins> | <ins>87.5</ins> | <ins>84.9</ins> | 79.8 | n/r |
| GPT-4o\* ([paper, Table 3](https://arxiv.org/html/2502.05167v3#A3)) | 128K | 8K | 99.3 (84.4) | n/r | n/r | <ins>98.1</ins> | <ins>98.0</ins> | <ins>95.7</ins> | <ins>89.2</ins> | 81.6 | 69.7 | n/r |
| **DeepSeek V4.1 Flash, thinking off (ours)** | 1M | **8K** | 97.1 (82.5) | <ins>95.6</ins> | <ins>94.9</ins> | <ins>93.9</ins> | <ins>93.2</ins> | <ins>89.6</ins> | <ins>85.0</ins> | 80.2 | 74.4 | \$12.90 |
| Gemini 2.5 Flash, w/o thinking\* ([GitHub](https://github.com/adobe-research/NoLiMa/tree/main)) | 1M | 2K | 94.4 (80.2) | n/r | n/r | <ins>90.1</ins> | <ins>86.1</ins> | 79.4 | 68.2 | 57.9 | 48.4 | n/r |

\* Scores taken from the paper or the authors' GitHub README, not run by us. We couldn't reproduce the benchmark exactly (see the [2026-11-20 entry](../2026-11-20-reproduce-gpt-4o-mini/record.md)), so these scores are not exactly comparable with ours. The effective lengths can probably be trusted, though.

Notes:

- **8K is impressive.** DeepSeek V4.1 Flash costs \$0.03 per million input tokens on OpenRouter, and it keeps 85% of its base score up to 8K, as GPT-4o does.
- **Failures concentrate in a few two-hop tests.** For example, `0408_T01_C02_twohop` and `0408Inv_T01_C02_twohop` drop from about 90 at 250 to under 10 at 8K. Many one-hop tests stay at 100 up to 16K.
- **Cut-offs:** 114 requests hit `max_tokens` (`finish_reason: length`), most at 8K (9), 16K (18) and 32K (84). They were scored as wrong unless the partial answer matched.

### Full reproduction details

- **Run:** `deepseek_v4.1_flash_1017_nothink_openrouter`
- **Commit:** `d932a45` (250-16K), `2d0bc17` (32K)
- **Model / provider:** `deepseek/deepseek-v4.1-flash-1017` via OpenRouter, restricted to Cloudflare (`only: ["cloudflare"]`, no fallbacks), reasoning off
- **Config:** the paper's settings: greedy decoding (`temperature` 0, `top_p` 1), `max_tokens` 192, with the model's own Hugging Face tokenizer (`deepseek-ai/DeepSeek-V4.1-Flash-1017`)
- **Context lengths:** 250-32K. Each length has 7,540 requests.
- **Cost:** \$12.90 in total: \$7.47 for 250-16K and \$5.42 for 32K.
