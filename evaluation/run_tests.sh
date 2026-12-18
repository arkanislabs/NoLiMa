# Config and data paths are relative to evaluation/, so run from there regardless of the caller's cwd
cd "$(dirname "$0")" || exit 1
export PYTHONPATH="../"
# The HF tokenizer runs before the process forks; disable its threads to silence the fork warning
export TOKENIZERS_PARALLELISM=false
echo $$

# Whole text + RAG (rag.full_text): the prompt has the whole haystack, plus
#  - the search tool with top_k 1, which the model may use or not (run_config/*_rag_full_tool_*.yaml)
#  - the top_k 3 retrieved chunks after the whole text, no tool (run_config/*_rag_full_c1000_k3_*.yaml)
# Memory tool with WikiTrace insights in the prompt (setup C, 7 depths per test), after build_memory.py has built the
# memories under results/memory/; uncomment to run (run_config/*_rag_tool_wikitrace_insights_c1000_k1_*.yaml)
# One config per line; comment a line out with # to skip that stage
configs=(
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_tool_c1000_k1_250.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_tool_c1000_k1_500.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_tool_c1000_k1_1K.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_tool_c1000_k1_2K.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_tool_c1000_k1_4K.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_tool_c1000_k1_8K.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_tool_c1000_k1_16K.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_tool_c1000_k1_32K.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_wikitrace_insights_c1000_k1_1K.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_wikitrace_insights_c1000_k1_2K.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_wikitrace_insights_c1000_k1_4K.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_wikitrace_insights_c1000_k1_8K.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_wikitrace_insights_c1000_k1_16K.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_tool_wikitrace_insights_c1000_k1_32K.yaml
    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_c1000_k3_250.yaml
    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_c1000_k3_500.yaml
    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_c1000_k3_1K.yaml
    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_c1000_k3_2K.yaml
    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_c1000_k3_4K.yaml
    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_c1000_k3_8K.yaml
    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_c1000_k3_16K.yaml
#    run_config/nolima_deepseek_v4.1_flash_1017_nothink_openrouter_rag_full_c1000_k3_32K.yaml
)

stage=0
for config in "${configs[@]}"; do
    stage=$((stage + 1))
    # 8 tests at once: each test waits for its slowest episode, so one at a time leaves the API mostly idle
    # Stop at the first failed stage (e.g. the API key ran out of funds): later stages would fail the same way
    python -u run_tests.py --config "$config" --concurrent_tests 8 --progress_label "[$stage/${#configs[@]}]" || {
        status=$?
        echo "Stage $stage/${#configs[@]} failed (exit $status): $config. Stopping; re-running resumes from the request cache." >&2
        exit "$status"
    }
done
