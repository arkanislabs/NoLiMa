import glob
import os

import pytest
import yaml

from search_agent import FULL_TEXT_SEARCH_TASK_TEMPLATE, SEARCH_TASK_TEMPLATE

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "evaluation", "run_config")
HINT = "Hint: the answer might be stated indirectly, look for synonyms or linked concepts."

def full_context_hint_template() -> str:
    """The full context + hint prompt, which the memory tool hint runs also fall back to."""
    with open(os.path.join(CONFIG_DIR, "nolima_deepseek_v4.1_flash_1017_nothink_openrouter_hint_4K.yaml")) as f:
        return yaml.safe_load(f)["task_template"]


HINT_CONFIGS = sorted(glob.glob(os.path.join(CONFIG_DIR, "*_rag_tool_hint_c1000_k1_*.yaml")))
FULL_HINT_CONFIGS = sorted(glob.glob(os.path.join(CONFIG_DIR, "*_rag_full_tool_hint_c1000_k1_*.yaml")))


def test_there_is_a_hint_config_for_every_length():
    lengths = [os.path.basename(path).rsplit("_", 1)[1] for path in HINT_CONFIGS]
    assert sorted(lengths) == sorted(f"{n}.yaml" for n in ("250", "500", "1K", "2K", "4K", "8K", "16K", "32K"))


@pytest.mark.parametrize("path", HINT_CONFIGS, ids=os.path.basename)
def test_hint_configs_differ_from_the_memory_tool_only_by_the_hint(path):
    with open(path) as f:
        config = yaml.safe_load(f)
    with open(path.replace("_rag_tool_hint_", "_rag_tool_")) as f:
        base = yaml.safe_load(f)
    assert config.pop("task_template") == full_context_hint_template()   # the fallback at 250/500
    template = config["rag"].pop("search_task_template")
    assert template.count(HINT) == 1
    assert template.replace(HINT + "\n\n", "", 1) == SEARCH_TASK_TEMPLATE
    assert "up to {max_searches} searches.\n\n" + HINT + "\n\nUse the information in the passages" in template
    assert config.pop("parent_results_dir") == base.pop("parent_results_dir").replace("_rag_tool_", "_rag_tool_hint_")
    assert config == base


def test_there_is_a_full_context_hint_config_for_every_length_up_to_16k():
    lengths = [os.path.basename(path).rsplit("_", 1)[1] for path in FULL_HINT_CONFIGS]
    assert sorted(lengths) == sorted(f"{n}.yaml" for n in ("250", "500", "1K", "2K", "4K", "8K", "16K"))


@pytest.mark.parametrize("path", FULL_HINT_CONFIGS, ids=os.path.basename)
def test_full_context_hint_configs_differ_from_full_context_memory_tool_only_by_the_hint(path):
    with open(path) as f:
        config = yaml.safe_load(f)
    with open(path.replace("_rag_full_tool_hint_", "_rag_full_tool_")) as f:
        base = yaml.safe_load(f)
    assert config.pop("task_template") == full_context_hint_template()   # the fallback at 250/500
    template = config["rag"].pop("search_task_template")
    assert template.count(HINT) == 1
    assert template.replace(HINT + "\n\n", "", 1) == FULL_TEXT_SEARCH_TASK_TEMPLATE
    assert "up to {max_searches} searches.\n\n" + HINT + "\n\nUse the information provided in the book snippet" in template
    assert config.pop("parent_results_dir") == base.pop("parent_results_dir").replace("_rag_full_tool_", "_rag_full_tool_hint_")
    assert config == base


FULL_CONTEXT_HINT_CONFIGS = sorted(glob.glob(os.path.join(CONFIG_DIR, "*_openrouter_hint_*.yaml")))


def test_there_is_a_full_context_only_hint_config_for_every_length_up_to_16k():
    lengths = [os.path.basename(path).rsplit("_", 1)[1] for path in FULL_CONTEXT_HINT_CONFIGS]
    assert sorted(lengths) == sorted(f"{n}.yaml" for n in ("250", "500", "1K", "2K", "4K", "8K", "16K"))


@pytest.mark.parametrize("path", FULL_CONTEXT_HINT_CONFIGS, ids=os.path.basename)
def test_full_context_only_hint_configs_differ_from_full_context_only_by_the_hint(path):
    from run_tests import DEFAULT_TASK_TEMPLATE

    with open(path) as f:
        config = yaml.safe_load(f)
    with open(path.replace("_openrouter_hint_", "_openrouter_")) as f:
        base = yaml.safe_load(f)
    template = config.pop("task_template")
    assert "task_template" not in base
    assert template.count(HINT) == 1
    assert template.replace(HINT + "\n\n", "", 1) == DEFAULT_TASK_TEMPLATE
    assert "{haystack}\n\n" + HINT + "\n\nUse the information provided in the book snippet" in template
    assert config.pop("parent_results_dir") == base.pop("parent_results_dir").replace("_openrouter/", "_openrouter_hint/")
    assert config == base


INSIGHTS_CONFIGS = sorted(glob.glob(os.path.join(CONFIG_DIR, "*_rag_tool_wikitrace_insights_c1000_k1_*.yaml")))


def test_there_is_an_insights_config_for_every_length_from_1k_to_32k():
    lengths = [os.path.basename(path).rsplit("_", 1)[1] for path in INSIGHTS_CONFIGS]
    assert sorted(lengths) == sorted(f"{n}.yaml" for n in ("1K", "2K", "4K", "8K", "16K", "32K"))


@pytest.mark.parametrize("path", INSIGHTS_CONFIGS, ids=os.path.basename)
def test_insights_configs_differ_from_the_memory_tool_only_by_memory_and_split(path):
    with open(path) as f:
        config = yaml.safe_load(f)
    with open(path.replace("_rag_tool_wikitrace_insights_", "_rag_tool_")) as f:
        base = yaml.safe_load(f)
    assert config["rag"].pop("memory") == "./results/memory/wikitrace_rag_tool_c1000_k1_split10"
    assert config["rag"].pop("memory_mode") == "insights"
    assert config.pop("split") == "./splits/depth10_seed0.json"
    assert "depth_sample" not in config and "depth_sample_seed" not in config
    if path.endswith("_32K.yaml"):   # A has no rand_book_5 at 32K
        assert config.pop("haystack_files") == [f"rand_book_{n}.txt" for n in (1, 2, 3, 4)]
    assert config.pop("parent_results_dir") == base.pop("parent_results_dir").replace("_rag_tool_", "_rag_tool_wikitrace_insights_")
    assert config == base
