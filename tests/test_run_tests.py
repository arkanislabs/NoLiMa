from run_tests import DEFAULT_TASK_TEMPLATE, EmbeddingTally, RunTally, depths_kept, episode_count, task_template_for


def log(tokens, hits, cost, sent=1, ranked=True):
    return {"ranked": ranked, "embedding": {"texts_sent": sent, "cache_hits": hits, "tokens": tokens, "cost": cost}}


def test_embedding_tally_is_silent_until_something_is_embedded():
    tally = EmbeddingTally()
    tally.add(log(0, 0, 0.0, sent=0, ranked=False))
    assert tally.postfix() == ""
    assert tally.summary() == "none needed (every chunk retrieved in all 1 requests)"


def test_embedding_tally_sums_tokens_cost_and_cache_hits():
    tally = EmbeddingTally()
    tally.add(log(1000, 2, 0.00002))
    tally.add(log(5000, 0, 0.0001))
    tally.add(log(0, 0, 0.0, sent=0, ranked=False))
    assert tally.postfix() == " | embeddings $0.0001 (6,000 tokens)"
    assert tally.summary() == ("6,000 tokens sent, cost $0.0001, 2 texts from the embedding cache, "
                               "1 requests not embedded (every chunk retrieved)")
    tally.add(log(10, 0, None))
    assert "+ unreported" in tally.postfix()


def test_run_tally_counts_spend_and_cache_hits_as_results_arrive():
    tally = RunTally()
    tally.add({"cost": 0.002, "request_cache_hit": False})
    tally.add({"cost": 0.002, "request_cache_hit": True})
    assert tally.postfix() == "spent $0.0020 | cached 1/2"


def test_run_tally_in_tool_mode_shows_searches_and_needle_found():
    tally = RunTally(tool_mode=True)
    turns = [{"cost": 0.001, "request_cache_hit": False}, {"cost": 0.001, "request_cache_hit": True}]
    tally.add({"turns": turns, "request_cache_hit": False, "rag": {"n_searches": 3, "needle_retrieved": True}})
    tally.add({"turns": turns[1:], "request_cache_hit": True, "rag": {"n_searches": 0, "needle_retrieved": False}})
    assert tally.postfix() == "spent $0.0010 | cached 1/2 | searches 1.5/ep, needle found 50%"


def test_run_tally_counts_whole_text_requests_apart_from_episodes():
    tally = RunTally(tool_mode=True)
    tally.add({"cost": 0.001, "request_cache_hit": True, "rag": {"fallback": "whole_text", "n_searches": 0, "needle_retrieved": True}})
    assert tally.postfix() == "spent $0.0000 | cached 1/1 | whole text 1"
    tally.add({"turns": [{"cost": 0.002, "request_cache_hit": False}], "request_cache_hit": False,
               "rag": {"n_searches": 2, "needle_retrieved": False}})
    assert tally.postfix() == "spent $0.0020 | cached 1/2 | searches 2.0/ep, needle found 0% | whole text 1"


NEEDLE_SET_TEMPLATE = "Needle set prompt:\n\n{haystack}\n\nQuestion: {question}"
RUN_CONFIG_TEMPLATE = "Run config prompt:\n\n{haystack}\n\nHint: look closer.\n\nQuestion: {question}"


def test_run_config_task_template_overrides_the_needle_set():
    assert task_template_for({"task_template": NEEDLE_SET_TEMPLATE}, RUN_CONFIG_TEMPLATE) == RUN_CONFIG_TEMPLATE


def test_needle_set_task_template_is_used_without_a_run_config_one():
    assert task_template_for({"task_template": NEEDLE_SET_TEMPLATE}, None) == NEEDLE_SET_TEMPLATE
    assert task_template_for({}, None) == DEFAULT_TASK_TEMPLATE


def test_progress_total_counts_sampled_episodes():
    assert episode_count(n_runs=6, n_depths=26, depth_sample=None) == 156
    assert episode_count(n_runs=6, n_depths=26, depth_sample=7) == 42
    assert depths_kept(26, None) == 26
    assert depths_kept(26, 7) == 7


def test_progress_total_counts_split_episodes():
    assert depths_kept(26, None, split_depths=10) == 10
    assert episode_count(n_runs=6, n_depths=26, depth_sample=None, split_depths=10) == 60
