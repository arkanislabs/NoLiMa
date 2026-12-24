import json

import pytest

from compare_runs import cluster_bootstrap_ci, compare, format_table, mcnemar_exact
from splits import Split


def placement(depth):
    return {"static_depth": -1, "token_depth": depth, "depth": float(depth), "context_length_wo_needle": 1000}


def write_result(run_dir, metrics, test="0401_T01_C02_onehop", haystack="rand_book_1", needle=None, searches=None,
                 depths=None):
    """One result file in the layout run_tests.py writes: <run>/CL1K/<test>/<model>_book_<test>_<haystack>_CL1000.json"""
    depths = depths or list(range(len(metrics)))
    results = []
    for i, metric in enumerate(metrics):
        res = {"metric": metric, "placement_metadata": placement(depths[i])}
        if needle is not None:
            res["rag"] = {"needle_retrieved": needle[i], "n_searches": searches[i]}
        results.append(res)
    path = run_dir / "CL1K" / test / f"m_book_{test}_{haystack}_CL1000.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"context_length": 1000, "test_name": test, "haystack_path": f"data/{haystack}.txt",
                                "document_depth_percent_min": 0, "document_depth_percent_max": 100,
                                "document_depth_percent_intervals": 26, "results": results}))


def test_counts_gained_and_lost(tmp_path):
    write_result(tmp_path / "base", [1, 0, 0, 1], needle=[True, False, False, True], searches=[1, 2, 3, 2])
    write_result(tmp_path / "new", [1, 1, 0, 0], needle=[True, True, True, False], searches=[2, 2, 2, 2])
    row = compare(str(tmp_path / "base"), str(tmp_path / "new"))[1000]
    assert row["n_paired"] == 4 and row["gained"] == 1 and row["lost"] == 1
    assert row["base_acc"] == row["new_acc"] == 50.0
    assert row["base_needle"] == 50.0 and row["new_needle"] == 75.0
    assert row["base_searches"] == 2.0 and row["new_searches"] == 2.0
    assert row["mcnemar_p"] == 1.0


def test_runs_without_rag_have_no_needle_or_search_numbers(tmp_path):
    write_result(tmp_path / "base", [1, 0])
    write_result(tmp_path / "new", [1, 1], needle=[True, True], searches=[1, 1])
    row = compare(str(tmp_path / "base"), str(tmp_path / "new"))[1000]
    assert row["base_needle"] is None and row["base_searches"] is None and row["new_needle"] == 100.0


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    assert mcnemar_exact(5, 5) == 1.0


def test_unpaired_files_are_counted_not_dropped_silently(tmp_path):
    write_result(tmp_path / "base", [1, 0])
    write_result(tmp_path / "new", [1, 1])
    write_result(tmp_path / "new", [1, 1], haystack="rand_book_2")
    row = compare(str(tmp_path / "base"), str(tmp_path / "new"))[1000]
    assert row["n_paired"] == 2 and row["unpaired_base"] == 0 and row["unpaired_new"] == 1


def test_mismatched_placements_raise(tmp_path):
    write_result(tmp_path / "base", [1, 0], depths=[0, 50])
    write_result(tmp_path / "new", [1, 0], depths=[0, 50])
    path = next((tmp_path / "new").rglob("*.json"))
    data = json.loads(path.read_text())
    data["results"][1]["placement_metadata"]["token_depth"] = 51
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        compare(str(tmp_path / "base"), str(tmp_path / "new"))


def test_sampled_run_pairs_with_a_full_run(tmp_path):
    write_result(tmp_path / "base", [1, 0, 1, 0], depths=[0, 25, 50, 75])
    write_result(tmp_path / "new", [1, 1], depths=[25, 75])
    row = compare(str(tmp_path / "base"), str(tmp_path / "new"))[1000]
    assert row["n_paired"] == 2 and row["gained"] == 2
    assert row["unmatched_base"] == 2 and row["unmatched_new"] == 0
    assert row["unpaired_base"] == 0 and row["unpaired_new"] == 0


def test_different_selected_character_at_one_depth_raises(tmp_path):
    write_result(tmp_path / "base", [1], depths=[0])
    write_result(tmp_path / "new", [1], depths=[0])
    path = next((tmp_path / "new").rglob("*.json"))
    data = json.loads(path.read_text())
    data["results"][0]["selected_character"] = "Ann"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        compare(str(tmp_path / "base"), str(tmp_path / "new"))


def test_two_results_at_one_depth_in_a_file_raise(tmp_path):
    write_result(tmp_path / "base", [1, 0], depths=[5, 5])
    write_result(tmp_path / "new", [1, 0], depths=[5, 6])
    with pytest.raises(ValueError):
        compare(str(tmp_path / "base"), str(tmp_path / "new"))


def pair(base, new):
    return {"metric": base}, {"metric": new}


def test_cluster_bootstrap_ci():
    same = {f"f{i}": [pair(i % 2, i % 2), pair(1, 1)] for i in range(5)}
    assert cluster_bootstrap_ci(same) == (0.0, 0.0)
    better = {f"f{i}": [pair(0, 1)] * 3 for i in range(5)}
    assert cluster_bootstrap_ci(better) == (100.0, 100.0)


def test_cluster_bootstrap_ci_is_deterministic_and_leaves_numpy_global_state_alone():
    import numpy as np
    groups = {f"f{i}": [pair(0, i % 2), pair(1, 1)] for i in range(8)}
    np.random.seed(7)
    expected_next = np.random.random()
    np.random.seed(7)
    first = cluster_bootstrap_ci(groups, n_boot=200)
    assert np.random.random() == expected_next
    assert cluster_bootstrap_ci(groups, n_boot=200) == first
    assert first[0] < first[1]


def test_table_shows_the_interval_and_unmatched_requests(tmp_path):
    write_result(tmp_path / "base", [0, 0, 0, 0], depths=[0, 1, 2, 3])
    write_result(tmp_path / "new", [1, 1], depths=[0, 1])
    write_result(tmp_path / "base", [0, 1], haystack="rand_book_2", depths=[0, 1])
    write_result(tmp_path / "new", [1, 1], haystack="rand_book_2", depths=[0, 1])
    rows = compare(str(tmp_path / "base"), str(tmp_path / "new"))
    assert rows[1000]["diff_ci"] is not None
    table = format_table(rows)
    assert "| 95% CI of Δ | Unmatched requests (base / new) | Names seen only in memory (base / new) |" in table
    assert table.splitlines()[2].endswith("| 0 / 0 | [+50.0, +100.0] | 2 / 0 | – / – |")


def test_row_without_pairs_has_no_interval(tmp_path):
    write_result(tmp_path / "base", [1], depths=[0])
    write_result(tmp_path / "new", [1], depths=[9])
    row = compare(str(tmp_path / "base"), str(tmp_path / "new"))[1000]
    assert row["n_paired"] == 0 and row["diff_ci"] is None
    assert "| – |" in format_table({1000: row})


def test_table_has_a_pooled_row_over_the_chosen_lengths(tmp_path):
    write_result(tmp_path / "base", [0] * 10)
    write_result(tmp_path / "new", [1] * 10)
    table = format_table(compare(str(tmp_path / "base"), str(tmp_path / "new")), pool=[1000])
    assert "| 1K | 10 | 0.0 | 100.0 | +100.0 | 10 | 0 | 0.002 |" in table
    assert "| Pooled 1K | 10 | 0.0 | 100.0 | +100.0 | 10 | 0 | 0.002 |" in table


def test_file_level_sign_test_counts_each_result_file_once(tmp_path):
    # Requests of one file share the test and haystack, so they are not independent: one file with 10 gains
    # is one better file, not 10 independent wins
    write_result(tmp_path / "base", [0] * 10, haystack="rand_book_1")
    write_result(tmp_path / "new", [1] * 10, haystack="rand_book_1")
    write_result(tmp_path / "base", [1, 1, 0], haystack="rand_book_2")
    write_result(tmp_path / "new", [0, 0, 1], haystack="rand_book_2")
    write_result(tmp_path / "base", [1, 0], haystack="rand_book_3")
    write_result(tmp_path / "new", [0, 1], haystack="rand_book_3")
    rows = compare(str(tmp_path / "base"), str(tmp_path / "new"))
    row = rows[1000]
    assert row["gained"] == 12 and row["lost"] == 3
    assert row["files_better"] == 1 and row["files_worse"] == 1
    assert row["file_p"] == 1.0
    assert "| 12 | 3 | 0.035 | 1 / 1 (1.000) |" in format_table(rows)


# ---------------------------------------------------------------- names seen only in the memory

@pytest.fixture
def make_memory_runs(make_tester, fake_embedder, search_model, tmp_path):
    """A factory of a memory-tool run without a memory and one with, over the same placements, as run_tests.py writes
    them; its keyword arguments shape the fold (see `write_fold`)."""
    from conftest import MEMORY_TEST, SEARCH_RAG, write_memory
    import dataclasses

    def make(**fold):
        write_memory(tmp_path / "memory", **fold)
        model, _ = search_model
        make_tester(str(tmp_path / "base" / "CL1K" / MEMORY_TEST), rag=SEARCH_RAG, search_model=model, test_name=MEMORY_TEST).evaluate()
        rag = dataclasses.replace(SEARCH_RAG, memory=str(tmp_path / "memory"))
        make_tester(str(tmp_path / "new" / "CL1K" / MEMORY_TEST), rag=rag, search_model=model, test_name=MEMORY_TEST).evaluate()
        return tmp_path / "base", tmp_path / "new"
    return make


@pytest.fixture
def memory_runs(make_memory_runs):
    """The runs over a fold whose insight names Yuki, so the model was shown that name."""
    return make_memory_runs(insight_note=" Yuki knows.")


def rewrite_results(run_dir, change):
    (path,) = run_dir.rglob("*.json")
    data = json.loads(path.read_text())
    for res in data["results"]:
        change(res)
    path.write_text(json.dumps(data))
    return data


def test_memory_name_answers_counts_names_seen_only_in_memory(memory_runs):
    base_dir, new_dir = memory_runs

    def answer_yuki(res):   # a wrong answer for the placements whose character is someone else
        res["response"], res["metric"] = "Yuki", int(res["selected_character"] == "Yuki")

    rewrite_results(base_dir, answer_yuki)
    data = rewrite_results(new_dir, answer_yuki)
    others = [res for res in data["results"] if res["selected_character"] != "Yuki"]
    assert others and len(others) < len(data["results"])   # the test needs both kinds of placement
    row = compare(str(base_dir), str(new_dir))[200]
    # Yuki is in the fold's raw traces, and in no passage of an episode whose needle names someone else.
    # The base run has no memory, so there is nothing to count.
    assert row["base_names"] is None and row["new_names"] == len(others)
    assert format_table({200: row}).splitlines()[2].endswith(f"| – / {len(others)} |")


def test_a_name_in_a_retrieved_passage_is_not_counted(memory_runs):
    base_dir, new_dir = memory_runs
    # Every answer is wrong and names the character the needle holds (so a passage holds it too): none comes from memory
    data = rewrite_results(new_dir, lambda res: res.update(response=res["selected_character"], metric=0))
    assert all(res["rag"]["needle_retrieved"] for res in data["results"])
    assert compare(str(base_dir), str(new_dir))[200]["new_names"] == 0


def test_a_name_that_is_not_in_the_memory_is_not_counted(memory_runs):
    base_dir, new_dir = memory_runs
    rewrite_results(new_dir, lambda res: res.update(response="Stuart", metric=0))   # only Yuki is in the fold's files
    assert compare(str(base_dir), str(new_dir))[200]["new_names"] == 0


def test_names_are_whole_words(memory_runs):
    base_dir, new_dir = memory_runs
    rewrite_results(new_dir, lambda res: res.update(response="Yukimura", metric=0))
    assert compare(str(base_dir), str(new_dir))[200]["new_names"] == 0


def test_a_rebuilt_haystack_with_another_chunk_count_is_refused(memory_runs):
    base_dir, new_dir = memory_runs

    def change(res):
        res["response"], res["metric"] = "Yuki", 0
        res["rag"]["n_chunks"] += 1

    rewrite_results(new_dir, change)
    with pytest.raises(ValueError, match="n_chunks"):
        compare(str(base_dir), str(new_dir))


def test_runs_without_a_memory_need_no_books_or_tokenizer(tmp_path, monkeypatch):
    import builtins
    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name in ("traces", "async_api_connector", "data.book_haystack"):
            raise AssertionError(f"imported {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    write_result(tmp_path / "base", [1, 0])
    write_result(tmp_path / "new", [1, 1])
    row = compare(str(tmp_path / "base"), str(tmp_path / "new"))[1000]
    assert row["base_names"] is None and row["new_names"] is None


def test_the_haystack_dir_replaces_the_logged_haystack_path(memory_runs, tmp_path):
    base_dir, new_dir = memory_runs
    rewrite_results(new_dir, lambda res: res.update(response="Yuki", metric=0))
    (tmp_path / "books").mkdir()
    (tmp_path / "books" / "book.txt").write_text((tmp_path / "book.txt").read_text())
    (tmp_path / "book.txt").unlink()   # the logged path no longer exists
    with pytest.raises(FileNotFoundError):
        compare(str(base_dir), str(new_dir))
    assert compare(str(base_dir), str(new_dir), haystack_dir=str(tmp_path / "books"))[200]["new_names"] > 0


def answer_yuki_wrongly(run_dir, memory_mode=None):
    """Every answer of the run is wrong and names Yuki, who is in a passage only when the needle holds Yuki. Returns the
    number of answers whose needle holds someone else; with `memory_mode`, the run is logged as made in that mode."""
    (path,) = run_dir.rglob("*.json")
    data = json.loads(path.read_text())
    for res in data["results"]:
        res["response"], res["metric"] = "Yuki", 0
    if memory_mode:
        data["rag"]["memory_mode"] = memory_mode
    path.write_text(json.dumps(data))
    others = sum(res["selected_character"] != "Yuki" for res in data["results"])
    assert others   # the test needs a placement for Yuki to be named by guessing
    return others


@pytest.mark.parametrize("fold", [dict(raw_answer="Yuki", insight_note=""), dict(compilation_note=" Yuki found it.")],
                         ids=["raw", "compilation"])
def test_insights_mode_ignores_names_only_in_the_raw_or_compilation_files(make_memory_runs, fold):
    base_dir, new_dir = make_memory_runs(**fold)   # a setup C model never sees these files
    answer_yuki_wrongly(new_dir)
    assert compare(str(base_dir), str(new_dir))[200]["new_names"] == 0


def test_insights_mode_counts_a_name_in_an_insight(make_memory_runs):
    base_dir, new_dir = make_memory_runs(raw_answer="Stuart", insight_note=" Yuki knows.")
    n = answer_yuki_wrongly(new_dir)
    assert compare(str(base_dir), str(new_dir))[200]["new_names"] == n


def test_insights_mode_counts_a_name_in_the_tests_recommended_runs(make_memory_runs):
    base_dir, new_dir = make_memory_runs(raw_answer="Stuart", question="Which character, such as Yuki, has been to Dresden?")
    n = answer_yuki_wrongly(new_dir)
    assert compare(str(base_dir), str(new_dir))[200]["new_names"] == n


def test_wikitrace_mode_counts_a_name_only_in_a_raw_file(make_memory_runs):
    base_dir, new_dir = make_memory_runs(raw_answer="Yuki")   # the model may read the raw traces in this mode
    n = answer_yuki_wrongly(new_dir, memory_mode="wikitrace")
    assert compare(str(base_dir), str(new_dir))[200]["new_names"] == n


def test_compare_runs_split_restricts_pairs(tmp_path):
    depths = [0.0, 0.04, 0.08, 0.12]   # grid indices 0, 1, 2, 3
    write_result(tmp_path / "base", [1, 0, 1, 0], depths=depths)
    write_result(tmp_path / "new", [1, 1, 1, 1], depths=depths)
    split = Split(name="s", sha256="x", n_depths=26, test={"0401_T01_C02_onehop": {"rand_book_1.txt": [1, 3]}})
    row = compare(str(tmp_path / "base"), str(tmp_path / "new"), split=split)[1000]
    assert row["n_paired"] == 2 and row["gained"] == 2
