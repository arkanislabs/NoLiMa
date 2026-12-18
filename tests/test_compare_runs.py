import json

import pytest

from compare_runs import cluster_bootstrap_ci, compare, format_table, mcnemar_exact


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
    path.write_text(json.dumps({"context_length": 1000, "results": results}))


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
    assert "| 95% CI of Δ | Unmatched requests (base / new) |" in table
    assert table.splitlines()[2].endswith("| 0 / 0 | [+50.0, +100.0] | 2 / 0 |")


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
