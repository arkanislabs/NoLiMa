import json
import os
import zlib

import numpy as np
import pytest

import splits
from splits import Split, depth_index, load_split, make_split, test_names as names_of

ROOT = os.path.join(os.path.dirname(__file__), "..")
HAYSTACKS = [f"rand_book_{i}.txt" for i in range(1, 6)]


def real_needle_set():
    with open(os.path.join(ROOT, "data", "needlesets", "needle_set.json")) as file:
        return json.load(file)


def test_test_names_match_run_tests():
    names = names_of(real_needle_set())
    assert len(names) == 58 and len(set(names)) == 58
    assert "0401Inv_T15_C02_onehop" in names
    assert "0409_T09_C02_onehop" in names
    # question types are the outer loop, tests the inner one, as in run_tests.main
    needle = [{"id": "01", "questions": {"a": "", "b": ""}, "tests": {"T1": {}, "T2": {}}}]
    assert names_of(needle) == ["01_T1_a", "01_T2_a", "01_T1_b", "01_T2_b"]


def test_split_draws_10_of_26_per_test_and_haystack():
    names = names_of(real_needle_set())
    split = make_split(names, HAYSTACKS)
    assert split["name"] == "depth10_seed0"
    assert set(split["test"]) == set(names)
    for per_haystack in split["test"].values():
        assert set(per_haystack) == set(HAYSTACKS)
        for indices in per_haystack.values():
            assert indices == sorted(set(indices)) and len(indices) == 10
            assert all(0 <= i < 26 for i in indices)


def test_split_uses_the_documented_draw():
    split = make_split(["t"], ["h.txt"])
    rng = np.random.default_rng([0, zlib.crc32(b"t"), zlib.crc32(b"h.txt")])
    assert split["test"]["t"]["h.txt"] == sorted(int(i) for i in rng.choice(26, 10, replace=False))


def test_split_is_deterministic_and_independent_of_order():
    names = names_of(real_needle_set())
    assert make_split(names, HAYSTACKS) == make_split(names[::-1], HAYSTACKS[::-1])


def test_split_does_not_touch_the_global_numpy_state():
    np.random.seed(123)
    before = np.random.get_state()[1].copy()
    make_split(["t"], ["h.txt"])
    assert (np.random.get_state()[1] == before).all()


def test_load_split_hash_and_lookups(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps(make_split(["t"], ["h.txt"])))
    split = load_split(str(path))
    assert isinstance(split, Split) and split.name == "depth10_seed0" and split.n_depths == 26
    import hashlib
    assert split.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    depths = split.test_depths("t", "h.txt")
    assert len(depths) == 10
    inside, outside = next(iter(depths)), next(i for i in range(26) if i not in depths)
    assert split.is_test("t", "h.txt", inside) and not split.is_test("t", "h.txt", outside)
    with pytest.raises(KeyError, match="t.*other.txt|other.txt.*t"):
        split.test_depths("t", "other.txt")
    with pytest.raises(KeyError):
        split.is_test("nope", "h.txt", 0)


def test_depth_index_maps_float_depths():
    data = {"document_depth_percent_min": 0, "document_depth_percent_max": 100, "document_depth_percent_intervals": 26}
    assert depth_index(data, {"placement_metadata": {"depth": 0.12}}) == 3
    assert depth_index(data, {"placement_metadata": {"depth": 1.0}}) == 25
    with pytest.raises(ValueError):
        depth_index(data, {"placement_metadata": {"depth": 0.13}})
    one = {"document_depth_percent_min": 0, "document_depth_percent_max": 0, "document_depth_percent_intervals": 2}
    with pytest.raises(ValueError):
        depth_index(one, {"placement_metadata": {"depth": 0.0}})


def test_usable_for_memory_needs_turns_and_no_whole_text_fallback():
    from splits import usable_for_memory
    assert usable_for_memory({"turns": [{"request_hash": "h"}], "rag": {"mode": "tool"}})
    assert usable_for_memory({"turns": [{"request_hash": "h"}], "rag": None})
    assert not usable_for_memory({"turns": [], "rag": {"mode": "tool"}})
    assert not usable_for_memory({"turns": [{"request_hash": "h"}], "rag": {"fallback": "whole_text"}})


def test_make_split_source_table_tolerates_a_result_without_rag(tmp_path):
    from make_split import source_table
    data = {"test_name": "t", "haystack_path": "../h/b.txt", "context_length": 1000, "document_depth_percent_min": 0,
            "document_depth_percent_max": 100, "document_depth_percent_intervals": 26,
            "results": [{"metric": 0, "turns": [{}], "rag": None, "placement_metadata": {"depth": 0.04}},
                        {"metric": 1, "turns": [{}], "rag": None, "placement_metadata": {"depth": 0.0}}]}
    (tmp_path / "r.json").write_text(json.dumps(data))
    split = {"test": {"t": {"b.txt": [0]}}}
    assert source_table(split, str(tmp_path)) == [(1000, 1, 1.0, 0)]
