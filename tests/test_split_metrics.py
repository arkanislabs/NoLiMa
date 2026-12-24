import copy

from gather_results import build_report, summarize_models, summarize_runs
from split_metrics import filter_to_test
from splits import Split

SPLIT = Split(name="s", sha256="x", n_depths=26, test={"t": {"h.txt": [0, 2]}})


def depth(i):
    return round(i / 25, 2)


def data_for(run="r", length=1000, test="t", haystack="h.txt", metrics=(1, 0, 1, 0), source=None):
    data = {"model_name": "m", "test_name": test, "context_length": length, "haystack_path": f"data/{haystack}",
            "result_dir": f"./results/{run}/CL{length}/{test}", "document_depth_percent_min": 0,
            "document_depth_percent_max": 100, "document_depth_percent_intervals": 26,
            "results": [{"metric": m, "prompt_tokens": 1, "completion_tokens": 1, "finish_reason": "stop", "cost": 0.0,
                         "placement_metadata": {"depth": depth(i)}} for i, m in enumerate(metrics)]}
    if source:
        data["rag"] = {"mode": "tool", "memory_source": source}
    return data


def test_filter_to_test_keeps_only_test_depths():
    loaded = [("a.json", data_for(metrics=(1, 0, 1, 0)))]
    before = copy.deepcopy(loaded)
    [(path, data)] = filter_to_test(loaded, SPLIT)
    assert path == "a.json"
    assert [res["placement_metadata"]["depth"] for res in data["results"]] == [depth(0), depth(2)]
    assert loaded == before   # the input is not mutated


def test_filter_to_test_drops_files_outside_the_split():
    loaded = [("a.json", data_for(test="other")), ("b.json", data_for(haystack="other.txt")),
              ("c.json", data_for())]
    off_grid = data_for()
    off_grid["results"][1]["placement_metadata"]["depth"] = 0.5   # between grid depths
    loaded.append(("d.json", off_grid))
    train_only = data_for()
    train_only["results"] = train_only["results"][1:2]   # no test depth left
    loaded.append(("e.json", train_only))
    assert [path for path, _ in filter_to_test(loaded, SPLIT)] == ["c.json"]


def test_report_has_a_test_split_section_with_every_run():
    loaded = [("a.json", data_for(run="r1")), ("b.json", data_for(run="r2", metrics=(1, 1, 1, 1)))]
    report = build_report(summarize_runs(loaded), summarize_models(loaded), ["results"],
                          test_summaries=summarize_runs(filter_to_test(loaded, SPLIT)), split=SPLIT)
    assert "## Summary (all depths)" in report
    section = report.split("## Test split (2 of 26 depths, s)")[1].split("## Cost by model")[0]
    assert "`r1`" in section and "`r2`" in section
    assert report.index("## Summary (all depths)") < report.index("## Test split") < report.index("## Cost by model")


def memory_loaded(own_250=False):
    source = "src"
    loaded = [("s250.json", data_for(run=source, length=250, metrics=(1, 1, 1, 1))),
              ("s500.json", data_for(run=source, length=500, metrics=(1, 0, 1, 0))),
              ("s1k.json", data_for(run=source, length=1000, metrics=(1, 1, 1, 1))),
              ("m1k.json", data_for(run="mem", length=1000, metrics=(0, 0, 1, 1), source=source)),
              ("m2k.json", data_for(run="mem", length=2000, metrics=(0, 0, 1, 1), source=source))]
    if own_250:
        loaded.append(("m250.json", data_for(run="mem", length=250, metrics=(0, 0, 0, 0), source=source)))
    return loaded


def test_memory_run_borrows_only_250_and_500_from_its_source():
    summaries = summarize_runs(memory_loaded())
    mem = summaries["mem"]
    assert mem["base"] == 1.0   # the source's 250 (100%), not its own 1K (50%) and not the source's 1K
    assert mem["base_from"] == "src" and mem["base_lengths_present"] == [250, 500, 1000]
    # the source's 1K would not change the best here; show that it is ignored when the 250 / 500 are weaker
    loaded = [(p, d) for p, d in memory_loaded() if p != "s250.json"]
    assert summarize_runs(loaded)["mem"]["base"] == 0.5   # the source's 500 (50%) vs own 1K (50%), not the source's 1K (100%)
    assert summaries["src"]["base_from"] is None


def test_a_run_with_its_own_250_does_not_borrow():
    mem = summarize_runs(memory_loaded(own_250=True))["mem"]
    assert mem["base_from"] is None and mem["base"] == 0.5 and mem["base_lengths_present"] == [250, 1000]


def test_a_memory_run_borrows_only_for_its_own_tests():
    loaded = [("a250.json", data_for(run="src", length=250, test="t", metrics=(1, 1, 1, 1))),
              ("b250.json", data_for(run="src", length=250, test="u", metrics=(0, 0, 0, 0))),
              ("m1k.json", data_for(run="mem", length=1000, test="t", metrics=(1, 0, 0, 0), source="src"))]
    mem = summarize_runs(loaded)["mem"]
    assert mem["base"] == 1.0   # test t only: not averaged with the source's test u


def test_filter_to_test_drops_files_with_another_depth_grid():
    short = data_for(metrics=(1, 0, 1))
    short["document_depth_percent_intervals"] = 3   # indices 0-2 would match the 26-depth test set
    for res, d in zip(short["results"], (0.0, 0.5, 1.0)):
        res["placement_metadata"]["depth"] = d
    assert filter_to_test([("smoke.json", short), ("c.json", data_for())], SPLIT)[0][0] == "c.json"
    assert [path for path, _ in filter_to_test([("smoke.json", short)], SPLIT)] == []


def test_report_notes_that_split_runs_cover_test_depths_only_and_that_split_costs_are_partial():
    plain = data_for(run="r1")
    on_split = data_for(run="r2")
    on_split["split"] = {"name": "s", "sha256": "x", "part": "test"}
    for loaded, expect_note in (([("a.json", plain)], False), ([("a.json", plain), ("b.json", on_split)], True)):
        report = build_report(summarize_runs(loaded), summarize_models(loaded), ["results"],
                              test_summaries=summarize_runs(filter_to_test(loaded, SPLIT)), split=SPLIT)
        note = "Rows of split runs (`r2`) cover their test depths only"
        assert (note in report) == expect_note
        assert report.index("## Summary (all depths)") < report.find(note, 0) < report.index("## Test split") if expect_note else True
        assert "cost column counts only the requests kept here" in report
