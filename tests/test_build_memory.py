import asyncio
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

import build_memory
from build_memory import CompilationError, build, build_memory_root, compile_step, recommend, select_steps
from request_cache import RequestCache, request_key
from splits import Split
from wikitrace.store import Step, family, load_corpus

TRACE = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"},
         {"role": "assistant", "content": "Yuki"}]


def write_result(root, test, haystack, length, outcomes, fallback_at=(), no_turns_at=()):
    """A result file of one test, haystack and length: one episode per outcome (1 or 0), episode i at depth index i of
    a 26-depth grid (stored as a float, as the runner does)."""
    results = []
    for i, metric in enumerate(outcomes):
        results.append({"metric": metric, "selected_character": "Yuki",
                        "placement_metadata": {"depth": round(i * 0.04, 2)},
                        "turns": [] if i in no_turns_at else [{"request_hash": f"h{i}"}],
                        "rag": {"fallback": "whole_text"} if i in fallback_at else {"mode": "tool"}})
    folder = Path(root) / f"CL{length // 1000}K" / test
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"m_{haystack}_CL{length}.json").write_text(json.dumps({
        "test_name": test, "retrieval_question": f"Which character has been to {test}?", "context_length": length,
        "haystack_path": f"../data/haystack/{haystack}.txt", "document_depth_percent_min": 0.0,
        "document_depth_percent_max": 100.0, "document_depth_percent_intervals": 26, "results": results}))


def compilation(outcome=True, n_insights=2):
    key = "key_decisions" if outcome else "failure_causes"
    return {"title": "A case", "description": "One sentence.",
            key: [{"decision": "searched the place", "support": "found the passage"}],
            "candidate_insights": [{"title": f"Insight {n}", "guideline": "Search the exact words.",
                                    "applicability": "Always."} for n in range(n_insights)]}


class FakeConnector:
    """Answers each compile request with `reply`, or a function of the user message; records the calls."""
    model_config = {"max_tokens": 8192, "temperature": 0.0, "top_p": 1.0}
    encode = decode = staticmethod(lambda text: text)

    def __init__(self, reply=None):
        self.reply = reply
        self.calls = []

    async def generate_response(self, system_prompt, user_prompt, max_tokens=100, temperature=0.0, top_p=1.0,
                                add_default_system_prompt=True):
        self.calls.append({"system": system_prompt, "user": user_prompt, "default": add_default_system_prompt,
                           "max_tokens": max_tokens})
        reply = self.reply(user_prompt) if callable(self.reply) else self.reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return {"response": text, "finish_reason": "stop", "cost": 0.001, "request_cache_hit": False,
                "request_hash": f"hash{len(self.calls)}"}


async def fake_embed(texts):
    """Vectors that put questions mentioning the same word close together."""
    words = ["a", "b", "c", "d"]
    return np.array([[float(w in t) + 0.01 for w in words] for t in texts]), {"cost": None}


def step(step_id="step-0001", test="0401Inv_T01_C02_onehop", outcome=True):
    return Step(step_id, test, family(test), f"Which character has been to {test}?", outcome, 4000, "x.json", 0)


# ---------------------------------------------------------------- select_steps

def test_select_steps_balances_outcomes_and_skips_fallbacks(tmp_path):
    write_result(tmp_path, "0401Inv_T01_C02_onehop", "book_1", 4000, [1, 1, 1, 0], fallback_at=(3,))
    write_result(tmp_path, "0401Inv_T01_C02_onehop", "book_1", 16000, [0, 0, 1, 0], no_turns_at=(2,))
    write_result(tmp_path, "0401Inv_T01_C02_onehop", "book_1", 8000, [0, 0])   # a length that was not asked for
    steps = select_steps(str(tmp_path), [4000, 16000], per_test=2, seed=0)
    assert sorted(s.outcome for s in steps) == [False, True]
    assert {s.length for s in steps} == {4000, 16000}
    assert all(s.index not in (3,) or s.length == 16000 for s in steps)
    assert [s.step_id for s in steps] == ["step-0001", "step-0002"]
    assert all(s.source.endswith(".json") and not Path(s.source).is_absolute() for s in steps)
    assert all(s.family == "0401" and s.question == f"Which character has been to {s.test_name}?" for s in steps)


def test_select_steps_takes_what_exists_when_one_outcome_is_missing(tmp_path):
    write_result(tmp_path, "0402Inv_T01_C02_onehop", "book_1", 4000, [1, 1, 1])
    steps = select_steps(str(tmp_path), [4000], per_test=2, seed=0)
    assert [s.outcome for s in steps] == [True, True]


def test_select_steps_is_deterministic_and_each_test_is_independent(tmp_path):
    for test in ("0401Inv_T01_C02_onehop", "0402Inv_T02_C02_onehop"):
        for haystack in ("book_1", "book_2"):
            for length in (4000, 16000):
                write_result(tmp_path, test, haystack, length, [1, 0, 1, 0, 1, 0])
    first = select_steps(str(tmp_path), [4000, 16000], per_test=4, seed=3)
    assert select_steps(str(tmp_path), [4000, 16000], per_test=4, seed=3) == first
    write_result(tmp_path, "0401Inv_T00_C02_onehop", "book_1", 4000, [1, 0, 1, 0])
    again = select_steps(str(tmp_path), [4000, 16000], per_test=4, seed=3)
    pick = lambda steps, test: [(s.source, s.index) for s in steps if s.test_name == test]
    assert pick(again, "0402Inv_T02_C02_onehop") == pick(first, "0402Inv_T02_C02_onehop")
    assert pick(again, "0401Inv_T01_C02_onehop") == pick(first, "0401Inv_T01_C02_onehop")


def test_select_steps_does_not_tie_outcome_to_length(tmp_path):
    for n in range(12):
        for length in (4000, 16000):
            write_result(tmp_path, f"0401Inv_T{n:02d}_C02_onehop", "book_1", length, [1, 0])
    steps = select_steps(str(tmp_path), [4000, 16000], per_test=2, seed=0)
    assert all({s.length for s in steps if s.test_name == t} == {4000, 16000} for t in {s.test_name for s in steps})
    assert {s.length for s in steps if s.outcome} == {4000, 16000}


# ---------------------------------------------------------------- compile_step

def run(coro):
    return asyncio.run(coro)


def test_compile_step_returns_the_compilation_and_passes_the_compiler_system_prompt():
    connector = FakeConnector(compilation())
    result = run(compile_step(step(), TRACE, connector))
    assert result["title"] == "A case" and len(result["candidate_insights"]) == 2
    (call,) = connector.calls
    assert call["default"] is False and call["max_tokens"] == 8192
    assert "expert in answering questions about a book" in call["system"]


def test_compiler_system_prompt_reaches_the_request(make_connector, tmp_path, monkeypatch):
    connector = make_connector(RequestCache(str(tmp_path / "cache")))
    connector.model_config.update(max_tokens=50, temperature=0.0, top_p=1.0)
    sent = []

    async def send(request):
        sent.append(request)
        return {"response": json.dumps(compilation()), "finish_reason": "stop"}

    monkeypatch.setattr(connector, "_send", send)
    run(compile_step(step(), TRACE, connector))
    assert sent[0]["messages"][0]["role"] == "system"
    assert "expert in answering questions about a book" in sent[0]["messages"][0]["content"]
    assert sent[0]["max_tokens"] == 50


def test_compile_step_tolerates_a_json_fence_only():
    fenced = "```json\n" + json.dumps(compilation()) + "\n```"
    assert run(compile_step(step(), TRACE, FakeConnector(fenced)))["title"] == "A case"
    with pytest.raises(CompilationError):
        run(compile_step(step(), TRACE, FakeConnector("Here it is: " + json.dumps(compilation()))))


def test_more_than_three_insights_are_cut_to_three():
    result = run(compile_step(step(), TRACE, FakeConnector(compilation(n_insights=5))))
    assert [i["title"] for i in result["candidate_insights"]] == ["Insight 0", "Insight 1", "Insight 2"]


def test_unparsable_compiler_output_raises_with_the_step():
    with pytest.raises(CompilationError, match=r"step-0007.*hash1"):
        run(compile_step(step("step-0007"), TRACE, FakeConnector("not json at all")))


@pytest.mark.parametrize("break_it", [
    lambda c: c.pop("title"),
    lambda c: c.update(description=" "),
    lambda c: c.pop("key_decisions"),
    lambda c: c.update(key_decisions=[{"decision": "x"}]),
    lambda c: c.pop("candidate_insights"),
    lambda c: c["candidate_insights"][0].update(guideline=""),
    lambda c: c["candidate_insights"][0].update(applicability=3),
])
def test_incomplete_compilations_raise(break_it):
    broken = compilation()
    break_it(broken)
    with pytest.raises(CompilationError, match="step-0001"):
        run(compile_step(step(), TRACE, FakeConnector(broken)))


def test_a_failed_run_needs_failure_causes():
    with pytest.raises(CompilationError):
        run(compile_step(step(outcome=False), TRACE, FakeConnector(compilation(outcome=True))))
    assert run(compile_step(step(outcome=False), TRACE, FakeConnector(compilation(outcome=False))))["failure_causes"]


def test_a_reply_cut_off_by_max_tokens_raises():
    class Cut(FakeConnector):
        async def generate_response(self, *args, **kwargs):
            return {**await super().generate_response(*args, **kwargs), "finish_reason": "length"}

    with pytest.raises(CompilationError, match="length"):
        run(compile_step(step(), TRACE, Cut(compilation())))


# ---------------------------------------------------------------- recommend

def test_recommend_returns_the_three_nearest_with_ties_by_step_id():
    steps = [step("step-0004"), step("step-0002"), step("step-0003"), step("step-0001")]
    steps = [Step(s.step_id, s.test_name, s.family, q, s.outcome, 4000, "x", 0)
             for s, q in zip(steps, ["a b", "a", "a", "c"])]
    assert run(recommend("a", steps, fake_embed)) == ["step-0002", "step-0003", "step-0004"]
    assert run(recommend("a", steps[:2], fake_embed)) == ["step-0002", "step-0004"]


# ---------------------------------------------------------------- build

FAMILIES = ["0401", "0402", "0405"]


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "run"
    for fam in FAMILIES:
        for t in (1, 2):
            write_result(root, f"{fam}Inv_T0{t}_C02_onehop", "book_1", 4000, [1, 0])
    (tmp_path / "book_1.txt").write_text("a book")
    return root


@pytest.fixture
def rebuilt(monkeypatch):
    calls = []

    def rebuild(data, i, cache_dir, encode, decode, haystack):
        calls.append((data["test_name"], i, cache_dir))
        return [*TRACE[:2], {"role": "assistant", "content": unique_text(data["test_name"], i)}]

    monkeypatch.setattr(build_memory, "rebuild_trace", rebuild)
    return calls


def unique_text(test, index):
    return f"trace-text-{test}-{index}"


def unique_compilation(user):
    """A compilation that carries the unique text of the trace it was asked about."""
    (marker,) = set(re.findall(r"trace-text-\S+", user))
    return {**compilation(outcome="correct" in user), "title": f"case {marker}"}


def do_build(source, tmp_path, connector, **kwargs):
    options = dict(source_dir=str(source), name="mem", out_dir=str(tmp_path / "out"), lengths=[4000], per_test=2,
                   seed=0, connector=connector, embed=fake_embed, haystack_dir=str(tmp_path),
                   trace_cache_dir=str(tmp_path / "trace_cache"), compiler_meta={"model": "m"})
    options.update(kwargs)
    return run(build(**options))


def test_fold_never_contains_its_own_family(source, tmp_path, rebuilt):
    connector = FakeConnector(unique_compilation)
    folds = do_build(source, tmp_path, connector)
    steps = select_steps(str(source), [4000], per_test=2, seed=0)
    assert sorted(Path(f).name for f in folds) == FAMILIES
    for fold in folds:
        held_out = Path(fold).name
        corpus = load_corpus(fold)
        assert corpus.steps and all(s.family != held_out for s in corpus.steps)
        assert set(corpus.recommendations) == {f"{held_out}Inv_T01_C02_onehop", f"{held_out}Inv_T02_C02_onehop"}
        kept = {s.step_id for s in corpus.steps}
        assert all(set(r) <= kept for r in corpus.recommendations.values())
        assert all(i.source_step in kept for i in corpus.insights)
        gone = [s for s in steps if s.family == held_out]
        forbidden = [s.step_id for s in gone] + [s.test_name for s in gone] + \
                    [unique_text(s.test_name, s.index) for s in gone]
        for path in Path(fold).rglob("*"):
            text = path.relative_to(fold).as_posix()   # file and folder names
            if path.is_file():
                content = path.read_text()
                if path.name == "recommendations.json":   # its keys are the held-out tests, by design
                    content = json.dumps(list(json.loads(content).values()))
                text += "\n" + content
            assert not [f for f in forbidden if f in text], path
        for step in corpus.steps:   # each kept step holds its own trace, not another's
            trace = (Path(fold) / "raw" / step.step_id / "trace.jsonl").read_text()
            assert unique_text(step.test_name, step.index) in trace
            assert f"case {unique_text(step.test_name, step.index)}" in \
                (Path(fold) / "compilation" / f"{step.step_id}.md").read_text()


def test_each_step_is_compiled_once_across_folds(source, tmp_path, rebuilt):
    connector = FakeConnector(lambda user: compilation(outcome="correct" in user))
    folds = do_build(source, tmp_path, connector)
    assert len(connector.calls) == 12 and len(rebuilt) == 12
    # one run has the same id and the same insights in every fold
    by_fold = [{s.step_id: s for s in load_corpus(f).steps} for f in folds]
    assert all(a[k] == b[k] for a in by_fold for b in by_fold for k in a if k in b)
    insights = [{i.insight_id: i for i in load_corpus(f).insights} for f in folds]
    assert all(a[k] == b[k] for a in insights for b in insights for k in a if k in b)


def test_trace_cache_is_only_read_and_meta_has_no_dates_or_paths(source, tmp_path, rebuilt):
    connector = FakeConnector(lambda user: compilation(outcome="correct" in user))
    (fold, *_) = do_build(source, tmp_path, connector)
    assert {cache for _, _, cache in rebuilt} == {str(tmp_path / "trace_cache")}
    assert not (tmp_path / "trace_cache").exists()
    meta = load_corpus(fold).meta
    assert meta["name"] == "mem" and meta["source"] == "run" and meta["lengths"] == [4000]
    assert meta["held_out_family"] == Path(fold).name and meta["compiler"] == {"model": "m"}
    assert str(tmp_path) not in json.dumps(meta)


def test_build_refuses_an_occupied_folder_before_compiling(source, tmp_path, rebuilt):
    taken = tmp_path / "out" / "mem" / "0402"
    taken.mkdir(parents=True)
    (taken / "x").write_text("x")
    connector = FakeConnector(compilation())
    with pytest.raises(FileExistsError, match="0402"):
        do_build(source, tmp_path, connector)
    assert connector.calls == [] and rebuilt == []


def test_failed_compilations_are_raised_after_the_others_finish_and_nothing_is_written(source, tmp_path, rebuilt):
    connector = FakeConnector(lambda user: "garbage" if "0402" in user else compilation(outcome="correct" in user))
    with pytest.raises(CompilationError, match=r"(?s)4 of 12.*step-0005.*step-0008"):
        do_build(source, tmp_path, connector)
    assert len(connector.calls) == 12
    assert not (tmp_path / "out").exists()


def test_an_embedding_failure_on_a_later_fold_leaves_nothing_written(source, tmp_path, rebuilt):
    calls = []

    async def embed(texts):
        calls.append(texts)
        if len(calls) > 2:   # the first fold's two tests succeed, the second fold's first test fails
            raise RuntimeError("embedding down")
        return await fake_embed(texts)

    with pytest.raises(RuntimeError, match="embedding down"):
        do_build(source, tmp_path, FakeConnector(unique_compilation), embed=embed)
    assert not (tmp_path / "out" / "mem").exists() or not any((tmp_path / "out" / "mem").iterdir())


def test_a_test_without_a_usable_episode_raises_before_anything_is_compiled(source, tmp_path, rebuilt):
    write_result(source, "0401Inv_T03_C02_onehop", "book_1", 4000, [1, 0], fallback_at=(0, 1))
    connector = FakeConnector(compilation())
    with pytest.raises(ValueError, match="0401Inv_T03_C02_onehop"):
        do_build(source, tmp_path, connector)
    assert connector.calls == [] and rebuilt == []


def test_a_length_without_a_usable_episode_raises(source, tmp_path, rebuilt):
    write_result(source, "0401Inv_T01_C02_onehop", "book_1", 500, [1, 0], fallback_at=(0, 1))
    with pytest.raises(ValueError, match="500"):
        do_build(source, tmp_path, FakeConnector(compilation()), lengths=[500, 4000])
    assert rebuilt == []


# ---------------------------------------------------------------- one memory per length, from train only

TESTS = [f"{fam}Inv_T0{t}_C02_onehop" for fam in FAMILIES for t in (1, 2)]
TEST_DEPTHS = [0, 1, 2, 3]   # of each test and book; train: depth 4 and up
SPLIT = Split(name="depth4_test", sha256="f" * 64, n_depths=26,
              test={test: {"book_1.txt": TEST_DEPTHS} for test in TESTS})


@pytest.fixture
def split_source(tmp_path):
    """Every test at 1K and 4K: right and wrong at the test depths 0-3, then a right (4) and a wrong (5) train episode."""
    root = tmp_path / "run"
    for test in TESTS:
        for length in (1000, 4000):
            write_result(root, test, "book_1", length, [1, 0, 1, 0, 1, 0])
    (tmp_path / "book_1.txt").write_text("a book")
    return root


def do_build_root(source, tmp_path, connector, **kwargs):
    options = dict(source_dir=str(source), name="mem", out_dir=str(tmp_path / "out"), lengths=[1000, 4000],
                   per_test=2, seed=0, connector=connector, embed=fake_embed, haystack_dir=str(tmp_path),
                   trace_cache_dir=str(tmp_path / "trace_cache"), compiler_meta={"model": "m"}, split=SPLIT)
    options.update(kwargs)
    return run(build_memory_root(**options))


def folds_of(root):
    return sorted(p for p in Path(root).glob("CL*/*") if p.is_dir())


def test_select_steps_with_a_split_drops_the_test_depths(split_source):
    steps = select_steps(str(split_source), [4000], per_test=2, seed=0, split=SPLIT)
    assert len(steps) == 2 * len(TESTS)
    assert {s.index for s in steps} == {4, 5}
    assert all(sorted(s.outcome for s in steps if s.test_name == t) == [False, True] for t in TESTS)


def test_memory_never_holds_a_test_depth(split_source, tmp_path, rebuilt):
    root = do_build_root(split_source, tmp_path, FakeConnector(unique_compilation))
    assert sorted({i for _, i, _ in rebuilt}) == [4, 5]
    for fold in folds_of(root):
        corpus = load_corpus(str(fold))
        assert corpus.steps and all(s.index >= len(TEST_DEPTHS) for s in corpus.steps)
        for path in fold.rglob("*.jsonl"):
            assert not [i for i in TEST_DEPTHS for t in TESTS if unique_text(t, i) in path.read_text()]


def test_each_length_is_built_from_itself_only(split_source, tmp_path, rebuilt):
    connector = FakeConnector(unique_compilation)
    root = do_build_root(split_source, tmp_path, connector)
    assert sorted(p.name for p in Path(root).iterdir()) == ["CL1K", "CL4K", "memory.json"]
    for folder, length in (("CL1K", 1000), ("CL4K", 4000)):
        folds = sorted(p.name for p in (Path(root) / folder).iterdir())
        assert folds == FAMILIES
        for fam in folds:
            corpus = load_corpus(str(Path(root) / folder / fam))
            assert {s.length for s in corpus.steps} == {length}
            assert all(s.source.startswith(f"{folder}/") for s in corpus.steps)
            assert corpus.meta["lengths"] == [length] and corpus.meta["held_out_family"] == fam
        # each length is its own build: its ids start at step-0001
        ids = sorted({s.step_id for fam in folds for s in load_corpus(str(Path(root) / folder / fam)).steps})
        assert ids[0] == "step-0001" and len(ids) == 2 * len(TESTS)
    assert len(connector.calls) == 2 * 2 * len(TESTS)


def test_two_successes_when_a_test_has_no_failure_at_that_length(split_source, tmp_path, rebuilt):
    # wrong only at the test depths of 1K: its train episodes (4, 5) are both right; 4K keeps its wrong train episode
    write_result(split_source, "0401Inv_T01_C02_onehop", "book_1", 1000, [1, 0, 1, 0, 1, 1, 1])
    root = do_build_root(split_source, tmp_path, FakeConnector(unique_compilation))
    manifest = json.loads((Path(root) / "memory.json").read_text())
    assert manifest["lengths"]["1000"]["two_successes"] == ["0401Inv_T01_C02_onehop"]
    assert manifest["lengths"]["4000"]["two_successes"] == []
    steps = [s for s in load_corpus(str(Path(root) / "CL1K" / "0402")).steps if s.test_name == "0401Inv_T01_C02_onehop"]
    assert [s.outcome for s in steps] == [True, True] and {s.length for s in steps} == {1000}


@pytest.mark.parametrize("outcomes, fallback_at", [
    ([1, 0, 1, 0, 1], ()),           # one train episode
    ([1, 0, 1, 0, 1, 0], (5,)),      # two, but one answered from the whole text
    ([1, 0, 1, 0, 0, 0], ()),        # two train episodes, both wrong
])
def test_a_test_without_two_train_episodes_or_any_success_is_refused(split_source, tmp_path, rebuilt, outcomes,
                                                                     fallback_at):
    write_result(split_source, "0402Inv_T02_C02_onehop", "book_1", 4000, outcomes, fallback_at=fallback_at)
    with pytest.raises(ValueError, match=r"(?s)(4000.*0402Inv_T02_C02_onehop|0402Inv_T02_C02_onehop.*4000)"):
        select_steps(str(split_source), [4000], per_test=2, seed=0, split=SPLIT)
    connector = FakeConnector(unique_compilation)
    with pytest.raises(ValueError, match="0402Inv_T02_C02_onehop"):
        do_build_root(split_source, tmp_path, connector)
    assert connector.calls == [] and rebuilt == [] and not (tmp_path / "out").exists()


def test_memory_json_records_split_source_and_fold_fingerprints(split_source, tmp_path, rebuilt):
    root = do_build_root(split_source, tmp_path, FakeConnector(unique_compilation))
    assert root == str(tmp_path / "out" / "mem")
    manifest = json.loads((Path(root) / "memory.json").read_text())
    assert manifest["name"] == "mem" and manifest["source"] == "run"
    assert manifest["split"] == {"name": "depth4_test", "sha256": "f" * 64}
    assert manifest["per_test"] == 2 and manifest["seed"] == 0 and manifest["compiler"] == {"model": "m"}
    assert manifest["port_commit"] == build_memory.PORT_COMMIT
    assert sorted(manifest["lengths"]) == ["1000", "4000"]
    for length, folder in (("1000", "CL1K"), ("4000", "CL4K")):
        entry = manifest["lengths"][length]
        assert entry["folder"] == folder
        assert entry["families"] == {fam: load_corpus(str(Path(root) / folder / fam)).fingerprint for fam in FAMILIES}
    assert all(load_corpus(str(f)).meta["split"] == manifest["split"] for f in folds_of(root))
    assert str(tmp_path) not in json.dumps(manifest)


def test_nothing_is_written_until_every_length_has_compiled(split_source, tmp_path, monkeypatch):
    def rebuild(data, i, cache_dir, encode, decode, haystack):   # the trace text names the length too
        return [*TRACE[:2], {"role": "assistant", "content": f"trace-text-{data['test_name']}-{i}-L{data['context_length']}"}]

    monkeypatch.setattr(build_memory, "rebuild_trace", rebuild)
    connector = FakeConnector(lambda user: "garbage" if "0405Inv_T01_C02_onehop" in user and "-L1000" in user
                              else unique_compilation(user))
    with pytest.raises(CompilationError, match=r"(?s)CL1K.*2 of 12"):
        do_build_root(split_source, tmp_path, connector)
    assert len(connector.calls) == 2 * 2 * len(TESTS)   # the later length still compiled before the failures are raised
    assert not (tmp_path / "out").exists()


def test_an_occupied_folder_of_a_later_length_is_refused_before_compiling(split_source, tmp_path, rebuilt):
    taken = tmp_path / "out" / "mem" / "CL4K" / "0402"
    taken.mkdir(parents=True)
    (taken / "x").write_text("x")
    connector = FakeConnector(unique_compilation)
    with pytest.raises(FileExistsError, match="0402"):
        do_build_root(split_source, tmp_path, connector)
    assert connector.calls == [] and rebuilt == []
    assert sorted(p.name for p in (tmp_path / "out" / "mem").iterdir()) == ["CL4K"]


def test_a_built_memory_is_not_built_again(split_source, tmp_path, rebuilt):
    do_build_root(split_source, tmp_path, FakeConnector(unique_compilation))
    connector = FakeConnector(unique_compilation)
    with pytest.raises(FileExistsError, match="memory.json"):
        do_build_root(split_source, tmp_path, connector)
    assert connector.calls == []


def test_the_cli_needs_a_split_for_more_than_one_length(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["build_memory.py", "--source", "x", "--name", "m", "--lengths", "1000", "2000",
                                     "--per-test", "2", "--compiler", "c"])
    with pytest.raises(SystemExit):
        build_memory.main()
    assert "--split" in capsys.readouterr().err


def test_the_documented_command_runs_from_the_repository_root():
    """Runs the usage command of the script's docstring, with its environment prefix, from the repository root."""
    usage = re.search(r"^Usage:\n\s+((?:\S+=\S+ )*)uv run python (\S+)", build_memory.__doc__, re.MULTILINE)
    prefix, script = usage.groups()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(pair.split("=", 1) for pair in prefix.split())
    root = Path(__file__).resolve().parent.parent
    done = subprocess.run(["uv", "run", "python", script, "--help"], cwd=root, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "--per-test" in done.stdout


def test_a_file_with_another_depth_grid_is_refused_with_a_split(split_source):
    path = next(split_source.rglob("*CL4000.json"))
    data = json.loads(path.read_text())
    data["document_depth_percent_intervals"] = 3
    for res, d in zip(data["results"], (0.0, 0.5, 1.0, 0.0, 0.5, 1.0)):   # all on the 3-depth grid
        res["placement_metadata"]["depth"] = d
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="3 depths"):
        select_steps(str(split_source), [4000], per_test=2, seed=0, split=SPLIT)
