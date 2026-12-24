import json
import re

import pytest

from search_agent import SEARCH_TASK_TEMPLATE
from wikitrace import prompts
from wikitrace.store import Insight, Step, family, length_folder, load_corpus, memory_for, memory_manifest, write_corpus

NEEDLE = "Actually, Calvin has been to Semper Opera House."
PASSAGE = "[passage 3]\nHe visited the Semper Opera House in Dresden.\n\n[passage 7]\nThe river was cold."


def make_step(n, outcome, test_name="0401Inv_T04_C02_onehop", question="Which character has been to Dresden?"):
    return Step(step_id=f"step-{n:04d}", test_name=test_name, family=family(test_name), question=question,
                outcome=outcome, length=4000, source=f"/runs/{test_name}_4000.json", index=n)


def make_trace(question, query="Dresden", answer="Calvin"):
    return [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": SEARCH_TASK_TEMPLATE.format(max_searches=5, question=question)},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_0", "type": "function", "function": {"name": "search", "arguments": json.dumps({"query": query})}}]},
        {"role": "tool", "tool_call_id": "call_0", "content": PASSAGE},
        {"role": "assistant", "content": answer},
    ]


def make_compilation(outcome):
    insight = {"title": "Search the place", "guideline": "Query the place.", "applicability": "Where questions."}
    if outcome:
        return {"title": "Found it", "description": "Searched the place.", "candidate_insights": [insight],
                "key_decisions": [{"decision": "Searched Dresden at turn 2", "support": "The passage named the hall"}]}
    return {"title": "Missed it", "description": "Searched the wrong word.", "candidate_insights": [insight],
            "failure_causes": [{"decision": "Searched the opera at turn 2", "support": "No passage matched"}]}


@pytest.fixture
def fold():
    steps = [make_step(3, True), make_step(17, False, question="Which character has been to Frankfurt?")]
    traces = {s.step_id: make_trace(s.question) for s in steps}
    compilations = {s.step_id: make_compilation(s.outcome) for s in steps}
    insights = [
        Insight("insight-0001", "Search the place", "Query the place.", "Where questions.", "step-0003", "success"),
        Insight("insight-0002", "Do not search the building", "Skip it.", "Never.", "step-0017", "failure"),
    ]
    recommendations = {"0402Inv_T01_C01_onehop": ["step-0003", "step-0017"]}
    return steps, traces, compilations, insights, recommendations, {"fold": "0402", "level": 2}


def build(root, fold):
    write_corpus(str(root), *fold)
    return load_corpus(str(root))


def written_files(root):
    return sorted(p for p in root.rglob("*") if p.is_file())


def test_family():
    assert family("0401Inv_T04_C02_onehop") == "0401"
    assert family("0409_T04_C02_onehop") == "0409"
    with pytest.raises(ValueError):
        family("onehop")


def test_corpus_round_trip(tmp_path, fold):
    steps, _, _, insights, recommendations, meta = fold
    corpus = build(tmp_path / "0402", fold)
    assert corpus.insights == insights
    assert corpus.recommendations == recommendations
    assert corpus.meta == meta
    assert corpus.steps == steps
    assert re.fullmatch(r"[0-9a-f]{64}", corpus.fingerprint)
    names = {str(p.relative_to(tmp_path / "0402")) for p in written_files(tmp_path / "0402")}
    assert names == {
        "raw/_index.md", "raw/step-0003/trace.jsonl", "raw/step-0003/metadata.md",
        "raw/step-0017/trace.jsonl", "raw/step-0017/metadata.md",
        "compilation/_index.md", "compilation/step-0003.md", "compilation/step-0017.md",
        "insight/_index.md", "insight/insight-0001.md", "insight/insight-0002.md",
        "recommendations.json", "corpus.json"}


def test_trace_has_one_numbered_line_per_message(tmp_path, fold):
    corpus = build(tmp_path / "0402", fold)
    rows = [json.loads(line) for line in corpus.read("raw/step-0003/trace.jsonl").splitlines()]
    trace = fold[1]["step-0003"]
    assert [r["turn"] for r in rows] == list(range(len(trace)))
    assert [{k: v for k, v in r.items() if k != "turn"} for r in rows] == trace


def test_no_privileged_fields_in_corpus(tmp_path):
    """The needle and a selected character the trace never shows, and the step's test name and result path: none is written."""
    step = make_step(1, False, test_name="0402_T01_C01_onehop")
    trace = make_trace(step.question, answer="Marcus")
    assert "Calvin" not in json.dumps(trace)
    fold = ([step], {step.step_id: trace}, {step.step_id: make_compilation(False)},
            [Insight("insight-0001", "Search the place", "Query it.", "Where.", step.step_id, "failure")],
            {}, {"fold": "0401"})
    write_corpus(str(tmp_path / "0401"), *fold)
    forbidden = [NEEDLE, "Calvin", "needle_retrieved", "needle_rank", "needle_chunks", "selected_character",
                 step.test_name, step.source, "4000"]
    for path in written_files(tmp_path / "0401"):
        if path.name in ("corpus.json", "recommendations.json"):
            continue
        for secret in forbidden:
            assert secret not in path.read_text(), (path, secret)
    # the passages the model saw may hold the needle's words
    assert "Semper Opera House" in (tmp_path / "0401/raw/step-0001/trace.jsonl").read_text()


def test_metadata_md_has_question_and_outcome_only(tmp_path, fold):
    corpus = build(tmp_path / "0402", fold)
    assert corpus.read("raw/step-0003/metadata.md") == (
        "# step-0003\n\nQuestion: Which character has been to Dresden?\n\nOutcome: success\n")
    assert corpus.read("raw/step-0017/metadata.md").endswith("Outcome: failure\n")


def test_documents_name_source_step_and_outcome_and_link_insights(tmp_path, fold):
    corpus = build(tmp_path / "0402", fold)
    doc = corpus.read("insight/insight-0002.md")
    assert "step-0017 (failure)" in doc and "compilation/step-0017.md" in doc and "raw/step-0017/" in doc
    assert "Skip it." in doc and "Never." in doc
    assert "insight-0002: Do not search the building (step-0017, failure)" in corpus.read("insight/_index.md")
    assert "insight-0001: Search the place (step-0003, success)" in corpus.read("insight/_index.md")
    comp = corpus.read("compilation/step-0003.md")
    assert "outcome: success" in comp and "Searched Dresden at turn 2" in comp
    assert "insight-0001: Search the place (insight/insight-0001.md)" in comp
    assert "insight-0002" not in comp
    assert "Searched the opera at turn 2" in corpus.read("compilation/step-0017.md")
    assert "step-0017" in corpus.read("raw/_index.md") and "failure" in corpus.read("raw/_index.md")
    assert "Missed it" in corpus.read("compilation/_index.md")


def test_fingerprint_ignores_folder_and_dict_order(tmp_path, fold):
    steps, traces, compilations, insights, recommendations, meta = fold
    first = build(tmp_path / "a" / "0402", fold)
    reordered = (steps, dict(reversed(traces.items())), dict(reversed(compilations.items())), insights,
                 recommendations, dict(reversed(meta.items())))
    assert build(tmp_path / "b" / "other", reordered).fingerprint == first.fingerprint


def test_fingerprint_changes_with_content_and_meta(tmp_path, fold):
    steps, traces, compilations, insights, recommendations, meta = fold
    first = build(tmp_path / "a", fold)
    changed_meta = build(tmp_path / "b", (steps, traces, compilations, insights, recommendations, {**meta, "level": 1}))
    traces = {**traces, "step-0003": make_trace(steps[0].question, answer="Marcus")}
    changed_trace = build(tmp_path / "c", (steps, traces, compilations, insights, recommendations, meta))
    assert len({first.fingerprint, changed_meta.fingerprint, changed_trace.fingerprint}) == 3


def test_write_refuses_a_non_empty_root(tmp_path, fold):
    (tmp_path / "0402").mkdir()
    write_corpus(str(tmp_path / "0402"), *fold)   # an empty folder is fine
    with pytest.raises(FileExistsError):
        write_corpus(str(tmp_path / "0402"), *fold)


def test_load_detects_a_changed_file(tmp_path, fold):
    build(tmp_path / "0402", fold)
    path = tmp_path / "0402/compilation/step-0003.md"
    path.write_text(path.read_text() + "edited\n")
    with pytest.raises(ValueError, match="fingerprint"):
        load_corpus(str(tmp_path / "0402"))


def test_load_detects_changed_meta(tmp_path, fold):
    build(tmp_path / "0402", fold)
    path = tmp_path / "0402/corpus.json"
    data = json.loads(path.read_text())
    data["meta"]["fold"] = "0409"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="fingerprint"):
        load_corpus(str(tmp_path / "0402"))


def test_read_stays_inside_the_fold(tmp_path, fold):
    """Two folds side by side: the held-out family's fold must never be reachable from the other."""
    corpus = build(tmp_path / "0402", fold)
    build(tmp_path / "0401", fold)
    (tmp_path / "secret.txt").write_text("outside")
    (tmp_path / "0402" / "link").symlink_to(tmp_path / "secret.txt")
    (tmp_path / "0402" / "dirlink").symlink_to(tmp_path / "0401")
    (tmp_path / "0402" / "inside").symlink_to(tmp_path / "0402" / "corpus.json")
    assert corpus.read("insight/_index.md").startswith("# Insights")
    for bad in [str(tmp_path / "0402/insight/_index.md"), "/etc/hosts", "../0401/insight/_index.md",
                "insight/../../0401/insight/_index.md", "../secret.txt", "link", "dirlink/insight/_index.md",
                "corpus.json", "recommendations.json", "inside", "./corpus.json", "insight/../corpus.json",
                "CORPUS.JSON", "./Corpus.json", "insight/../Recommendations.json", "Corpus.json/",
                "Recommendations.json", "", "."]:
        with pytest.raises(ValueError):
            corpus.read(bad)
    for missing in ["insight/insight-0099.md", "insight", "raw/step-0003", "raw"]:
        with pytest.raises(FileNotFoundError):
            corpus.read(missing)


def test_read_serves_each_layer(tmp_path, fold):
    corpus = build(tmp_path / "0402", fold)
    assert corpus.read("insight/_index.md").startswith("# Insights")
    assert corpus.read("compilation/step-0003.md").startswith("---")
    assert corpus.read("raw/step-0003/trace.jsonl").startswith('{"turn": 0')


def test_read_allows_inner_dots(tmp_path, fold):
    corpus = build(tmp_path / "0402", fold)
    assert corpus.read("insight/../insight/_index.md") == corpus.read("insight/_index.md")


@pytest.mark.parametrize("bad", ["../step-0001", "step-1/x", "step-abc", ""])
def test_write_refuses_ids_that_are_not_plain(tmp_path, fold, bad):
    steps, traces, compilations, insights, recommendations, meta = fold
    step = make_step(1, True)
    step = Step(**{**step.__dict__, "step_id": bad})
    with pytest.raises(ValueError):
        write_corpus(str(tmp_path / "0402"), [step], {bad: []}, {}, [], {}, meta)
    assert not (tmp_path / "0402").exists() or not any((tmp_path / "0402").iterdir())


def test_write_refuses_an_insight_without_its_step(tmp_path, fold):
    steps, traces, compilations, _, recommendations, meta = fold
    stray = [Insight("insight-0001", "t", "g", "a", "step-0099", "success")]
    with pytest.raises(ValueError, match="step-0099"):
        write_corpus(str(tmp_path / "0402"), steps, traces, compilations, stray, recommendations, meta)


def test_write_refuses_a_recommendation_without_its_step(tmp_path, fold):
    steps, traces, compilations, insights, _, meta = fold
    with pytest.raises(ValueError, match="step-0099"):
        write_corpus(str(tmp_path / "0402"), steps, traces, compilations, insights, {"t": ["step-0099"]}, meta)


# prompts

PLACEHOLDERS = ["{task_kind}", "{solver_prompt}", "{task_metadata}", "{trajectory}", "{execution_outcome}",
                "{insights}", "{steps}"]


def test_compiler_messages_choose_by_outcome():
    success, failure = make_step(3, True), make_step(17, False)
    trace = make_trace(success.question)
    system_ok, user_ok = prompts.compiler_messages(success, trace)
    system_bad, user_bad = prompts.compiler_messages(failure, trace)
    assert "how an agent successfully" in system_ok and "key_decisions" in system_ok
    assert "how an agent attempted the task\nbut failed" in system_bad and "failure_causes" in system_bad
    assert user_ok.rstrip().endswith("Compile this successful trajectory.")
    assert user_bad.rstrip().endswith("Compile this failed trajectory.")
    assert "The answer was correct." in user_ok and "The answer was wrong." in user_bad


def test_failure_prompt_says_the_answer_was_scored_wrong():
    system, _ = prompts.compiler_messages(make_step(17, False), make_trace("q"))
    assert "did not report the task done" not in system and "completed most" not in system
    text = " ".join(system.split())
    assert "The answer was scored wrong. The outcome does not say what the right answer is" in text


@pytest.mark.parametrize("outcome", [True, False])
def test_finished_prompts_have_no_leftover_placeholders_and_keep_json_braces(outcome):
    step = make_step(3, outcome, question="What about {braces} and {question}?")
    system, user = prompts.compiler_messages(step, make_trace(step.question, query="{x}", answer="{answer}"))
    for text in (system, user):
        for placeholder in PLACEHOLDERS:
            assert placeholder not in text
        assert "{{" not in text and "}}" not in text
    assert '{\n    "title": <the insight in a few words>,\n    "guideline"' in system
    assert '"candidate_insights": [<candidate insights>]\n}' in system
    assert SEARCH_TASK_TEMPLATE in system
    assert "What about {braces} and {question}?" in user and 'search("{x}")' in user
    assert "<execution_outcome>" in user


def test_trajectory_is_the_trace_without_the_system_message():
    step = make_step(3, True)
    _, user = prompts.compiler_messages(step, make_trace(step.question))
    assert "You are helpful." not in user
    assert 'search("Dresden")' in user and PASSAGE in user and "Calvin" in user
    assert user.index("[turn 1]") < user.index("[turn 2]") < user.index("[turn 3]") < user.index("[turn 4]")
    assert "[turn 0]" not in user


def test_prompts_name_no_privileged_field():
    system_ok, _ = prompts.compiler_messages(make_step(3, True), make_trace("q"))
    system_bad, _ = prompts.compiler_messages(make_step(3, False), make_trace("q"))
    for text in (system_ok, system_bad, prompts.MEMORY_BLOCK, prompts.DESCEND_BLOCK):
        for word in ("needle", "selected_character", "gold"):
            assert word not in text


def test_memory_block_holds_only_the_insights(fold):
    insights = fold[3]
    block = prompts.memory_block(insights)
    assert "{insights}" not in block and "{{" not in block
    for insight in insights:
        assert f'<insight id="{insight.insight_id}">' in block
        assert f"{insight.source_step} ({insight.outcome})" in block
    assert block == prompts.memory_block(list(reversed(insights)))
    assert "Dresden" not in block and "Frankfurt" not in block


def test_recommendation_lists_steps_with_their_insights(fold):
    steps, _, _, insights, _, _ = fold
    text = prompts.render_recommendation(["step-0017", "step-0003"], insights, {s.step_id: s for s in steps})
    assert text.startswith("<similar_past_runs>") and text.endswith("</similar_past_runs>")
    assert text.index("### step-0017 (failure)") < text.index("### step-0003 (success)")
    assert "Task: Which character has been to Frankfurt?" in text
    assert "- insight-0002: Do not search the building" in text
    assert "insight-0001" in text


def test_descend_block_points_at_corpus_relative_paths():
    block = prompts.DESCEND_BLOCK.format(insights="X")
    for path in ("compilation/step-0003.md", "raw/step-0003/trace.jsonl", "insight/_index.md"):
        assert path in block
    for gone in ("/work", "bash", "grep", "game step"):
        assert gone not in block
    assert "does not use up your searches" in block and "Memory rules" in block


def test_length_folder():
    assert [length_folder(n) for n in (500, 1000, 32000)] == ["CL500", "CL1K", "CL32K"]


def test_memory_for_returns_the_fold_of_the_length_without_the_family(tmp_path):
    from conftest import MEMORY_TEST, write_memory
    write_memory(tmp_path, lengths=(1000, 2000), families=("0401", "0402"))
    corpus = memory_for(str(tmp_path), MEMORY_TEST, 2000)
    assert corpus.root == tmp_path / "CL2K" / "0401" and corpus.meta["held_out_family"] == "0401"
    assert memory_manifest(str(tmp_path))["lengths"]["2000"]["families"]["0401"] == corpus.fingerprint


def test_memory_for_refuses_a_missing_length_and_a_changed_fold(tmp_path):
    from conftest import MEMORY_TEST, write_memory
    with pytest.raises(ValueError, match="memory.json"):
        memory_for(str(tmp_path), MEMORY_TEST, 1000)
    write_memory(tmp_path, lengths=(1000,))
    with pytest.raises(ValueError, match="2000"):
        memory_for(str(tmp_path), MEMORY_TEST, 2000)
    with pytest.raises(ValueError, match="0402"):
        memory_for(str(tmp_path), "0402Inv_T01_C01_onehop", 1000)
    # a fold rebuilt after memory.json was written: self-consistent, but not the one listed
    import shutil
    from conftest import write_fold
    shutil.rmtree(tmp_path / "CL1K" / "0401")
    write_fold(tmp_path / "CL1K" / "0401", insight_note=" changed")
    with pytest.raises(ValueError, match="memory.json"):
        memory_for(str(tmp_path), MEMORY_TEST, 1000)


def test_memory_for_refuses_a_fold_built_without_another_family_and_a_test_without_recommendations(tmp_path):
    from conftest import MEMORY_TEST, write_memory
    write_memory(tmp_path / "a", meta_family="0402")
    with pytest.raises(ValueError, match="0402"):
        memory_for(str(tmp_path / "a"), MEMORY_TEST, 200)
    write_memory(tmp_path / "b", tests=("0401Inv_T09_C01_onehop",))
    with pytest.raises(ValueError, match=MEMORY_TEST):
        memory_for(str(tmp_path / "b"), MEMORY_TEST, 200)
