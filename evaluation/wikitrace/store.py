"""
A fold's memory on disk, in WikiTrace's layout: raw traces, one compilation per run, and short insights, each layer with
an `_index.md`. Ported from github.com/yukyeongleee/wikitrace at dc06570f2fc69e20d36fede62128a806e35edfcd
(Apache-2.0); see NOTICE.md.

A model reads these files, so they never hold the needle, the gold answer, the test name, the result path or the context
length. Bookkeeping lives in `corpus.json` and `recommendations.json`, which `Corpus.read` refuses.
"""
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from request_cache import write_json_atomic

CORPUS_FILE = "corpus.json"
RECOMMENDATIONS_FILE = "recommendations.json"
MEMORY_FILE = "memory.json"   # the manifest at the root of a memory: one fold per length and family under it
LAYERS = ("raw", "compilation", "insight")
STEP_ID = re.compile(r"step-\d{4,}")
INSIGHT_ID = re.compile(r"insight-\d{4,}")


def family(test_name: str) -> str:
    """The needle family of a test: its four leading digits, as in `0401Inv_T04_C02_onehop` -> `0401`."""
    match = re.match(r"\d{4}", test_name)
    if not match:
        raise ValueError(f"No four-digit family at the start of test name {test_name!r}")
    return match.group()


@dataclass(frozen=True)
class Step:
    """One run in the corpus. `source` is its result file; `index` is the episode in that file."""
    step_id: str
    test_name: str
    family: str
    question: str
    outcome: bool
    length: int
    source: str
    index: int


@dataclass(frozen=True)
class Insight:
    """A lesson drawn from one run; `outcome` is that run's, "success" or "failure"."""
    insight_id: str
    title: str
    guideline: str
    applicability: str
    source_step: str
    outcome: str


@dataclass(frozen=True)
class Corpus:
    root: Path
    steps: list[Step]
    insights: list[Insight]
    recommendations: dict[str, list[str]]
    meta: dict
    fingerprint: str

    def read(self, path: str) -> str:
        """The text of a file at `path`, relative to the fold's root. Anything that could leave the fold, such as an
        absolute path, `..` or a symlink, and anything outside raw/, compilation/ and insight/ (the bookkeeping files)
        raise ValueError."""
        root = self.root.resolve()
        if Path(path).is_absolute():
            raise ValueError(f"Path {path!r} is absolute: give a path relative to the memory root")
        target = (root / path).resolve()
        if target != root and root not in target.parents:
            raise ValueError(f"Path {path!r} leaves the memory root")
        if target == root or target.relative_to(root).parts[0] not in LAYERS:
            raise ValueError(f"Path {path!r} is not in raw/, compilation/ or insight/")
        if not target.is_file():
            raise FileNotFoundError(f"No file {path!r} in the memory")
        return target.read_text(encoding="utf-8")


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _fingerprint(root: Path, meta: dict) -> str:
    """sha256 over every file but `corpus.json` (relative path and bytes, in path order) and the canonical `meta`."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p != root / CORPUS_FILE):
        name = path.relative_to(root).as_posix().encode("utf-8")
        data = path.read_bytes()
        digest.update(len(name).to_bytes(8, "big") + name + len(data).to_bytes(8, "big") + data)
    digest.update(_canonical(meta))
    return digest.hexdigest()


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _cards(heading: str, cards: list[tuple[str, list[tuple[str, str]]]]) -> str:
    blocks = ["\n".join([f"### {title}", *(f"**{k}**: {v}" for k, v in fields)]) for title, fields in cards]
    return f"## {heading}\n" + "\n\n".join(blocks)


def _outcome(step: Step) -> str:
    return "success" if step.outcome else "failure"


def _render_compilation(step: Step, compilation: dict, insights: list[Insight]) -> str:
    """The compilation document. Its insights are the fold's own, linked, not the compiler's raw candidates."""
    outcome = _outcome(step)
    title = f"[{outcome}] {compilation['title'].strip()}"
    if step.outcome:
        causes = _cards("Key Decisions", [(f"Decision {n}", [("Decision", d["decision"]), ("Support", d["support"])])
                                          for n, d in enumerate(compilation["key_decisions"], 1)])
    else:
        causes = _cards("Failure Causes", [(f"Cause {n}", [("Decision", c["decision"]), ("Support", c["support"])])
                                           for n, c in enumerate(compilation["failure_causes"], 1)])
    links = [f"- {i.insight_id}: {i.title} (insight/{i.insight_id}.md)" for i in insights if i.source_step == step.step_id]
    return "\n\n".join([
        "\n".join(["---", "type: trajectory-compilation", f"title: {title}",
                   f"description: {_one_line(compilation['description'])}", f"step_id: {step.step_id}",
                   f"outcome: {outcome}", "---"]),
        f"# Compilation ({outcome})",
        f"## Task\nquestion: {step.question}",
        causes,
        "\n".join(["## Insights from this run", *links]),
    ]) + "\n"


def _render_insight(insight: Insight, question: str) -> str:
    return "\n".join([
        "---", "type: insight", f"id: {insight.insight_id}", f"title: {insight.title}",
        f"source_step: {insight.source_step}", "---", "",
        "## Insight", insight.guideline.strip(), "",
        "## Applicability", insight.applicability.strip(), "",
        "## Source episode", f"{insight.source_step} ({insight.outcome})", f"- Question: {question}",
        f"- Compilation: compilation/{insight.source_step}.md", f"- Raw trace: raw/{insight.source_step}/trace.jsonl",
    ]) + "\n"


def _render_raw_index(steps: list[Step]) -> str:
    entries = [f"- [{s.step_id}](raw/{s.step_id}/): {_outcome(s)} | {_one_line(s.question)}" for s in steps]
    return "\n".join([
        "# Past runs, one step each, successes and failures.",
        "Each raw/step-NNNN/ holds metadata.md (its question and outcome) and trace.jsonl (one JSON line per message,",
        "numbered from 0; the system message comes first, and the last line is the model's final answer).", "",
        *entries]) + "\n"


def _render_compilation_index(steps: list[Step], compilations: dict[str, dict]) -> str:
    entries = [f"- [{s.step_id}](compilation/{s.step_id}.md): [{_outcome(s)}] {compilations[s.step_id]['title'].strip()}"
               f" | {_one_line(compilations[s.step_id]['description'])}" for s in steps if s.step_id in compilations]
    return "\n".join([
        "# Compilations, one per past run.",
        "Each compilation/step-NNNN.md is a model's account of one run: its question, the decisions or failure causes",
        "it found, and links to the insights drawn from the run. The model saw only whether the run succeeded or "
        "failed.", "", *entries]) + "\n"


def _render_insight_index(insights: list[Insight]) -> str:
    entries = [f"- {i.insight_id}: {i.title} ({i.source_step}, {i.outcome})" for i in insights]
    return "\n".join([
        "# Insights, each drawn from one past run.",
        "Read an insight's source run and compilation before applying it. Each insight/insight-NNNN.md names its "
        "source step and whether that run succeeded or failed.", "", *entries]) + "\n"


def _check_ids(steps: list[Step], insights: list[Insight], recommendations: dict[str, list[str]]) -> None:
    for step in steps:
        if not STEP_ID.fullmatch(step.step_id):
            raise ValueError(f"Step id {step.step_id!r} is not step-NNNN")
    for insight in insights:
        if not INSIGHT_ID.fullmatch(insight.insight_id):
            raise ValueError(f"Insight id {insight.insight_id!r} is not insight-NNNN")
    known = {s.step_id for s in steps}
    for insight in insights:
        if insight.source_step not in known:
            raise ValueError(f"Insight {insight.insight_id} comes from {insight.source_step}, which is not a step")
    for test, recommended in recommendations.items():
        for step_id in recommended:
            if step_id not in known:
                raise ValueError(f"Test {test} is recommended {step_id}, which is not a step")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_corpus(root: str, steps: list[Step], traces: dict[str, list[dict]], compilations: dict[str, dict],
                 insights: list[Insight], recommendations: dict[str, list[str]], meta: dict) -> None:
    """Writes a fold's memory under `root`. A non-empty `root` is refused, so a fold never mixes two builds.
    `compilations` holds each run's parsed compiler JSON."""
    _check_ids(steps, insights, recommendations)
    out = Path(root)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{root} is not empty: a fold is built once, into a fresh folder")
    questions = {s.step_id: s.question for s in steps}
    _write(out / "raw" / "_index.md", _render_raw_index(steps))
    for step in steps:
        rows = (json.dumps({"turn": turn, **message}, ensure_ascii=False) for turn, message in enumerate(traces[step.step_id]))
        _write(out / "raw" / step.step_id / "trace.jsonl", "".join(f"{row}\n" for row in rows))
        _write(out / "raw" / step.step_id / "metadata.md",
               f"# {step.step_id}\n\nQuestion: {step.question}\n\nOutcome: {_outcome(step)}\n")
    _write(out / "compilation" / "_index.md", _render_compilation_index(steps, compilations))
    for step in steps:
        if step.step_id in compilations:
            _write(out / "compilation" / f"{step.step_id}.md", _render_compilation(step, compilations[step.step_id], insights))
    _write(out / "insight" / "_index.md", _render_insight_index(insights))
    for insight in insights:
        _write(out / "insight" / f"{insight.insight_id}.md", _render_insight(insight, questions[insight.source_step]))
    write_json_atomic(str(out / RECOMMENDATIONS_FILE), recommendations, indent=2, sort_keys=True)
    write_json_atomic(str(out / CORPUS_FILE), {
        "meta": meta, "fingerprint": _fingerprint(out, meta),
        "steps": [asdict(s) for s in steps], "insights": [asdict(i) for i in insights]}, indent=2)


def load_corpus(root: str) -> Corpus:
    """The corpus under `root`. Raises ValueError when its files no longer hash to the stored fingerprint."""
    path = Path(root)
    stored = json.loads((path / CORPUS_FILE).read_text(encoding="utf-8"))
    fingerprint = _fingerprint(path, stored["meta"])
    if fingerprint != stored["fingerprint"]:
        raise ValueError(f"The files under {root} do not match the corpus fingerprint: they were changed after the build")
    return Corpus(
        root=path, steps=[Step(**s) for s in stored["steps"]], insights=[Insight(**i) for i in stored["insights"]],
        recommendations=json.loads((path / RECOMMENDATIONS_FILE).read_text(encoding="utf-8")),
        meta=stored["meta"], fingerprint=fingerprint)


def length_folder(length: int) -> str:
    """The folder of a context length, named like the result folders: 1000 -> CL1K, 500 -> CL500."""
    return f"CL{length // 1000}K" if length % 1000 == 0 else f"CL{length}"


def memory_manifest(root: str) -> dict:
    """The `memory.json` of a memory root. Raises ValueError when the root has none (a memory built before one folder
    per length, or not a memory)."""
    path = Path(root) / MEMORY_FILE
    if not path.is_file():
        raise ValueError(f"No {MEMORY_FILE} under {root}: it is not a memory root built by build_memory.py")
    return json.loads(path.read_text(encoding="utf-8"))


def memory_for(root: str, test_name: str, context_length: int) -> Corpus:
    """The fold a run of `test_name` at `context_length` uses: the memory of that length built without the test's
    family. Raises ValueError when the root has no `memory.json`, the length or the family is not in it, the fold was
    built without another family, its files differ from the fingerprint in `memory.json`, or it has no recommendations
    for the test."""
    manifest = memory_manifest(root)
    entry = manifest["lengths"].get(str(context_length))
    if entry is None:
        raise ValueError(f"The memory under {root} has no fold for context length {context_length} "
                         f"(it has {', '.join(manifest['lengths'])}): memories are never borrowed across lengths")
    fam = family(test_name)
    if fam not in entry["families"]:
        raise ValueError(f"The memory under {root} has no fold without family {fam} at length {context_length}")
    corpus = load_corpus(str(Path(root) / entry["folder"] / fam))
    if corpus.meta["held_out_family"] != fam:
        raise ValueError(f"The memory under {corpus.root} was built without family {corpus.meta['held_out_family']}, "
                         f"not without {fam}, the family of test {test_name}: it may hold runs of it")
    if corpus.fingerprint != entry["families"][fam]:
        raise ValueError(f"The memory under {corpus.root} does not match {MEMORY_FILE}: it was changed or replaced "
                         f"after the memory was built")
    if test_name not in corpus.recommendations:
        raise ValueError(f"The memory under {corpus.root} has no recommendations for test {test_name}")
    return corpus
