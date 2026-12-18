"""
Compile past memory-tool episodes into WikiTrace memories, one per held-out needle family.

Each selected episode is rebuilt as a trace and compiled once. A fold's memory is every step but those of its held-out
family, so an episode is always answered with a memory built without its own family. Folds keep the step and insight ids
of the whole selection, so one run has the same name in every fold.

Usage:
  PYTHONPATH=. uv run python evaluation/build_memory.py --source evaluation/results/<run> --name <memory name> \
      --lengths 4000 16000 --per-test 2 --seed 0 --compiler deepseek_v4.1_flash_1017_think_compiler_openrouter \
      --out evaluation/results/memory
"""
import argparse
import asyncio
import json
import os
import random
import re
import zlib
from pathlib import Path
from typing import Awaitable, Callable, Optional

import numpy as np
from tqdm import tqdm

from async_api_connector import APIConnector
from data.book_haystack import BookHaystack
from embeddings import DEFAULT_EMBEDDING_CACHE_DIR, load_embedder
from env_utils import expand_env_vars, load_env, redact_secrets
from request_cache import DEFAULT_REQUEST_CACHE_DIR, RequestCache, cost_summary
from traces import rebuild_trace
from wikitrace.prompts import compiler_messages, memory_block, outcome_word
from wikitrace.store import Insight, Step, family, load_corpus, write_corpus

EVALUATION_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_CONFIGS_DIR = os.path.join(EVALUATION_DIR, "model_configs")
DEFAULT_OUT_DIR = os.path.join(EVALUATION_DIR, "results", "memory")
EMBEDDING_CONFIG = "text_embedding_3_small_openrouter"
PORT_COMMIT = "dc06570f2fc69e20d36fede62128a806e35edfcd"   # the WikiTrace commit the prompts and layout come from
MAX_INSIGHTS = 3
N_RECOMMENDED = 3
CONCURRENCY = 8


class CompilationError(ValueError):
    """A compiler reply that cannot be used. The reply is in the request cache: delete its entry to ask again."""


# ---------------------------------------------------------------- selection

def _episodes(source_dir: str, lengths: list[int]) -> tuple[dict[str, list[dict]], set[str]]:
    """The usable episodes of each test of a run, in file and episode order, and every test that has a file at one of
    the lengths. Whole-text fallbacks and episodes without model requests have no trace to compile, and a distractor
    cannot be re-placed."""
    root = Path(source_dir)
    by_test: dict[str, list[dict]] = {}
    tests: set[str] = set()
    for path in sorted(root.rglob("*.json")):
        data = json.loads(path.read_text())
        if "results" not in data or data.get("context_length") not in lengths or data.get("distractor"):
            continue
        tests.add(data["test_name"])
        for i, result in enumerate(data["results"]):
            if (result.get("rag") or {}).get("fallback") == "whole_text" or not result.get("turns"):
                continue
            question = data["retrieval_question"].replace("{CHAR}", result.get("selected_character", "{CHAR}"))
            by_test.setdefault(data["test_name"], []).append({
                "source": path.relative_to(root).as_posix(), "index": i, "outcome": result["metric"] == 1,
                "length": data["context_length"], "question": question})
    return by_test, tests


def _take(pools: dict, outcome: bool, length: int, rng: random.Random) -> Optional[dict]:
    """A random unused episode: of this outcome and length, else of this outcome, else of the other outcome at this
    length, else any."""
    tiers = [[(outcome, length)], [k for k in pools if k[0] == outcome], [(not outcome, length)], list(pools)]
    for tier in tiers:
        options = [k for k in tier if pools.get(k)]
        if options:
            pool = pools[options[0] if len(options) == 1 else rng.choice(options)]
            return pool.pop(rng.randrange(len(pool)))
    return None


def _select_for_test(test: str, episodes: list[dict], lengths: list[int], per_test: int, seed: int) -> list[dict]:
    rng = random.Random((seed << 32) | zlib.crc32(test.encode("utf-8")))
    pools: dict[tuple[bool, int], list[dict]] = {}
    for episode in episodes:
        pools.setdefault((episode["outcome"], episode["length"]), []).append(episode)
    present = sorted({length for _, length in pools})
    # Outcomes alternate from a random first one and lengths are balanced, each in its own order: an outcome is not
    # tied to a length, and the test still spreads over the lengths
    first = rng.random() < 0.5
    slot_lengths = [present[n % len(present)] for n in range(per_test)]
    rng.shuffle(slot_lengths)
    chosen = []
    for n, length in enumerate(slot_lengths):
        episode = _take(pools, first == (n % 2 == 0), length, rng)
        if episode is None:
            break
        chosen.append(episode)
    return chosen


def select_steps(source_dir: str, lengths: list[int], per_test: int, seed: int) -> list[Step]:
    """`per_test` episodes of each test over all its haystacks and lengths, alternating success and failure where both
    exist. Each test is drawn from its own generator, so its sample does not depend on the other tests. Ids run from
    step-0001 over the whole selection, tests in name order. Raises ValueError for a test, or a length, with no usable
    episode: every test of a held-out family needs recommendations, and such a test would get none."""
    by_test, tests = _episodes(source_dir, lengths)
    unusable = sorted(tests - set(by_test))
    if unusable:
        raise ValueError(f"No usable episode (answered by search, with a trace) at lengths {lengths} for tests: "
                         f"{', '.join(unusable)}")
    missing = sorted(set(lengths) - {e["length"] for episodes in by_test.values() for e in episodes})
    if missing:
        raise ValueError(f"No usable episode at lengths {missing} in {source_dir}: they may have been answered "
                         f"from the whole text, without the search tool")
    steps = []
    for test, episodes in sorted(by_test.items()):
        for episode in _select_for_test(test, episodes, lengths, per_test, seed):
            steps.append(Step(f"step-{len(steps) + 1:04d}", test, family(test), episode["question"], episode["outcome"],
                              episode["length"], episode["source"], episode["index"]))
    return steps


# ---------------------------------------------------------------- compilation

_FENCE = re.compile(r"\A```json[ \t]*\n(.*)\n```\Z", re.DOTALL)


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse(reply: str, outcome: bool) -> dict:
    """The compiler's JSON, checked for every field the memory needs. Raises ValueError saying what is wrong."""
    text = reply.strip()
    fenced = _FENCE.match(text)
    try:
        compilation = json.loads(fenced.group(1) if fenced else text)
    except ValueError as error:
        raise ValueError(f"the reply is not JSON: {error}") from None
    if not isinstance(compilation, dict):
        raise ValueError("the reply is not a JSON object")
    for field in ("title", "description"):
        if not _text(compilation.get(field)):
            raise ValueError(f"{field} is missing or empty")
    key = "key_decisions" if outcome else "failure_causes"
    decisions = compilation.get(key)
    if not isinstance(decisions, list) or not all(
            isinstance(d, dict) and _text(d.get("decision")) and _text(d.get("support")) for d in decisions):
        raise ValueError(f"{key} must be a list of {{decision, support}} with text in both")
    insights = compilation.get("candidate_insights")
    if not isinstance(insights, list) or not all(
            isinstance(i, dict) and all(_text(i.get(f)) for f in ("title", "guideline", "applicability"))
            for i in insights):
        raise ValueError("candidate_insights must be a list of {title, guideline, applicability} with text in each")
    return {**compilation, "candidate_insights": insights[:MAX_INSIGHTS]}


async def compile_step(step: Step, trace: list[dict], connector, usage: Optional[list] = None) -> dict:
    """The compilation of one run: the compiler's JSON with at most 3 candidate insights. The request goes through the
    connector, so it is cached; `usage` collects the response record (its cost) even when the reply is unusable."""
    system, user = compiler_messages(step, trace)
    config = connector.model_config
    output = await connector.generate_response(
        system, user, max_tokens=config["max_tokens"], temperature=config["temperature"], top_p=config["top_p"],
        add_default_system_prompt=False)   # otherwise the connector's default system prompt replaces the compiler's
    if usage is not None:
        usage.append(output)
    where = f"{step.step_id}, request {output['request_hash']}"
    if output["finish_reason"] == "length":
        raise CompilationError(f"{where}: the reply was cut off by max_tokens (finish_reason length); "
                               f"delete its request cache entry to retry")
    try:
        return _parse(output["response"], step.outcome)
    except ValueError as error:
        raise CompilationError(f"{where}: {error}; delete its request cache entry to retry") from None


async def compile_all(steps: list[Step], traces: dict[str, list[dict]], connector, usage: list,
                      concurrency: int = CONCURRENCY) -> dict[str, dict]:
    """Compiles every step with bounded concurrency. When some fail, the others finish first (their replies are
    cached), then all failures are raised together."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(step: Step, progress: tqdm):
        async with semaphore:
            try:
                return await compile_step(step, traces[step.step_id], connector, usage)
            finally:
                progress.update()

    with tqdm(total=len(steps), desc="Compiling") as progress:
        results = await asyncio.gather(*(one(s, progress) for s in steps), return_exceptions=True)
    failures = [r for r in results if isinstance(r, BaseException)]
    if failures:
        raise CompilationError(f"{len(failures)} of {len(steps)} compilations failed:\n" +
                               "\n".join(str(f) for f in failures))
    return {step.step_id: result for step, result in zip(steps, results)}


def make_insights(steps: list[Step], compilations: dict[str, dict]) -> list[Insight]:
    """Every candidate insight of every step, numbered over the whole selection."""
    insights = []
    for step in steps:
        for candidate in compilations[step.step_id]["candidate_insights"]:
            insights.append(Insight(f"insight-{len(insights) + 1:04d}", candidate["title"].strip(),
                                    candidate["guideline"].strip(), candidate["applicability"].strip(),
                                    step.step_id, outcome_word(step.outcome)))
    return insights


# ---------------------------------------------------------------- recommendations

async def recommend(test_question: str, fold_steps: list[Step], embed: Callable[[list[str]], Awaitable]) -> list[str]:
    """The ids of the 3 steps whose question is nearest the test's by cosine similarity; ties go to the lower id."""
    vectors, _ = await embed([test_question] + [s.question for s in fold_steps])
    vectors = np.asarray(vectors, dtype=np.float64)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    similarity = vectors[1:] @ vectors[0]
    ranked = sorted(zip(fold_steps, similarity), key=lambda pair: (-round(float(pair[1]), 9), pair[0].step_id))
    return [s.step_id for s, _ in ranked[:N_RECOMMENDED]]


# ---------------------------------------------------------------- build

def rebuild_traces(steps: list[Step], source_dir: str, haystack_dir: Optional[str], trace_cache_dir: str,
                   connector) -> dict[str, list[dict]]:
    """The trace of each step, rebuilt from its result file, the haystack and the request cache (only read)."""
    traces, haystacks = {}, {}
    for source in sorted({s.source for s in steps}):
        data = json.loads((Path(source_dir) / source).read_text())
        path = data["haystack_path"]
        # The runner runs from evaluation/, so a relative path in a result file is relative to that
        path = str(Path(haystack_dir) / Path(path).name) if haystack_dir else str(Path(EVALUATION_DIR) / path)
        if path not in haystacks:
            haystacks[path] = BookHaystack(path)
        haystack = haystacks[path]
        for step in (s for s in steps if s.source == source):
            try:
                traces[step.step_id] = rebuild_trace(data, step.index, trace_cache_dir, connector.encode,
                                                     connector.decode, haystack)
            except (ValueError, FileNotFoundError) as error:
                raise type(error)(f"{step.step_id} ({source}, episode {step.index}): {error}") from error
    return traces


async def build(source_dir: str, name: str, out_dir: str, lengths: list[int], per_test: int, seed: int, connector,
                embed: Callable[[list[str]], Awaitable], haystack_dir: Optional[str], trace_cache_dir: str,
                compiler_meta: dict, usage: Optional[list] = None) -> list[str]:
    """Writes `<out_dir>/<name>/<family>/` for each family of the selection and returns those folders. Nothing is
    written, and nothing compiled, until every folder is free and every trace is rebuilt."""
    usage = [] if usage is None else usage
    steps = select_steps(source_dir, lengths, per_test, seed)
    if not steps:
        raise ValueError(f"No usable episodes of lengths {lengths} in {source_dir}")
    families = sorted({s.family for s in steps})
    roots = {fam: Path(out_dir) / name / fam for fam in families}
    for fam, root in roots.items():
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"The folder of family {fam} is not empty: {root}")
    traces = rebuild_traces(steps, source_dir, haystack_dir, trace_cache_dir, connector)
    compilations = await compile_all(steps, traces, connector, usage)
    insights = make_insights(steps, compilations)
    questions = {s.test_name: s.question for s in steps}
    # Everything that can fail on the network comes before the first file is written
    plans = []
    for fam, root in roots.items():
        fold = [s for s in steps if s.family != fam]
        recommendations = {test: await recommend(question, fold, embed)
                           for test, question in sorted(questions.items()) if family(test) == fam}
        meta = {"name": name, "held_out_family": fam, "source": Path(source_dir).name, "lengths": lengths,
                "per_test": per_test, "seed": seed, "compiler": compiler_meta, "port_commit": PORT_COMMIT}
        plans.append((root, fold, recommendations, meta))
    for root, fold, recommendations, meta in plans:
        kept = {s.step_id for s in fold}
        write_corpus(str(root), fold, {i: traces[i] for i in kept}, {i: compilations[i] for i in kept},
                     [i for i in insights if i.source_step in kept], recommendations, meta)
    return [str(root) for root in roots.values()]


# ---------------------------------------------------------------- CLI

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Result folder of a memory-tool run, e.g. evaluation/results/<run>")
    parser.add_argument("--name", required=True, help="Memory name: the folders go to <out>/<name>/<family>/")
    parser.add_argument("--lengths", type=int, nargs="+", required=True, help="Context lengths to take episodes from")
    parser.add_argument("--per-test", type=int, required=True, help="Episodes per test, over all its haystacks and lengths")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compiler", required=True, help="Model config name (without .json) of the compiler")
    parser.add_argument("--out", default=DEFAULT_OUT_DIR, help="Folder that holds the memories")
    parser.add_argument("--model-configs-dir", default=DEFAULT_MODEL_CONFIGS_DIR)
    parser.add_argument("--haystack-dir", default=None,
                        help="Folder of the haystack files; default: the haystack path in each result file")
    parser.add_argument("--trace-cache-dir", default=DEFAULT_REQUEST_CACHE_DIR,
                        help="Request cache of the source run, only read, to rebuild the traces")
    parser.add_argument("--request-cache-dir", default=DEFAULT_REQUEST_CACHE_DIR, help="Request cache of the compiler")
    parser.add_argument("--embedding-cache-dir", default=DEFAULT_EMBEDDING_CACHE_DIR)
    args = parser.parse_args()

    load_env()
    config_path = os.path.join(args.model_configs_dir, args.compiler + ".json")
    with open(config_path) as file:
        raw_config = json.load(file)
    connector = APIConnector(cache=RequestCache(args.request_cache_dir),
                             **expand_env_vars(raw_config, source=config_path))
    embedder = load_embedder(EMBEDDING_CONFIG, args.model_configs_dir, args.embedding_cache_dir)
    usage: list = []
    folds = asyncio.run(build(
        args.source, args.name, args.out, args.lengths, args.per_test, args.seed, connector, embedder.embed,
        args.haystack_dir, args.trace_cache_dir, redact_secrets(raw_config), usage))
    print(cost_summary(usage))
    for fold in folds:
        corpus = load_corpus(fold)
        print(f"{fold}: {len(corpus.steps)} steps, {len(corpus.insights)} insights, "
              f"{connector.token_count(memory_block(corpus.insights))} tokens in the memory block")


if __name__ == "__main__":
    main()
