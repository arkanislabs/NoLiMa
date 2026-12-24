# Copyright 2022 Adobe
# All Rights Reserved.

# NOTICE: Adobe permits you to use, modify, and distribute this file in
# accordance with the terms of the Adobe license agreement accompanying
# it.

import asyncio
import os

# transformers warns at import that no deep-learning framework is installed; only its tokenizers are used
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
import json
from typing import List, Optional, Union
from tqdm import tqdm
import time
from copy import copy

from jsonargparse import ArgumentParser, ActionConfigFile

from async_evaluate import NoLiMa_Tester
from embeddings import DEFAULT_EMBEDDING_CACHE_DIR
from rag import RAGConfig
from request_cache import DEFAULT_REQUEST_CACHE_DIR, cost_summary, current_cost
from data.book_haystack import BookHaystack
from splits import load_split

DEFAULT_TASK_TEMPLATE = "You will answer a question based on the following book snippet:\n\n{haystack}\n\nUse the information provided in the book snippet to answer the question. Your answer should be short and based on either explicitly stated facts or strong, logical inferences.\n\nQuestion: {question}\n\n Return only the final answer with no additional explanation or reasoning."


def task_template_for(exp_config: dict, run_config_template: Optional[str]) -> str:
    """The prompt of one experiment: the run config's task_template, else the needle set's, else the default."""
    if run_config_template is not None:
        return run_config_template
    return exp_config.get("task_template", DEFAULT_TASK_TEMPLATE)

def depths_kept(n_depths: int, depth_sample: Optional[int], split_depths: Optional[int] = None) -> int:
    """The depths each test runs: all of them, the sample, or the test depths of a split."""
    if split_depths is not None:
        return split_depths
    return n_depths if depth_sample is None else depth_sample


def episode_count(n_runs: int, n_depths: int, depth_sample: Optional[int], split_depths: Optional[int] = None) -> int:
    """The placements of a run, one per kept depth of each haystack and test."""
    return n_runs * depths_kept(n_depths, depth_sample, split_depths)


class RunTally:
    """What a run has done so far, for the progress bar: spend, requests served from the cache and, in tool mode, searching."""

    def __init__(self, tool_mode: bool = False):
        self.tool_mode = tool_mode
        self.done = self.cached = self.whole_text = self.searches = self.found = 0
        self.spent = 0.0

    def add(self, result: dict) -> None:
        """Count one finished request (in tool mode, one episode)."""
        self.done += 1
        self.cached += bool(result.get("request_cache_hit"))
        cost = current_cost(result)
        if cost is not None:
            self.spent += cost
        if self.tool_mode and result["rag"].get("fallback") == "whole_text":
            self.whole_text += 1   # the haystack fit in top_k chunks: answered from the whole text, without the tool
        elif self.tool_mode:
            self.searches += result["rag"]["n_searches"]
            self.found += bool(result["rag"]["needle_retrieved"])

    def postfix(self) -> str:
        text = f"spent ${self.spent:.4f} | cached {self.cached}/{self.done}"
        episodes = self.done - self.whole_text
        if self.tool_mode and episodes:
            text += f" | searches {self.searches / episodes:.1f}/ep, needle found {100 * self.found / episodes:.0f}%"
        if self.whole_text:
            text += f" | whole text {self.whole_text}"
        return text


class EmbeddingTally:
    """Embedding usage of a RAG run so far: tokens sent and their cost, cache hits, requests that needed no embedding."""

    def __init__(self):
        self.tokens = self.cache_hits = self.embedded = self.skipped = 0
        self.cost = 0.0
        self.cost_unknown = False

    def add(self, info: dict) -> None:
        """Count one request's retrieval log (the `rag` entry of a result)."""
        usage = info["embedding"]
        self.tokens += usage["tokens"]
        self.cache_hits += usage["cache_hits"]
        self.embedded += info["ranked"]
        self.skipped += not info["ranked"]
        if usage["cost"] is None:
            self.cost_unknown = self.cost_unknown or usage["texts_sent"] > 0
        else:
            self.cost += usage["cost"]

    def _cost(self) -> str:
        return f"${self.cost:.4f}" + (" + unreported" if self.cost_unknown else "")

    def postfix(self) -> str:
        """For the progress bar: empty until some request needed embeddings."""
        return f" | embeddings {self._cost()} ({self.tokens:,} tokens)" if self.embedded else ""

    def summary(self) -> str:
        if not self.embedded:
            return f"none needed (every chunk retrieved in all {self.skipped:,} requests)"
        return (f"{self.tokens:,} tokens sent, cost {self._cost()}, {self.cache_hits:,} texts from the embedding cache"
                + (f", {self.skipped:,} requests not embedded (every chunk retrieved)" if self.skipped else ""))


if __name__ == "__main__":
    parser = ArgumentParser(description="NoLiMa Multi-setup Tester")
    parser.add_argument('--config', action=ActionConfigFile, help='Path to a configuration YAML file.')
    parser.add_argument("--model_name", type=str, help="Name of the model to test")
    parser.add_argument("--model_configs_dir", type=str, help="Directory containing model configurations")
    parser.add_argument('--needle_set_path', type=str, help='Path to a file containing the needle tests configuration')
    parser.add_argument('--haystack_dir', type=str, help='Directory containing the haystack files')
    parser.add_argument("--task_template", type=Optional[str], default=None, help="Prompt with {haystack} and {question}, in place of the needle set's task_template")
    parser.add_argument("--use_default_system_prompt", type=bool, help="Use default system prompt")
    parser.add_argument("--parent_results_dir", type=str, help="Parent directory to save results")
    parser.add_argument("--context_length", type=int, help="Context length for the needle placement")
    parser.add_argument("--document_depth_percent_min", type=float, default=0, help="Minimum document depth percentage")
    parser.add_argument("--document_depth_percent_max", type=float, default=100, help="Maximum document depth percentage")
    parser.add_argument("--document_depth_percent_intervals", type=int, default=35, help="Number of intervals between min and max depth")
    parser.add_argument("--shift", type=int, default=0, help="Shift applied to the beginning of the haystack")
    parser.add_argument("--static_depth", type=float, default=-1, help="Static depth for needle placement")
    parser.add_argument("--metric", type=str, default="EM", help="Evaluation metric")
    parser.add_argument("--log_placements_dir", type=str, default="", help="Directory to save needle placements for debugging")
    parser.add_argument("--base_seed", type=int, default=42, help="Base seed for random character selection")
    parser.add_argument("--test_names", type=Optional[List[str]], default=None, help="Run only these tests, named <exp_id>_<test_id>_<question_type> (e.g. 0401_T17_C02_onehop); default runs all")
    parser.add_argument("--haystack_files", type=Optional[List[str]], default=None, help="Run only these files from haystack_dir (e.g. rand_book_1.txt); default runs all")
    parser.add_argument("--request_cache_dir", type=str, default=DEFAULT_REQUEST_CACHE_DIR, help="Directory of the LLM request cache, shared by all runs")
    parser.add_argument("--use_request_cache", type=bool, default=True, help="Answer identical requests from the request cache instead of the API")
    parser.add_argument("--rag", type=Optional[RAGConfig], default=None, help="RAG baseline: answer from the top_k retrieved chunks of the haystack instead of the whole haystack")
    parser.add_argument("--embedding_cache_dir", type=str, default=DEFAULT_EMBEDDING_CACHE_DIR, help="Directory of the embedding cache, shared by all runs")
    parser.add_argument("--depth_sample", type=Optional[int], default=None, help="Run only this many of the depths in each test and haystack, the same ones in every run with the same depth_sample_seed; default runs all")
    parser.add_argument("--split", type=Optional[str], default=None, help="A split file (see make_split.py), relative to evaluation/: run only the test depths of each test and haystack; not with --depth_sample")
    parser.add_argument("--depth_sample_seed", type=int, default=0, help="Seed of the depth sample")
    parser.add_argument("--concurrent_tests", type=int, default=1, help="Tests to run at once; each runs all its depths at once")
    parser.add_argument("--progress_label", type=str, default="", help="Prefix for the progress bar, e.g. the stage of a multi-run script ([2/5])")

    args = parser.instantiate_classes(parser.parse_args())

    with open(args.needle_set_path, "r") as file:
        needle_set = json.load(file)

    tests = []

    for exp_config in needle_set:
        system_prompt = exp_config["system_prompt"]
        exp_id = exp_config["id"]
        for question_type, question in exp_config["questions"].items():
            for test_id, test in exp_config["tests"].items():
                full_needle = "" + exp_config["needle"]
                input_args = test["input_args"]
                tests.append({
                    "test_name": exp_id+"_"+test_id+"_"+question_type,
                    "system_prompt": system_prompt,
                    "task_template": task_template_for(exp_config, args.task_template),
                    "gold_answers": test["gold_answers"] if "gold_answers" in test else "",
                    "seed": args.base_seed + int(exp_id[:4])
                })
                if "character_set" in exp_config:
                    tests[-1]["character_set"] = exp_config["character_set"]
                else:
                    tests[-1]["character_set"] = ""
                full_question = copy(question)
                full_distractor = None
                for arg_no, arg in enumerate(input_args):
                    arg_placeholder = "{"+str(arg_no+1)+"}"
                    if arg_placeholder in question:
                        full_question = question.replace(arg_placeholder, arg)
                    if arg_placeholder in full_needle:
                        full_needle = full_needle.replace(arg_placeholder, arg)
                    if "distractors" in exp_config and arg_placeholder in exp_config["distractors"][question_type]:
                        full_distractor = exp_config["distractors"][question_type].replace(arg_placeholder, arg)
                tests[-1]["needle"] = full_needle
                tests[-1]["retrieval_question"] = full_question
                tests[-1]["distractor"] = full_distractor

    if args.test_names is not None:
        unknown_tests = set(args.test_names) - {test["test_name"] for test in tests}
        if unknown_tests:
            raise ValueError(f"Unknown test_names (not in {args.needle_set_path}): {sorted(unknown_tests)}")
        tests = [test for test in tests if test["test_name"] in args.test_names]

    haystacks = os.listdir(args.haystack_dir)
    if args.haystack_files is not None:
        unknown_haystacks = set(args.haystack_files) - set(haystacks)
        if unknown_haystacks:
            raise ValueError(f"Unknown haystack_files (not in {args.haystack_dir}): {sorted(unknown_haystacks)}")
    selected_haystacks = [h for h in haystacks if args.haystack_files is None or h in args.haystack_files]
    n_runs = len(selected_haystacks) * len(tests)
    label = f"{args.progress_label} CL{args.context_length}".strip()
    if args.rag is None:
        rag_line = ""
    elif args.rag.mode == "tool":
        rag_line = (f" (RAG tool, {args.rag.method}: up to {args.rag.max_searches} searches of top {args.rag.top_k} of "
                    f"{args.rag.chunk_size}-token chunks, overlap {args.rag.chunk_overlap})")
    else:
        rag_line = f" (RAG {args.rag.method}: top {args.rag.top_k} of {args.rag.chunk_size}-token chunks, overlap {args.rag.chunk_overlap})"
    if args.rag is not None and args.rag.full_text:
        rag_line = rag_line.replace(" (RAG", " (whole text + RAG", 1)
    tool_mode = args.rag is not None and args.rag.mode == "tool"
    # In tool mode a placement is an episode of several API requests
    unit = "episode" if tool_mode else "req"
    split = load_split(args.split) if args.split else None
    if split is not None and args.depth_sample is not None:
        raise ValueError("--split and --depth_sample cannot be combined")
    split_depths = None if split is None else len(next(iter(next(iter(split.test.values())).values())))
    n_depths = depths_kept(args.document_depth_percent_intervals, args.depth_sample, split_depths)
    n_episodes = episode_count(n_runs, args.document_depth_percent_intervals, args.depth_sample, split_depths)
    print(f"{label}: {args.model_name}, {len(selected_haystacks)} haystacks x {len(tests)} tests x "
          f"{n_depths} depths = {n_episodes} "
          f"{'episodes' if tool_mode else 'requests'}" + rag_line)
    progress = tqdm(total=n_episodes, desc=label, unit=unit, dynamic_ncols=True)
    tally = RunTally(tool_mode)
    embeddings = EmbeddingTally() if args.rag and args.rag.uses_embeddings else None
    # Built by the first test and reused by the rest: reloading the tokenizer and re-tokenizing each book
    # for every test took most of the time of a run whose requests were all cached
    shared = {"api_connector": None, "embedder": None, "search_model": None}
    state = {"started": 0, "finished": 0, "current": ""}

    def show_progress():
        running = state["started"] - state["finished"]
        progress.set_postfix_str(f"test {state['started']}/{n_runs} {state['current']}"
                                 + (f" ({running} running)" if args.concurrent_tests > 1 else "")
                                 + f" | {tally.postfix()}" + (embeddings.postfix() if embeddings is not None else ""))

    def count_result(result: dict) -> None:
        tally.add(result)
        show_progress()

    # Filter while enumerating so haystack_no, and therefore the seed, matches a full run
    jobs = [(haystack_no, haystack, test) for haystack_no, haystack in enumerate(haystacks)
            if haystack in selected_haystacks for test in tests]
    books = {}   # each book is tokenized by its first test

    def make_tester(haystack_no: int, haystack: str, test: dict) -> NoLiMa_Tester:
        haystack_path = os.path.join(args.haystack_dir, haystack)
        if haystack_path not in books:
            books[haystack_path] = BookHaystack(haystack_path)
        tester = NoLiMa_Tester(
            model_name=args.model_name,
            model_configs_dir=args.model_configs_dir,
            needle=test["needle"],
            haystack_path=haystack_path,
            results_dir=os.path.join(args.parent_results_dir, test["test_name"]),
            retrieval_question=test["retrieval_question"],
            gold_answers=json.dumps(test["gold_answers"]) if test["gold_answers"] != "" else "",
            character_set=json.dumps(test["character_set"]) if test["character_set"] != "" else "",
            system_prompt=test["system_prompt"],
            use_default_system_prompt=args.use_default_system_prompt,
            task_template=test["task_template"],
            context_length=args.context_length,
            document_depth_percent_min=args.document_depth_percent_min,
            document_depth_percent_max=args.document_depth_percent_max,
            document_depth_percent_intervals=args.document_depth_percent_intervals,
            shift=args.shift,
            static_depth=args.static_depth,
            metric=args.metric,
            log_placements_dir=args.log_placements_dir,
            test_name=test["test_name"],
            seed=test["seed"] + haystack_no,
            distractor=test["distractor"],
            request_cache_dir=args.request_cache_dir,
            use_request_cache=args.use_request_cache,
            api_connector=shared["api_connector"],
            haystack=books[haystack_path],
            rag=args.rag,
            embedding_cache_dir=args.embedding_cache_dir,
            embedder=shared["embedder"],
            search_model=shared["search_model"],
            depth_sample=args.depth_sample,
            depth_sample_seed=args.depth_sample_seed,
            split=split
        )
        shared["api_connector"] = tester.api_connector
        shared["embedder"] = getattr(tester, "embedder", None)
        shared["search_model"] = getattr(tester, "search_model", None)
        return tester

    async def run_all() -> list:
        """Runs up to concurrent_tests tests at once, in order. After a test fails no new test starts; the running ones
        finish (their responses are cached), then the first failure is raised."""
        slots = asyncio.Semaphore(args.concurrent_tests)
        running = []

        def failed() -> bool:
            return any(t.done() and not t.cancelled() and t.exception() is not None for t in running)

        async def run(tester: NoLiMa_Tester) -> list:
            try:
                return await tester.evaluate_async(progress=progress,
                                                   on_retrieval=embeddings.add if embeddings is not None else None,
                                                   on_result=count_result)
            finally:
                state["finished"] += 1
                slots.release()
                show_progress()

        for haystack_no, haystack, test in jobs:
            await slots.acquire()
            if failed():
                slots.release()
                break
            tester = make_tester(haystack_no, haystack, test)
            state["started"] += 1
            state["current"] = f"{haystack.split('.')[0]} {test['test_name']}"
            show_progress()
            running.append(asyncio.ensure_future(run(tester)))
        outcomes = await asyncio.gather(*running, return_exceptions=True)
        errors = [o for o in outcomes if isinstance(o, BaseException)]
        if errors:
            raise errors[0]
        return [result for results in outcomes for result in results]

    all_results = asyncio.get_event_loop().run_until_complete(run_all())
    progress.close()

    print(f"{label} done. {cost_summary(all_results)}")
    if embeddings is not None:
        print(f"{label} embeddings: {embeddings.summary()}")

