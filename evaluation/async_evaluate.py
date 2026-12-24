# Copyright 2022 Adobe
# All Rights Reserved.

# NOTICE: Adobe permits you to use, modify, and distribute this file in
# accordance with the terms of the Adobe license agreement accompanying
# it.

import os
import json
import zlib
import dataclasses
from typing import Callable, Optional, Union
from tqdm import tqdm
import asyncio

import numpy as np
from tenacity import AsyncRetrying, retry_if_exception, stop_after_delay, wait_random

from async_api_connector import APIConnector
from env_utils import load_env, expand_env_vars, redact_secrets
from request_cache import RequestCache, DEFAULT_REQUEST_CACHE_DIR, cost_summary, write_json_atomic

from jsonargparse import ArgumentParser, ActionConfigFile
from data.book_haystack import BookHaystack
from embeddings import DEFAULT_EMBEDDING_CACHE_DIR, Embedder, load_embedder
from rag import FULL_TEXT_PASSAGES_HEADER, RAGConfig, RETRIEVERS, build_index, retrieve_context
from search_agent import (OpenRouterModel, SearchSession, build_search_agent, build_search_model, memory_prompt,
                          memory_task_template, run_search_episode, search_model_settings, search_task_template)
from splits import Split
from wikitrace.store import memory_for, memory_manifest
from pydantic_ai.exceptions import ModelHTTPError, ModelRateLimitError   # after search_agent, which hides its banner


# A rate-limited search episode is run again with the policy inject mode applies to RateLimitError
# (`APIConnector._send`); its earlier turns replay from the request cache
SEARCH_RETRY_WAIT = wait_random(1, 20)
SEARCH_RETRY_STOP = stop_after_delay(300)


def _is_rate_limited(error: BaseException) -> bool:
    """Any 429, like openai's RateLimitError that inject mode retries."""
    return isinstance(error, ModelRateLimitError) or (isinstance(error, ModelHTTPError) and error.status_code == 429)


def result_file_name(model_name: str, test_name: str, haystack_path: str, context_length: int) -> str:
    """
    Name (without .json) of a test's result file: the same test, haystack and context length always
    map to the same file, so a re-run overwrites it instead of adding a duplicate.
    """
    haystack_name = os.path.splitext(os.path.basename(haystack_path))[0]
    return "_".join(part for part in (model_name, "book", test_name, haystack_name, f"CL{context_length}") if part)


# Not test settings: the name, the outcome, and the model config (changing it and re-running is expected)
_NOT_SETTINGS = {"eval_name", "results", "model_config"}


def changed_settings(existing_path: str, outputs: dict) -> list:
    """
    Top-level settings (needle, haystack path, depths, seed, ...) that differ between an existing result
    file and the one about to replace it. The file name only encodes model, test, haystack file name and
    context length, so a different experiment pointed at the same folder would replace it silently.
    """
    try:
        with open(existing_path, "r") as file:
            existing = json.load(file)
    except (OSError, ValueError):
        return []
    new = json.loads(json.dumps(outputs))  # compare as stored (e.g. tuples become lists)
    keys = (set(existing) | set(new)) - _NOT_SETTINGS
    return sorted(key for key in keys if existing.get(key) != new.get(key))


def sampled_depth_indices(n_depths: int, n_keep: int, sample_seed: int, test_seed: int, test_name: str) -> set:
    """
    The depth indices a sampled run keeps. A private generator, so the global one that draws the characters
    stays untouched; seeded with the test's seed and name too, so each test and haystack keeps different depths
    (the seed alone is shared by the tests of a family on one haystack). crc32, not hash(), which varies between processes.
    """
    return {int(i) for i in np.random.default_rng([sample_seed, test_seed, zlib.crc32(test_name.encode("utf-8"))]).choice(n_depths, n_keep, replace=False)}


# The tool-mode fields of a request answered without the tool (the haystack fit in top_k chunks)
WHOLE_TEXT_FALLBACK = {"mode": "tool", "fallback": "whole_text", "searches": [], "n_searches": 0, "budget_refusals": 0,
                       "first_search_needle_retrieved": None}


class NoLiMa_Tester:
    def __init__(
        self,
        model_name: str,
        model_configs_dir: str,
        needle: str,
        haystack_path: str,
        results_dir: str,
        retrieval_question: str,
        system_prompt: str,
        use_default_system_prompt: bool,
        task_template: str,
        context_length: int,
        document_depth_percent_min = 0,
        document_depth_percent_max = 100,
        document_depth_percent_intervals = 35,
        seed: int = 42,
        gold_answers: str = "",
        character_set: str = "",
        shift: int = 0,
        static_depth: float = -1,
        test_name: str = "",
        log_placements_dir: str = "",
        metric: str = "EM",
        distractor: Union[str, None] = None,
        request_cache_dir: str = DEFAULT_REQUEST_CACHE_DIR,
        use_request_cache: bool = True,
        api_connector: Optional[APIConnector] = None,
        haystack: Optional[BookHaystack] = None,
        rag: Optional[RAGConfig] = None,
        embedding_cache_dir: str = DEFAULT_EMBEDDING_CACHE_DIR,
        embedder: Optional[Embedder] = None,
        search_model: Optional[OpenRouterModel] = None,
        depth_sample: Optional[int] = None,
        depth_sample_seed: int = 0,
        split: Optional[Split] = None
    ) -> None:
        """
        `api_connector` and `haystack`, when given, are reused instead of built: loading a tokenizer takes
        about a second and tokenizing a book (done by its first test) a second or two, which would otherwise
        repeat for every test even when all requests are cached. `api_connector` must come from the same model
        config (request_cache_dir and use_request_cache are then ignored), and `haystack` must be the book at
        `haystack_path`, tokenized (if at all) with that connector's tokenizer.
        `rag`, when given, answers each request from the `top_k` chunks of its haystack that the retriever
        picks instead of the whole haystack; embeddings are cached in `embedding_cache_dir`. `embedder`, when given,
        is reused instead of loaded, like `api_connector`; it must come from `rag.embedding_model`. A `bm25` run
        loads no embedder.
        With `rag.full_text`, the model also sees the whole haystack: inject mode puts the retrieved chunks after it,
        and tool mode offers the `search` tool on top of it, which the model may leave unused.
        With `rag.mode == "tool"`, the model searches the haystack with a `search` tool instead (OpenRouter model
        configs only, else ValueError). `search_model`, when given, is reused instead of built, like `api_connector`;
        it must come from the same model config and connector cache.
        """
        self.model_name = model_name
        self.model_config_path = os.path.join(model_configs_dir, model_name + ".json")

        if not os.path.exists(self.model_config_path):
            raise FileNotFoundError(f"Model configuration for {model_name} not found in {model_configs_dir}")
        
        load_env()
        with open(self.model_config_path, "r") as file:
            raw_model_config = json.load(file)
        # Logged in each result file: ${VAR} references stay unexpanded and literal secrets are redacted
        self.logged_model_config = redact_secrets(raw_model_config)
        self.model_config = expand_env_vars(raw_model_config, source=self.model_config_path)

        # Identical requests (from this or any earlier run) are answered from the request cache
        if api_connector is None:
            api_connector = APIConnector(
                cache=RequestCache(request_cache_dir) if use_request_cache else None,
                **self.model_config
            )
        self.api_connector = api_connector

        self.needle = needle
        if gold_answers != "":
            try:
                self.gold_answers = json.loads(gold_answers)
            except json.JSONDecodeError:
                self.gold_answers = gold_answers
        else:
            self.gold_answers = ""

        if character_set != "":
            try:
                self.character_set = json.loads(character_set)
            except json.JSONDecodeError:
                self.character_set = character_set
        else:
            self.character_set = ""

        self.system_prompt = system_prompt
        self.use_default_system_prompt = use_default_system_prompt
        self.task_template = task_template

        if not os.path.exists(haystack_path):
            raise FileNotFoundError(f"Haystack file not found at {haystack_path}")
        
        self.haystack_path = haystack_path

        if haystack is None:
            haystack = BookHaystack(self.haystack_path)
        elif not os.path.samefile(haystack.book_path, haystack_path):
            raise ValueError(f"haystack is the book at {haystack.book_path}, not haystack_path {haystack_path}")
        self.haystack = haystack

        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)

        self.retrieval_question = retrieval_question
        self.context_length = context_length
        self.document_depth_percent_min = document_depth_percent_min
        self.document_depth_percent_max = document_depth_percent_max
        self.document_depth_percent_intervals = document_depth_percent_intervals
        self.shift = shift
        self.static_depth = static_depth
        self.metric = metric
        self.seed = seed
        self.distractor = distractor
        if depth_sample is not None and not 1 <= depth_sample <= document_depth_percent_intervals:
            raise ValueError(f"depth_sample must be between 1 and the {document_depth_percent_intervals} depths, got {depth_sample}")
        self.depth_sample = depth_sample
        self.depth_sample_seed = depth_sample_seed
        if split is not None and depth_sample is not None:
            raise ValueError("split and depth_sample cannot be combined")
        if split is not None and split.n_depths != document_depth_percent_intervals:
            raise ValueError(f"split {split.name} is for {split.n_depths} depths, but the run has {document_depth_percent_intervals}")
        self.split = split
        # Looked up here so a test or haystack missing from the split fails before any request
        self.split_depths = None if split is None else split.test_depths(test_name, os.path.basename(haystack_path))
        
        self.rag = rag
        self.memory = self._load_memory(rag, test_name, context_length, split)
        if rag is not None and rag.mode == "tool":
            # Built before the embedder: a model config that cannot run tool mode fails before anything is loaded
            self.search_model = search_model or build_search_model(self.model_config, self.api_connector.cache)
            # The same system prompt as build_messages sends in inject mode
            default_prompt = self.api_connector.SYSTEM_PROMPT
            self._search_agent = build_search_agent(self.search_model, default_prompt or system_prompt, rag)
            self._search_settings = search_model_settings(self.model_config)
        self.embedder = None
        if rag is not None and rag.uses_embeddings:
            # Reused like `api_connector`: one embedding client (and its connection pool) for the whole run
            self.embedder = embedder or load_embedder(rag.embedding_model, model_configs_dir, embedding_cache_dir)

        self.log_placements = log_placements_dir != ""
        self.log_placements_dir = log_placements_dir

        self.test_name = test_name
        self.eval_name = result_file_name(model_name, test_name, haystack_path, context_length)

    
    @staticmethod
    def _load_memory(rag: Optional[RAGConfig], test_name: str, context_length: int, split: Optional[Split]):
        """The fold of the run's length and the test's family, built without any run of that family, or None without
        `rag.memory`. The memory and the run must both be on the same split, or both on none."""
        if rag is None or rag.memory is None:
            return None
        if rag.memory_mode != "insights":
            raise NotImplementedError(f"memory_mode {rag.memory_mode!r} is not available yet")
        built_on = memory_manifest(rag.memory).get("split")
        if (built_on or {}).get("sha256") != (None if split is None else split.sha256):
            raise ValueError(f"The memory under {rag.memory} was built on split {(built_on or {}).get('name')}, "
                             f"but this run is on split {None if split is None else split.name} "
                             f"(a memory and a run use the same split, or both none)")
        return memory_for(rag.memory, test_name, context_length)

    def _logged_task_template(self, results: list[dict]) -> str:
        """The template of the prompts this test sent: tool mode's own, unless every request fell back to the whole
        text, which is sent in the test's task_template."""
        if self.rag is None or self.rag.mode != "tool":
            return self.task_template
        if results and all((res.get("rag") or {}).get("fallback") == "whole_text" for res in results):
            return self.task_template
        if self.memory is not None:
            return memory_task_template(search_task_template(self.rag))
        return search_task_template(self.rag)

    def _evaluate_response(self, response: str, gold_answers = None) -> int:
        if gold_answers is None:
            gold_answers = self.gold_answers
        if self.metric == "EM":
            return int(response.strip() in gold_answers)
        elif self.metric == "contains":
            return int(any([gold_answer in response for gold_answer in gold_answers]))
        elif self.metric == "lastline_EM":
            return int(response.strip().split("\n")[-1] in gold_answers)
        elif self.metric == "lastline_contains":
            return int(any([gold_answer in response.strip().split("\n")[-1] for gold_answer in gold_answers]))
        else:
            raise ValueError(f"Invalid metric: {self.metric}")

    async def _generate_with_rag(self, text: str, question: str, needle: str) -> dict:
        context, info = await retrieve_context(
            text, question, needle, self.rag, self.api_connector.encode, self.api_connector.decode,
            self.embedder.embed if self.embedder is not None else None,
            encode_in_thread=self.api_connector.encode_in_thread
        )
        if self._on_retrieval is not None:
            self._on_retrieval(info)
        if self.rag.full_text and context != text:
            # The whole text, then the retrieved chunks. When they are the whole text, the plain full-context prompt.
            context = text + FULL_TEXT_PASSAGES_HEADER + context
        elif self.rag.full_text:
            info = {**info, "fallback": "whole_text"}
        response = await self.api_connector.generate_response(
            system_prompt=self.system_prompt,
            user_prompt=self.task_template.format(haystack=context, question=question),
            max_tokens=self.model_config["max_tokens"],
            temperature=self.model_config["temperature"],
            top_p=self.model_config["top_p"]
        )
        return {**response, "rag": info}

    async def _generate_with_search(self, text: str, question: str, needle: str) -> dict:
        embed = self.embedder.embed if self.embedder is not None else None
        index = await build_index(text, self.rag, self.api_connector.encode, self.api_connector.decode, embed,
                                  encode_in_thread=self.api_connector.encode_in_thread)
        if not index.ranked:
            # The haystack fits in top_k chunks, so a search could only return all of it. Like inject mode, give the
            # model the whole text in the test's own prompt: the request equals full context, and comes from its cache.
            response = await self._generate_with_rag(text, question, needle)
            return {**response, "rag": {**response["rag"], **WHOLE_TEXT_FALLBACK}}
        haystack = {"haystack": text} if self.rag.full_text else {}
        user_prompt = search_task_template(self.rag).format(max_searches=self.rag.max_searches, question=question,
                                                             **haystack)
        if self.memory is not None:
            user_prompt = memory_prompt(self.memory, self.test_name, user_prompt)
        async for attempt in AsyncRetrying(reraise=True, wait=SEARCH_RETRY_WAIT, stop=SEARCH_RETRY_STOP,
                                           retry=retry_if_exception(_is_rate_limited)):
            with attempt:
                session = SearchSession(index, needle, self.rag, embed)   # a fresh search log and budget per attempt
                episode = await run_search_episode(self._search_agent, self._search_settings, session, user_prompt)
        info = session.log()
        if self._on_retrieval is not None:
            self._on_retrieval(info)
        return {**episode, "rag": info}

    def evaluate(self, progress: Optional[tqdm] = None, on_retrieval: Optional[Callable[[dict], None]] = None,
                 on_result: Optional[Callable[[dict], None]] = None) -> list:
        """Runs `evaluate_async` to completion on the current event loop."""
        return asyncio.get_event_loop().run_until_complete(
            self.evaluate_async(progress=progress, on_retrieval=on_retrieval, on_result=on_result))

    async def evaluate_async(self, progress: Optional[tqdm] = None, on_retrieval: Optional[Callable[[dict], None]] = None,
                             on_result: Optional[Callable[[dict], None]] = None) -> list:
        """
        Runs the test, (over)writes its result file and returns the per-request results. Requests
        already in the request cache are not sent again, so re-running a test only pays for what is missing.
        `progress`, when given, is advanced by one as each request finishes and receives this test's messages.
        `on_retrieval`, when given, is called with each request's retrieval log (RAG only) as soon as its retrieval is done
        (in tool mode, when its episode is done).
        `on_result`, when given, is called with each request's result as soon as it finishes, before `progress` advances.
        """
        self._on_retrieval = on_retrieval
        write = progress.write if progress is not None else print
        np.random.seed(self.seed)
        outputs = {
            "eval_name": self.eval_name,
            "test_name": self.test_name,
            "model_name": self.model_name,
            "model_config_path": self.model_config_path,
            "retrieval_question": self.retrieval_question,
            "needle": self.needle,
            "gold_answers": self.gold_answers,
            "system_prompt": self.api_connector.SYSTEM_PROMPT if self.use_default_system_prompt else self.system_prompt,
            "use_default_system_prompt": self.use_default_system_prompt,
            "task_template": None,   # set once the results show which prompt was sent
            "haystack_path": self.haystack_path,
            "haystack_hash": self.haystack.get_hash(),
            "context_length": self.context_length,
            "character_set": self.character_set,
            "document_depth_percent_min": self.document_depth_percent_min,
            "document_depth_percent_max": self.document_depth_percent_max,
            "document_depth_percent_intervals": self.document_depth_percent_intervals,
            "shift": self.shift,
            "static_depth": self.static_depth,
            "metric": self.metric,
            "result_dir": self.results_dir,
            "log_placements_dir": self.log_placements_dir,
            "seed": self.seed,
            "results": []
        }
        if self.distractor is not None:
            outputs["distractor"] = self.distractor
        kept_depths = None
        if self.depth_sample is not None:
            outputs["depth_sample"] = {"n": self.depth_sample, "seed": self.depth_sample_seed}
            kept_depths = sampled_depth_indices(self.document_depth_percent_intervals, self.depth_sample,
                                                self.depth_sample_seed, self.seed, self.test_name)
        if self.split is not None:
            outputs["split"] = {"name": self.split.name, "sha256": self.split.sha256, "part": "test"}
            kept_depths = self.split_depths
        if self.rag is not None:
            # RETRIEVERS is read here, not at import, so the file records the method that produced it
            outputs["rag"] = {**self.rag.logged(), "retriever": dict(RETRIEVERS[self.rag.method])}
            if self.embedder is not None:
                outputs["rag"]["embedding_config"] = self.embedder.logged_config
            if self.memory is not None:
                outputs["rag"]["memory_fold"] = self.memory.meta["held_out_family"]
                outputs["rag"]["memory_fingerprint"] = self.memory.fingerprint
                outputs["rag"]["memory_source"] = memory_manifest(self.rag.memory)["source"]
        # Logged so the report can show the settings the results were produced with
        outputs["model_config"] = self.logged_model_config
        results_path = os.path.join(self.results_dir, f"{self.eval_name}.json")

        async_tasks = []
        for depth_index, i in enumerate(np.linspace(self.document_depth_percent_min, self.document_depth_percent_max, self.document_depth_percent_intervals)):
            needle_depth = i / 100
            api_output = {}
            if "{CHAR}" in self.needle:
                if type(self.character_set) is not list:
                    raise ValueError("Character set not provided")
                selected_character = str(np.random.choice(self.character_set))
                api_output["selected_character"] = selected_character
                needle = self.needle.replace("{CHAR}", selected_character)
            else:
                needle = self.needle

            if "{CHAR}" in self.retrieval_question:
                retrieval_question = self.retrieval_question.replace("{CHAR}", selected_character)
            else:
                retrieval_question = self.retrieval_question

            placement_output = self.haystack.generate_w_needle_placement(
                needle=needle, 
                token_count_func=self.api_connector.token_count,
                encoding_func=self.api_connector.encode,
                decoding_func=self.api_connector.decode,
                context_length=self.context_length,
                depth=needle_depth,
                shift=self.shift,
                static_depth=self.static_depth,
                distractor=self.distractor
            )
            # After the draws above, so a sampled run places its needles and picks its characters as the full run does
            if kept_depths is not None and depth_index not in kept_depths:
                continue

            if self.rag is None:
                filled_template = self.task_template.format(haystack=placement_output["text"], question=retrieval_question)
                async_tasks.append(self.api_connector.generate_response(
                    system_prompt=self.system_prompt,
                    user_prompt=filled_template,
                    max_tokens=self.model_config["max_tokens"], 
                    temperature=self.model_config["temperature"],
                    top_p=self.model_config["top_p"]
                ))
            elif self.rag.mode == "tool":
                async_tasks.append(self._generate_with_search(placement_output["text"], retrieval_question, needle))
            else:
                async_tasks.append(self._generate_with_rag(placement_output["text"], retrieval_question, needle))

            api_output["placement_metadata"] = {k: v for k, v in placement_output.items() if k != "text"}

            outputs["results"].append(api_output)

            if self.log_placements:
                placement_log_path = os.path.join(self.log_placements_dir, f"{self.eval_name}_{str(np.round(i, 3))}.txt")
                with open(placement_log_path, "w") as file:
                    file.write(placement_output["text"])

        async def tick(task):
            try:
                result = await task
                if on_result is not None:
                    on_result(result)
                return result
            finally:
                if progress is not None:
                    progress.update(1)

        # Everything above is synchronous, so tests run concurrently seed numpy and place their needles without
        # interleaving: the placements are the same as in a sequential run.
        # Let every request finish before failing on one: each response is cached as it arrives,
        # so a re-run only pays for the requests that failed
        responses = await asyncio.gather(*map(tick, async_tasks), return_exceptions=True)
        errors = [response for response in responses if isinstance(response, BaseException)]
        if errors:
            raise errors[0]

        for i in range(len(responses)):
            outputs["results"][i]["metric"] = self._evaluate_response(responses[i]["response"], gold_answers=[outputs["results"][i]["selected_character"]]) if "{CHAR}" in self.needle else self._evaluate_response(responses[i]["response"])
            for k, v in responses[i].items():
                outputs["results"][i][k] = v
            
        outputs["task_template"] = self._logged_task_template(outputs["results"])

        # One file per model, test, haystack and context length; written atomically so a crash keeps the previous version
        if os.path.exists(results_path):
            changed = changed_settings(results_path, outputs)
            if changed:
                write(f"Warning: overwriting {results_path}, which was produced with different settings: {', '.join(changed)}. "
                      "Use a separate parent_results_dir to keep both.")
            elif progress is None:
                print(f"Overwriting {results_path}")
        write_json_atomic(results_path, outputs, indent=4)
        
        if progress is None:
            print(f"Results saved at {results_path}")
            print(cost_summary(outputs["results"]))
        return outputs["results"]

    


if __name__ == "__main__":
    parser = ArgumentParser(description="NoLiMa Tester")
    parser.add_argument('--config', action=ActionConfigFile, help='Path to a configuration YAML file.')
    parser.add_argument("--model_name", type=str, help="Name of the model to test")
    parser.add_argument("--model_configs_dir", type=str, help="Directory containing model configurations")
    parser.add_argument("--needle", type=str, help="Needle to search in the haystack")
    parser.add_argument("--haystack_path", type=str, help="Path to the haystack file")
    parser.add_argument("--results_dir", type=str, help="Directory to save results")
    parser.add_argument("--retrieval_question", type=str, help="Question to retrieve the needle")
    parser.add_argument("--gold_answers", type=str, help="Gold answers to evaluate the response")
    parser.add_argument("--system_prompt", type=str, help="System prompt for the model")
    parser.add_argument("--use_default_system_prompt", type=bool, default=False, help="Use default system prompt")
    parser.add_argument("--task_template", type=str, help="Task template for the model")
    parser.add_argument("--system_prompt", type=str, help="System prompt for the model")
    parser.add_argument("--context_length", type=int, help="Context length for the needle placement")
    parser.add_argument("--document_depth_percent_min", type=int, default=0, help="Minimum document depth percentage")
    parser.add_argument("--document_depth_percent_max", type=int, default=100, help="Maximum document depth percentage")
    parser.add_argument("--document_depth_percent_intervals", type=int, default=35, help="Number of intervals between min and max depth")
    parser.add_argument("--static_depth", type=float, default=-1, help="Static depth for needle placement")
    parser.add_argument("--metric", type=str, default="EM", help="Evaluation metric")
    parser.add_argument("--log_placements_dir", type=str, default="", help="Directory to save needle placements for debugging")
    parser.add_argument("--test_name", type=str, default="", help="Name of the test")
    parser.add_argument("--seed", type=int, default=42, help="Seed for random character selection")
    parser.add_argument("--distractor", type=str, default="", help="Distractor text placed in the haystack")
    parser.add_argument("--request_cache_dir", type=str, default=DEFAULT_REQUEST_CACHE_DIR, help="Directory of the LLM request cache, shared by all runs")
    parser.add_argument("--use_request_cache", type=bool, default=True, help="Answer identical requests from the request cache instead of the API")

    args = parser.parse_args()

    tester = NoLiMa_Tester(
        model_name=args.model_name,
        model_configs_dir=args.model_configs_dir,
        needle=args.needle,
        haystack_path=args.haystack_path,
        results_dir=args.results_dir,
        retrieval_question=args.retrieval_question,
        gold_answers=args.gold_answers,
        system_prompt=args.system_prompt,
        use_default_system_prompt=args.use_default_system_prompt,
        task_template=args.task_template,
        context_length=args.context_length,
        document_depth_percent_min=args.document_depth_percent_min,
        document_depth_percent_max=args.document_depth_percent_max,
        document_depth_percent_intervals=args.document_depth_percent_intervals,
        static_depth=args.static_depth,
        metric=args.metric,
        seed=args.seed,
        distractor=args.distractor if args.distractor != "" else None,
        request_cache_dir=args.request_cache_dir,
        use_request_cache=args.use_request_cache,
    )

    tester.evaluate()

