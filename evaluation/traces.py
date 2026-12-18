"""
Rebuild a memory-tool episode as the model saw it: the conversation of its last request, with the full passages.

The request cache stores long strings only as a digest ({"sha256", "chars", ...}), so the passages a search returned
are recomputed from the result file and the haystack, and each is checked against its digest. A passage that does
not match is never returned: a wrongly rebuilt trace would teach a wrong memory.
"""
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Callable

from data.book_haystack import BookHaystack
from rag import RAGConfig, chunk_text
from search_agent import (EMPTY_QUERY_RESULT, PASSAGE_SEPARATOR, SEARCH_BUDGET_SPENT, search_task_template)


class TraceMismatch(ValueError):
    """Text in a stored request that nothing rebuilt from the result file and haystack reproduces."""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_digest(value) -> bool:
    return isinstance(value, dict) and "sha256" in value and "chars" in value


def _stored_request(cache_dir: str, request_hash: str) -> dict:
    paths = list(Path(cache_dir).glob(f"*/{request_hash[:2]}/{request_hash}.json"))
    if not paths:
        raise FileNotFoundError(f"No request cache entry for request {request_hash} under {cache_dir}")
    return json.loads(paths[0].read_text())["request"]


def _rag_config(logged: dict) -> RAGConfig:
    """The RAGConfig behind a result file's `rag` entry, which also logs the retriever and embedding settings."""
    return RAGConfig(**{f.name: logged[f.name] for f in dataclasses.fields(RAGConfig) if f.name in logged})


def _candidates(data: dict, config: RAGConfig, result: dict, question: str, placed_text: str,
                chunks: list[str]) -> dict[str, str]:
    """The texts the stored messages can hold, by sha256: the system and user prompts, and every search's passages."""
    haystack = {"haystack": placed_text} if config.full_text else {}
    texts = [
        data["system_prompt"],
        search_task_template(config).format(max_searches=config.max_searches, question=question, **haystack),
        EMPTY_QUERY_RESULT,
        SEARCH_BUDGET_SPENT,
    ]
    for search in result["rag"]["searches"]:
        if search["retrieved"]:
            texts.append(PASSAGE_SEPARATOR.join(f"[passage {j}]\n{chunks[j]}" for j in search["retrieved"]))
    return {_sha256(text): text for text in texts}


def _restore(value, candidates: dict[str, str]):
    """`value` with each digest replaced by the candidate it hashes; tool results short enough to be stored inline must
    be candidates too."""
    if _is_digest(value):
        if value["sha256"] not in candidates:
            raise TraceMismatch(f"No rebuilt text has sha256 {value['sha256']} ({value['chars']} chars, "
                                f"starting {value['head'][:60]!r})")
        return candidates[value["sha256"]]
    if isinstance(value, dict):
        restored = {k: _restore(v, candidates) for k, v in value.items()}
        if value.get("role") == "tool" and isinstance(value.get("content"), str) \
                and _sha256(value["content"]) not in candidates:
            raise TraceMismatch(f"A tool result of {len(value['content'])} chars is not what any search returns: "
                                f"{value['content'][:60]!r}")
        return restored
    if isinstance(value, list):
        return [_restore(v, candidates) for v in value]
    return value


def place_episode(data: dict, i: int, encode: Callable, decode: Callable,
                  haystack: BookHaystack) -> tuple[str, str, list[str]]:
    """
    The question, the haystack with the needle re-placed, and the haystack's chunks, of episode `i` of the result file
    `data`, as the run made them. Raises ValueError when the haystack cannot be re-placed or is not the run's book.
    """
    result = data["results"][i]
    if data.get("distractor"):
        raise ValueError("The result file has a distractor, which is placed with numpy's global random generator: "
                         "the haystack cannot be re-placed")
    if haystack.get_hash() != data["haystack_hash"]:
        raise ValueError(f"The haystack {haystack.book_path} is not the book of this result file (haystack_hash differs)")

    needle = data["needle"]
    question = data["retrieval_question"]
    if "selected_character" in result:
        needle = needle.replace("{CHAR}", result["selected_character"])
        question = question.replace("{CHAR}", result["selected_character"])
    placement = haystack.generate_w_needle_placement(
        needle=needle,
        token_count_func=lambda text: len(encode(text)),
        encoding_func=encode,
        decoding_func=decode,
        context_length=data["context_length"],
        depth=result["placement_metadata"]["depth"],
        shift=data["shift"],
        static_depth=data["static_depth"],
    )
    _, _, chunks = chunk_text(placement["text"], _rag_config(data["rag"]), encode, decode)
    return question, placement["text"], chunks


def rebuild_trace(data: dict, i: int, cache_dir: str, encode: Callable, decode: Callable,
                  haystack: BookHaystack) -> list[dict]:
    """
    The messages of episode `i` of the result file `data`: system, user, the assistant's tool calls, the tool results
    with their full passages, and the final answer. Raises FileNotFoundError when the cache entry is missing,
    TraceMismatch when a digest matches no rebuilt text, and ValueError when there is no trace to rebuild.
    """
    result = data["results"][i]
    rag = result.get("rag") or {}
    if rag.get("fallback") == "whole_text":
        raise ValueError(f"Episode {i} was answered with the whole text, without the search tool: no trace to rebuild")
    if not result.get("turns"):
        raise ValueError(f"Episode {i} has no model requests")
    question, placed_text, chunks = place_episode(data, i, encode, decode, haystack)
    config = _rag_config(data["rag"])

    stored = _stored_request(cache_dir, result["turns"][-1]["request_hash"])
    candidates = _candidates(data, config, result, question, placed_text, chunks)
    messages = _restore(stored["body"]["messages"], candidates)
    return messages + [{"role": "assistant", "content": result["response"]}]
