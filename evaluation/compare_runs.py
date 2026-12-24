"""
Paired comparison of two NoLiMa runs, per context length. A request is paired with the one in the other run that has
the same result file and the same needle depth, not the same list position, so a run holding a sample of the depths
pairs with a full run on the depths they share. Requests at depths only one run has are counted as unmatched, not
dropped silently; files only one run has are counted as unpaired. The same depth with a different placement or
character is an error.
Gained: wrong in the base run, right in the new one; lost: the reverse. The p-value is an exact two-sided McNemar test
on those discordant pairs. The requests of one result file share its test and haystack and differ only in the
needle's depth, so they are not independent: the file-level sign test counts the files whose score went up or down,
which is the more cautious of the two. The 95% CI of the accuracy difference is a bootstrap that resamples whole result
files (test x haystack), so it respects that dependence; McNemar's p-value does not. Needle found and searches per request come from tool-mode RAG logs, when the run has them.
Names seen only in memory counts, for a run with a memory, its wrong answers that name a character of the needle set which
the memory text holds and none of the passages the episode's searches returned. That is evidence of a leak from the memory,
not proof: the model can also guess a name. The memory text is what the model could read: in `insights` mode the memory
block and the test's recommended runs (the raw traces and compilations are never shown to it), in `wikitrace` mode every
file of the fold. It re-places the needle in the haystack and tokenizes it again, so it
needs the repository root on PYTHONPATH and the haystack (`--haystack-dir`, else the result file's haystack_path, relative
to evaluation/); runs without a memory, and runs without such an answer, load neither.

Run from the repository root or evaluation/:
    uv run python evaluation/compare_runs.py <base_run_dir> <new_run_dir> [--lengths 1000 2000] [--pool 2000 4000]
    ... --split evaluation/splits/depth10_seed0.json   # only the split's test depths
For runs with a memory:
    PYTHONPATH=. uv run python evaluation/compare_runs.py <base_run_dir> <new_run_dir> --haystack-dir data/haystack/rand_shuffle
"""
import argparse
import glob
import json
import os
import re
from math import comb
from pathlib import Path
from typing import Optional

import numpy as np

from gather_results import format_length
from split_metrics import filter_to_test
from splits import Split, load_split

EVALUATION_DIR = os.path.dirname(os.path.abspath(__file__))


def mcnemar_exact(gained: int, lost: int) -> float:
    """Two-sided exact McNemar test: the discordant pairs against a fair coin."""
    n = gained + lost
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n)


def cluster_bootstrap_ci(pairs_by_group: dict[str, list[tuple[dict, dict]]], n_boot: int = 2000,
                         seed: int = 0) -> tuple[float, float]:
    """95% CI of new - base accuracy in points, resampling whole groups (result files) with replacement."""
    gain = np.array([sum(bool(n["metric"]) - bool(b["metric"]) for b, n in group) for group in pairs_by_group.values()])
    size = np.array([len(group) for group in pairs_by_group.values()])
    picks = np.random.default_rng(seed).integers(0, len(gain), size=(n_boot, len(gain)))
    diffs = 100 * gain[picks].sum(axis=1) / size[picks].sum(axis=1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(low), float(high)


def _load(run_dir: str) -> dict[str, dict]:
    """Result files of a run, keyed by their path under the run (CL folder, test, file name)."""
    paths = glob.glob(os.path.join(run_dir, "CL*", "*", "*.json"))
    loaded = {}
    for path in paths:
        with open(path) as f:
            loaded[os.path.relpath(path, run_dir)] = json.load(f)
    return loaded


def _mean(values: list) -> Optional[float]:
    return None if not values or any(v is None for v in values) else sum(values) / len(values)


def _rag_value(res: dict, key: str):
    rag = res.get("rag")
    return None if rag is None else rag.get(key)


def _row(pairs: list[tuple[dict, dict, str]], unpaired_base: int, unpaired_new: int,
         unmatched_base: int = 0, unmatched_new: int = 0, base_names: Optional[int] = None,
         new_names: Optional[int] = None) -> dict:
    gained = sum(not b["metric"] and n["metric"] for b, n, _ in pairs)
    lost = sum(b["metric"] and not n["metric"] for b, n, _ in pairs)
    file_change: dict[str, int] = {}
    for b, n, key in pairs:
        file_change[key] = file_change.get(key, 0) + bool(n["metric"]) - bool(b["metric"])
    files_better = sum(change > 0 for change in file_change.values())
    files_worse = sum(change < 0 for change in file_change.values())

    by_file: dict[str, list[tuple[dict, dict]]] = {}
    for b, n, key in pairs:
        by_file.setdefault(key, []).append((b, n))

    def pct(values):
        mean = _mean([None if v is None else float(bool(v)) for v in values])
        return None if mean is None else 100 * mean

    return {
        "n_paired": len(pairs),
        "base_acc": 100 * _mean([b["metric"] for b, _, _ in pairs]) if pairs else None,
        "new_acc": 100 * _mean([n["metric"] for _, n, _ in pairs]) if pairs else None,
        "gained": gained,
        "lost": lost,
        "mcnemar_p": mcnemar_exact(gained, lost),
        "files_better": files_better,
        "files_worse": files_worse,
        "file_p": mcnemar_exact(files_better, files_worse),
        "base_needle": pct([_rag_value(b, "needle_retrieved") for b, _, _ in pairs]),
        "new_needle": pct([_rag_value(n, "needle_retrieved") for _, n, _ in pairs]),
        "base_searches": _mean([_rag_value(b, "n_searches") for b, _, _ in pairs]),
        "new_searches": _mean([_rag_value(n, "n_searches") for _, n, _ in pairs]),
        "unpaired_base": unpaired_base,
        "unpaired_new": unpaired_new,
        "unmatched_base": unmatched_base,
        "unmatched_new": unmatched_new,
        "base_names": base_names,
        "new_names": new_names,
        "diff_ci": cluster_bootstrap_ci(by_file) if pairs else None,
    }


def _by_depth(key: str, results: list[dict]) -> dict[float, dict]:
    by_depth: dict[float, dict] = {}
    for res in results:
        depth = res["placement_metadata"]["depth"]
        if depth in by_depth:
            raise ValueError(f"{key}: two results at depth {depth}")
        by_depth[depth] = res
    return by_depth


def _load_filtered(run_dir: str, split: Optional[Split]) -> dict[str, dict]:
    loaded = _load(run_dir)
    return loaded if split is None else dict(filter_to_test(list(loaded.items()), split))


def paired_requests(base_dir: str, new_dir: str) -> tuple[dict[int, list], dict[int, list[int]], dict[int, list[int]]]:
    """Per context length: the (base, new, result file) triples paired on file and depth, the counts of files found in
    only one run, and the counts of requests at a depth only one run has (within files both runs have)."""
    return _pair(_load(base_dir), _load(new_dir))


def _pair(base: dict[str, dict], new: dict[str, dict]) -> tuple[dict[int, list], dict[int, list[int]], dict[int, list[int]]]:
    pairs: dict[int, list] = {}
    unpaired: dict[int, list[int]] = {}
    unmatched: dict[int, list[int]] = {}
    for key in sorted(set(base) | set(new)):
        data = base.get(key) or new[key]
        length = data["context_length"]
        pairs.setdefault(length, [])
        counts = unpaired.setdefault(length, [0, 0])
        unmatched_counts = unmatched.setdefault(length, [0, 0])
        if key not in new:
            counts[0] += 1
            continue
        if key not in base:
            counts[1] += 1
            continue
        b_by_depth = _by_depth(key, base[key]["results"])
        n_by_depth = _by_depth(key, new[key]["results"])
        for depth, b in b_by_depth.items():
            n = n_by_depth.get(depth)
            if n is None:
                unmatched_counts[0] += 1
                continue
            if (b["placement_metadata"] != n["placement_metadata"]
                    or b.get("selected_character") != n.get("selected_character")):
                raise ValueError(f"{key}, depth {depth}: the placement or character differs between the two runs")
            pairs[length].append((b, n, key))
        unmatched_counts[1] += len(set(n_by_depth) - set(b_by_depth))
    return pairs, unpaired, unmatched


def _has_word(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text) is not None


class _NameCheck:
    """Counts the wrong answers of a run that name a character only its memory holds. The memory files, the books and the
    tokenizer are read on first use, so a run without a memory, or without a wrong answer that names a character the
    memory holds, reads none of them."""

    def __init__(self, haystack_dir: Optional[str]):
        self.haystack_dir = haystack_dir
        self._memory_texts: dict[tuple, str] = {}
        self._connectors: dict[str, object] = {}
        self._books: dict[str, object] = {}

    def count(self, files: dict[str, dict], results: list[tuple[dict, str]]) -> Optional[int]:
        """Over the given (result, file key) pairs of a run; None when no file of the run has a memory."""
        if not any("memory" in (data.get("rag") or {}) for data in files.values()):
            return None
        return sum(self._names_only_from_memory(files[key], next(i for i, r in enumerate(files[key]["results"]) if r is res))
                   for res, key in results if "memory" in (files[key].get("rag") or {}))

    def _memory_text(self, data: dict) -> str:
        """The memory text the run's model could read, from the fold the run used (which must be the one it logged). In
        insights mode, the memory block and the test's recommended runs, built by the prompt's own functions, since the
        model sees nothing else; in wikitrace mode, every model-readable file of the fold."""
        from search_agent import memory_prompt
        from wikitrace.store import LAYERS, memory_for
        rag = data["rag"]
        root = os.path.join(EVALUATION_DIR, rag["memory"])   # relative to evaluation/, like the runner
        key = (root, data["context_length"], rag["memory_fold"], rag["memory_mode"],
               data["test_name"] if rag["memory_mode"] == "insights" else None)
        if key not in self._memory_texts:
            corpus = memory_for(root, data["test_name"], data["context_length"])
            if corpus.fingerprint != rag["memory_fingerprint"]:
                raise ValueError(f"The memory under {corpus.root} is not the one this run used (fingerprint differs)")
            if rag["memory_mode"] == "insights":
                self._memory_texts[key] = memory_prompt(corpus, data["test_name"], "")
            else:
                self._memory_texts[key] = "\n".join(
                    corpus.read(path.relative_to(corpus.root).as_posix())
                    for layer in LAYERS for path in sorted((corpus.root / layer).rglob("*")) if path.is_file())
        return self._memory_texts[key]

    def _chunks(self, data: dict, i: int) -> list[str]:
        from async_api_connector import APIConnector
        from data.book_haystack import BookHaystack
        from traces import place_episode
        config = json.dumps(data["model_config"], sort_keys=True)
        if config not in self._connectors:   # the logged config: the tokenizer loads, no request is sent
            self._connectors[config] = APIConnector(cache=None, **data["model_config"])
        connector = self._connectors[config]
        path = data["haystack_path"]
        path = str(Path(self.haystack_dir) / Path(path).name) if self.haystack_dir else str(Path(EVALUATION_DIR) / path)
        if path not in self._books:
            self._books[path] = BookHaystack(path)
        _, _, chunks = place_episode(data, i, connector.encode, connector.decode, self._books[path])
        return chunks

    def _names_only_from_memory(self, data: dict, i: int) -> bool:
        res = data["results"][i]
        if res["metric"] or (res.get("rag") or {}).get("fallback") == "whole_text":
            return False
        named = [name for name in data.get("character_set") or [] if _has_word(res["response"], name)]
        if not named:
            return False
        named = [name for name in named if _has_word(self._memory_text(data), name)]
        if not named:
            return False
        chunks = self._chunks(data, i)
        if len(chunks) != res["rag"]["n_chunks"]:
            raise ValueError(f"Episode {i}: the haystack gives {len(chunks)} chunks, the result file logged n_chunks "
                             f"{res['rag']['n_chunks']}: it is not the haystack the run used")
        passages = "\n".join(chunks[j] for search in res["rag"]["searches"] for j in search["retrieved"])
        return any(not _has_word(passages, name) for name in named)


def compare(base_dir: str, new_dir: str, lengths: Optional[list[int]] = None,
            haystack_dir: Optional[str] = None, split: Optional[Split] = None) -> dict[int, dict]:
    """Per context length: paired accuracy with the bootstrap CI of the difference, gained and lost requests, McNemar p,
    files better and worse with their sign test p, needle found, searches, the unmatched requests and the names seen only
    in memory (which look for the books in `haystack_dir`). With a `split`, both runs are cut to its test depths first."""
    base, new = _load_filtered(base_dir, split), _load_filtered(new_dir, split)
    pairs, unpaired, unmatched = _pair(base, new)
    names = _NameCheck(haystack_dir)
    rows = {}
    for length in sorted(pairs):
        if lengths is None or length in lengths:
            rows[length] = _row(pairs[length], *unpaired[length], *unmatched[length],
                                names.count(base, [(b, key) for b, _, key in pairs[length]]),
                                names.count(new, [(n, key) for _, n, key in pairs[length]])) | {"_pairs": pairs[length]}
    return rows


def _sum_or_none(values: list[Optional[int]]) -> Optional[int]:
    """The sum of the counts a run has; None if it has none (the run has no memory)."""
    counts = [v for v in values if v is not None]
    return sum(counts) if counts else None


def _fmt(value, digits=1, signed=False) -> str:
    if value is None:
        return "–"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _fmt_ci(ci: Optional[tuple[float, float]]) -> str:
    return "–" if ci is None else f"[{_fmt(ci[0], signed=True)}, {_fmt(ci[1], signed=True)}]"


def _table_line(label: str, row: dict) -> str:
    delta = None if row["base_acc"] is None else row["new_acc"] - row["base_acc"]
    return (f"| {label} | {row['n_paired']} | {_fmt(row['base_acc'])} | {_fmt(row['new_acc'])} | {_fmt(delta, signed=True)} "
            f"| {row['gained']} | {row['lost']} | {_fmt_p(row['mcnemar_p'])} "
            f"| {row['files_better']} / {row['files_worse']} ({_fmt_p(row['file_p'])}) "
            f"| {_fmt(row['base_needle'])} → {_fmt(row['new_needle'])} "
            f"| {_fmt(row['base_searches'], 2)} → {_fmt(row['new_searches'], 2)} "
            f"| {row['unpaired_base']} / {row['unpaired_new']} "
            f"| {_fmt_ci(row['diff_ci'])} | {row['unmatched_base']} / {row['unmatched_new']} "
            f"| {_fmt(row['base_names'], 0)} / {_fmt(row['new_names'], 0)} |")


def format_table(rows: dict[int, dict], pool: Optional[list[int]] = None) -> str:
    """A markdown table, one line per length, then a line pooled over the `pool` lengths (all of them by default)."""
    lines = ["| Context length | Paired requests | Base acc. | New acc. | Δ points | Gained | Lost | McNemar p "
             "| Files better / worse (sign test p) | Needle found (%) | Searches / request | Unpaired files (base / new) "
             "| 95% CI of Δ | Unmatched requests (base / new) | Names seen only in memory (base / new) |",
             "|:---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|"]
    lines += [_table_line(format_length(length), row) for length, row in rows.items()]
    pool = [length for length in (pool or list(rows)) if length in rows]
    if pool:
        pooled = _row([pair for length in pool for pair in rows[length]["_pairs"]],
                      sum(rows[length]["unpaired_base"] for length in pool),
                      sum(rows[length]["unpaired_new"] for length in pool),
                      sum(rows[length]["unmatched_base"] for length in pool),
                      sum(rows[length]["unmatched_new"] for length in pool),
                      _sum_or_none([rows[length]["base_names"] for length in pool]),
                      _sum_or_none([rows[length]["new_names"] for length in pool]))
        lines.append(_table_line("Pooled " + ", ".join(format_length(length) for length in pool), pooled))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base_run_dir")
    parser.add_argument("new_run_dir")
    parser.add_argument("--lengths", type=int, nargs="+", help="context lengths to show (default: all in either run)")
    parser.add_argument("--pool", type=int, nargs="+", help="lengths of the pooled line (default: all shown)")
    parser.add_argument("--haystack-dir", default=None,
                        help="Folder of the haystack files, matched by file name, in place of the result files' haystack_path; "
                             "used for the names seen only in memory")
    parser.add_argument("--split", default=None, help="Split file (evaluation/splits/*.json): compare only its test depths")
    args = parser.parse_args()
    split = None if args.split is None else load_split(args.split)
    print(f"Base: {args.base_run_dir}\nNew:  {args.new_run_dir}\n")
    print(format_table(compare(args.base_run_dir, args.new_run_dir, args.lengths, args.haystack_dir, split), args.pool))


if __name__ == "__main__":
    main()
