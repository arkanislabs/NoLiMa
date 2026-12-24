"""A fixed train/test split of the needle depths, one per (test, haystack file).

The split file (evaluation/splits/*.json) is written by make_split.py and read by the runner and the memory builder.
"""
import hashlib
import json
import zlib
from dataclasses import dataclass

import numpy as np


def test_names(needle_set: list) -> list:
    """The test names run_tests.py builds: <id>_<test_id>_<question_type>, question types outermost."""
    return [f"{config['id']}_{test_id}_{question_type}"
            for config in needle_set
            for question_type in config["questions"]
            for test_id in config["tests"]]


test_names.__test__ = False  # not a pytest test


def make_split(test_names: list, haystack_files: list, n_depths: int = 26, n_test: int = 10, seed: int = 0) -> dict:
    """Draws the test depth indices of every test and haystack file. Independent of input order and of numpy's global state."""
    test = {}
    for name in sorted(test_names):
        test[name] = {}
        for haystack in sorted(haystack_files):
            rng = np.random.default_rng([seed, zlib.crc32(name.encode("utf-8")), zlib.crc32(haystack.encode("utf-8"))])
            test[name][haystack] = sorted(int(i) for i in rng.choice(n_depths, n_test, replace=False))
    return {"name": f"depth{n_test}_seed{seed}", "n_depths": n_depths, "n_test": n_test, "seed": seed, "test": test}


@dataclass(frozen=True)
class Split:
    name: str
    sha256: str
    n_depths: int
    test: dict

    @property
    def n_test(self) -> int:
        """Test depths per test and haystack file."""
        return len(next(iter(next(iter(self.test.values())).values())))

    def test_depths(self, test_name: str, haystack_file: str) -> set:
        try:
            return set(self.test[test_name][haystack_file])
        except KeyError:
            raise KeyError(f"split {self.name} has no test depths for test {test_name!r} and haystack {haystack_file!r}") from None

    def is_test(self, test_name: str, haystack_file: str, depth_index: int) -> bool:
        return depth_index in self.test_depths(test_name, haystack_file)


def load_split(path: str) -> Split:
    with open(path, "rb") as file:
        raw = file.read()
    data = json.loads(raw)
    return Split(name=data["name"], sha256=hashlib.sha256(raw).hexdigest(), n_depths=data["n_depths"], test=data["test"])


def usable_for_memory(res: dict) -> bool:
    """An episode the memory can be compiled from: it has model turns and was not answered from the whole text."""
    return bool(res.get("turns")) and (res.get("rag") or {}).get("fallback") != "whole_text"


def depth_index(data: dict, res: dict) -> int:
    """The index in the depth grid of a result's depth, which is stored as a float."""
    grid = np.linspace(data["document_depth_percent_min"], data["document_depth_percent_max"],
                       data["document_depth_percent_intervals"]) / 100
    depth = res["placement_metadata"]["depth"]
    matches = np.flatnonzero(np.isclose(grid, depth))
    if len(matches) != 1:
        raise ValueError(f"depth {depth} matches {len(matches)} of the {len(grid)} grid depths")
    return int(matches[0])
