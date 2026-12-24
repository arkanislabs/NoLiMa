"""Writes the train/test split of the needle depths (see splits.py).

  python make_split.py --needle-set ../data/needlesets/needle_set.json --haystack-dir ../data/haystack/rand_shuffle \
      --n-test 10 --seed 0 --out splits/depth10_seed0.json [--source results/<run>]

With --source, prints per context length, for the run's results: the test examples, the accuracy on them, and the
tests without a wrong train example (fallbacks to the whole text and results without turns do not count).
"""
import argparse
import json
import os
import sys
from collections import defaultdict

from splits import depth_index, make_split, test_names


def render(split: dict) -> str:
    return json.dumps(split, indent=2, sort_keys=True) + "\n"


def write_split(split: dict, out: str) -> None:
    text = render(split)
    if os.path.exists(out):
        with open(out) as file:
            if file.read() != text:
                sys.exit(f"{out} exists and differs; refusing to overwrite")
        return
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as file:
        file.write(text)


def source_table(split: dict, source: str) -> list:
    """Rows (context length, test examples, accuracy on them, tests with no wrong train example) over a run's result files."""
    n_test, n_right = defaultdict(int), defaultdict(int)
    wrong_train, tests = defaultdict(set), defaultdict(set)
    for root, _, files in os.walk(source):
        for name in sorted(files):
            if not name.endswith(".json"):
                continue
            with open(os.path.join(root, name)) as file:
                data = json.load(file)
            length = data["context_length"]
            test, haystack = data["test_name"], os.path.basename(data["haystack_path"])
            test_depths = split["test"][test][haystack]
            tests[length].add(test)
            for res in data["results"]:
                if depth_index(data, res) in test_depths:
                    n_test[length] += 1
                    n_right[length] += res["metric"] == 1
                elif res.get("turns") and res.get("rag", {}).get("fallback") != "whole_text" and res["metric"] != 1:
                    wrong_train[length].add(test)
    return [(length, n_test[length], n_right[length] / n_test[length] if n_test[length] else float("nan"),
             len(tests[length] - wrong_train[length])) for length in sorted(tests)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--needle-set", required=True)
    parser.add_argument("--haystack-dir", required=True)
    parser.add_argument("--n-test", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-depths", type=int, default=26)
    parser.add_argument("--out", required=True)
    parser.add_argument("--source", help="a run directory to print per-length statistics for")
    args = parser.parse_args()

    with open(args.needle_set) as file:
        names = test_names(json.load(file))
    haystacks = sorted(f for f in os.listdir(args.haystack_dir) if f.endswith(".txt"))
    split = make_split(names, haystacks, n_depths=args.n_depths, n_test=args.n_test, seed=args.seed)
    write_split(split, args.out)
    print(f"{split['name']}: {len(names)} tests x {len(haystacks)} haystacks, {args.n_test} of {args.n_depths} depths each "
          f"= {len(names) * len(haystacks) * args.n_test} test examples -> {args.out}")
    if args.source:
        print(f"{'length':>7} {'test examples':>14} {'accuracy':>9} {'tests w/o wrong train':>22}")
        for length, n, accuracy, no_wrong in source_table(split, args.source):
            print(f"{length:>7} {n:>14} {accuracy:>9.3f} {no_wrong:>22}")


if __name__ == "__main__":
    main()
