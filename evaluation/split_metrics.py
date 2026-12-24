"""Every run's metrics on the test depths of a split (evaluation/splits/*.json), without the examples a memory could be built from.

The same summary table gather_results.py writes into the report's "Test split" section:
  python evaluation/split_metrics.py [RESULTS_DIR ...] [--split evaluation/splits/depth10_seed0.json]
"""
import argparse
import copy
import os

from splits import Split, depth_index, load_split

EVALUATION_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SPLIT_PATH = os.path.join(EVALUATION_DIR, "splits", "depth10_seed0.json")


def filter_to_test(loaded: list, split: Split) -> list:
    """Copies of the (path, data) result files with only the requests at test depths. Files whose test or haystack is
    not in the split, with another depth grid than the split's (its n_depths), whose depths are not on that grid, or that keep no request are dropped. The input is not changed."""
    kept = []
    for path, data in loaded:
        haystack = os.path.basename(data.get("haystack_path", ""))
        if data["test_name"] not in split.test or haystack not in split.test[data["test_name"]]:
            continue
        if data["document_depth_percent_intervals"] != split.n_depths:   # e.g. a 3-depth smoke run: its indices mean other depths
            continue
        try:
            results = [res for res in data["results"] if split.is_test(data["test_name"], haystack, depth_index(data, res))]
        except ValueError:   # a depth off the grid: not a run of this split's depth grid
            continue
        if results:
            kept.append((path, {**{k: copy.deepcopy(v) for k, v in data.items() if k != "results"}, "results": copy.deepcopy(results)}))
    return kept


def main() -> None:
    from gather_results import DEFAULT_RESULTS_DIR, load_result_files, summarize_runs, summary_table
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dirs", nargs="*", default=[DEFAULT_RESULTS_DIR])
    parser.add_argument("--split", default=DEFAULT_SPLIT_PATH)
    args = parser.parse_args()
    split = load_split(args.split)
    loaded = [file for results_dir in args.results_dirs for file in load_result_files(results_dir)]
    print(f"{split.name}: {split.n_test} of {split.n_depths} depths per test and haystack\n")
    print("\n".join(summary_table(summarize_runs(filter_to_test(loaded, split), n_examples=0))))


if __name__ == "__main__":
    main()
