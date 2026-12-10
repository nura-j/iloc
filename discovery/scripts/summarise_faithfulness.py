"""Median faithfulness by edge budget for circuit records, per folder and task.

Each records folder (for example one discovery setting of a pilot) gives one
block: its attribution method, integrated-gradient steps and edge selection,
then per task the median faithfulness at every budget of the sweep, with the
median number of connected edges in brackets where the records have it.

    python -m discovery.scripts.summarise_faithfulness --dirs analysis/pilot/*/gpt2_multi/results
"""

import argparse
import glob
import json
import os
import statistics
from collections import defaultdict


def summarise(results_dir: str, tasks=None):
    """(settings, {task: {budget: (median faithfulness, median edges or None, n)}})."""
    by = defaultdict(lambda: defaultdict(list))
    settings = None
    for path in sorted(glob.glob(os.path.join(results_dir, "*_results.json"))):
        with open(path) as f:
            record = json.load(f)
        task = os.path.basename(path).split("_v")[0]
        if tasks and task not in tasks:
            continue
        layer0 = record.get("layer0") or {}
        settings = (layer0.get("attribution_method"), layer0.get("ig_steps") or 3,
                    layer0.get("edge_selection") or "topn")
        metrics = record["layer1"]["metrics"]
        sweep = metrics.get("k_sweep") or {str(record["layer1"]["circuit"]["num_edges"]): {
            "faithfulness": metrics["faithfulness"], "num_edges": record["layer1"]["circuit"]["num_edges"]}}
        for k, v in sweep.items():
            by[task][int(k)].append((v["faithfulness"], v.get("num_edges")))
    table = {}
    for task, budgets in by.items():
        table[task] = {}
        for k, vals in sorted(budgets.items()):
            edges = [e for _, e in vals if e is not None]
            table[task][k] = (statistics.median(f for f, _ in vals),
                              statistics.median(edges) if edges else None, len(vals))
    return settings, table


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dirs", nargs="+", required=True, help="Records folders (shell globs are expanded)")
    ap.add_argument("--tasks", nargs="+", default=None, help="Task keys, e.g. ioi source (default: all)")
    args = ap.parse_args()
    for results_dir in args.dirs:
        settings, table = summarise(results_dir, args.tasks)
        if not table:
            continue
        method, steps, selection = settings
        print(f"{results_dir}  [{method}, {steps} IG steps, {selection}]")
        for task, budgets in sorted(table.items()):
            cells = [f"{k}:{f:.2f}" + (f"({e:.0f})" if e is not None else "") for k, (f, e, _) in budgets.items()]
            n = max(c for _, _, c in budgets.values())
            print(f"  {task:12} n={n}  " + "  ".join(cells))


if __name__ == "__main__":
    main()
