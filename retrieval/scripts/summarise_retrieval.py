"""Cluster bootstrap and per-query complementarity of a saved retrieval comparison.

Reads queries.csv and predictions.csv from --in_dir (compare_retrieval
outputs) and writes bootstrap.json (2,000 target-model resamples, seed 42,
with paired contrasts) and complementarity.json (top-ranked successes per
representation, their overlap, and three CFS + membership combinations).

    python -m retrieval.scripts.summarise_retrieval
    python -m retrieval.scripts.summarise_retrieval --resamples 10000
"""

import argparse
import csv
import json
import os

from retrieval.stats import DEFAULT_METHODS, RESAMPLES, SEED, cluster_bootstrap, complementarity


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in_dir", default="./analysis/retrieval")
    ap.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--raw_ties", action="store_true",
                    help="Rank raw scores in the complementarity analysis (no rounding to 12 decimals)")
    args = ap.parse_args()

    with open(os.path.join(args.in_dir, "queries.csv")) as f:
        queries = list(csv.DictReader(f))
    present = {q["method"] for q in queries}
    methods = [m for m in args.methods if m in present]
    boot = cluster_bootstrap(queries, methods, resamples=args.resamples, seed=args.seed)
    with open(os.path.join(args.in_dir, "predictions.csv")) as f:
        comp = complementarity(list(csv.DictReader(f)), decimals=None if args.raw_ties else 12)
    for name, obj in (("bootstrap.json", boot), ("complementarity.json", comp)):
        with open(os.path.join(args.in_dir, name), "w") as f:
            f.write(json.dumps(obj, indent=2) + "\n")

    for regime, result in boot["results"].items():
        print(regime)
        for method, v in result["methods"].items():
            print(f"  {method:30} {v['mean']:.4f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")
        for name, v in result["paired_contrasts"].items():
            print(f"  {name:50} {v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
        c = comp.get(regime)
        if c:
            print(f"  top-ranked: {c['top_ranked']}; membership only: {c['ILP_bank_not_CFS']} (not CFS), "
                  f"{c['ILP_bank_not_WL_functional']} (not functional WL); better of CFS and membership: "
                  f"{c['better_of_CFS_ILP_bank']}")
    print(f"-> {args.in_dir}/bootstrap.json, complementarity.json")


if __name__ == "__main__":
    main()
