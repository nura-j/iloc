"""Cross-model retrieval of same-task circuits under target-model and target-family exclusion.

Reads one CFS record per model and task (and the circuit it was computed
on), builds the clause bank from one fold of the rules files, evaluates
every clause on every circuit, and scores every target registry for every
permitted query. Writes per-query AUROCs, per-candidate scores, the banks,
the profiles, the activation table and the summary.

    python -m retrieval.scripts.compare_retrieval --rules analysis/learning/*/rules.json
    python -m retrieval.scripts.summarise_retrieval
"""

import argparse
import csv
import json
import os

import numpy as np

from hierarchy.bank import activation_values, collect_bodies
from ilp.config import rules_config
from retrieval.compare import compare
from retrieval.profiles import load_profiles

TABLE = ("CFS", "WL_functional", "WL_depth", "structural_profile", "ILP_bank", "CFS_plus_WL_depth",
         "CFS_plus_WL_functional", "tree_CFS", "CFS_ILP_equal", "CFS_plus_structural_profile")


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dump(path, obj):
    with open(path, "w") as f:
        f.write(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rules", nargs="+", required=True,
                    help="Rules files: learning.compare_learners outputs or the stored ablation rules")
    ap.add_argument("--fold", type=int, default=None, help="Held-out fold whose clauses form the bank (default: the last)")
    ap.add_argument("--root", default=".", help="Folder the CFS and circuit paths are relative to")
    ap.add_argument("--cfs_dir", default="analysis/cfs_scaled", help="<cfs_dir>/<model>/<task>.json")
    ap.add_argument("--results_template", default="analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--head_types_dir", default="analysis/head_types",
                    help="Head-type files, for rules learned with head types (relative to --root)")
    ap.add_argument("--no_combinations", action="store_true", help="Skip the post-hoc CFS + WL/structural scores")
    ap.add_argument("--out_dir", default="./analysis/retrieval")
    args = ap.parse_args()

    rule_sets = []
    for path in args.rules:
        with open(path) as f:
            rule_sets.append(json.load(f))
    configs = {rules_config(r) for r in rule_sets}
    if len(configs) != 1:
        raise SystemExit("the rules files were learned with different ILP settings")
    config = configs.pop()
    bodies, origins = collect_bodies(rule_sets, args.fold)
    records = load_profiles(args.root, args.cfs_dir, args.results_template, config, args.head_types_dir)
    print(f"{len(records)} circuits from {len({r.model for r in records})} models; {len(bodies)} clause bodies",
          flush=True)
    activations = activation_values(bodies, [r.example for r in records])
    out = compare(records, bodies, origins, activations, combinations=not args.no_combinations, verbose=True)

    os.makedirs(args.out_dir, exist_ok=True)
    write_csv(os.path.join(args.out_dir, "queries.csv"), out["queries"])
    write_csv(os.path.join(args.out_dir, "predictions.csv"), out["predictions"])
    dump(os.path.join(args.out_dir, "summary.json"), out["summary"])
    dump(os.path.join(args.out_dir, "banks.json"), out["banks"])
    dump(os.path.join(args.out_dir, "profiles.json"),
         [{"model": r.model, "task": r.task, "path": r.path, "cfs_path": r.cfs_path,
           "cfs": np.asarray(r.functional).tolist(), "structural": r.structural} for r in records])
    dump(os.path.join(args.out_dir, "clause_activations.json"),
         {"paths": [r.path for r in records], "bodies": bodies, "origins": origins,
          "values": np.asarray(activations, dtype=int).tolist()})

    print(f"\n{'Representation':32} {'model held out':>15} {'family held out':>16}")
    for method in TABLE:
        cells = [out["summary"][regime]["all_different_models"].get(method, {}).get("query_mean_auc")
                 for regime in ("leave_target_model_out", "leave_target_family_out")]
        if None not in cells:
            print(f"{method:32} {cells[0]:15.4f} {cells[1]:16.4f}")
    print(f"-> {args.out_dir}")


if __name__ == "__main__":
    main()
