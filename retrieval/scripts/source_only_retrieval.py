"""Source-only structural retrieval: banks learned in one model, scored on another's circuits.

For every source model and task with a learned signature, the source's own
clause bank (fold fitted on prompt variants one and two) scores every
target model's variant-3 circuits against the mean profile of the source
task's training circuits. Writes per-query AUROCs, per-candidate scores,
the source banks and a summary by relation (same model, within family,
cross family).

    python -m retrieval.scripts.source_only_retrieval --rules analysis/learning/*/rules.json
"""

import argparse
import csv
import json
import os

from ilp.config import rules_config
from retrieval.source_only import RELATIONS, load_circuits, load_rules, source_only, source_rules


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rules", nargs="+", required=True, help="Rules files in the learner-comparison format")
    ap.add_argument("--fold", type=int, default=2, help="Held-out fold whose fits are the source banks")
    ap.add_argument("--models", nargs="+", default=None, help="Default: every model of the rules")
    ap.add_argument("--results_template", default="./analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--path_root", default=".")
    ap.add_argument("--head_types_dir", default="./analysis/head_types",
                    help="Head-type files, for rules learned with head types")
    ap.add_argument("--out_dir", default="./analysis/retrieval/source_only")
    args = ap.parse_args()

    items = load_rules(args.rules)
    rules = source_rules(items, args.fold)
    models = args.models or sorted({r["model"] for r in items})
    data = load_circuits(models, args.results_template, args.path_root, rules_config(items), args.head_types_dir)
    print(f"{sum(len(f) for t in data.values() for f in t.values())} circuits from {len(models)} models", flush=True)
    out = source_only(data, rules, verbose=True)

    os.makedirs(args.out_dir, exist_ok=True)
    for name, rows in (("queries.csv", out["queries"]), ("predictions.csv", out["predictions"])):
        with open(os.path.join(args.out_dir, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for name in ("summary", "banks"):
        with open(os.path.join(args.out_dir, name + ".json"), "w") as f:
            f.write(json.dumps(out[name], indent=2, allow_nan=False) + "\n")

    s = out["summary"]
    print(f"\n{'Method':28}" + "".join(f"{r:>22}" for r in RELATIONS))
    for method in sorted(s["same_model"]):
        cells = "".join(f"{s[r][method]['query_mean_auc']:14.4f} ({s[r][method]['n_queries']:4d})" for r in RELATIONS)
        print(f"{method:28}{cells}")
    print(f"-> {args.out_dir}")


if __name__ == "__main__":
    main()
