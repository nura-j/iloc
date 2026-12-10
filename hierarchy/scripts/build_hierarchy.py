"""Build the certified containment order over a bank of learned clauses.

Collects the Pool A and Pool B bodies of one fold of the rules files,
evaluates every body on the chosen circuit of every task of the rules'
models (variant 1, split 0 by default), and certifies every ordered pair of
bodies. Writes the activation table and the order.

    python -m hierarchy.scripts.build_hierarchy --rules analysis/ablation_rules.json
    python -m hierarchy.scripts.build_hierarchy --rules analysis/*-k*_multi/heldout_paper.json
    python -m hierarchy.scripts.build_hierarchy --activations analysis/hierarchy/clause_activations.json

Certificates cover clauses without negation; bodies with a negated pattern or
motif (rules learned with --negation) are left out of the bank, and their
number is reported.
"""

import argparse
import json
import os

from hierarchy.bank import activation_table, circuit_paths, collect_bodies
from ilp.config import rules_config
from hierarchy.order import build_order, sha256, write_order

NEGATION = "\\+"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--rules", nargs="+", help="Rules files (ablation list or evaluate_heldout output)")
    src.add_argument("--activations", help="Use an existing activation table instead of evaluating")
    ap.add_argument("--fold", type=int, default=None,
                    help="Fold (ablation list) or held-out variant (evaluate_heldout) to use; default: the last")
    ap.add_argument("--pools", nargs="+", default=["A", "B"], choices=["A", "B", "A+B"])
    ap.add_argument("--root", default=".", help="Folder the circuit paths are relative to")
    ap.add_argument("--results_template", default="analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--models", nargs="+", default=None, help="Default: the models of the rules")
    ap.add_argument("--variant", type=int, default=1)
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--table_out", default="./analysis/hierarchy/clause_activations.json")
    ap.add_argument("--out", default="./analysis/hierarchy/order_results.json")
    ap.add_argument("--head_types_dir", default="analysis/head_types",
                    help="Head-type files, for rules learned with head types (relative to --root)")
    args = ap.parse_args()

    if args.activations:
        table_path = args.activations
        with open(table_path) as f:
            table = json.load(f)
    else:
        rule_sets = []
        for path in args.rules:
            with open(path) as f:
                rule_sets.append(json.load(f))
        configs = {rules_config(r) for r in rule_sets}
        if len(configs) != 1:
            raise SystemExit("the rules files were learned with different ILP settings")
        config = configs.pop()
        bodies, origins = collect_bodies(rule_sets, args.fold, args.pools)
        negated = [b for b in bodies if NEGATION in b]
        if negated:
            print(f"{len(negated)} of {len(bodies)} bodies have a negated pattern and are left out "
                  "(certificates cover clauses without negation)")
            bodies = [b for b in bodies if NEGATION not in b]
            origins = {b: origins[b] for b in bodies}
        models = args.models or sorted({o["model"] for v in origins.values() for o in v})
        paths = circuit_paths(args.root, models, args.results_template, args.variant, args.split)
        print(f"{len(bodies)} bodies from {len(models)} models; evaluating on {len(paths)} circuits")
        print(f"circuit facts: preset {config.preset}")
        table = activation_table(args.root, paths, bodies, origins, config,
                                 os.path.join(args.root, args.head_types_dir))
        table_path = args.table_out
        os.makedirs(os.path.dirname(table_path) or ".", exist_ok=True)
        with open(table_path, "w") as f:
            json.dump(table, f)
    if any(NEGATION in b for b in table["bodies"]):
        raise SystemExit("the activation table has bodies with negation, which certificates do not cover")
    order = build_order(table["bodies"], table["values"], table.get("origins"), table.get("paths"),
                        source_sha256=sha256(table_path), input_type=table.get("input_type", "mlp"),
                        facts={k: table[k] for k in ("strong_edges", "head_type_thresholds") if k in table})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_order(order, args.out)
    print(json.dumps(order["summary"], indent=2))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
