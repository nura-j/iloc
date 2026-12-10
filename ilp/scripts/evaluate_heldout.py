"""Held-out evaluation by prompt variant of the learned signatures of one model.

Writes analysis/<model>-k<k*>_multi/heldout_<preset>.json with the macro-F1
of the Pool A, Pool B and A+B clauses, per-task counts and every fold.

Starts from --preset improved (ILPConfig(), the default) or paper
(ILPConfig.paper()); the other flags change single settings on top of it.

    python -m ilp.scripts.evaluate_heldout --model pythia1b
    python -m ilp.scripts.evaluate_heldout --model pythia1b --preset paper
    python -m ilp.scripts.evaluate_heldout --model pythia1b --preset paper --train_splits all --ports
"""

import argparse
import json
import os

from data_generation.pool import model_short
from ilp import ILPConfig, load_examples, with_facts
from ilp.records import load_head_types
from ilp.evaluate import heldout_by_variant
from ilp.records import find_kstar


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Model name or folder name, e.g. pythia1b")
    ap.add_argument("--kstar", type=int, default=None)
    ap.add_argument("--preset", default="improved", choices=["improved", "paper"])
    ap.add_argument("--train_splits", default=None, choices=["first", "all"],
                    help="Learn from the first or every split of the training variants")
    ap.add_argument("--test_splits", default="first", choices=["first", "all"])
    ap.add_argument("--ports", action="store_true", help="Add query/key/value inputs of edges")
    ap.add_argument("--no_ports", action="store_true", help="Leave out the query/key/value inputs")
    ap.add_argument("--functional", action="store_true", help="Add facts from the circuits' CFS")
    ap.add_argument("--no_roles", action="store_true",
                    help="With --functional: DLA facts only, no attention roles")
    ap.add_argument("--cfs_dir", default="./analysis/cfs_circuits/{model}",
                    help="Per-circuit signatures for --functional")
    ap.add_argument("--head_types", action="store_true", help="Add head-type facts")
    ap.add_argument("--readout", action="store_true", help="Add pb_readout")
    ap.add_argument("--strong_edges", type=float, default=0.0, help="Fraction of edges marked strong")
    ap.add_argument("--head_types_dir", default="./analysis/head_types",
                    help="<dir>/<model>.json from cfs.scripts.compute_head_types")
    ap.add_argument("--head_type_names", nargs="+", default=None,
                    help="Head types used (default: all six), e.g. previous_token duplicate_token induction")
    ap.add_argument("--negation", action="store_true", help="Clauses may say what a circuit does not contain")
    ap.add_argument("--selection", default=None, choices=["train", "validation"],
                    help="Choose the Pool A or Pool B clause by training F1 or held-out training groups")
    ap.add_argument("--min_faithfulness", type=float, default=None,
                    help="Leave out circuits below this faithfulness (default: use every circuit)")
    ap.add_argument("--name", default=None, help="Name stored with the results (default: from the preset and flags)")
    ap.add_argument("--results_dir", default="./analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--out", default="./analysis/{model}-k{kstar}_multi/heldout_{preset}.json")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    model = model_short(args.model)
    kstar = args.kstar if args.kstar is not None else find_kstar(args.results_dir, model)
    base = ILPConfig.preset_named(args.preset)
    changes = {}
    if args.train_splits and args.train_splits != base.train_splits:
        changes["train_splits"] = args.train_splits
    if args.ports or args.no_ports:
        if args.ports and args.no_ports:
            ap.error("--ports and --no_ports exclude each other")
        if args.ports != base.ports:
            changes["ports"] = args.ports
    if args.functional:
        changes.update(functional=True, functional_roles=not args.no_roles)
    flags = [f"{k}_{v}" if k == "train_splits" else (k if v else f"no_{k}") for k, v in changes.items()
             if k != "functional_roles"] + (["no_roles"] if changes.get("functional_roles") is False else [])
    facts = with_facts(base.with_(preset="_".join([args.preset] + flags), **changes),
                       args.head_types, args.readout, args.strong_edges, args.head_type_names,
                       args.negation, args.selection, args.min_faithfulness)
    preset = args.name or facts.preset
    config = facts.with_(preset=preset)
    head_types = (load_head_types(os.path.join(args.head_types_dir, f"{model}.json"), config)
                  if config.head_types else None)
    splits = "all" if "all" in (config.train_splits, args.test_splits) else "first"
    data = load_examples(args.results_dir.format(model=model, kstar=kstar), splits=splits,
                         config=config, cfs_dir=args.cfs_dir.format(model=model), head_types=head_types)
    result = heldout_by_variant(data, config, args.test_splits, verbose=not args.quiet)
    result.update(model=model, kstar=kstar)
    out = args.out.format(model=model, kstar=kstar, preset=preset)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"{model} {preset}: macro-F1 " + ", ".join(f"{k} {v:.4f}" for k, v in result["macro_f1"].items())
          + f"  ({result['seconds']}s) -> {out}")


if __name__ == "__main__":
    main()
