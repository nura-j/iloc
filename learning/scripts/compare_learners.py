"""Held-out comparison of the clause learners and their controls, per model.

Holds out each prompt variant in turn and fits seven methods on the others:
Pool A, Pool B, A+B, Pool A without motifs, the best single condition, the
best single scalar condition and a depth-two decision tree. For each model,
writes to <out_dir>/<model>/ the rules (the format that
hierarchy.scripts.build_hierarchy reads), one row per fold and method, and
every held-out prediction. --refit also learns A, B and A+B on all variants.
The rules file is a checkpoint: a rerun reuses its fits.

--preset improved (default) fits every method on all splits of the training
variants with the improved facts (ILPConfig()) and writes to
analysis/learning_improved; --preset paper reproduces the paper
(ILPConfig.paper(), lowest split only) in analysis/learning. The held-out
circuits are the same in both. --head_types, --readout and --strong_edges add
the opt-in facts (output folder analysis/learning_<preset>_<facts>), and
--extras adds further baselines of learning.baselines (a rerun adds missing
ones to stored fits without refitting the others).

    python -m learning.scripts.compare_learners --models pythia14m gpt2
    python -m learning.scripts.compare_learners --models pythia14m --preset paper --refit
    python -m learning.scripts.compare_learners --models pythia14m gpt2 --extras all
    python -m learning.scripts.compare_learners --models pythia14m --head_types --readout --strong_edges 0.1
"""

import argparse
import csv
import json
import os

from ilp.config import ILPConfig, with_facts
from ilp.records import load_head_types
from learning.baselines import EXTRAS
from learning.compare import compare_model, inventory_splits, refit_model, results_dir, training_inventory


def dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", required=True, help="Model folder names, e.g. pythia14m gpt2")
    ap.add_argument("--results_template", default="./analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--kstar", type=int, default=None, help="Edge budget (only with a single model)")
    ap.add_argument("--path_root", default=".", help="Circuit paths are stored relative to this folder")
    ap.add_argument("--preset", default="improved", choices=["improved", "paper"])
    ap.add_argument("--head_types", action="store_true", help="Add head-type facts (needs --head_types_dir)")
    ap.add_argument("--readout", action="store_true", help="Add pb_readout")
    ap.add_argument("--strong_edges", type=float, default=0.0, help="Fraction of edges marked strong (pb_strong)")
    ap.add_argument("--head_types_dir", default="./analysis/head_types",
                    help="<dir>/<model>.json from cfs.scripts.compute_head_types")
    ap.add_argument("--head_type_names", nargs="+", default=None,
                    help="Head types used (default: all six), e.g. previous_token duplicate_token induction")
    ap.add_argument("--negation", action="store_true", help="Clauses may say what a circuit does not contain")
    ap.add_argument("--selection", default=None, choices=["train", "validation"],
                    help="Choose the Pool A or Pool B clause by training F1 or held-out training groups")
    ap.add_argument("--min_faithfulness", type=float, default=None,
                    help="Leave out circuits below this faithfulness (default: use every circuit)")
    ap.add_argument("--extras", nargs="*", default=[], choices=list(EXTRAS) + ["all"],
                    help="Further baselines; 'all' adds every one")
    ap.add_argument("--out_dir", default=None,
                    help="Default: ./analysis/learning_<preset> (./analysis/learning with --preset paper)")
    ap.add_argument("--refit", action="store_true", help="Also learn A, B and A+B on all variants")
    args = ap.parse_args()
    if args.kstar is not None and len(args.models) > 1:
        ap.error("--kstar needs a single model")

    config = with_facts(ILPConfig.preset_named(args.preset), args.head_types, args.readout, args.strong_edges,
                        args.head_type_names, args.negation, args.selection, args.min_faithfulness)
    extras = list(EXTRAS) if "all" in args.extras else args.extras
    out_dir = args.out_dir or ("./analysis/learning" if config.preset == "paper"
                               else f"./analysis/learning_{config.preset}")
    for model in args.models:
        out = os.path.join(out_dir, model)
        os.makedirs(out, exist_ok=True)
        rules_path = os.path.join(out, "rules.json")
        stored = []
        if os.path.exists(rules_path):
            with open(rules_path) as f:
                stored = json.load(f)
        done = {(r["fold"], r["task"]): r for r in stored}
        current = dict(done)

        def save(item):
            current[(item["fold"], item["task"])] = item
            dump(rules_path, sorted(current.values(), key=lambda r: (r["fold"], r["task"])))

        head_types = (load_head_types(os.path.join(args.head_types_dir, f"{model}.json"), config)
                      if config.head_types else None)
        circuits = inventory_splits(results_dir(model, args.results_template, args.kstar), args.path_root, config,
                                    config.train_splits, head_types)
        data = {t: {f: es[0] for f, es in folds.items()} for t, folds in circuits.items()}
        training = training_inventory(circuits, config)
        print(f"{model}: {len(data)} tasks, {len(done)} fits reused", flush=True)
        rules, rows, predictions = compare_model(model, data, config, done, on_fold=save, verbose=True,
                                                 training=training, extras=extras)
        dump(rules_path, rules)
        write_csv(os.path.join(out, "folds.csv"), rows)
        write_csv(os.path.join(out, "predictions.csv"), predictions)
        if args.refit:
            dump(os.path.join(out, "refit_rules.json"),
                 {"config": config.to_dict(), "rules": refit_model(model, data, config, training)})
        print(f"-> {out} ({len(rules)} class folds)", flush=True)


if __name__ == "__main__":
    main()
