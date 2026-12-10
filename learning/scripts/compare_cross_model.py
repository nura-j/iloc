"""Cross-model comparison of the clause learners and their controls.

Each model in turn is held out: every method is fitted on the other models'
circuits (--regime model) or on the models of other families (--regime
family) and applied to the held-out model's circuits. Writes, for each
held-out model, <out_dir>/<model>/rules.json, folds.csv and predictions.csv
(the learning.compare format), so summarise_learning and compare_presets
apply. rules.json is a checkpoint.

    python -m learning.scripts.compare_cross_model --models gpt2 gpt2large pythia14m pythia410m pythia1b \
        pythia6.9b Llama3.21B Llama3.23B Qwen2.50.5B Qwen2.51.5B Qwen2.53B Qwen2.57B --extras all
    python -m learning.scripts.compare_cross_model --models ... --regime family --preset paper
    python -m learning.scripts.compare_cross_model --models ... --labels operation --balance_seed 0

--balance_seed cuts the semantic-role class of the operation labels to the
size of a single task, sampled across the eight roles (learning.cross_model.
balance_roles); several seeds give several samples.
"""

import argparse
import json
import os

from ilp.config import ILPConfig, with_facts
from ilp.records import load_head_types
from learning.baselines import EXTRAS
from learning.compare import inventory_splits, results_dir
from learning.cross_model import LABELS, REGIMES, compare_cross_model
from learning.scripts.compare_learners import dump, write_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", required=True, help="Model folder names (all take part in training)")
    ap.add_argument("--held_out", nargs="+", default=None, help="Models to hold out (default: every model)")
    ap.add_argument("--regime", default="model", choices=REGIMES)
    ap.add_argument("--labels", default="task", choices=LABELS,
                    help="Classify by task, or by operation (semantic role, IOI, greater-than)")
    ap.add_argument("--balance_seed", type=int, default=None,
                    help="With --labels operation: sample the role circuits down to one task's size (seed)")
    ap.add_argument("--results_template", default="./analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--path_root", default=".")
    ap.add_argument("--preset", default="improved", choices=["improved", "paper"])
    ap.add_argument("--head_types", action="store_true")
    ap.add_argument("--readout", action="store_true")
    ap.add_argument("--strong_edges", type=float, default=0.0)
    ap.add_argument("--head_types_dir", default="./analysis/head_types")
    ap.add_argument("--head_type_names", nargs="+", default=None,
                    help="Head types used (default: all six), e.g. previous_token duplicate_token induction")
    ap.add_argument("--negation", action="store_true", help="Clauses may say what a circuit does not contain")
    ap.add_argument("--selection", default=None, choices=["train", "validation"],
                    help="Choose the Pool A or Pool B clause by training F1 or held-out training groups")
    ap.add_argument("--min_faithfulness", type=float, default=None,
                    help="Leave out circuits below this faithfulness (default: use every circuit)")
    ap.add_argument("--extras", nargs="*", default=[], choices=list(EXTRAS) + ["all"])
    ap.add_argument("--out_dir", default=None, help="Default: ./analysis/cross_<regime>_<preset>")
    args = ap.parse_args()

    config = with_facts(ILPConfig.preset_named(args.preset), args.head_types, args.readout, args.strong_edges,
                        args.head_type_names, args.negation, args.selection, args.min_faithfulness)
    extras = list(EXTRAS) if "all" in args.extras else args.extras
    if args.balance_seed is not None and args.labels != "operation":
        ap.error("--balance_seed needs --labels operation")
    out_dir = args.out_dir or (f"./analysis/cross_{args.regime}_{config.preset}"
                               + ("_operation" if args.labels == "operation" else "")
                               + (f"_balanced{args.balance_seed}" if args.balance_seed is not None else ""))
    data = {}
    for model in args.models:
        head_types = (load_head_types(os.path.join(args.head_types_dir, f"{model}.json"), config)
                      if config.head_types else None)
        data[model] = inventory_splits(results_dir(model, args.results_template), args.path_root, config,
                                       config.train_splits, head_types)
    print(f"{len(data)} models, {sum(len(e) for m in data.values() for t in m.values() for e in t.values())} "
          f"circuits; regime {args.regime}, preset {config.preset}", flush=True)
    for held in args.held_out or args.models:
        out = os.path.join(out_dir, held)
        os.makedirs(out, exist_ok=True)
        rules_path = os.path.join(out, "rules.json")
        stored = []
        if os.path.exists(rules_path):
            with open(rules_path) as f:
                stored = json.load(f)
        current = {(r["fold"], r["task"]): r for r in stored}

        def save(item):
            current[(item["fold"], item["task"])] = item
            dump(rules_path, sorted(current.values(), key=lambda r: (r["fold"], r["task"])))

        rules, rows, predictions = compare_cross_model(data, held, args.regime, config, extras, dict(current),
                                                       on_fold=save, verbose=True, labels=args.labels,
                                                       balance_seed=args.balance_seed)
        dump(rules_path, rules)
        write_csv(os.path.join(out, "folds.csv"), rows)
        write_csv(os.path.join(out, "predictions.csv"), predictions)
        print(f"-> {out} ({len(rules)} tasks)", flush=True)


if __name__ == "__main__":
    main()
