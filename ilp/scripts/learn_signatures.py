"""Learn one architectural signature per task from a model's k* circuits.

Positives are the task's circuits, negatives the other tasks' circuits, over
the chosen prompt variants. Writes analysis/<model>-k<k*>_multi/signatures.json
with the Pool A, Pool B and A+B clause of every task, the training circuits,
the ILP version and the full configuration.

--preset improved (default) learns from every split with the improved
facts (ILPConfig()); --preset paper uses the first split of each variant
and the paper's facts (ILPConfig.paper()) and writes signatures_paper.json.

    python -m ilp.scripts.learn_signatures --model pythia1b
    python -m ilp.scripts.learn_signatures --model pythia1b --preset paper --variants 1 2
"""

import argparse
import json
import os
import time

from data_generation.pool import model_short
from ilp import ILPConfig, SignatureLearner, load_examples, with_facts
from ilp.records import load_head_types
from ilp.records import find_kstar


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Model name or folder name, e.g. pythia1b")
    ap.add_argument("--kstar", type=int, default=None,
                    help="Edge budget (default: the single <model>-k*_multi folder)")
    ap.add_argument("--variants", nargs="*", type=int, default=None,
                    help="Prompt variants to learn from (default: all)")
    ap.add_argument("--tasks", nargs="*", default=None, help="Task keys (default: all)")
    ap.add_argument("--preset", default="improved", choices=["improved", "paper"])
    ap.add_argument("--splits", default=None, choices=["first", "all"],
                    help="Override the preset: the first split of each variant or every split")
    ap.add_argument("--head_types", action="store_true", help="Add head-type facts")
    ap.add_argument("--readout", action="store_true", help="Add pb_readout")
    ap.add_argument("--strong_edges", type=float, default=0.0, help="Fraction of edges marked strong")
    ap.add_argument("--head_types_dir", default="./analysis/head_types")
    ap.add_argument("--head_type_names", nargs="+", default=None,
                    help="Head types used (default: all six), e.g. previous_token duplicate_token induction")
    ap.add_argument("--negation", action="store_true", help="Clauses may say what a circuit does not contain")
    ap.add_argument("--selection", default=None, choices=["train", "validation"],
                    help="Choose the Pool A or Pool B clause by training F1 or held-out training groups")
    ap.add_argument("--min_faithfulness", type=float, default=None,
                    help="Leave out circuits below this faithfulness (default: use every circuit)")
    ap.add_argument("--results_dir", default="./analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--out", default=None, help="Default: <results_dir>/../signatures.json "
                    "(signatures_paper.json with --preset paper)")
    args = ap.parse_args()

    model = model_short(args.model)
    kstar = args.kstar if args.kstar is not None else find_kstar(args.results_dir, model)
    results_dir = args.results_dir.format(model=model, kstar=kstar)
    config = with_facts(ILPConfig.preset_named(args.preset), args.head_types, args.readout, args.strong_edges,
                        args.head_type_names, args.negation, args.selection, args.min_faithfulness)
    if args.splits:
        config = config.with_(train_splits=args.splits)
    head_types = (load_head_types(os.path.join(args.head_types_dir, f"{model}.json"), config)
                  if config.head_types else None)
    data = load_examples(results_dir, splits=config.train_splits, config=config, head_types=head_types)
    examples = [e for t, vs in sorted(data.items()) for v, es in sorted(vs.items())
                if args.variants is None or v in args.variants for e in es]
    learner = SignatureLearner(config)
    signatures = []
    for task in sorted(data):
        if args.tasks and task not in args.tasks:
            continue
        pos = [e for e in examples if e.task == task]
        neg = [e for e in examples if e.task != task]
        if not pos or not neg:
            print(f"  {task}: needs positive and negative circuits, skipped")
            continue
        start = time.monotonic()
        sig = learner.fit(task, pos, neg)
        signatures.append({**sig.to_dict(), "seconds": round(time.monotonic() - start, 2),
                           "training": [e.path for e in pos + neg]})
        print(f"  {task}: {sig.best.pool} F1={sig.best.train_f1:.3f}  {sig.best.clause}")

    name = ("signatures_paper.json" if config.preset == "paper" else "signatures.json"
            if config.preset == "improved" else f"signatures_{config.preset}.json")
    out = (args.out or f"./analysis/{{model}}-k{{kstar}}_multi/{name}").format(model=model, kstar=kstar)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump({"config": config.to_dict(), "model": model, "kstar": kstar,
                   "variants": args.variants, "splits": config.train_splits,
                   "signatures": signatures}, f, indent=2)
    print(f"{len(signatures)} signatures in {out}")


if __name__ == "__main__":
    main()
