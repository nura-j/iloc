"""Summarise a learner comparison: task and macro F1, sign tests and selection counts.

Reads <in_dir>/<model>/rules.json and predictions.csv (and refit_rules.json
when present) for every model folder, or for --models only, and writes one
summary JSON. Prints the table of task F1 (mean over eligible models) and
model-mean macro-F1, and the contrasts with A+B.

    python -m learning.scripts.summarise_learning
    python -m learning.scripts.summarise_learning --in_dir analysis/learning
    python -m learning.scripts.summarise_learning --models pythia14m gpt2 --out summary_small.json
    python -m learning.scripts.summarise_learning --class_folds_of analysis/learning \
        --out analysis/learning_improved/summary_paper_folds.json
"""

import argparse
import csv
import json
import os

from learning.summary import format_table, summarise

LABELS = {"A": "Pool A", "B": "Pool B", "A+B": "A+B selection",
          "A_without_motifs": "Pool A without motifs", "single_condition": "Best single condition",
          "scalar_only": "Best single scalar condition", "tree_depth2": "Depth-two decision tree",
          "all_positive": "All positive", "conjunction": "Best conjunction (≤ 3 conditions)",
          "prop_tree": "Depth-two tree on Pool B patterns", "prop_conjunction": "Best conjunction of Pool B patterns",
          "wl_svm": "WL-kernel SVM", "nearest_circuit": "Nearest circuit (shared edges)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in_dir", default="./analysis/learning_improved",
                    help="Output folder of compare_learners (analysis/learning for --preset paper)")
    ap.add_argument("--models", nargs="+", default=None, help="Default: every model folder in --in_dir")
    ap.add_argument("--out", default=None, help="Default: <in_dir>/summary.json")
    ap.add_argument("--class_folds_of", default=None,
                    help="Another compare_learners folder: keep only the (model, fold, task) class folds it "
                         "also has, so that two settings are compared on the same folds")
    args = ap.parse_args()

    models = args.models or sorted(
        d for d in os.listdir(args.in_dir)
        if all(os.path.exists(os.path.join(args.in_dir, d, f)) for f in ("rules.json", "predictions.csv")))
    if not models:
        raise SystemExit(f"no <model>/rules.json in {args.in_dir}")
    rules, predictions, refit = [], [], []
    for model in models:
        folder = os.path.join(args.in_dir, model)
        with open(os.path.join(folder, "rules.json")) as f:
            rules += json.load(f)
        with open(os.path.join(folder, "predictions.csv")) as f:
            predictions += list(csv.DictReader(f))
        if os.path.exists(os.path.join(folder, "refit_rules.json")):
            with open(os.path.join(folder, "refit_rules.json")) as f:
                refit += json.load(f)["rules"]
    if args.class_folds_of:
        keep = set()
        for model in models:
            path = os.path.join(args.class_folds_of, model, "rules.json")
            if os.path.exists(path):
                with open(path) as f:
                    keep |= {(r["model"], int(r["fold"]), r["task"]) for r in json.load(f)}
        rules = [r for r in rules if (r["model"], int(r["fold"]), r["task"]) in keep]
        predictions = [p for p in predictions if (p["model"], int(p["fold"]), p["class_task"]) in keep]
    summary = summarise(rules, predictions, refit or None)
    out = args.out or os.path.join(args.in_dir, "summary.json")
    with open(out, "w") as f:
        f.write(json.dumps(summary, indent=2) + "\n")

    print("\n".join(format_table(summary, LABELS)))
    sel = summary["selection"]
    print(f"\n{len(models)} models, {sel['class_folds']} class folds; Pool B selected in {sel['B_selected']} "
          f"({sel['B_strict_training_wins']} strict training wins, {sel['B_selected_on_training_ties']} ties)")
    for method, c in summary["contrasts_vs_A+B"].items():
        print(f"A+B vs {LABELS.get(method, method)}: {c['wins']} wins, {c['losses']} losses, "
              f"{c['ties']} ties, sign test p = {c['p']:.3f}")
    if "refit" in summary:
        r = summary["refit"]
        print(f"Refit on all variants: {r['selected']} over {r['pairs']} model-task pairs; "
              f"Pool B edges {r['B_edge_counts']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
