"""Compare two learner comparisons model by model, e.g. the improved and the paper settings.

Reads the summary.json of summarise_learning for each, and prints, for every
method, the model-mean macro-F1 of both, the mean difference (first minus
second) and a sign test over the models both contain. Writes the comparison
as JSON.

    python -m learning.scripts.compare_presets
    python -m learning.scripts.compare_presets --first analysis/learning_improved/summary.json \
        --second analysis/learning/summary.json --out analysis/learning_improved/vs_paper.json
"""

import argparse
import json
import os

from learning.summary import compare_summaries

LABELS = {"A": "Pool A", "B": "Pool B", "A+B": "A+B selection",
          "A_without_motifs": "Pool A without motifs", "single_condition": "Best single condition",
          "scalar_only": "Best single scalar condition", "tree_depth2": "Depth-two decision tree",
          "all_positive": "All positive", "conjunction": "Best conjunction (≤ 3 conditions)",
          "prop_tree": "Depth-two tree on Pool B patterns", "prop_conjunction": "Best conjunction of Pool B patterns",
          "wl_svm": "WL-kernel SVM", "nearest_circuit": "Nearest circuit (shared edges)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first", default="./analysis/learning_improved/summary.json")
    ap.add_argument("--second", default="./analysis/learning/summary.json")
    ap.add_argument("--out", default=None, help="Default: vs_<second folder>.json next to --first")
    args = ap.parse_args()

    with open(args.first) as f:
        first = json.load(f)
    with open(args.second) as f:
        second = json.load(f)
    result = compare_summaries(first, second)
    print("| Method | First | Second | Difference | Wins / losses / ties | Sign test p |")
    print("| --- | ---: | ---: | ---: | --- | ---: |")
    for method, r in result.items():
        print(f"| {LABELS.get(method, method)} | {r['first_mean']:.4f} | {r['second_mean']:.4f} | "
              f"{r['mean_difference']:+.4f} | {r['wins']} / {r['losses']} / {r['ties']} | {r['p']:.3g} |")
    folder = os.path.dirname(os.path.abspath(args.second))
    out = args.out or os.path.join(os.path.dirname(args.first) or ".", f"vs_{os.path.basename(folder)}.json")
    with open(out, "w") as f:
        json.dump({"first": args.first, "second": args.second, "methods": result}, f, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
