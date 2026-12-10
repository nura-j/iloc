"""Relate retrieval scores to intervention outcomes, and compare same-task with other candidates.

Joins the retrieval comparison's candidate scores (predictions.csv) with
the live matrices for the source queries of each target. The default pair
set ('paper') is GPT-2 (sources GPT-2-large, Pythia-1B) and Pythia-410M
(sources Pythia-1B, Llama-3.2-1B); 'up_to_3b' takes every model up to 3B as a
target, each with one source from its own family and one from another
(intervention.concordance.PAIRS_UP_TO_3B). It reports per-query concordance and Spearman correlation
for all prompts and, with the audit, after removing overlapping prompts and
unequal lengths. It also summarises the same-task candidate against the
other candidates, the empty circuit and the full model, and gives cluster
bootstrap intervals over target-task matrices.

    python -m intervention.scripts.relate_profiles
    python -m intervention.scripts.relate_profiles --pair_set up_to_3b --out_dir ./analysis/intervention/up_to_3b
"""

import argparse
import csv
import json
import os

from intervention.concordance import (PAIR_SETS, candidate_rows, concordance_intervals, relate,
                                      same_task_summary)

ORDER = ("CFS", "CFS_ILP_equal", "ILP_bank", "WL_functional", "WL_depth", "tree_CFS")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--live_dir", default="./analysis/intervention/live")
    ap.add_argument("--predictions", default="./analysis/retrieval/predictions.csv")
    ap.add_argument("--audit", default="./analysis/intervention/prompt_audit.json",
                    help="Prompt audit (skipped if the file does not exist)")
    ap.add_argument("--pair_set", default="paper", choices=sorted(PAIR_SETS),
                    help="Targets and their source models: 'paper' (GPT-2, Pythia-410M) or 'up_to_3b'")
    ap.add_argument("--pairs", nargs="+", default=None, metavar="TARGET:SOURCE,SOURCE",
                    help="Targets and their source models, in place of --pair_set")
    ap.add_argument("--out_dir", default="./analysis/intervention")
    args = ap.parse_args()

    pairs = dict(PAIR_SETS[args.pair_set])
    if args.pairs:
        pairs = {p.split(":")[0]: tuple(p.split(":")[1].split(",")) for p in args.pairs}
    live = {}
    for target in pairs:
        with open(os.path.join(args.live_dir, f"live_{target}.json")) as f:
            live[target] = json.load(f)
    audits = None
    if args.audit and os.path.exists(args.audit):
        with open(args.audit) as f:
            audits = json.load(f)
    with open(args.predictions) as f:
        result = relate(live, csv.DictReader(f), audits, pairs)
    same = {"all_prompts": same_task_summary(candidate_rows(live))}
    if audits:
        same["exclude_overlap_and_unequal_lengths"] = same_task_summary(candidate_rows(live, audits))
    report = {"concordance": result["summary"], "concordance_intervals": concordance_intervals(result["queries"]),
              "same_task": same}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "concordance_queries.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result["queries"][0]))
        w.writeheader()
        w.writerows(result["queries"])
    with open(os.path.join(args.out_dir, "concordance.json"), "w") as f:
        f.write(json.dumps(report, indent=2) + "\n")

    s = result["summary"]
    filtered = "exclude_overlap_and_unequal_lengths"
    print(f"{'Score':16} {'model held out':>15} {'family held out':>16} {'filtered':>9}")
    for method in ORDER:
        try:
            cells = [s["leave_target_model_out"]["all_prompts"]["all"][method]["mean_concordance"],
                     s["leave_target_family_out"]["all_prompts"]["all"][method]["mean_concordance"]]
            cells.append(s["leave_target_family_out"][filtered]["all"][method]["mean_concordance"] if audits else float("nan"))
        except KeyError:
            continue
        print(f"{method:16} {cells[0]:15.4f} {cells[1]:16.4f} {cells[2]:9.4f}")
    for name, v in same.items():
        print(f"same task ({name}): {v['n_groups']} groups, {v['n_prompts']} prompts, own {v['mean_own_cnp']:.4f} "
              f"vs other {v['mean_other_cnp']:.4f}, gap {v['mean_own_minus_other']:.4f}, "
              f"{v['mean_own_minus_full_model']:+.4f} vs full model, above empty in {v['own_above_empty']}")
    print(f"-> {args.out_dir}/concordance.json, concordance_queries.csv")


if __name__ == "__main__":
    main()
