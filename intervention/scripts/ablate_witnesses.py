"""Ablate the components that clauses learned without a target model name in its circuits.

For each target, each task's registry circuit is matched against the Pool B
clauses that compare_cross_model learned with the target held out
(<rules_dir>/<target>/rules.json). The heads and MLP blocks in any satisfying
assignment are removed from the circuit, and the drop in CNP on the target's
query prompts is compared with control sets of the same size: random, same
layer, same head type and depth quarter, and the top components by
attribution. Results go to <out_dir>/witness_<target>.json after every group;
--summarise writes summary.json and table.md from the files in out_dir.

    python -m intervention.scripts.ablate_witnesses --targets pythia14m \\
        --rules_dirs analysis/v2/results/cross_model_types_val_task analysis/v2/results/cross_model_types_val_operation \\
        --source_rules analysis/v2/results/learning/*/rules.json \\
        --results_template "analysis/v2/{model}-k{kstar}_multi/results" --out_dir analysis/v2/results/witness
    python -m intervention.scripts.ablate_witnesses --functional --targets pythia14m \\
        --cfs_dir analysis/v2/cfs --out_dir analysis/v2/results/witness
    python -m intervention.scripts.ablate_witnesses --summarise --out_dir analysis/v2/results/witness
"""

import argparse
import glob
import json
import os

from intervention.registry import MODEL_IDS


def table(summary):
    lines = ["| Labels / clause | Groups (targets) | Size | Witness effect | Control | Control effect | "
             "Witness ahead–behind | Sign p | Wilcoxon p |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key, entry in summary.items():
        for name, c in entry["controls"].items():
            lines.append(f"| {key} | {entry['n_groups']} ({entry['n_targets']}) | {entry['mean_size']:.1f} | "
                         f"{entry['mean_witness_effect']:.3f} | {name} | {c['mean_control_effect']:.3f} | "
                         f"{c['witness_ahead']}–{c['witness_behind']} | {c['sign_p']:.3g} | {c['wilcoxon_p']:.3g} |")
    return "\n".join(lines) + "\n"


def specificity_table(out):
    lines = ["", "| Target | Witness sets | Own-task drop | Random | Specificity | Random | Own-task rank | "
             "Attribution percentile | Overlap with top |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t, v in out["by_target"].items():
        lines.append(f"| {t} | {v['n_sets']} | {v['own']:.3f} | {v['own_random']:.3f} | {v['specificity']:.3f} | "
                     f"{v['specificity_random']:.3f} | {v['own_rank']:.1f} | {v['percentile']:.2f} | "
                     f"{v['top_overlap']:.2f} |")
    lines.append("")
    for k, v in out["summary"].items():
        if not isinstance(v, dict):
            lines.append(f"- {k}: {v}")
            continue
        lines.append(f"- {k}: " + ", ".join(f"{a} {b:.3g}" if isinstance(b, float) else f"{a} {b}"
                                            for a, b in v.items()))
    return "\n".join(lines) + "\n"


def functional_table(out):
    lines = ["", "| Labels | Control | Groups | Witness | Control | Groups ahead–behind | Sign p | "
             "Models ahead–behind | Sign p |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for labels, entry in out["summary"].items():
        for name, c in entry.items():
            g, m = c["groups"], c["models"]
            lines.append(f"| {labels} | {name} | {g['n']} | {g['mean_witness']:.3f} | {g['mean_control']:.3f} | "
                         f"{g['ahead']}–{g['behind']} | {g['sign_p']:.3g} | {m['ahead']}–{m['behind']} | "
                         f"{m['sign_p']:.3g} |")
    lines.append("")
    lines.append("- groups by status: " + ", ".join(f"{k} {v}" for k, v in sorted(out["status"].items(), key=str)))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--targets", nargs="+", choices=sorted(MODEL_IDS))
    ap.add_argument("--rules_dirs", nargs="+", help="compare_cross_model output folders (one per label set)")
    ap.add_argument("--source_rules", nargs="*", default=[],
                    help="Learner-comparison rules, one file per model: also test each other model's clause for the task")
    ap.add_argument("--chain", default=None,
                    help="verification.json of verify_hierarchy: also test its certified chain on every circuit "
                         "(not in the models a body was learned in); with --summarise, needed when the files hold chain groups")
    ap.add_argument("--methods", nargs="+", default=["B"], help="Rule methods to use; only Pool B clauses name components")
    ap.add_argument("--tasks", nargs="+", default=None, help="Only these tasks (default: every query task)")
    ap.add_argument("--root", default=".", help="Folder the circuit and prompt paths are relative to")
    ap.add_argument("--results_template", default="analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--splits_template", default="analysis/{model}/splits_variants")
    ap.add_argument("--head_types_dir", default="analysis/head_types")
    ap.add_argument("--out_dir", default="./analysis/witness")
    ap.add_argument("--draws", type=int, default=10, help="Control sets drawn per control")
    ap.add_argument("--cap", type=int, default=2000, help="Most satisfying assignments enumerated per clause")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_threads", type=int, default=2)
    ap.add_argument("--max_examples", type=int, default=16)
    ap.add_argument("--revision", default=None, help="Hub commit (default: the one of the live matrices, if known)")
    ap.add_argument("--online", action="store_true", help="Download the model if it is not cached")
    ap.add_argument("--specificity", action="store_true",
                    help="Remove each witness set of out_dir/witness_<target>.json from the whole model and measure "
                         "every task (needs the witness run first)")
    ap.add_argument("--specificity_draws", type=int, default=3, help="Random sets per witness set for --specificity")
    ap.add_argument("--functional", action="store_true",
                    help="Add controls matched on the CFS label to every evaluated group of "
                         "out_dir/witness_<target>.json (needs the witness run first)")
    ap.add_argument("--cfs_dir", default="analysis/cfs_scaled",
                    help="<cfs_dir>/<model>/<task>.json, the CFS records of the witness circuits (for --functional)")
    ap.add_argument("--summarise", action="store_true", help="Summarise the files in out_dir and stop")
    args = ap.parse_args()

    if args.summarise:
        from intervention.witness_ablation import chain_origins, summarise
        paths = sorted(glob.glob(os.path.join(args.out_dir, "witness_*.json")))
        if not paths:
            raise SystemExit(f"no witness_*.json in {args.out_dir}")
        origins = chain_origins(args.chain) if args.chain else None
        out = summarise(paths, origins)
        with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
            json.dump(out, f, indent=1)
        spec = sorted(p for p in glob.glob(os.path.join(args.out_dir, "specificity_*.json"))
                      if os.path.basename(p) != "specificity_summary.json")
        if spec:
            from intervention.witness_ablation import summarise_specificity
            out_spec = summarise_specificity(spec, origins)
            with open(os.path.join(args.out_dir, "specificity_summary.json"), "w") as f:
                json.dump(out_spec, f, indent=1)
        func = sorted(p for p in glob.glob(os.path.join(args.out_dir, "functional_*.json"))
                      if os.path.basename(p) != "functional_summary.json")
        if func:
            from intervention.witness_ablation import summarise_functional
            out_func = summarise_functional(func, origins)
            with open(os.path.join(args.out_dir, "functional_summary.json"), "w") as f:
                json.dump(out_func, f, indent=1)
        text = table(out["summary"])
        if out.get("chain_levels"):
            text += "\n| Chain level | Groups | Size | Witness effect | Per component | Random control |\n" \
                    "| --- | --- | --- | --- | --- | --- |\n"
            for level, c in out["chain_levels"].items():
                text += (f"| {level} | {c['n_groups']} | {c['mean_size']:.1f} | {c['mean_witness_effect']:.3f} | "
                         f"{c['mean_effect_per_component']:.3f} | {c['mean_random_effect']:.3f} |\n")
        if spec:
            text += specificity_table(out_spec)
        if func:
            text += functional_table(out_func)
        with open(os.path.join(args.out_dir, "table.md"), "w") as f:
            f.write(text)
        print(text, end="")
        print(f"-> {args.out_dir}/summary.json, table.md")
        return
    if not args.targets:
        ap.error("--targets is needed unless --summarise")
    if not (args.specificity or args.functional) and not (args.rules_dirs or args.source_rules):
        ap.error("--rules_dirs or --source_rules is needed (or --specificity / --functional, after a witness run)")
    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from intervention.witness_ablation import run_functional, run_specificity, run_target   # after the offline setting

    if args.functional:
        for target in args.targets:
            path = run_functional(target, args.out_dir, root=args.root, cfs_dir=args.cfs_dir,
                                  splits_template=args.splits_template, draws=args.draws, device=args.device,
                                  dtype=args.dtype, batch_size=args.batch_size, num_threads=args.num_threads,
                                  max_examples=args.max_examples, revision=args.revision,
                                  local_files_only=not args.online)
            print(f"-> {path}")
        return

    if args.specificity:
        for target in args.targets:
            path = run_specificity(target, args.out_dir, root=args.root, splits_template=args.splits_template,
                                   draws=args.specificity_draws, device=args.device, dtype=args.dtype,
                                   batch_size=args.batch_size, num_threads=args.num_threads,
                                   max_examples=args.max_examples, revision=args.revision,
                                   local_files_only=not args.online)
            print(f"-> {path}")
        return
    for target in args.targets:
        rules = [os.path.join(d, target, "rules.json") for d in args.rules_dirs or []]
        missing = [p for p in rules if not os.path.exists(p)]
        if missing:
            raise SystemExit(f"{target}: missing {missing}")
        path = run_target(target, rules, args.out_dir, root=args.root, source_rules=args.source_rules,
                          chain=args.chain,
                          results_template=args.results_template,
                          splits_template=args.splits_template, head_types_dir=args.head_types_dir,
                          methods=args.methods, draws=args.draws, cap=args.cap, device=args.device,
                          dtype=args.dtype, batch_size=args.batch_size, num_threads=args.num_threads,
                          max_examples=args.max_examples, revision=args.revision,
                          local_files_only=not args.online, tasks=args.tasks)
        print(f"-> {path}")


if __name__ == "__main__":
    main()
