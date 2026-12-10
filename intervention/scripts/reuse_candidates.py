"""Selected-candidate reuse across models: a source signature picks a target circuit to test.

For every (source, target) pair, each shared task's source signature selects
the nearest target-task signature by syntactic distance (d_syn), and the
target's highest-faithfulness circuit for that task is evaluated in the
target model on the requested task's prompts. Signatures are learned from
every stored circuit of a model and cached in <out_dir>/signatures_<model>.json.
--select_only writes the selections without loading any model. Finished
pairs in <out_dir>/reuse_<target>.json are skipped on a rerun.

    python -m intervention.scripts.reuse_candidates --select_only
    python -m intervention.scripts.reuse_candidates --targets pythia14m gpt2 --device cuda
"""

import argparse
import json
import os

TARGETS = "pythia14m gpt2 Qwen2.50.5B pythia410m gpt2large pythia1b Qwen2.51.5B Llama3.21B Qwen2.53B Llama3.23B pythia6.9b Qwen2.57B"


def batch_size(model: str) -> int:
    if "7B" in model or "6.9" in model:
        return 2
    if "3B" in model or "3b" in model:
        return 4
    return 8


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--targets", nargs="+", default=TARGETS.split(), choices=sorted(TARGETS.split()))
    ap.add_argument("--pool", default="A", choices=["A", "B", "A+B"],
                    help="Clause whose summary represents a signature (A reproduces the stored run)")
    ap.add_argument("--results_template", default="./analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--splits_template", default="./analysis/{model}/splits_variants")
    ap.add_argument("--prompt_split", default="v1_s0", help="Prompt file of the requested task: <task>_<split>.csv")
    ap.add_argument("--path_root", default=".")
    ap.add_argument("--select_only", action="store_true", help="Write the selections without evaluating")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--online", action="store_true", help="Download models that are not cached")
    ap.add_argument("--unpinned", action="store_true",
                    help="Use the cached default revision instead of the pinned commits")
    ap.add_argument("--preset", default="improved", choices=["improved", "paper"],
                    help="ILP settings of the signatures (paper: as in the stored reuse run)")
    ap.add_argument("--out_dir", default=None, help="Default: ./analysis/intervention/reuse_improved, "
                    "or ./analysis/intervention/reuse with --preset paper")
    args = ap.parse_args()
    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    # imported after the offline setting, which the Hugging Face libraries read at import
    from intervention.registry import MODEL_IDS, REVISIONS
    from intervention.reuse import (SOURCES, best_circuit, entry, evaluate_selection, selections,
                                    signature_registry, summarise_reuse)
    from ilp.config import ILPConfig
    from learning.compare import results_dir
    config = ILPConfig.preset_named(args.preset)
    args.out_dir = args.out_dir or ("./analysis/intervention/reuse" if args.preset == "paper"
                                    else "./analysis/intervention/reuse_improved")
    os.makedirs(args.out_dir, exist_ok=True)

    registries = {}

    def registry(model):
        if model not in registries:
            path = os.path.join(args.out_dir, f"signatures_{model}.json")
            if os.path.exists(path):
                with open(path) as f:
                    cached = json.load(f)
                if cached["pool"] == args.pool and cached.get("preset", "paper") == args.preset:
                    registries[model] = cached["signatures"]
            if model not in registries:
                print(f"learning {model} signatures (pool {args.pool})", flush=True)
                registries[model] = signature_registry(results_dir(model, args.results_template), args.pool,
                                                       config=config, path_root=args.path_root)
                cache = {"pool": args.pool, "signatures": registries[model]}
                if args.preset != "paper":
                    cache = {"pool": args.pool, "preset": args.preset, "signatures": registries[model]}
                with open(path, "w") as f:
                    f.write(json.dumps(cache, indent=2) + "\n")
        return registries[model]

    combined = {}
    for target in args.targets:
        out_path = os.path.join(args.out_dir, f"reuse_{target}.json")
        done = {}
        if os.path.exists(out_path):
            with open(out_path) as f:
                done = json.load(f)
        model, cache = None, {}
        target_dir = results_dir(target, args.results_template)
        for source in SOURCES[target]:
            pair = f"{source}_to_{target}"
            if pair in done and (args.select_only or all("acc_t" in e for e in done[pair].values())):
                continue
            result = {}
            for task, (chosen, distance) in selections(registry(source), registry(target)).items():
                prompts = os.path.join(args.splits_template.format(model=target), f"{task}_{args.prompt_split}.csv")
                circuit = best_circuit(target_dir, chosen)
                if not os.path.exists(prompts) or circuit is None:
                    continue
                circuit_rel = os.path.relpath(circuit, args.path_root)
                if args.select_only:
                    result[task] = {"candidate_task": chosen, "same_task": chosen == task,
                                    "d_ilp": round(distance, 4), "candidate_json": circuit_rel}
                    continue
                if model is None:
                    from intervention.live import load_target
                    model = load_target(MODEL_IDS[target], None if args.unpinned else REVISIONS.get(target),
                                        args.device, args.dtype,
                                        local_files_only=not args.online)
                scores = evaluate_selection(model, prompts, circuit, batch_size(target), cache)
                result[task] = entry(task, chosen, distance, circuit_rel, scores)
                print(f"  {pair} {task}: {chosen} {'accepted' if result[task]['accepted'] else 'rejected'}",
                      flush=True)
            done[pair] = result
            with open(out_path, "w") as f:
                f.write(json.dumps(done, indent=1) + "\n")
        combined.update(done)
    if not args.select_only:
        summary = summarise_reuse(combined)
        with open(os.path.join(args.out_dir, "reuse_summary.json"), "w") as f:
            f.write(json.dumps(summary, indent=2) + "\n")
        t = summary["total"]
        print(f"{t['queries']} queries, {t['recovered']} recovered, {t['accepted']} accepted "
              f"({t['rate']:.0%}), {t['same_task']} same-task")
    print(f"-> {args.out_dir}")


if __name__ == "__main__":
    main()
