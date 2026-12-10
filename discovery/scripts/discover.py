"""Discover the circuits of one model for every task x variant x split.

Reads analysis/<model>/splits_variants/<task>_<variant>_s<i>.csv and writes
analysis/<model>_multi/results/<task>_<variant>_s<i>_results.json.
Batch size, dtype and edge budgets default to the per-model settings; the
attribution method, integrated-gradient steps and edge selection default to
the paper settings (EAP-IG-inputs, 3 steps, top-n).

    python -m discovery.scripts.discover --model EleutherAI/pythia-1b
    python -m discovery.scripts.discover --model gpt2 --tasks IOI --variants v1 --n_splits 1 \
        --ig_steps 10 --selection greedy --k_sweep 100,500,2000 --out ./analysis/pilot/{model}_multi/results
"""

import argparse

from discovery import CircuitDiscovery, DiscoveryConfig, TASK_NAMES, load_model
from eap.attribute import METHODS
from eap.config import SELECTIONS


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="HuggingFace model name")
    ap.add_argument("--tasks", nargs="*", default=None, choices=TASK_NAMES,
                    help="Tasks to run (default: all; tasks without split files are reported and skipped)")
    ap.add_argument("--variants", nargs="*", default=["v1", "v2", "v3"],
                    help="Prompt variants; pass none for unsuffixed split files")
    ap.add_argument("--n_splits", type=int, default=3, help="Splits per task and variant")
    ap.add_argument("--top_k", type=int, default=None,
                    help="Edges in the exported circuit (default: largest budget of the sweep)")
    ap.add_argument("--k_sweep", default=None,
                    help="Comma-separated budgets to measure faithfulness at (default: per model)")
    ap.add_argument("--batch_size", type=int, default=None, help="Pairs per batch (default: per model)")
    ap.add_argument("--dtype", default=None, choices=["float32", "bfloat16", "float16"],
                    help="Model dtype (default: per model)")
    ap.add_argument("--device", default="auto", help="cpu, cuda, mps or auto")
    ap.add_argument("--splits_dir", default="./analysis/{model}/splits_variants")
    ap.add_argument("--out", default="./analysis/{model}_multi/results")
    ap.add_argument("--overwrite", action="store_true", help="Redo circuits that already have a record")
    ap.add_argument("--method", default=None, choices=METHODS, help="Attribution method (default: EAP-IG-inputs)")
    ap.add_argument("--ig_steps", type=int, default=None, help="Integrated-gradient steps (default: 3)")
    ap.add_argument("--selection", default=None, choices=SELECTIONS,
                    help="topn (default) or greedy: how an edge budget becomes a circuit")
    args = ap.parse_args()

    overrides = {k: v for k, v in dict(
        top_k=args.top_k, batch_size=args.batch_size, dtype=args.dtype, method=args.method,
        ig_steps=args.ig_steps, selection=args.selection,
        k_sweep=[int(x) for x in args.k_sweep.split(",")] if args.k_sweep else None,
    ).items() if v is not None}
    if "k_sweep" in overrides and "top_k" not in overrides:
        overrides["top_k"] = max(overrides["k_sweep"])
    config = DiscoveryConfig.for_model(
        args.model, tasks=args.tasks, variants=tuple(args.variants), n_splits=args.n_splits,
        device=args.device, splits_dir=args.splits_dir, out_dir=args.out,
        overwrite=args.overwrite, **overrides)

    print(f"{config.model} ({config.model_short}): batch={config.batch_size}, dtype={config.dtype}, "
          f"top_k={config.top_k}, k_sweep={config.k_sweep}, method={config.method}, "
          f"ig_steps={config.ig_steps}, selection={config.selection}")
    model = load_model(config.model, config.device, config.dtype)
    CircuitDiscovery(config).run(model)


if __name__ == "__main__":
    main()
