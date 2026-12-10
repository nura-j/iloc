"""Live intervention matrix of a target model: every registry circuit on every query task.

For each target, the registry is one variant-1 circuit per task at k*; each
query task's prompts are the first valid rows of its variant-3 prompt
file. The full model, the empty circuit and every registry circuit are
evaluated by corrupted-activation patching, and per-prompt CNP is written
to <out_dir>/live_<target>.json after every evaluation. A rerun completes
an unfinished matrix with the same contract.

    python -m intervention.scripts.run_interventions --targets gpt2 pythia410m
    python -m intervention.scripts.run_interventions --targets Qwen2.50.5B --device cuda --online
"""

import argparse
import os

from intervention.registry import MODEL_IDS


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--targets", nargs="+", required=True, choices=sorted(MODEL_IDS))
    ap.add_argument("--root", default=".", help="Folder the circuit and prompt paths are relative to")
    ap.add_argument("--results_template", default="analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--splits_template", default="analysis/{model}/splits_variants")
    ap.add_argument("--out_dir", default="./analysis/intervention/live")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_threads", type=int, default=2)
    ap.add_argument("--max_examples", type=int, default=16)
    ap.add_argument("--revision", default=None,
                    help="Model revision (default: the pinned commit when known; '' for the cached default)")
    ap.add_argument("--online", action="store_true", help="Download the model if it is not cached")
    ap.add_argument("--max_queries", type=int, default=None, help="Stop after this many query tasks")
    args = ap.parse_args()
    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from intervention.live import run_target   # after the offline setting, which is read at import

    for target in args.targets:
        path = run_target(target, args.out_dir, root=args.root, revision=args.revision, device=args.device,
                          dtype=args.dtype, batch_size=args.batch_size, num_threads=args.num_threads,
                          max_examples=args.max_examples, results_template=args.results_template,
                          splits_template=args.splits_template, local_files_only=not args.online,
                          max_queries=args.max_queries)
        print(f"-> {path}")


if __name__ == "__main__":
    main()
