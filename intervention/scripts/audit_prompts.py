"""Audit the query prompts of live intervention matrices.

For each target and query task: which query prompts share a base example
with the split the same-task candidate was extracted from, and which
clean/corrupted pairs differ in token count. Optionally records the size
and SHA-256 of the cached model files.

    python -m intervention.scripts.audit_prompts --targets gpt2 pythia410m
"""

import argparse
import json
import os

from intervention.audit import audit_matrix, checkpoint_files
from intervention.registry import MODEL_IDS


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--live_dir", default="./analysis/intervention/live")
    ap.add_argument("--root", default=".", help="Folder the prompt files are relative to")
    ap.add_argument("--splits_template", default="analysis/{model}/splits_variants")
    ap.add_argument("--hf_cache", default=None, help="Hugging Face hub cache, to hash the model snapshot")
    ap.add_argument("--online", action="store_true", help="Download the tokenizer if it is not cached")
    ap.add_argument("--out", default="./analysis/intervention/prompt_audit.json")
    args = ap.parse_args()

    if not args.online:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer
    report = {}
    for target in args.targets:
        with open(os.path.join(args.live_dir, f"live_{target}.json")) as f:
            matrix = json.load(f)
        model_id = matrix["contract"].get("model", MODEL_IDS[target])
        revision = matrix["contract"].get("revision") or None
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=not args.online)
        report[target] = audit_matrix(matrix, tokenizer, args.root, args.splits_template)
        if args.hf_cache and revision:
            snapshot = os.path.join(args.hf_cache, "models--" + model_id.replace("/", "--"), "snapshots", revision)
            report[target]["checkpoint_files"] = checkpoint_files(snapshot)
        tasks = report[target]["tasks"]
        print(f"{target}: {sum(len(t['selected_query_base_id_overlap_with_own_candidate']) for t in tasks.values())} "
              f"overlapping prompts, {sum(t['unequal_lengths'] for t in tasks.values())} unequal lengths")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
