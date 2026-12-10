"""Score every attention head of a model for the head types and write them to JSON.

Writes analysis/head_types/<model>.json with the scores of every head
(previous-token, current-token, sink, duplicate-token and induction attention
on random repeated sequences; copying from the weights) and the types at the
default thresholds. ILP reads the scores with ILPConfig(head_types=True).

    python -m cfs.scripts.compute_head_types --model EleutherAI/pythia-14m --device cpu
    python -m cfs.scripts.compute_head_types --model gpt2 --device cuda
"""

import argparse
import json
import os

from cfs.head_types import HEAD_TYPES, compute_head_types
from data_generation.pool import model_short
from discovery import load_model


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Hugging Face model name")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--sequences", type=int, default=64, help="Random sequences")
    ap.add_argument("--length", type=int, default=50, help="Tokens before the repeat")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", default="./analysis/head_types/{model}.json")
    args = ap.parse_args()

    model = load_model(args.model, args.device, args.dtype)
    short = model_short(args.model)
    record = compute_head_types(model, short, args.sequences, args.length, args.seed, args.batch_size)
    record["meta"]["hf_name"] = args.model
    out = args.out.format(model=short)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(record, f, indent=1)
    counts = {t: sum(t in v for v in record["types"].values()) for t in HEAD_TYPES}
    print(f"{short}: {len(record['types'])} heads; " + ", ".join(f"{t} {n}" for t, n in counts.items()))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
