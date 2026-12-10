"""Independently re-check a containment order and re-evaluate a chain.

Every stored certificate is re-checked with a separate decoder, and each
body of the chain is evaluated afresh on every circuit with exact depths
and compared with the stored coverage. The chain defaults to the longest
strict Pool B chain of the order.

    python -m hierarchy.scripts.verify_hierarchy
    python -m hierarchy.scripts.verify_hierarchy --chain 189 137 155
"""

import argparse
import json
import os

from hierarchy.order import chain as check_chain
from hierarchy.order import sha256
from hierarchy.verify import verify


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--order", default="./analysis/hierarchy/order_results.json")
    ap.add_argument("--root", default=".", help="Folder the circuit paths are relative to")
    ap.add_argument("--chain", nargs="+", type=int, default=None, help="Body ids, most general first")
    ap.add_argument("--head_types_dir", default=None,
                    help="Head-type files, for orders built with head types (default: <root>/analysis/head_types)")
    ap.add_argument("--out", default="./analysis/hierarchy/verification.json")
    args = ap.parse_args()

    with open(args.order) as f:
        order = json.load(f)
    ids = args.chain or order["summary"]["pool_b_longest_witnessed_chain"]
    check_chain(order, ids)
    report = verify(order, ids, args.root, args.head_types_dir)
    report["order_results_sha256"] = sha256(args.order)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print(f"{report['certificates_independently_checked']} certificates checked; "
          f"{report['fresh_graph_clause_evaluations']} fresh evaluations")
    for i, body, n in zip(report["chain"], report["bodies"], report["coverage"]):
        print(f"  {i:4d}  {n:4d} circuits  {body}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
