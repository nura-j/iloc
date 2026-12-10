"""Choose k* for one model from its k-sweep and write the trimmed circuit pool.

Reads analysis/<model>_multi/results and writes the circuits cut to k* edges
to analysis/<model>-k<k*>_multi/results.

    python -m discovery.scripts.select_kstar --model pythia1b

--kstar keeps a given budget instead of choosing one, and --tasks writes only
those tasks' circuits; together they add a new task to an existing pool
without changing the other circuits:

    python -m discovery.scripts.select_kstar --model pythia1b --kstar 200 --tasks sva
"""

import argparse

from data_generation.pool import model_short
from discovery.kstar import choose_kstar, derive_pool, median_curve, records_with_sweep


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Model name or folder name, e.g. pythia1b")
    ap.add_argument("--tau", type=float, default=0.5, help="Median faithfulness to reach")
    ap.add_argument("--results_dir", default="./analysis/{model}_multi/results")
    ap.add_argument("--out", default="./analysis/{model}-k{kstar}_multi/results")
    ap.add_argument("--dry_run", action="store_true", help="Report k* without writing the pool")
    ap.add_argument("--kstar", type=int, default=None, help="Use this budget instead of choosing k*")
    ap.add_argument("--tasks", nargs="+", default=None,
                    help="Write only these tasks' circuits (task keys, e.g. sva greaterthan)")
    args = ap.parse_args()

    model = model_short(args.model)
    results_dir = args.results_dir.format(model=model)
    records = records_with_sweep(results_dir)
    if not records:
        raise SystemExit(f"No circuits with a k_sweep in {results_dir}")

    curve = median_curve(records)
    kstar, med, reached = choose_kstar(curve, args.tau)
    if args.kstar is not None:
        kstar, reached = args.kstar, True
    print(f"{model}: {len(records)} circuits")
    for k, v in curve.items():
        print(f"  k={k:<5} median faithfulness {v:+.3f}{'  <- k*' if k == kstar else ''}")
    note = " (given)" if args.kstar is not None else ("" if reached else f" (tau={args.tau} not reached; largest budget)")
    print(f"k* = {kstar}{note}")

    if args.tasks:
        wanted = {t.lower() for t in args.tasks}
        records = {key: r for key, r in records.items() if key.split("_v")[0].lower() in wanted}
        if not records:
            raise SystemExit(f"No circuits of {sorted(wanted)} in {results_dir}")
    missing = [key for key, r in records.items() if str(kstar) not in r["layer1"]["metrics"]["k_sweep"]]
    if missing:
        raise SystemExit(f"k={kstar} is not in the sweep of {len(missing)} circuits, e.g. {missing[0]}")

    if not args.dry_run:
        out_dir = args.out.format(model=model, kstar=kstar)
        n = derive_pool(records, kstar, out_dir)
        print(f"{n} circuits at k={kstar} in {out_dir}")


if __name__ == "__main__":
    main()
