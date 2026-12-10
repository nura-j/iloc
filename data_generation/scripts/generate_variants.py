"""Generate the prompt-variant pools: three framings of every task.

Run from the repository root:
    python -m data_generation.scripts.generate_variants \
        --source_dirs ./data/semroles_v1_filtered_14m ./data/semroles_v1_filtered_1b \
                      ./data/semroles_v1_Llama_3_2_1B_filtered \
        --out ./data/variants

The defaults rebuild the paper pools (pool id 4bdfd9012c89): eight semantic
roles x 2000 rows, IOI x 992 and greater-than x 960 rows per variant. The
semantic-role variants need the filtered role-cross pairs given by
--source_dirs and spaCy's en_core_web_sm; IOI and greater-than need neither.

Subject-verb agreement (--tasks sva) is built from BLiMP minimal pairs,
downloaded into --blimp_dir when missing:
    python -m data_generation.scripts.generate_variants --tasks sva
Adding it changes the pool id.
"""

import argparse

from ..ioi import IOIVariantConfig, IOIVariantGenerator
from ..numbers import GreaterThanVariantConfig, GreaterThanVariantGenerator
from ..pool import PAPER_POOL_ID, pool_id, write_pool
from ..semantic_role_generation.variants import ROLES, RoleVariantConfig, RoleVariantGenerator
from ..sva import SVAVariantConfig, SVAVariantGenerator


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="./data/variants", help="Pool folder: <out>/<task>/<variant>/prompts_raw.csv")
    ap.add_argument("--source_dirs", nargs="+", default=None,
                    help="Folders with <Role>/both_correct/prompts.csv (default: RoleVariantConfig)")
    ap.add_argument("--tasks", nargs="+", default=["roles", "ioi", "greaterthan"],
                    choices=["roles", "ioi", "greaterthan", "sva"], help="Task families to generate")
    ap.add_argument("--roles", nargs="*", default=None, help=f"Subset of {ROLES}")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_role", type=int, default=2000, help="Rows per role and variant")
    ap.add_argument("--n_ioi", type=int, default=992, help="IOI rows per variant")
    ap.add_argument("--n_gt", type=int, default=960, help="Greater-than rows per variant")
    ap.add_argument("--blimp_dir", default="./data/blimp", help="BLiMP paradigm files for --tasks sva")
    args = ap.parse_args()

    tasks = {}
    if "roles" in args.tasks:
        import spacy
        role_kwargs = {"n_rows": args.n_role, "seed": args.seed}
        if args.source_dirs:
            role_kwargs["source_dirs"] = args.source_dirs
        if args.roles:
            role_kwargs["roles"] = args.roles
        config = RoleVariantConfig(**role_kwargs)
        generator = RoleVariantGenerator(config)
        nlp = spacy.load(config.spacy_model)
        for role in config.roles:
            tasks[role.lower()] = generator.generate(role, nlp)
    if "ioi" in args.tasks:
        tasks["ioi"] = IOIVariantGenerator(IOIVariantConfig(n_rows=args.n_ioi, seed=args.seed)).generate()
    if "greaterthan" in args.tasks:
        tasks["greaterthan"] = GreaterThanVariantGenerator(
            GreaterThanVariantConfig(n_rows=args.n_gt, seed=args.seed)).generate()
    if "sva" in args.tasks:
        generator = SVAVariantGenerator(SVAVariantConfig(blimp_dir=args.blimp_dir, seed=args.seed))
        tasks["sva"] = generator.generate()
        for vkey, counts in generator.stats.items():
            print(f"  sva {vkey}: {counts}")

    total = write_pool(tasks, args.out)
    pid = pool_id(args.out)
    note = " (paper pool)" if pid == PAPER_POOL_ID else ""
    print(f"\n{total} rows under {args.out}/, pool id {pid}{note}")


if __name__ == "__main__":
    main()
