"""Uncertainty and per-query analyses of a retrieval comparison.

cluster_bootstrap resamples whole target models (the cluster) with
replacement, keeps every query of a drawn target with its multiplicity and
recomputes the query-weighted mean AUROC. The interval is the 2.5th to
97.5th percentile (linear interpolation), and paired contrasts use the same
draws for both methods.

complementarity asks, per query, whether a method ranks the same-task
candidate first (the first candidate with the highest score, in registry
order), how far the methods' successes overlap, and how well three fixed
combinations of CFS and the membership profile do: equal-weight scores,
mean normalised rank, and CFS with the membership rank as a tie-break.
Scores are rounded to 12 decimals first, so that scores equal up to
floating-point noise count as ties (ordinal ranks break ties by registry
order); decimals=None uses the raw scores.
"""

import random
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

RESAMPLES = 2000
SEED = 42
DEFAULT_METHODS = ("CFS", "ILP_bank", "CFS_ILP_equal", "WL_depth", "WL_functional", "structural_profile",
                 "CFS_plus_WL_depth", "CFS_plus_WL_functional", "CFS_plus_structural_profile", "tree_CFS")
DEFAULT_CONTRASTS = (("CFS_ILP_equal", "CFS"), ("CFS_plus_WL_functional", "CFS_ILP_equal"),
                   ("CFS_plus_WL_depth", "CFS_ILP_equal"))
TIE_BREAK = 0.001
DECIMALS = 12


def quantile(values: Sequence[float], q: float) -> float:
    x = sorted(values)
    z = (len(x) - 1) * q
    lo = int(z)
    hi = min(lo + 1, len(x) - 1)
    return x[lo] + (x[hi] - x[lo]) * (z - lo)


def cluster_bootstrap(queries: Sequence[Dict], methods: Sequence[str] = DEFAULT_METHODS,
                      contrasts: Sequence[Tuple[str, str]] = DEFAULT_CONTRASTS,
                      resamples: int = RESAMPLES, seed: int = SEED) -> Dict:
    """{regime: {'methods': {method: n, mean, ci95}, 'paired_contrasts': {...}}}.

    queries: rows with regime, source, target, task, method and auc. Every
    method must have the same queries within a regime.
    """
    results = {}
    for regime in sorted({q["regime"] for q in queries}):
        by: Dict[str, Dict[tuple, float]] = defaultdict(dict)
        for q in queries:
            if q["regime"] != regime or q["method"] not in methods:
                continue
            key = (q["source"], q["target"], q["task"])
            if key in by[q["method"]]:
                raise ValueError(f"duplicate query {key} for {q['method']}")
            by[q["method"]][key] = float(q["auc"])
        keys = set(by[methods[0]])
        for method, values in by.items():
            if set(values) != keys:
                raise ValueError(f"{regime} {method}: queries differ from {methods[0]}")
        targets = sorted({k[1] for k in keys})
        cluster = {m: {t: [v for k, v in vals.items() if k[1] == t] for t in targets} for m, vals in by.items()}
        rng = random.Random(seed)
        draws = [rng.choices(targets, k=len(targets)) for _ in range(resamples)]
        boot = {m: [sum(sum(cs[t]) for t in draw) / sum(len(cs[t]) for t in draw) for draw in draws]
                for m, cs in cluster.items()}
        summary = {m: {"n_queries": len(vals), "mean": sum(vals.values()) / len(vals),
                       "ci95": [quantile(boot[m], 0.025), quantile(boot[m], 0.975)]}
                   for m, vals in by.items()}
        paired = {}
        for lhs, rhs in contrasts:
            if lhs in boot and rhs in boot:
                diff = [a - b for a, b in zip(boot[lhs], boot[rhs])]
                paired[f"{lhs} minus {rhs}"] = {"mean": summary[lhs]["mean"] - summary[rhs]["mean"],
                                                "ci95": [quantile(diff, 0.025), quantile(diff, 0.975)]}
        results[regime] = {"methods": summary, "paired_contrasts": paired}
    return {"resamples": resamples, "seed": seed, "cluster": "target model",
            "estimator": "query-weighted mean", "percentiles": [0.025, 0.975], "results": results}


def _ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0] * len(values)
    for position, i in enumerate(order):
        ranks[i] = position
    return [r / max(len(values) - 1, 1) for r in ranks]


def _auroc(scores: Sequence[float], truth: Sequence[int]):
    pos = [s for s, t in zip(scores, truth) if t == 1]
    neg = [s for s, t in zip(scores, truth) if t == 0]
    if not pos or not neg:
        return None
    return sum(1 if p > n else 0.5 if p == n else 0 for p in pos for n in neg) / (len(pos) * len(neg))


def _top_is_positive(scores: Sequence[float], truth: Sequence[int]) -> bool:
    return truth[max(range(len(scores)), key=lambda i: scores[i])] == 1


def complementarity(predictions: Sequence[Dict], first: str = "CFS", second: str = "ILP_bank",
                    other: str = "WL_functional", decimals: Optional[int] = DECIMALS) -> Dict:
    """Top-ranked successes per method, their overlaps, and three CFS + membership combinations."""
    queries: Dict[tuple, Dict[str, List[Dict]]] = defaultdict(lambda: defaultdict(list))
    for p in predictions:
        score = float(p["score"])
        p = dict(p, score=round(score, decimals) if decimals is not None else score)
        queries[(p["regime"], p["source"], p["target"], p["task"])][p["method"]].append(p)
    hits = defaultdict(set)
    fused = defaultdict(list)
    fused_top = defaultdict(lambda: [0, 0])
    for key, methods in queries.items():
        regime = key[0]
        for method, rows in methods.items():
            truth = [int(r["truth"]) for r in rows]
            if any(truth) and _top_is_positive([float(r["score"]) for r in rows], truth):
                hits[(regime, method)].add(key[1:])
        if first not in methods or second not in methods:
            continue
        rows = methods[first]
        second_by_path = {r["path"]: float(r["score"]) for r in methods[second]}
        truth = [int(r["truth"]) for r in rows]
        if not any(truth) or all(truth):
            continue
        a = [float(r["score"]) for r in rows]
        b = [second_by_path[r["path"]] for r in rows]
        ra, rb = _ranks(a), _ranks(b)
        for name, values in ((first, a), ("equal_score", [(x + y) / 2 for x, y in zip(a, b)]),
                             ("mean_rank", [(x + y) / 2 for x, y in zip(ra, rb)]),
                             ("tie_break", [x + TIE_BREAK * y for x, y in zip(ra, rb)])):
            auc = _auroc(values, truth)
            if auc is not None:
                fused[(regime, name)].append(auc)
            fused_top[(regime, name)][0] += _top_is_positive(values, truth)
            fused_top[(regime, name)][1] += 1
    out = {}
    for regime in sorted({k[0] for k in queries}):
        a, b, c = hits[(regime, first)], hits[(regime, second)], hits[(regime, other)]
        out[regime] = {
            "queries": sum(1 for k in queries if k[0] == regime and first in queries[k]),
            "top_ranked": {first: len(a), second: len(b), other: len(c)},
            f"{second}_not_{first}": len(b - a), f"{second}_not_{other}": len(b - c),
            f"better_of_{first}_{second}": len(a | b),
            "combinations": {name: {"mean_auc": sum(fused[(regime, name)]) / len(fused[(regime, name)]),
                                    "top_ranked_rate": fused_top[(regime, name)][0] / fused_top[(regime, name)][1]}
                             for name in (first, "equal_score", "mean_rank", "tie_break")
                             if fused[(regime, name)]},
        }
    return out
