"""How well profile rankings agree with intervention outcomes.

A live matrix (intervention.live) holds, for one target model and each of
its query tasks, the per-prompt CNP of the full model, of the empty circuit
and of every registry candidate. A source query (source model, target,
task) ranks the target's candidates by a retrieval score
(retrieval.compare predictions). Concordance is the share of candidate
pairs with unequal mean CNP whose score order matches their CNP order;
equal scores (within 1e-12) count half. Spearman correlation uses scores
rounded to 12 decimals and is 0 for a constant score.

same_task_summary compares, per target and task, the candidate extracted
for the queried task with the mean of the other candidates, the empty
circuit and the full model.
"""

import random
import statistics
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

TIE = 1e-12
SUBSETS = ("all_prompts", "exclude_overlap_and_unequal_lengths")
RELATIONS = ("all", "within_family", "cross_family")
LIVE_PAIRS = {"gpt2": ("gpt2large", "pythia1b"), "pythia410m": ("pythia1b", "Llama3.21B")}
# Every model up to 3B as a target, each with one source from its own family and one from
# another family; GPT-2 and Pythia-410M keep the sources of LIVE_PAIRS.
PAIRS_UP_TO_3B = {
    "gpt2": ("gpt2large", "pythia1b"),
    "gpt2large": ("gpt2", "Qwen2.53B"),
    "pythia14m": ("pythia1b", "gpt2"),
    "pythia410m": ("pythia1b", "Llama3.21B"),
    "pythia1b": ("pythia410m", "Llama3.21B"),
    "Qwen2.50.5B": ("Qwen2.51.5B", "pythia410m"),
    "Qwen2.51.5B": ("Qwen2.50.5B", "Llama3.21B"),
    "Qwen2.53B": ("Qwen2.51.5B", "Llama3.23B"),
    "Llama3.21B": ("Llama3.23B", "pythia1b"),
    "Llama3.23B": ("Llama3.21B", "Qwen2.53B"),
}
PAIR_SETS = {"paper": LIVE_PAIRS, "up_to_3b": PAIRS_UP_TO_3B}


def concordance(scores: Sequence[float], outcomes: Sequence[float]) -> Tuple[float, int]:
    """(concordance, number of comparable pairs)."""
    points = []
    for i in range(len(scores)):
        for j in range(i):
            observed = outcomes[i] - outcomes[j]
            if abs(observed) <= TIE:
                continue
            predicted = scores[i] - scores[j]
            points.append(0.5 if abs(predicted) <= TIE else float(predicted * observed > 0))
    if not points:
        raise ValueError("no candidate pair with unequal outcomes")
    return float(np.mean(points)), len(points)


def kept_prompts(query: Dict, audit: Optional[Dict]) -> List[int]:
    """Prompt indices left after removing extraction-split overlaps and unequal lengths."""
    if audit is None:
        return list(range(len(query["prompts"])))
    overlap = set(audit["selected_query_base_id_overlap_with_own_candidate"])
    return [i for i, p in enumerate(query["prompts"])
            if p["base_id"] not in overlap and audit["lengths"][i][0] == audit["lengths"][i][1]]


def source_queries(live: Dict[str, Dict], predictions: Iterable[Dict],
                   pairs: Dict[str, Sequence[str]] = LIVE_PAIRS) -> Dict[Tuple, Dict[Tuple, List[Dict]]]:
    """{(source, target, task): {(regime, relation, method): candidate rows}} for the live targets."""
    wanted = {(s, t, task) for t, sources in pairs.items() if t in live
              for s in sources for task in live[t]["queries"]}
    out: Dict[Tuple, Dict[Tuple, List[Dict]]] = defaultdict(lambda: defaultdict(list))
    for r in predictions:
        key = (r["source"], r["target"], r["task"])
        if key in wanted:
            out[key][(r["regime"], r["relation"], r["method"])].append(r)
    return out


def relate(live: Dict[str, Dict], predictions: Iterable[Dict], audits: Optional[Dict[str, Dict]] = None,
           pairs: Dict[str, Sequence[str]] = LIVE_PAIRS) -> Dict:
    """Per-query concordance and Spearman for every regime, method and prompt subset, and their means."""
    rows = []
    for (source, target, task), groups in source_queries(live, predictions, pairs).items():
        q = live[target]["queries"][task]
        audit = audits[target]["tasks"][task] if audits else None
        for (regime, relation, method), rr in groups.items():
            if {r["path"] for r in rr} != set(q["candidates"]):
                raise ValueError(f"{target} {task}: retrieval candidates differ from the live matrix")
            scores = np.array([float(r["score"]) for r in rr])
            subsets = [("all_prompts", list(range(len(q["prompts"]))))]
            if audit is not None:
                subsets.append(("exclude_overlap_and_unequal_lengths", kept_prompts(q, audit)))
            for subset, indices in subsets:
                outcomes = np.array([np.mean([q["candidates"][r["path"]]["values"][i] for i in indices]) for r in rr])
                value, n_pairs = concordance(scores, outcomes)
                rounded = np.round(scores, 12)
                constant = len(set(rounded)) == 1
                rho = 0.0 if constant else float(spearmanr(rounded, outcomes).statistic)
                rows.append({"regime": regime, "source": source, "target": target, "task": task,
                             "relation": relation, "method": method, "prompt_subset": subset,
                             "n_candidates": len(rr), "n_prompts": len(indices), "concordance": value,
                             "n_comparable_pairs": n_pairs, "spearman": rho, "constant_score": int(constant)})
    return {"queries": rows, "summary": summarise_relations(rows)}


def summarise_relations(rows: Sequence[Dict]) -> Dict:
    summary: Dict = {}
    for regime in sorted({r["regime"] for r in rows}):
        summary[regime] = {}
        for subset in SUBSETS:
            summary[regime][subset] = {}
            for relation in RELATIONS:
                methods = {}
                for method in sorted({r["method"] for r in rows}):
                    rr = [r for r in rows if r["regime"] == regime and r["prompt_subset"] == subset
                          and r["method"] == method and (relation == "all" or r["relation"] == relation)]
                    if rr:
                        methods[method] = {"n_queries": len(rr),
                                           "n_target_tasks": len({(r["target"], r["task"]) for r in rr}),
                                           "mean_concordance": float(np.mean([r["concordance"] for r in rr])),
                                           "mean_spearman": float(np.mean([r["spearman"] for r in rr])),
                                           "constant_score_queries": sum(r["constant_score"] for r in rr)}
                if methods:
                    summary[regime][subset][relation] = methods
    return summary


def candidate_rows(live: Dict[str, Dict], audits: Optional[Dict[str, Dict]] = None) -> List[Dict]:
    """One row per target, query task and candidate: mean CNP and its contrasts (filtered prompts with audits)."""
    rows = []
    for target, data in live.items():
        for task, q in data["queries"].items():
            idx = kept_prompts(q, audits[target]["tasks"][task]) if audits else list(range(len(q["prompts"])))
            empty = float(np.mean([q["empty"]["values"][i] for i in idx]))
            full = float(np.mean([q["baseline"]["values"][i] for i in idx]))
            for path, c in q["candidates"].items():
                values = [c["values"][i] for i in idx]
                cnp = float(np.mean(values))
                rows.append({"target": target, "query_task": task, "candidate_path": path,
                             "candidate_task": c["task"], "own_task": c["task"] == task, "n_prompts": len(idx),
                             "cnp": cnp, "empty_cnp": empty, "full_model_cnp": full,
                             "candidate_minus_empty": cnp - empty, "candidate_minus_full_model": cnp - full,
                             "correct_label_preference_count": sum(v > 0 for v in values)})
    return rows


def same_task_summary(rows: Sequence[Dict]) -> Dict:
    """Same-task candidate against the other candidates, the empty circuit and the full model."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["target"], r["query_task"])].append(r)
    per_group = []
    for (target, task), rr in sorted(groups.items()):
        own = [r for r in rr if r["own_task"]]
        if len(own) != 1:
            raise ValueError(f"{target} {task}: expected one same-task candidate")
        other = [r["cnp"] for r in rr if not r["own_task"]]
        per_group.append({"target": target, "task": task, "n_prompts": own[0]["n_prompts"],
                          "own_cnp": own[0]["cnp"], "other_mean_cnp": float(np.mean(other)),
                          "own_minus_other": own[0]["cnp"] - float(np.mean(other)),
                          "own_minus_empty": own[0]["candidate_minus_empty"],
                          "own_minus_full_model": own[0]["candidate_minus_full_model"]})
    mean = lambda k: float(np.mean([g[k] for g in per_group]))
    return {"n_groups": len(per_group), "n_prompts": sum(g["n_prompts"] for g in per_group),
            "mean_own_cnp": mean("own_cnp"), "mean_other_cnp": mean("other_mean_cnp"),
            "mean_own_minus_other": mean("own_minus_other"), "mean_own_minus_empty": mean("own_minus_empty"),
            "mean_own_minus_full_model": mean("own_minus_full_model"),
            "own_above_other_mean": sum(g["own_minus_other"] > 0 for g in per_group),
            "own_above_empty": sum(g["own_minus_empty"] > 0 for g in per_group), "groups": per_group}


def cluster_bootstrap(values: Dict[tuple, List[float]], resamples: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """95% percentile interval of the mean, resampling clusters (e.g. target-task matrices)."""
    rng = random.Random(seed)
    keys = list(values)
    boots = sorted(statistics.mean([x for k in rng.choices(keys, k=len(keys)) for x in values[k]])
                   for _ in range(resamples))
    return boots[int(0.025 * resamples)], boots[int(0.975 * resamples) - 1]


def concordance_intervals(rows: Sequence[Dict], methods: Sequence[str] = ("CFS", "CFS_ILP_equal"),
                          resamples: int = 2000, seed: int = 0) -> List[Dict]:
    """Mean concordance with intervals that resample target-task outcome matrices."""
    out = []
    for regime in sorted({r["regime"] for r in rows}, reverse=True):
        for subset in SUBSETS:
            for method in methods:
                q = [r for r in rows if r["regime"] == regime and r["prompt_subset"] == subset and r["method"] == method]
                if not q:
                    continue
                clusters: Dict[tuple, List[float]] = {}
                for r in q:
                    clusters.setdefault((r["target"], r["task"]), []).append(float(r["concordance"]))
                lo, hi = cluster_bootstrap(clusters, resamples, seed)
                out.append({"regime": regime, "prompt_subset": subset, "method": method, "n_queries": len(q),
                            "n_clusters": len(clusters), "mean": statistics.mean(float(r["concordance"]) for r in q),
                            "ci95_lo": lo, "ci95_hi": hi})
    return out
