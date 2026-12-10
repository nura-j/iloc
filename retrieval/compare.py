"""Cross-model retrieval of same-task circuits under target exclusion.

Each circuit is a query against every other model's task registry. For a
target model, a regime excludes the target model ('leave_target_model_out')
or its whole family ('leave_target_family_out') from everything fitted:
the clause bank (a body stays if one of its origins is permitted), the
standardisation of the CFS and structural profiles, the motif vocabulary
and the trees. Queries are the permitted circuits whose task the target
also has. The positive is the target's circuit for that task, and every
other target circuit is a negative.

    CFS, structural_profile   cosine after standardisation on permitted circuits
    ILP_bank                  cosine of clause-membership vectors
    WL_depth, WL_functional   cosine of WL histograms (nothing fitted)
    CFS_ILP_equal             mean of the CFS and ILP_bank scores
    tree_*                    unrestricted-depth multiclass trees on permitted
                              circuits (balanced, seed 42); a candidate's score is
                              its predicted probability of the queried task
    CFS_plus_*                equal-weight CFS + WL_depth / WL_functional /
                              structural_profile (post-hoc combinations)

The score of a query is its pairwise AUROC: the share of negatives the
positive outscores, with half credit for differences within 1e-12.
"""

from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .profiles import (STRUCTURAL_FEATURES, ProfileRecord, histogram_cosine, matrix_cosine,
                       standardise)

REGIMES = ("leave_target_model_out", "leave_target_family_out")
RELATIONS = ("all_different_models", "within_family", "cross_family")
TIE = 1e-12
TREE_SEED = 42
COMBINED = ("WL_depth", "WL_functional", "structural_profile")


def pair_auc(scores, truth) -> float:
    """AUROC of one positive against the negatives; ties within 1e-12 count half."""
    scores, truth = np.asarray(scores), np.asarray(truth, dtype=bool)
    if truth.sum() != 1 or len(truth) < 2:
        raise ValueError("one positive and at least one negative expected")
    differences = scores[truth][0] - scores[~truth]
    return float(np.mean((differences > TIE) + 0.5 * (np.abs(differences) <= TIE)))


def excluded_models(regime: str, target: str, records: Sequence[ProfileRecord]) -> set:
    if regime == "leave_target_model_out":
        return {target}
    family = next(r.family for r in records if r.model == target)
    return {r.model for r in records if r.family == family}


def compare(records: Sequence[ProfileRecord], bodies: Sequence[str], origins: Dict[str, List[Dict]],
            activations: np.ndarray, regimes: Sequence[str] = REGIMES, combinations: bool = True,
            verbose: bool = False) -> Dict:
    """Per-query AUROCs, per-candidate scores, banks and summaries.

    activations: (circuits x bodies), whether each circuit satisfies each body.
    Returns {'queries', 'predictions', 'banks', 'summary'}.
    """
    models = sorted({r.model for r in records})
    activations = np.asarray(activations, dtype=float)
    cfs_values = np.asarray([r.functional for r in records])
    fixed = {"WL_depth": np.array([[histogram_cosine(a.wl, b.wl) for b in records] for a in records]),
             "WL_functional": np.array([[histogram_cosine(a.wl_functional, b.wl_functional) for b in records]
                                        for a in records])}
    queries, predictions, banks = [], [], {}
    for regime in regimes:
        banks[regime] = {}
        for target in models:
            excluded = excluded_models(regime, target, records)
            training = [i for i, r in enumerate(records) if r.model not in excluded]
            candidates = [i for i, r in enumerate(records) if r.model == target]
            allowed = {b: [o for o in org if o["model"] not in excluded] for b, org in origins.items()}
            allowed = {b: org for b, org in allowed.items() if org}
            columns = [i for i, b in enumerate(bodies) if b in allowed]
            if not columns:
                raise ValueError(f"{regime} {target}: no permitted clause")
            ilp = activations[:, columns]
            motifs = sorted({m for i in training for m in records[i].example.features["motifs"]})
            structural_values = np.array([r.structural + [float(m in r.example.features["motifs"]) for m in motifs]
                                          for r in records])
            cfs, cfs_mean, cfs_scale = standardise(cfs_values, training)
            structural, s_mean, s_scale = standardise(structural_values, training)
            matrices = {"CFS": matrix_cosine(cfs), "ILP_bank": matrix_cosine(ilp),
                        "structural_profile": matrix_cosine(structural),
                        "WL_depth": fixed["WL_depth"], "WL_functional": fixed["WL_functional"]}
            matrices["CFS_ILP_equal"] = 0.5 * matrices["CFS"] + 0.5 * matrices["ILP_bank"]
            tree_inputs = {"tree_structural": structural_values, "tree_CFS": cfs_values,
                           "tree_CFS_structural": np.column_stack([cfs_values, structural_values]),
                           "tree_ILP_structural": np.column_stack([ilp, structural_values]),
                           "tree_CFS_ILP_structural": np.column_stack([cfs_values, ilp, structural_values])}
            labels = np.array([records[i].task for i in training])
            tree_scores, trees = {}, {}
            for method, matrix in tree_inputs.items():
                tree = DecisionTreeClassifier(random_state=TREE_SEED, class_weight="balanced")
                tree.fit(matrix[training], labels)
                proba = tree.predict_proba(matrix[candidates])
                tree_scores[method] = {task: proba[:, j] for j, task in enumerate(tree.classes_)}
                trees[method] = {"depth": int(tree.get_depth()), "leaves": int(tree.get_n_leaves()),
                                 "classes": tree.classes_.tolist()}
            banks[regime][target] = {
                "excluded_models": sorted(excluded), "training_models": sorted(set(models) - excluded),
                "training_paths": [records[i].path for i in training], "n_clauses": len(columns),
                "clauses": [{"body": b, "allowed_origins": allowed[b]} for b in bodies if b in allowed],
                "cfs_mean": cfs_mean.tolist(), "cfs_std": cfs_scale.tolist(),
                "structural_features": list(STRUCTURAL_FEATURES) + ["motif_" + m for m in motifs],
                "structural_mean": s_mean.tolist(), "structural_std": s_scale.tolist(), "trees": trees}
            target_tasks = {records[i].task for i in candidates}
            target_family = records[candidates[0]].family
            for qi in training:
                query = records[qi]
                if query.task not in target_tasks:
                    continue
                truth = np.array([records[i].task == query.task for i in candidates])
                relation = "within_family" if query.family == target_family else "cross_family"
                scores = {m: matrix[qi, candidates] for m, matrix in matrices.items()}
                scores.update({m: per_task.get(query.task, np.zeros(len(candidates)))
                               for m, per_task in tree_scores.items()})
                if combinations:
                    for other in COMBINED:
                        scores["CFS_plus_" + other] = (scores["CFS"] + scores[other]) / 2
                for method, ss in scores.items():
                    queries.append({"regime": regime, "source": query.model, "target": target,
                                    "task": query.task, "relation": relation, "method": method,
                                    "n_candidates": len(candidates), "auc": pair_auc(ss, truth),
                                    "n_distinct_scores": len(set(map(float, ss)))})
                    for ci, s, y in zip(candidates, ss, truth):
                        predictions.append({"regime": regime, "source": query.model, "target": target,
                                            "task": query.task, "relation": relation, "method": method,
                                            "candidate_task": records[ci].task, "path": records[ci].path,
                                            "truth": int(y), "score": float(s)})
            if verbose:
                print(f"  {regime} {target}: {len(training)} permitted circuits, {len(columns)} clauses",
                      flush=True)
    return {"queries": queries, "predictions": predictions, "banks": banks,
            "summary": summarise_queries(queries, models)}


def summarise_queries(queries: Sequence[Dict], models: Optional[Sequence[str]] = None) -> Dict:
    """{regime: {relation: {method: query mean, target-model mean, per target and task}}}."""
    models = models or sorted({q["target"] for q in queries})
    out: Dict = {}
    grouped = defaultdict(list)
    for q in queries:
        grouped[(q["regime"], q["method"])].append(q)
    for regime in sorted({q["regime"] for q in queries}, key=lambda r: REGIMES.index(r) if r in REGIMES else 9):
        out[regime] = {}
        for relation in RELATIONS:
            methods = {}
            for method in sorted({q["method"] for q in queries if q["regime"] == regime}):
                rows = [q for q in grouped[(regime, method)]
                        if relation == "all_different_models" or q["relation"] == relation]
                if not rows:
                    continue
                by_target = {t: float(np.mean([q["auc"] for q in rows if q["target"] == t]))
                             for t in models if any(q["target"] == t for q in rows)}
                by_task = {t: float(np.mean([q["auc"] for q in rows if q["task"] == t]))
                           for t in sorted({q["task"] for q in rows})}
                methods[method] = {"n_queries": len(rows), "query_mean_auc": float(np.mean([q["auc"] for q in rows])),
                                   "target_model_mean_auc": float(np.mean(list(by_target.values()))),
                                   "per_target": by_target, "per_task": by_task,
                                   "constant_queries": sum(q["n_distinct_scores"] == 1 for q in rows)}
            if methods:
                out[regime][relation] = methods
    return out
