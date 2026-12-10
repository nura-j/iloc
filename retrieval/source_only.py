"""Source-only structural retrieval: a bank learned in one model, applied to another.

For a source model and a task it has a learned signature for, the bank is
the source's own clauses for all its tasks (fitted on prompt variants one
and two). The query is the mean profile of the source task's two training
circuits; the candidates are every task's variant-3 circuit in a target
model (including the source itself, reported as 'same_model'). Nothing is
fitted on the target.

    A_profile, B_profile, A_B_profile   cosine to the mean membership vector
                                        of the training circuits, for the Pool A,
                                        Pool B or both clause banks
    scalar_motif_profile                cosine in the standardised space of the
                                        learner's scalar features and motif
                                        indicators (statistics from the source)
    structural_features                 minus the scaled distance of the six
                                        structural features to the mean
    motif_jaccard                       Jaccard of the named motifs
    node_edge_identity_jaccard          Jaccard of node names and edges
    tree_unrestricted                   probability of the task from an
                                        unrestricted tree fitted on the source
    wl, wl_depth                        mean WL cosine to the training circuits
                                        (type labels; type and depth quarter)
"""

import json
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from hierarchy.bank import body_of, model_family
from ilp.config import ILPConfig
from ilp.learner import coverage
from ilp.records import HeadTypes
from learning.baselines import tree_features
from learning.compare import inventory, results_dir

from .compare import pair_auc
from .profiles import histogram_cosine, structural_vector, wl_histogram

RELATIONS = ("all_different_models", "same_model", "within_family", "cross_family")
TRAIN_FOLDS = (0, 1)
TARGET_FOLD = 2
TREE_SEED = 42


def _identity(example) -> set:
    nodes, edges = example.raw
    names = {n["name"] for n in nodes}
    pairs = {("edge", e.get("source", e.get("parent")), e.get("target", e.get("child"))) for e in edges}
    return {("node", n) for n in names} | {p for p in pairs if p[1] in names and p[2] in names}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _cosine(centroid: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    denominator = np.linalg.norm(centroid) * np.linalg.norm(matrix, axis=1)
    return np.divide(matrix @ centroid, denominator, out=np.zeros(len(matrix)), where=denominator > 0)


def load_circuits(models: Sequence[str], template: str = "./analysis/{model}-k{kstar}_multi/results",
                  path_root: str = ".", config: Optional[ILPConfig] = None,
                  head_types_dir: Optional[str] = None) -> Dict[str, Dict]:
    """{model: {task: {fold: circuit info}}} for every task and variant (lowest split)."""
    data = {}
    for model in models:
        data[model] = {}
        for task, folds in inventory(results_dir(model, template), path_root, config,
                                     HeadTypes(head_types_dir, config).for_model(model)).items():
            data[model][task] = {}
            for fold, example in folds.items():
                nodes, edges = example.raw
                n_layers, n_heads = example.features["model_n_layers"], example.features["model_n_heads"]
                data[model][task][fold] = {
                    "example": example, "task": task, "path": example.path,
                    "vector": structural_vector(nodes, edges, n_layers, n_heads),
                    "wl": wl_histogram(nodes, edges, n_layers, depth=False),
                    "wl_depth": wl_histogram(nodes, edges, n_layers, depth=True),
                    "identity": _identity(example)}
    return data


def source_rules(rules: Sequence[Dict], fold: int = TARGET_FOLD) -> Dict:
    """{(model, task): rule item} of the given held-out fold (the source fits)."""
    return {(r["model"], r["task"]): r for r in rules if r["fold"] == fold}


def source_only(data: Dict[str, Dict], rules: Dict, verbose: bool = False) -> Dict:
    """Per-query AUROCs, per-candidate scores, the source banks and a summary."""
    rows, predictions, banks = [], [], {}
    targets = [vs[TARGET_FOLD] for tasks in data.values() for vs in tasks.values() if TARGET_FOLD in vs]
    for source, tasks in data.items():
        train = [r for vs in tasks.values() for f, r in vs.items() if f in TRAIN_FOLDS]
        eligible = [t for t in tasks if (source, t) in rules]
        evaluate = train + targets
        index = {r["path"]: i for i, r in enumerate(evaluate)}
        examples = [r["example"] for r in evaluate]
        vectors, banks[source] = {}, {}
        for pool in ("A", "B", "A_B"):
            used = ("A", "B") if pool == "A_B" else (pool,)
            clauses = ["profile(C) :- " + b for b in sorted({body_of(rules[source, t]["methods"][p]["clause"])
                                                              for t in eligible for p in used})]
            banks[source][pool] = clauses
            vectors[pool] = np.asarray([coverage(c, examples) for c in clauses], dtype=float).T
        motifs = sorted({m for r in train for m in r["example"].features["motifs"]})
        x_train = np.asarray(tree_features([r["example"] for r in train], motifs), dtype=float)
        x_all = np.asarray(tree_features(examples, motifs), dtype=float)
        center, scale = x_train.mean(axis=0), x_train.std(axis=0)
        scale[scale == 0] = 1.0
        standard = (x_all - center) / scale
        six_scale = np.std([r["vector"] for r in train], axis=0)
        six_scale[six_scale == 0] = 1.0
        for task in eligible:
            y = np.array([r["task"] == task for r in train])
            positives = [r for r in train if r["task"] == task]
            pos_ids = [index[r["path"]] for r in positives]
            tree = DecisionTreeClassifier(random_state=TREE_SEED, class_weight="balanced").fit(x_train, y)
            motif_set = {m for r in positives for m in r["example"].features["motifs"]}
            identity_set = set.union(*(r["identity"] for r in positives))
            centroid = np.mean([r["vector"] for r in positives], axis=0)
            for target, target_tasks in data.items():
                if task not in target_tasks or TARGET_FOLD not in target_tasks[task]:
                    continue
                candidates = [vs[TARGET_FOLD] for t, vs in sorted(target_tasks.items()) if TARGET_FOLD in vs]
                ids = [index[r["path"]] for r in candidates]
                truth = np.array([r["task"] == task for r in candidates])
                scores = {pool + "_profile": _cosine(m[pos_ids].mean(axis=0), m[ids]) for pool, m in vectors.items()}
                scores["scalar_motif_profile"] = _cosine(standard[pos_ids].mean(axis=0), standard[ids])
                scores["motif_jaccard"] = [_jaccard(motif_set, set(r["example"].features["motifs"]))
                                           for r in candidates]
                scores["node_edge_identity_jaccard"] = [_jaccard(identity_set, r["identity"]) for r in candidates]
                scores["structural_features"] = [-float(np.linalg.norm((centroid - r["vector"]) / six_scale))
                                                 for r in candidates]
                scores["tree_unrestricted"] = tree.predict_proba(x_all[ids])[:, list(tree.classes_).index(True)]
                for method in ("wl", "wl_depth"):
                    scores[method] = [np.mean([histogram_cosine(p[method], r[method]) for p in positives])
                                      for r in candidates]
                relation = ("same_model" if source == target else
                            "within_family" if model_family(source) == model_family(target) else "cross_family")
                for method, ss in scores.items():
                    rows.append({"source": source, "target": target, "task": task, "relation": relation,
                                 "method": method, "n_candidates": len(candidates),
                                 "pairwise_auc": pair_auc(ss, truth),
                                 "n_distinct_scores": len(set(float(s) for s in ss))})
                    for r, s, yv in zip(candidates, ss, truth):
                        predictions.append({"source": source, "target": target, "task": task,
                                            "relation": relation, "method": method, "path": r["path"],
                                            "candidate_task": r["task"], "truth": int(yv), "score": float(s)})
        if verbose:
            print(f"  {source}: {len(eligible)} tasks", flush=True)
    return {"queries": rows, "predictions": predictions, "banks": banks,
            "summary": summarise_source_only(rows, list(data))}


def summarise_source_only(rows: Sequence[Dict], models: List[str]) -> Dict:
    summary = {}
    for relation in RELATIONS:
        summary[relation] = {}
        for method in sorted({r["method"] for r in rows}):
            rr = [r for r in rows if r["method"] == method and
                  (r["relation"] != "same_model" if relation == "all_different_models" else r["relation"] == relation)]
            if not rr:
                continue
            per_source = {s: float(np.mean([r["pairwise_auc"] for r in rr if r["source"] == s]))
                          for s in models if any(r["source"] == s for r in rr)}
            summary[relation][method] = {
                "n_queries": len(rr), "query_mean_auc": float(np.mean([r["pairwise_auc"] for r in rr])),
                "source_model_mean_auc": float(np.mean(list(per_source.values()))), "per_source": per_source,
                "constant_score_queries": sum(r["n_distinct_scores"] == 1 for r in rr)}
    return summary


def load_rules(paths: Sequence[str]) -> List[Dict]:
    rules = []
    for path in paths:
        with open(path) as f:
            rules += json.load(f)
    return rules
