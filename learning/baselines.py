"""Interpretable controls for the clause learners, fitted on the same training circuits.

    A_without_motifs   Pool A candidates with their has_motif atoms removed,
                       selected as Pool A is (training F1, then length, then text).
    single_condition   the best single condition: one threshold on a scalar
                       feature or the presence of one named motif.
    scalar_only        the best single threshold on a scalar feature.
    tree_depth2        a depth-two decision tree on the scalar features and
                       motif indicators (Gini, balanced class weights, seed 42).

Further baselines (all_positive, conjunction, prop_tree, prop_conjunction,
wl_svm, nearest_circuit) are described with fit_extras below.

Thresholds are the midpoints between consecutive distinct training values,
plus one cut below the smallest and one above the largest, in both
directions. A single condition is chosen by training F1, then fewer false
positives, then its JSON description, so the choice is deterministic.
"""

import hashlib
import json
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from ilp.clauses import remove_motifs
from ilp.learner import LearnedClause, f1_counts, select
from ilp.records import CircuitExample

SCALARS = ("num_nodes", "rel_size", "component_ratio_float", "depth_min", "depth_max", "depth_mean",
           "density", "skip_connections", "hub_count")
TREE_SEED = 42
EDGE_CUT = 1e-6


def without_motifs(candidates_a: Sequence[str], examples: Sequence[CircuitExample], truth) -> LearnedClause:
    return select([remove_motifs(c) for c in candidates_a], "A_without_motifs", examples, truth)


def conditions(examples: Sequence[CircuitExample]) -> List[Dict]:
    """Every candidate single condition on the training circuits."""
    out = []
    for feature in SCALARS:
        values = sorted({e.features[feature] for e in examples})
        cuts = ([values[0] - EDGE_CUT] + [(a + b) / 2 for a, b in zip(values, values[1:])]
                + [values[-1] + EDGE_CUT])
        for cut in cuts:
            for op in ("<=", ">="):
                out.append({"kind": "scalar", "feature": feature, "op": op, "value": cut})
    for motif in sorted({m for e in examples for m in e.features["motifs"]}):
        out.append({"kind": "motif", "motif": motif})
    return out


def apply_condition(condition: Dict, examples: Sequence[CircuitExample]) -> np.ndarray:
    if condition["kind"] == "motif":
        return np.array([condition["motif"] in e.features["motifs"] for e in examples], dtype=bool)
    values = np.array([e.features[condition["feature"]] for e in examples])
    return values <= condition["value"] if condition["op"] == "<=" else values >= condition["value"]


def best_condition(examples: Sequence[CircuitExample], truth, scalar_only: bool = False) -> Dict:
    """The single condition with the best training F1 (then fewest false positives)."""
    best = None
    for c in conditions(examples):
        if scalar_only and c["kind"] != "scalar":
            continue
        counts = f1_counts(truth, apply_condition(c, examples))
        key = (-counts["f1"], counts["fp"], json.dumps(c, sort_keys=True))
        if best is None or key < best[0]:
            best = (key, c, counts["f1"])
    pool = "scalar" if scalar_only else "single"
    return {"condition": best[1], "pool": pool, "length": 1, "train_f1": best[2]}


def tree_features(examples: Sequence[CircuitExample], motifs: Sequence[str]) -> List[List[float]]:
    return [[e.features[k] for k in SCALARS] + [int(m in e.features["motifs"]) for m in motifs]
            for e in examples]


def fit_tree(train: Sequence[CircuitExample], truth, held: Sequence[CircuitExample]) -> Dict:
    """Depth-two tree; returns its node count, training F1 and held-out predictions."""
    motifs = sorted({m for e in train for m in e.features["motifs"]})
    tree = DecisionTreeClassifier(max_depth=2, random_state=TREE_SEED, class_weight="balanced")
    tree.fit(tree_features(train, motifs), truth)
    return {"pool": "tree", "length": int(tree.tree_.node_count),
            "train_f1": f1_counts(truth, tree.predict(tree_features(train, motifs)))["f1"],
            "held_predictions": [int(x) for x in tree.predict(tree_features(held, motifs))],
            "motifs": motifs}


# ---------------------------------------------------------------------------
# Further baselines (compare_model(..., extras=...))
#
#   all_positive        every held-out circuit predicted positive (the floor)
#   conjunction         the best conjunction of up to three single conditions
#                       (same conditions as single_condition), by training F1
#   prop_tree           depth-two tree on propositionalised Pool B patterns
#   prop_conjunction    best conjunction of up to three such patterns
#   wl_svm              linear SVM on Weisfeiler-Lehman subtree counts of the
#                       circuit graph (node labels: type and depth bin), with the
#                       iterations and C chosen by inner held-out variants
#   nearest_circuit     the task of the training circuit with the most edges
#                       in common (Jaccard on component names; within a model only)
# ---------------------------------------------------------------------------

EXTRAS = ("all_positive", "conjunction", "prop_tree", "prop_conjunction", "wl_svm", "nearest_circuit")
CONJUNCTION_SIZE = 3
CONJUNCTION_BEAM = 8
DEPTH_CUTS = (0.25, 0.5, 0.75)
WL_ITERATIONS = 1


def all_positive(truth, held: Sequence[CircuitExample]) -> Dict:
    return {"pool": "all_positive", "length": 0, "train_f1": f1_counts(truth, np.ones(len(truth), bool))["f1"],
            "held_predictions": [1] * len(held)}


def _best_conjunction(columns: Dict[str, np.ndarray], truth, size: int = CONJUNCTION_SIZE,
                      beam: int = CONJUNCTION_BEAM):
    """(names, training F1) of the best conjunction of up to size columns (boolean arrays):
    beam search, scored by training F1, then fewer false positives, then fewer
    conditions, then the names."""
    def key(names, mask):
        c = f1_counts(truth, mask)
        return (-c["f1"], c["fp"], len(names), names), c["f1"]
    singles = sorted(((key((n,), m)[0], (n,), m) for n, m in columns.items()), key=lambda x: x[0])
    best, frontier = singles[0], singles[:beam]
    for _ in range(size - 1):
        children = {}
        for _, names, mask in frontier:
            for n, m in columns.items():
                if n in names:
                    continue
                new = tuple(sorted(names + (n,)))
                if new not in children:
                    joint = mask & m
                    if joint.any():
                        children[new] = (key(new, joint)[0], new, joint)
        if not children:
            break
        frontier = sorted(children.values(), key=lambda x: x[0])[:beam]
        best = min(best, frontier[0], key=lambda x: x[0])
    return best[1], -best[0][0]


def _condition_name(c: Dict) -> str:
    return json.dumps(c, sort_keys=True)


def conjunction(train: Sequence[CircuitExample], truth, held: Sequence[CircuitExample]) -> Dict:
    """Best conjunction of up to three single conditions (scalar thresholds or motifs)."""
    conds = {_condition_name(c): c for c in conditions(train)}
    columns = {n: apply_condition(c, train) for n, c in conds.items()}
    names, f1 = _best_conjunction(columns, truth)
    chosen = [conds[n] for n in names]
    mask = np.ones(len(held), bool)
    for c in chosen:
        mask &= apply_condition(c, held)
    return {"pool": "conjunction", "length": len(chosen), "train_f1": f1, "conditions": chosen,
            "held_predictions": [int(x) for x in mask]}


def _depth_bin(depth: Optional[float]) -> str:
    if depth is None:
        return "na"
    return f"d{sum(depth >= c for c in DEPTH_CUTS)}"


def patterns(example: CircuitExample) -> set:
    """Propositionalised Pool B patterns of a circuit: typed nodes by depth bin,
    readout nodes, typed edges by depth bins and input port, and typed two-edge paths
    (cached on the example)."""
    cached = example.__dict__.get("_patterns")
    if cached is None:
        cached = example.__dict__["_patterns"] = _patterns(example)
    return cached


def _patterns(example: CircuitExample) -> set:
    g = example.graph
    t, d = g["types"], g["depths"]
    label = {n: f"{t[n]}@{_depth_bin(d.get(n))}" for n in g["nodes"]}
    out = {f"node:{label[n]}" for n in g["nodes"]}
    out |= {f"readout:{label[n]}" for n in g.get("readout", ())}
    port = {(s, v): p for s, v, p in g.get("ports", ())}
    for s, v in g["edges"]:
        out.add(f"edge:{label[s]}->{label[v]}")
        if (s, v) in port:
            out.add(f"edge:{label[s]}->{label[v]}<{port[s, v]}>")
        for w in g["out"].get(v, ()):
            out.add(f"path:{t[s]}->{t[v]}->{t[w]}")
    for n, types in g.get("headtypes", {}).items():
        out |= {f"headtype:{x}" for x in types}
    return out


def _pattern_matrix(examples: Sequence[CircuitExample], vocabulary: Sequence[str]) -> np.ndarray:
    index = {p: i for i, p in enumerate(vocabulary)}
    X = np.zeros((len(examples), len(vocabulary)), dtype=np.int8)
    for row, e in enumerate(examples):
        for p in patterns(e):
            if p in index:
                X[row, index[p]] = 1
    return X


def prop_tree(train: Sequence[CircuitExample], truth, held: Sequence[CircuitExample]) -> Dict:
    """Depth-two tree on the propositionalised patterns seen in training."""
    vocabulary = sorted(set().union(*(patterns(e) for e in train)))
    tree = DecisionTreeClassifier(max_depth=2, random_state=TREE_SEED, class_weight="balanced")
    tree.fit(_pattern_matrix(train, vocabulary), truth)
    return {"pool": "prop_tree", "length": int(tree.tree_.node_count),
            "train_f1": f1_counts(truth, tree.predict(_pattern_matrix(train, vocabulary)))["f1"],
            "held_predictions": [int(x) for x in tree.predict(_pattern_matrix(held, vocabulary))],
            "features": [vocabulary[i] for i in sorted({int(f) for f in tree.tree_.feature if f >= 0})]}


def prop_conjunction(train: Sequence[CircuitExample], truth, held: Sequence[CircuitExample]) -> Dict:
    """Best conjunction of up to three propositionalised patterns (presence)."""
    vocabulary = sorted(set().union(*(patterns(e) for e in train)))
    X = _pattern_matrix(train, vocabulary).astype(bool)
    names, f1 = _best_conjunction({p: X[:, i] for i, p in enumerate(vocabulary)}, truth)
    held_sets = [patterns(e) for e in held]
    return {"pool": "prop_conjunction", "length": len(names), "train_f1": f1, "patterns": list(names),
            "held_predictions": [int(all(p in s for p in names)) for s in held_sets]}


def wl_counts(example: CircuitExample, iterations: int = WL_ITERATIONS) -> Dict[str, int]:
    """Weisfeiler-Lehman subtree label counts of the directed circuit graph (cached on the example)."""
    cache = example.__dict__.setdefault("_wl", {})
    if iterations not in cache:
        cache[iterations] = _wl_counts(example, iterations)
    return cache[iterations]


def _wl_counts(example: CircuitExample, iterations: int) -> Dict[str, int]:
    g = example.graph
    label = {n: f"{g['types'][n]}@{_depth_bin(g['depths'].get(n))}" for n in g["nodes"]}
    counts: Dict[str, int] = {}
    for it in range(iterations + 1):
        for n in g["nodes"]:
            key = f"{it}:{label[n]}"
            counts[key] = counts.get(key, 0) + 1
        if it == iterations:
            break
        label = {n: label[n] + "|" + ",".join(sorted(label[m] for m in g["out"][n])) + "|"
                 + ",".join(sorted(label[m] for m in g["in"][n])) for n in g["nodes"]}
        label = {n: hashlib.blake2b(s.encode(), digest_size=8).hexdigest() for n, s in label.items()}
    return counts


WL_GRID = tuple((h, c) for h in (0, 1, 2) for c in (0.1, 1.0, 10.0))


def _wl_fit_predict(train, truth, held, iterations: int, c: float):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.preprocessing import normalize
    from sklearn.svm import LinearSVC
    vec = DictVectorizer()
    X = normalize(vec.fit_transform([wl_counts(e, iterations) for e in train]))
    svm = LinearSVC(C=c, class_weight="balanced", random_state=TREE_SEED, max_iter=20000)
    svm.fit(X, truth)
    return svm.predict(X), svm.predict(normalize(vec.transform([wl_counts(e, iterations) for e in held]))), X.shape[1]


def wl_svm(train: Sequence[CircuitExample], truth, held: Sequence[CircuitExample]) -> Dict:
    """Linear SVM (balanced class weights) on L2-normalised WL label counts. The number
    of WL iterations (0-2) and C (0.1, 1, 10) are chosen inside the training circuits,
    holding out each of their prompt variants in turn (pooled F1, then fewer
    iterations, then smaller C); with one training variant, 1 and 1."""
    truth = np.asarray(truth, bool)
    variants = sorted({e.variant for e in train})
    best = (1, 1.0)
    if len(variants) > 1:
        scores = {}
        for h, c in WL_GRID:
            counts = {"tp": 0, "fp": 0, "fn": 0}
            for v in variants:
                inner = np.array([e.variant != v for e in train])
                if truth[inner].all() or not truth[inner].any() or inner.all():
                    continue
                _, pred, _ = _wl_fit_predict([e for e, i in zip(train, inner) if i], truth[inner],
                                             [e for e, i in zip(train, inner) if not i], h, c)
                k = f1_counts(truth[~inner], pred)
                for key in counts:
                    counts[key] += k[key]
            d = 2 * counts["tp"] + counts["fp"] + counts["fn"]
            scores[(h, c)] = 2 * counts["tp"] / d if d else 0.0
        best = min(scores, key=lambda k: (-scores[k], k[0], k[1]))
    train_pred, held_pred, width = _wl_fit_predict(train, truth, held, *best)
    return {"pool": "wl_svm", "length": int(width), "train_f1": f1_counts(truth, train_pred)["f1"],
            "iterations": best[0], "C": best[1], "held_predictions": [int(x) for x in held_pred]}


def nearest_circuit(train: Sequence[CircuitExample], truth, held: Sequence[CircuitExample]) -> Dict:
    """Positive when the training circuit with the most edges in common (Jaccard on
    component names) is a positive; ties go to the first in training order."""
    def edges(e):
        return {(str(x.get("source")), str(x.get("target"))) for x in e.raw[1]}
    train_edges = [edges(e) for e in train]
    out = []
    for h in held:
        he = edges(h)
        scores = [len(he & te) / len(he | te) if he | te else 0.0 for te in train_edges]
        out.append(int(bool(truth[int(np.argmax(scores))])))
    return {"pool": "nearest_circuit", "length": len(train), "train_f1": 1.0, "held_predictions": out}


def fit_extras(task: str, train: Sequence[CircuitExample], held: Sequence[CircuitExample],
               names: Sequence[str]) -> Dict[str, Dict]:
    """The named further baselines fitted on train (positives: the task's circuits)."""
    pos = [e for e in train if e.task == task]
    neg = [e for e in train if e.task != task]
    ordered = pos + neg
    truth = np.array([True] * len(pos) + [False] * len(neg))
    fitters = {"all_positive": lambda: all_positive(truth, held),
               "conjunction": lambda: conjunction(ordered, truth, held),
               "prop_tree": lambda: prop_tree(ordered, truth, held),
               "prop_conjunction": lambda: prop_conjunction(ordered, truth, held),
               "wl_svm": lambda: wl_svm(ordered, truth, held),
               "nearest_circuit": lambda: nearest_circuit(ordered, truth, held)}
    unknown = set(names) - set(fitters)
    if unknown:
        raise ValueError(f"unknown baselines {sorted(unknown)}")
    return {n: fitters[n]() for n in names}
