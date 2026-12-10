"""Aggregates of a learner comparison: task and macro F1, sign tests, selection counts.

The inputs are the outputs of learning.compare: the rules (one item per
model, held-out fold and task, with each method's learned clause or
condition) and the held-out predictions (one row per model, fold, class
task, method and held-out circuit). Prediction counts are pooled over the
folds before the task F1; a model's macro-F1 averages its tasks, and the
model mean averages the models. Contrasts use the model as the unit: an
exact two-sided sign test over the models whose scores differ.
"""

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

METHODS = ("A", "B", "A+B", "A_without_motifs", "single_condition", "scalar_only", "tree_depth2",
           "all_positive", "conjunction", "prop_tree", "prop_conjunction", "wl_svm", "nearest_circuit")
REFERENCE = "A+B"
TIE = 1e-12


def f1(tp: int, fp: int, fn: int) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 0.0


def task_scores(predictions: Iterable[Dict]) -> Dict[str, Dict[str, Dict[str, Dict]]]:
    """{model: {method: {task: counts and f1}}}, counts pooled over folds."""
    counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0})
    for r in predictions:
        y, p = int(r["truth"]), int(r["prediction"])
        c = counts[(r["model"], r["method"], r["class_task"])]
        c["tp" if y and p else "fp" if p else "fn" if y else "tn"] += 1
    out: Dict = {}
    for (model, method, task), c in counts.items():
        out.setdefault(model, {}).setdefault(method, {})[task] = {**c, "f1": f1(c["tp"], c["fp"], c["fn"])}
    return out


def macro_f1(scores: Dict[str, Dict[str, Dict[str, Dict]]]) -> Dict[str, Dict[str, float]]:
    """{method: {model: macro-F1 over the model's tasks}}."""
    out: Dict = {}
    for model, methods in scores.items():
        for method, tasks in methods.items():
            out.setdefault(method, {})[model] = sum(t["f1"] for t in tasks.values()) / len(tasks)
    return out


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def sd(xs: Sequence[float]) -> float:
    """Sample standard deviation (n - 1)."""
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def sign_test(differences: Sequence[float]) -> Dict:
    """Exact two-sided sign test; ties (|d| <= 1e-12) are dropped."""
    wins = sum(d > TIE for d in differences)
    losses = sum(d < -TIE for d in differences)
    n = wins + losses
    k = min(wins, losses)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"wins": wins, "losses": losses, "ties": len(differences) - n, "p": p}


def learner_table(predictions: Sequence[Dict], methods: Sequence[str] = METHODS) -> Dict:
    """Per-task means over eligible models, per-model macro-F1 and model means."""
    scores = task_scores(predictions)
    macro = macro_f1(scores)
    models = sorted(scores)
    tasks = sorted({t for m in scores.values() for ms in m.values() for t in ms})
    table = {}
    for method in methods:
        per_task = {}
        for task in tasks:
            vals = [scores[m][method][task]["f1"] for m in models if task in scores[m].get(method, {})]
            if vals:
                per_task[task] = {"mean_f1": mean(vals), "n_models": len(vals)}
        per_model = {m: macro[method][m] for m in models if m in macro.get(method, {})}
        table[method] = {"tasks": per_task, "per_model": per_model,
                         "model_mean_macro_f1": mean(list(per_model.values())),
                         "model_sd_macro_f1": sd(list(per_model.values()))}
    return {"models": models, "tasks": tasks, "methods": table, "scores": scores}


def contrast(table: Dict, first: str, second: str) -> Dict:
    """first minus second, per model, with a sign test (wins are models where first is higher)."""
    a, b = table["methods"][first]["per_model"], table["methods"][second]["per_model"]
    diffs = [a[m] - b[m] for m in table["models"] if m in a and m in b]
    return {"mean_difference": mean(diffs), **sign_test(diffs)}


def contrasts(table: Dict, reference: str = REFERENCE) -> Dict:
    """Reference minus every other method, per model, with a sign test."""
    return {method: contrast(table, reference, method)
            for method in table["methods"] if method != reference}


def selection(rules: Sequence[Dict]) -> Dict:
    """How often A+B took the Pool B clause, and whether by a strict win or a tie."""
    folds = Counter()
    picked_b = Counter()
    for r in rules:
        folds[r["model"]] += 1
        picked_b[r["model"]] += r["methods"]["A+B"]["pool"] == "B"
    strict = sum(r["methods"]["B"]["train_f1"] > r["methods"]["A"]["train_f1"] + TIE for r in rules)
    tied_b = sum(r["methods"]["A+B"]["pool"] == "B"
                 and abs(r["methods"]["A"]["train_f1"] - r["methods"]["B"]["train_f1"]) < TIE for r in rules)
    return {"class_folds": len(rules), "B_selected": sum(picked_b.values()),
            "B_strict_training_wins": strict, "B_selected_on_training_ties": tied_b,
            "per_model": {m: {"folds": folds[m], "B_selected": picked_b[m]} for m in sorted(folds)}}


def tie_policy(rules: Sequence[Dict], predictions: Sequence[Dict]) -> float:
    """Model-mean macro-F1 when Pool A is kept on every training-F1 tie (no refit)."""
    choice = {(r["model"], str(r["fold"]), r["task"]):
              "B" if r["methods"]["B"]["train_f1"] > r["methods"]["A"]["train_f1"] else "A"
              for r in rules}
    rows = [dict(r, method="tie_policy") for r in predictions
            if r["method"] == choice[(r["model"], str(r["fold"]), r["class_task"])]]
    return mean(list(macro_f1(task_scores(rows))["tie_policy"].values()))


def refit_summary(refit: Sequence[Dict]) -> Dict:
    """Pool selected by the refit on all variants, and edge counts of the Pool B clauses."""
    chosen = [r["selected"] for r in refit]
    per_model: Dict = {}
    for r in refit:
        per_model.setdefault(r["model"], Counter())[r["selected"]["pool"]] += 1
    edges = Counter(c["clause"].count("pb_edge(") for c in chosen if c["pool"] == "B")
    return {"pairs": len(refit), "selected": dict(Counter(c["pool"] for c in chosen)),
            "B_strict_training_wins": sum(r["B"]["train_f1"] > r["A"]["train_f1"] + TIE for r in refit),
            "B_edge_counts": {str(k): edges[k] for k in sorted(edges)},
            "per_model": {m: dict(c) for m, c in sorted(per_model.items())}}


def summarise(rules: Sequence[Dict], predictions: Sequence[Dict],
              refit: Optional[Sequence[Dict]] = None, methods: Sequence[str] = METHODS) -> Dict:
    """Everything above in one JSON-ready dictionary."""
    methods = [m for m in methods if any(r["method"] == m for r in predictions)]
    table = learner_table(predictions, methods)
    out = {"models": table["models"], "tasks": table["tasks"], "methods": table["methods"],
           "contrasts_vs_" + REFERENCE: contrasts(table) if REFERENCE in methods else {},
           "contrast_A_vs_A_without_motifs": (contrast(table, "A", "A_without_motifs")
                                              if {"A", "A_without_motifs"} <= set(methods) else {}),
           "selection": selection(rules), "scores": table["scores"]}
    if "A" in methods and "B" in methods:
        out["tie_policy_prefer_A_model_mean_macro_f1"] = tie_policy(rules, predictions)
    if refit:
        out["refit"] = refit_summary(refit)
    return out


def format_table(summary: Dict, labels: Optional[Dict[str, str]] = None, digits: int = 2) -> List[str]:
    """Markdown rows: one per method, task columns and the model-mean macro-F1."""
    labels = labels or {}
    tasks = summary["tasks"]
    lines = ["| Learner | " + " | ".join(tasks) + " | Macro |",
             "| --- | " + " | ".join("---:" for _ in tasks) + " | ---: |"]
    for method, row in summary["methods"].items():
        cells = [f"{row['tasks'][t]['mean_f1']:.{digits}f}" if t in row["tasks"] else "–" for t in tasks]
        lines.append(f"| {labels.get(method, method)} | " + " | ".join(cells)
                     + f" | {row['model_mean_macro_f1']:.4f} |")
    return lines


def compare_summaries(first: Dict, second: Dict, methods: Sequence[str] = METHODS) -> Dict:
    """Per-model macro-F1 of each method in two summaries (e.g. the improved and the paper
    settings), first minus second, with a sign test over the models both contain."""
    out = {}
    for method in methods:
        a = first["methods"].get(method, {}).get("per_model", {})
        b = second["methods"].get(method, {}).get("per_model", {})
        models = sorted(set(a) & set(b))
        diffs = [a[m] - b[m] for m in models]
        out[method] = {"first_mean": mean([a[m] for m in models]), "second_mean": mean([b[m] for m in models]),
                       "mean_difference": mean(diffs), **sign_test(diffs),
                       "per_model": {m: {"first": a[m], "second": b[m]} for m in models}}
    return out
