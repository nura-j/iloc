"""Held-out comparison of the clause learners and their controls.

For one model, the held-out circuits are one per task and prompt variant
(the lowest split). Each fold holds out one variant: for every task with at
least two training positives and a held-out circuit, the methods are fitted
on the other variants' circuits (positives: the task's; negatives: the
other tasks') and applied to every held-out circuit. With
ILPConfig.train_splits='all' (the default) every method is fitted on all
splits of the training variants; with 'first' (ILPConfig.paper()) on their
lowest split only. The test set is the same in both.

    A, B, A+B          the ILP learner (ilp.SignatureLearner)
    A_without_motifs, single_condition, scalar_only, tree_depth2
                       the controls of learning.baselines

The refit learns A, B and A+B once per task on all variants; it describes
the selected patterns and is not a held-out result.
"""

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ilp.config import ILPConfig
from ilp.learner import SignatureLearner, coverage, f1_counts
from ilp.records import CircuitExample, find_kstar, load_examples

from .baselines import apply_condition, best_condition, fit_extras, fit_tree, without_motifs

Inventory = Dict[str, Dict[int, CircuitExample]]          # {task: {fold: circuit}}
SplitInventory = Dict[str, Dict[int, List[CircuitExample]]]   # {task: {fold: circuits, lowest split first}}


def inventory_splits(results_dir: str, path_root: Optional[str] = None,
                     config: Optional[ILPConfig] = None, splits: str = "all",
                     head_types: Optional[Dict[str, List[str]]] = None) -> SplitInventory:
    """Every circuit (splits='all') or the lowest split ('first') of each task and variant;
    fold i holds variant i + 1. head_types: the model's head types, for config.head_types.
    A variant whose circuits all fall below config.min_faithfulness has no fold."""
    data = load_examples(results_dir, splits, path_root, config, head_types=head_types)
    out: SplitInventory = {}
    for task, variants in data.items():
        if any(v < 1 for v in variants):
            raise ValueError(f"{task}: variants must be 1, 2, 3, ...; found {sorted(variants)}")
        out[task] = {variant - 1: variants[variant] for variant in sorted(variants)}
    return out


def inventory(results_dir: str, path_root: Optional[str] = None,
              config: Optional[ILPConfig] = None, head_types: Optional[Dict[str, List[str]]] = None) -> Inventory:
    """One circuit per task and variant (lowest split); fold i holds variant i + 1."""
    return {task: {fold: es[0] for fold, es in folds.items()}
            for task, folds in inventory_splits(results_dir, path_root, config, "first", head_types).items()}


def training_inventory(data: SplitInventory, config: Optional[ILPConfig] = None) -> SplitInventory:
    """The circuits the methods are fitted on: every split, or the lowest one (config.train_splits)."""
    first = (config or ILPConfig()).train_splits == "first"
    return {t: {f: es[:1] if first else list(es) for f, es in folds.items()} for t, folds in data.items()}


def _predict(spec: Dict, held: Sequence[CircuitExample]) -> np.ndarray:
    if "clause" in spec:
        return coverage(spec["clause"], held)
    if "condition" in spec:
        return apply_condition(spec["condition"], held)
    return np.array(spec["held_predictions"], dtype=bool)


def fit_methods(learner: SignatureLearner, task: str, train: Sequence[CircuitExample],
                held: Sequence[CircuitExample]) -> Tuple[Dict, int, int]:
    """Every method fitted on train; returns (methods, Pool A count, Pool B count)."""
    pos = [e for e in train if e.task == task]
    neg = [e for e in train if e.task != task]
    examples = pos + neg
    truth = np.array([True] * len(pos) + [False] * len(neg))
    sig = learner.fit(task, pos, neg)
    methods = {"A": sig.A.to_dict(), "B": sig.B.to_dict(), "A+B": sig.best.to_dict(),
               "A_without_motifs": without_motifs(sig.candidates_A, examples, truth).to_dict(),
               "single_condition": best_condition(examples, truth),
               "scalar_only": best_condition(examples, truth, scalar_only=True),
               "tree_depth2": fit_tree(examples, truth, held)}
    return methods, len(sig.candidates_A), len(sig.candidates_B)


def compare_model(model: str, data: Inventory, config: Optional[ILPConfig] = None,
                  done: Optional[Dict[Tuple[int, str], Dict]] = None, on_fold=None,
                  verbose: bool = False, training: Optional[SplitInventory] = None,
                  extras: Sequence[str] = ()) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """(rules, fold rows, predictions) of one model.

    data holds the held-out circuit of each task and fold; training (see
    training_inventory) the circuits the methods are fitted on, by default
    the same ones. extras: further baselines of learning.baselines (EXTRAS).
    done: already fitted rule items by (fold, task); they are reused when
    their training and held-out paths match, and missing extras are added to
    them. on_fold(item) is called after each new or extended fit (for
    checkpointing).
    """
    config = config or ILPConfig()
    learner = SignatureLearner(config)
    done = done or {}
    tasks = sorted(data)
    folds = sorted({f for vs in data.values() for f in vs})
    training = training or {t: {f: [e] for f, e in fs.items()} for t, fs in data.items()}
    rules, rows, predictions = [], [], []
    for fold in folds:
        train = [e for t in tasks for f, es in sorted(training[t].items()) if f != fold for e in es]
        held = [data[t][fold] for t in tasks if fold in data[t]]
        for task in tasks:
            pos = [e for e in train if e.task == task]
            if len(pos) < 2 or not any(e.task == task for e in held):
                continue
            ordered = pos + [e for e in train if e.task != task]
            train_paths, held_paths = [e.path for e in ordered], [e.path for e in held]
            item = done.get((fold, task))
            if item is not None:
                if item["train_paths"] != train_paths or item["held_paths"] != held_paths:
                    raise ValueError(f"{model} fold {fold} {task}: stored item has other circuits")
                if item.get("preset", "paper") != config.preset:
                    raise ValueError(f"{model} fold {fold} {task}: stored item has preset "
                                     f"{item.get('preset', 'paper')}, not {config.preset}")
                missing = [n for n in extras if n not in item["methods"]]
                if missing:
                    item = {**item, "methods": {**item["methods"], **fit_extras(task, ordered, held, missing)}}
                    if on_fold:
                        on_fold(item)
            else:
                tick = time.monotonic()
                methods, n_a, n_b = fit_methods(learner, task, ordered, held)
                methods.update(fit_extras(task, ordered, held, extras))
                item = {"model": model, "task": task, "fold": fold, "preset": config.preset,
                        "config": config.to_dict(), "methods": methods,
                        "A_candidates": n_a, "B_candidates": n_b, "seconds": time.monotonic() - tick,
                        "train_paths": train_paths, "held_paths": held_paths}
                if on_fold:
                    on_fold(item)
            rules.append(item)
            truth = np.array([e.task == task for e in held])
            for method, spec in item["methods"].items():
                predicted = _predict(spec, held)
                rows.append({"model": model, "task": task, "fold": fold, "method": method,
                             "pool": spec["pool"], "length": spec["length"], "train_f1": spec["train_f1"],
                             **f1_counts(truth, predicted)})
                for e, y, p in zip(held, truth, predicted):
                    predictions.append({"model": model, "fold": fold, "class_task": task,
                                        "circuit_task": e.task, "method": method, "path": e.path,
                                        "truth": int(y), "prediction": int(p)})
            if verbose:
                print(f"  fold {fold} {task:12} A+B {item['methods']['A+B']['pool']} "
                      f"{item['seconds']:.1f}s", flush=True)
    return rules, rows, predictions


def refit_model(model: str, data: Inventory, config: Optional[ILPConfig] = None,
                training: Optional[SplitInventory] = None) -> List[Dict]:
    """A, B and A+B learned on all variants (the circuits of training, by default data),
    one item per task."""
    learner = SignatureLearner(config or ILPConfig())
    training = training or {t: {f: [e] for f, e in fs.items()} for t, fs in data.items()}
    examples = [e for t, vs in sorted(training.items()) for f, es in sorted(vs.items()) for e in es]
    out = []
    for task in sorted(data):
        pos = [e for e in examples if e.task == task]
        neg = [e for e in examples if e.task != task]
        tick = time.monotonic()
        sig = learner.fit(task, pos, neg)
        out.append({"model": model, "task": task, "A": sig.A.to_dict(), "B": sig.B.to_dict(),
                    "selected": sig.best.to_dict(), "n_A": len(sig.candidates_A),
                    "n_B": len(sig.candidates_B), "seconds": time.monotonic() - tick,
                    "training": [e.path for e in pos + neg]})
    return out


def results_dir(model: str, template: str = "./analysis/{model}-k{kstar}_multi/results",
                kstar: Optional[int] = None) -> str:
    """The results folder of a model; k* is found from the folders when not given."""
    k = kstar if kstar is not None else find_kstar(template, model)
    return template.format(model=model, kstar=k)
