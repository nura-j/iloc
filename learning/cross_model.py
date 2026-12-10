"""Cross-model comparison: learn a task's description on other models, test it on a new one.

For each held-out model, every method is fitted on the circuits of the
other models (regime 'model') or of the models of other families (regime
'family'): positives are the task's circuits, negatives the other tasks'.
It is applied to the held-out model's circuits of every task (the lowest
split of each prompt variant). This tests whether a description carries
over to a model it has not seen; component names do not, so the
nearest-circuit baseline is not used here.

The outputs have the format of learning.compare (one item per held-out
model and task, fold 0), so learning.summary and summarise_learning apply,
with the held-out model as the unit of the sign tests.
"""

import dataclasses
import time
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from hierarchy.bank import model_family
from ilp.config import ILPConfig
from ilp.learner import SignatureLearner, f1_counts

from .baselines import fit_extras
from .compare import SplitInventory, _predict, fit_methods

REGIMES = ("model", "family")
SEMANTIC_ROLES = ("beneficiary", "goal", "instrument", "location", "path", "source", "time", "topic")
LABELS = ("task", "operation")


def operation(task: str) -> str:
    """The operation of a task: semantic_role for the eight role tasks, else the task itself."""
    return "semantic_role" if task in SEMANTIC_ROLES else task


def relabel(examples, labels: str):
    if labels == "task":
        return list(examples)
    if labels != "operation":
        raise ValueError(f"labels must be one of {LABELS}")
    return [dataclasses.replace(e, task=operation(e.task)) for e in examples]


def balance_roles(data: Dict[str, SplitInventory], seed: int) -> Dict[str, SplitInventory]:
    """Each model's role circuits replaced by one class of the size of a single task.

    Under operation labels the eight role tasks form one class with eight
    times the circuits of any other. Per model and prompt variant, this keeps
    a random sample of the role circuits as large as one task's circuits of
    that variant (the median over the model's tasks, normally 3), drawn
    across all eight roles. The sample depends only on seed and the model.
    """
    out = {}
    for model, tasks in data.items():
        out[model] = {t: folds for t, folds in tasks.items() if t not in SEMANTIC_ROLES}
        roles = sorted(t for t in tasks if t in SEMANTIC_ROLES)
        if not roles:
            continue
        size = int(np.median([len(es) for folds in tasks.values() for es in folds.values()]))
        pooled: Dict[int, list] = {}
        for t in roles:
            for fold, es in sorted(tasks[t].items()):
                pooled.setdefault(fold, []).extend(es)
        rng = np.random.default_rng([seed, zlib.crc32(model.encode())])
        out[model]["semantic_role"] = {
            fold: [es[i] for i in rng.choice(len(es), min(size, len(es)), replace=False)]
            for fold, es in sorted(pooled.items())}
    return out


def excluded(held_model: str, models: Sequence[str], regime: str) -> set:
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}")
    if regime == "model":
        return {held_model}
    family = model_family(held_model)
    return {m for m in models if model_family(m) == family}


def compare_cross_model(data: Dict[str, SplitInventory], held_model: str, regime: str = "model",
                        config: Optional[ILPConfig] = None, extras: Sequence[str] = (),
                        done: Optional[Dict[Tuple[int, str], Dict]] = None, on_fold=None,
                        verbose: bool = False, labels: str = "task",
                        balance_seed: Optional[int] = None) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """(rules, rows, predictions) for one held-out model.

    labels='operation' classifies by operation instead of task: the eight
    semantic-role tasks form one class, IOI, greater-than and SVA one each.
    With balance_seed (operation labels only), that class is cut to the size
    of a single task by balance_roles.

    data: {model: {task: {fold: circuits, lowest split first}}}. Training uses
    every split (config.train_splits='all') or the lowest one of the other
    models' circuits; the held-out circuits are the lowest split of each of
    the held-out model's variants."""
    config = config or ILPConfig()
    if balance_seed is not None:
        if labels != "operation":
            raise ValueError("balance_seed applies to labels='operation' only")
        data = balance_roles(data, balance_seed)
    learner = SignatureLearner(config)
    done = done or {}
    extras = [n for n in extras if n != "nearest_circuit"]
    out_models = excluded(held_model, sorted(data), regime)
    first = config.train_splits == "first"
    train = [e for m in sorted(data) if m not in out_models for t, folds in sorted(data[m].items())
             for f, es in sorted(folds.items()) for e in (es[:1] if first else es)]
    held = [es[0] for t, folds in sorted(data[held_model].items()) for f, es in sorted(folds.items())]
    train, held = relabel(train, labels), relabel(held, labels)
    rules, rows, predictions = [], [], []
    for task in sorted({e.task for e in held}):
        pos = [e for e in train if e.task == task]
        if len(pos) < 2:
            continue
        ordered = pos + [e for e in train if e.task != task]
        train_paths, held_paths = [e.path for e in ordered], [e.path for e in held]
        item = done.get((0, task))
        if item is not None:
            if item["train_paths"] != train_paths or item["held_paths"] != held_paths:
                raise ValueError(f"{held_model} {task}: stored item has other circuits")
            if item.get("preset", "paper") != config.preset or item.get("regime") != regime \
                    or item.get("labels", "task") != labels or item.get("balance_seed") != balance_seed:
                raise ValueError(f"{held_model} {task}: stored item has another preset or regime")
            missing = [n for n in extras if n not in item["methods"]]
            if missing:
                item = {**item, "methods": {**item["methods"], **fit_extras(task, ordered, held, missing)}}
                if on_fold:
                    on_fold(item)
        else:
            tick = time.monotonic()
            methods, n_a, n_b = fit_methods(learner, task, ordered, held)
            methods.update(fit_extras(task, ordered, held, extras))
            item = {"model": held_model, "task": task, "fold": 0, "regime": regime, "labels": labels,
                    "balance_seed": balance_seed, "preset": config.preset,
                    "config": config.to_dict(), "excluded_models": sorted(out_models), "methods": methods,
                    "A_candidates": n_a, "B_candidates": n_b, "seconds": time.monotonic() - tick,
                    "train_paths": train_paths, "held_paths": held_paths}
            if on_fold:
                on_fold(item)
        rules.append(item)
        truth = np.array([e.task == task for e in held])
        for method, spec in item["methods"].items():
            predicted = _predict(spec, held)
            rows.append({"model": held_model, "task": task, "fold": 0, "method": method,
                         "pool": spec["pool"], "length": spec["length"], "train_f1": spec["train_f1"],
                         **f1_counts(truth, predicted)})
            for e, y, p in zip(held, truth, predicted):
                predictions.append({"model": held_model, "fold": 0, "class_task": task,
                                    "circuit_task": e.task, "method": method, "path": e.path,
                                    "truth": int(y), "prediction": int(p)})
        if verbose:
            print(f"  {held_model} {task:12} A+B {item['methods']['A+B']['pool']} "
                  f"{item['seconds']:.1f}s", flush=True)
    return rules, rows, predictions
