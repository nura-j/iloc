"""A bank of learned clause bodies and the table of circuits that satisfy them.

Bodies are collected from learned rules in either of two formats:

    a list of {'model', 'task', 'fold', 'methods': {'A': {...}, 'B': {...}}}
    the output of ilp.scripts.evaluate_heldout: {'model', 'folds': [
        {'held_out_variant', 'task', 'A': {...}, 'B': {...}, 'A+B': {...}}]}

One fold is used (the last by default). Each pool's clause loses its head;
the bank is the sorted set of distinct bodies, and origins records, in input
order, every model, task and pool that learned each body.

The activation table is stored as JSON: {'paths', 'bodies', 'origins',
'values'}, with values[i][j] = 1 when circuit paths[i] satisfies bodies[j].
"""

import glob
import json
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ilp.config import ILPConfig
from ilp.learner import covers
from ilp.records import CircuitExample, HeadTypes

_FAMILIES = (("gpt2", "GPT-2"), ("pythia", "Pythia"), ("llama", "Llama"), ("qwen", "Qwen"))
_NAME = re.compile(r"(.+)_v(\d+)_s(\d+)_results\.json")


def model_family(model: str) -> str:
    """Family name of a model folder name (gpt2large -> GPT-2)."""
    low = model.lower()
    for prefix, family in _FAMILIES:
        if low.startswith(prefix):
            return family
    return model


def body_of(clause: str) -> str:
    """The body of 'head(C) :- body.' (with its final full stop)."""
    if ":-" not in clause:
        raise ValueError("Expected a Horn clause: " + clause)
    return clause.split(":-", 1)[1].strip()


def _rule_rows(rules, fold: Optional[int]) -> Iterable[Tuple[str, str, Dict[str, Dict]]]:
    """(model, task, {pool: learned clause}) of one fold of one rules object."""
    if isinstance(rules, dict) and "folds" in rules:
        folds = rules["folds"]
        key = "held_out_variant"
        model = rules.get("model", "")
        rows = [(model, f["task"], f) for f in folds]
    elif isinstance(rules, list):
        key = "fold"
        rows = [(r["model"], r["task"], r["methods"]) for r in rules]
        folds = rules
    else:
        raise ValueError("Unrecognised rules format")
    available = sorted({f[key] for f in folds})
    if not available:
        return []
    chosen = available[-1] if fold is None else fold
    if chosen not in available:
        raise ValueError(f"fold {chosen} not in {available}")
    return [row for row, f in zip(rows, folds) if f[key] == chosen]


def collect_bodies(rule_sets: Sequence, fold: Optional[int] = None,
                   pools: Sequence[str] = ("A", "B")) -> Tuple[List[str], Dict[str, List[Dict]]]:
    """Sorted distinct bodies and their origins from one or more rules objects."""
    origins: Dict[str, List[Dict]] = {}
    for rules in rule_sets:
        for model, task, methods in _rule_rows(rules, fold):
            for pool in pools:
                if pool not in methods:
                    continue
                body = body_of(methods[pool]["clause"])
                origins.setdefault(body, []).append(
                    {"model": model, "family": model_family(model), "task": task, "pool": pool})
    return sorted(origins), origins


def circuit_paths(root: str, models: Sequence[str], results_template: str,
                  variant: int = 1, split: int = 0) -> List[str]:
    """Sorted paths, relative to root, of every <task>_v<variant>_s<split>
    circuit of the models; results_template has '{model}' and '{kstar}'."""
    found = []
    for model in models:
        folders = sorted(glob.glob(os.path.join(root, results_template.format(model=model, kstar="*"))))
        regex = re.compile(re.escape(results_template).replace(re.escape("{model}"), re.escape(model))
                           .replace(re.escape("{kstar}"), r"\d+") + "$")
        folders = [d for d in folders if regex.match(os.path.relpath(d, root))]
        if len(folders) != 1:
            raise ValueError(f"expected one results folder for {model}, found {len(folders)}")
        for p in sorted(os.listdir(folders[0])):
            m = _NAME.fullmatch(p)
            if m and int(m[2]) == variant and int(m[3]) == split:
                found.append(os.path.relpath(os.path.join(folders[0], p), root))
    return sorted(found)


def load_circuit(root: str, path: str, config: Optional[ILPConfig] = None,
                 head_types_dir: Optional[str] = None) -> CircuitExample:
    with open(os.path.join(root, path)) as f:
        record = json.load(f)
    m = _NAME.fullmatch(os.path.basename(path))
    task, variant, split = (m[1], int(m[2]), int(m[3])) if m else ("", 0, 0)
    return CircuitExample.from_record(record, task, variant, split, path, config,
                                      head_types=HeadTypes(head_types_dir, config).for_path(path))


def activation_values(bodies: Sequence[str], examples: Sequence[CircuitExample]) -> np.ndarray:
    """(circuits x bodies) booleans: whether each circuit satisfies each body."""
    clauses = [f"h(C) :- {b}" for b in bodies]
    return np.array([[covers(c, e) for c in clauses] for e in examples], dtype=bool).reshape(
        len(examples), len(bodies))


def activation_table(root: str, paths: Sequence[str], bodies: Sequence[str],
                     origins: Dict[str, List[Dict]], config: Optional[ILPConfig] = None,
                     head_types_dir: Optional[str] = None) -> Dict:
    """The activation table of the bodies on the circuits at root/paths."""
    if any(re.search(r"\bpb_(dla|role)\(", b) for b in bodies):
        raise ValueError("bodies with pb_dla or pb_role need the circuits' CFS; "
                         "build their table with ilp.records.load_examples(config.functional)")
    examples = [load_circuit(root, p, config, head_types_dir) for p in paths]
    values = activation_values(bodies, examples)
    table = {"paths": list(paths), "bodies": list(bodies), "origins": origins,
             "values": values.astype(int).tolist()}
    if config is not None and config.input_type != "mlp":
        table["input_type"] = config.input_type
    if config is not None and config.strong_edges:
        table["strong_edges"] = config.strong_edges
    if config is not None and config.head_types:
        table["head_type_thresholds"] = [list(p) for p in config.head_type_thresholds]
    return table
