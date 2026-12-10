"""Circuits as learning examples: features, raw graph and Pool B graph."""

import glob
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .config import ILPConfig
from .features import as_input_type, circuit_features
from .pool_b import circuit_graph

_NAME = re.compile(r"(.+)_v(\d+)_s(\d+)_results\.json")


@dataclass
class CircuitExample:
    task: str
    variant: int
    split: int
    path: str
    features: Dict
    raw: Tuple[List, List]   # (nodes, edges) as stored
    graph: Dict              # Pool B matching structure

    @classmethod
    def from_record(cls, record: Dict, task: str, variant: int = 0, split: int = 0,
                    path: str = "", config: Optional[ILPConfig] = None,
                    functional: Optional[Dict[str, Dict]] = None,
                    head_types: Optional[Dict[str, List[str]]] = None) -> "CircuitExample":
        """functional: the 'components' of the circuit's Causal Functional Signature,
        used when config.functional is set. head_types: the model's head types
        ({head name: types}, see head_type_map), needed when config.head_types is set."""
        config = config or ILPConfig()
        circuit = as_input_type(record["layer1"]["circuit"], config.input_type)
        if not circuit.get("n_layers") or not circuit.get("n_heads"):
            raise ValueError(f"{path or task}: circuit needs n_layers and n_heads")
        if config.functional and functional is None:
            raise ValueError(f"{path or task}: functional=True needs the circuit's CFS components")
        if config.head_types and head_types is None:
            raise ValueError(f"{path or task}: head_types=True needs the model's head types")
        func = functional if config.functional else None
        types = head_types if config.head_types else None
        features = circuit_features(circuit, circuit["n_layers"], circuit["n_heads"],
                                    ports=config.ports, functional=func,
                                    functional_roles=config.functional_roles,
                                    readout_skips=config.readout_skips, head_types=types)
        raw = (circuit["nodes"], circuit["edges"])
        graph = circuit_graph(features, raw, func, config.functional_epsilon,
                              config.functional_roles, types, config.strong_edges)
        return cls(task, variant, split, path, features, raw, graph)


def head_type_map(record: Dict, config: Optional[ILPConfig] = None) -> Dict[str, List[str]]:
    """{head name: types} from a cfs.scripts.compute_head_types record, with the
    thresholds of config (head_type_thresholds)."""
    config = config or ILPConfig()
    thresholds = {t: cut for t, cut in config.head_type_thresholds if t in config.head_type_names}
    scores = record["scores"]
    out = {}
    for layer in range(record["meta"]["n_layers"]):
        for head in range(record["meta"]["n_heads"]):
            out[f"a{layer}.h{head}"] = [t for t, cut in thresholds.items()
                                        if t in scores and scores[t][layer][head] >= cut]
    return out


def load_head_types(path: str, config: Optional[ILPConfig] = None) -> Dict[str, List[str]]:
    with open(path) as f:
        return head_type_map(json.load(f), config)


_MODEL_DIR = re.compile(r"([^/\\]+)-k\d+_multi")


class HeadTypes:
    """The head types of each model, read once from <directory>/<model>.json and only
    when config.head_types is set (otherwise for_model returns None)."""

    def __init__(self, directory: Optional[str], config: Optional[ILPConfig] = None):
        self.directory, self.config, self._cache = directory, config or ILPConfig(), {}

    def for_model(self, model: str) -> Optional[Dict[str, List[str]]]:
        if not self.config.head_types:
            return None
        if not self.directory:
            raise ValueError("head_types=True needs the folder of the head-type files")
        if model not in self._cache:
            self._cache[model] = load_head_types(os.path.join(self.directory, f"{model}.json"), self.config)
        return self._cache[model]

    def for_path(self, path: str) -> Optional[Dict[str, List[str]]]:
        """For a circuit record path under <model>-k<k*>_multi."""
        if not self.config.head_types:
            return None
        m = _MODEL_DIR.search(path)
        if not m:
            raise ValueError(f"cannot tell the model of {path}")
        return self.for_model(m[1])


def load_examples(results_dir: str, splits: str = "first", path_root: Optional[str] = None,
                  config: Optional[ILPConfig] = None, cfs_dir: Optional[str] = None,
                  head_types: Optional[Dict[str, List[str]]] = None
                  ) -> Dict[str, Dict[int, List[CircuitExample]]]:
    """{task: {variant: [examples]}} for every <task>_v<i>_s<j>_results.json.

    splits='first' keeps only the lowest split of each task and variant (as
    in the paper); 'all' keeps every split, lowest first. Paths are stored
    relative to path_root when it is given. With config.functional, the
    signature of each circuit is read from <cfs_dir>/<task>_v<i>_s<j>.json
    (cfs.scripts.compute_cfs --all_circuits). With config.head_types,
    head_types gives the model's head types (load_head_types). With
    config.min_faithfulness, circuits below it are left out (before 'first'
    picks the lowest split, so that is the lowest faithful one); a task or
    variant without any is left out too.
    """
    config = config or ILPConfig()
    if config.functional and not cfs_dir:
        raise ValueError("functional=True needs cfs_dir")
    if splits not in ("first", "all"):
        raise ValueError("splits must be 'first' or 'all'")
    found: Dict[str, Dict[int, List[Tuple[int, str]]]] = {}
    for p in sorted(glob.glob(os.path.join(results_dir, "*_v*_s*_results.json"))):
        m = _NAME.fullmatch(os.path.basename(p))
        if m:
            found.setdefault(m[1], {}).setdefault(int(m[2]), []).append((int(m[3]), p))
    out: Dict[str, Dict[int, List[CircuitExample]]] = {}
    for task in sorted(found):
        out[task] = {}
        for variant in sorted(found[task]):
            records = []
            for split, p in sorted(found[task][variant]):
                with open(p) as f:
                    record = json.load(f)
                if faithful(record, config.min_faithfulness):
                    records.append((split, p, record))
            if splits == "first":
                records = records[:1]
            if not records:
                continue
            out[task][variant] = []
            for split, p, record in records:
                rel = os.path.relpath(p, path_root) if path_root else p
                functional = None
                if config.functional:
                    with open(os.path.join(cfs_dir, f"{task}_v{variant}_s{split}.json")) as f:
                        functional = json.load(f)["components"]
                out[task][variant].append(CircuitExample.from_record(
                    record, task, variant, split, rel, config, functional, head_types))
        if not out[task]:
            del out[task]
    return out


def faithful(record: Dict, threshold: Optional[float]) -> bool:
    """Whether a circuit record reaches the faithfulness threshold (always, without one)."""
    return threshold is None or record["layer1"]["metrics"]["faithfulness"] >= threshold


def find_kstar(results_template: str, model: str) -> int:
    """The k* of the single folder matching results_template ('{model}' and
    '{kstar}' placeholders) for a model; raises if there is none or several."""
    template = results_template.rstrip("/")
    regex = re.compile(re.escape(template).replace(re.escape("{model}"), re.escape(model))
                       .replace(re.escape("{kstar}"), r"(\d+)") + "$")
    found = sorted(int(m.group(1)) for d in glob.glob(template.format(model=model, kstar="*"))
                   if (m := regex.match(d.rstrip("/"))))
    if len(found) != 1:
        raise ValueError(f"set --kstar: found {found or 'no'} k* folders for {model}")
    return found[0]
