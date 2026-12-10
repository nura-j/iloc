"""Circuit profiles compared in retrieval.

    CFS                 the 16-entry comparison vector f(G) of the circuit's
                        Causal Functional Signature (cfs.functional_vector)
    structural          six fixed graph features: components over model
                        capacity, attention fraction, minimum, maximum and mean
                        relative depth, edges per stored node
    WL histograms       directed Weisfeiler-Leman label counts over three
                        refinements; initial labels are the component type, its
                        relative-depth quarter (depth-aware) and, for functional
                        WL, the component's DLA sign, binned relative DLA mass and
                        dominant attention role
    membership          which clauses of a bank the circuit satisfies
                        (hierarchy.bank.activation_values)

Only edges whose two endpoints are stored nodes enter a WL histogram, as in
the ILP evaluator; the readout node 'logits' is not stored.
"""

import glob
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from cfs.labellers import LINGUISTIC_ROLES
from cfs.signature import functional_vector
from hierarchy.bank import model_family
from ilp.config import ILPConfig
from ilp.records import CircuitExample, HeadTypes, faithful

ROLES = tuple(LINGUISTIC_ROLES)
STRUCTURAL_FEATURES = ("component_capacity_fraction", "attention_component_fraction", "depth_min_relative",
                       "depth_max_relative", "depth_mean_relative", "edges_per_node")
WL_ITERATIONS = 3
MASS_CUTS = (0.5, 1.0, 2.0)
_COMPONENT = re.compile(r"a\d+\.h\d+|m\d+")
_HEAD = re.compile(r"a\d+\.h\d+")


def structural_vector(nodes: Sequence[Dict], edges: Sequence[Dict], n_layers: int, n_heads: int) -> List[float]:
    """The six fixed structural features of a stored circuit."""
    comps = [n for n in nodes if _COMPONENT.fullmatch(n["name"])]
    depths = [n["layer"] / n_layers for n in comps] or [0.0]
    return [len(comps) / (n_layers * (n_heads + 1)),
            sum(n["type"] == "attn" for n in comps) / max(len(comps), 1),
            min(depths), max(depths), float(np.mean(depths)), len(edges) / max(len(nodes), 1)]


def role_values(name: str, component: Dict) -> Optional[np.ndarray]:
    """Normalised attention-role profile of a head; None for MLPs and empty profiles."""
    if not _HEAD.fullmatch(name):
        return None
    values = np.asarray([component.get("attention_profile", {}).get(r, 0.0) for r in ROLES], dtype=float)
    if values.sum() <= 0:
        return None
    return values / values.sum()


def functional_label(name: str, component: Optional[Dict], mean_mass: float) -> tuple:
    """(DLA sign, relative-mass bin, (dominant role, its probability quarter)) of a component."""
    if component is None:
        return ("missing_cfs",)
    score = float(component["dla_score"])
    relative = abs(score) / mean_mass if mean_mass else 0.0
    mass_bin = "zero" if score == 0 else int(np.searchsorted(MASS_CUTS, relative, side="right"))
    values = role_values(name, component)
    role = ("none",) if values is None else (ROLES[int(np.argmax(values))], min(3, int(4 * values.max())))
    return (int(np.sign(score)), mass_bin, role)


def _digest(value) -> str:
    return hashlib.sha256(repr(value).encode()).hexdigest()


def wl_histogram(nodes: Sequence[Dict], edges: Sequence[Dict], n_layers: int, depth: bool = True,
                 components: Optional[Dict[str, Dict]] = None) -> Counter:
    """Directed WL label counts, iterations 0 to 3.

    depth adds the relative-depth quarter to the initial label; components
    (a CFS record's 'components') makes it functional WL.
    """
    mean_mass = (float(np.mean([abs(c["dla_score"]) for c in components.values()]))
                 if components else 0.0)
    labels = {}
    for node in nodes:
        label = ((node["type"], min(3, int(4 * node.get("layer", 0) / n_layers))) if depth
                 else (node["type"],))
        if components is not None:
            label += (functional_label(node["name"], components.get(node["name"]), mean_mass),)
        labels[node["name"]] = _digest(label)
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for edge in edges:
        u, v = edge.get("source", edge.get("parent")), edge.get("target", edge.get("child"))
        if u in labels and v in labels:
            outgoing[u].append(v)
            incoming[v].append(u)
    counts = Counter((0, x) for x in labels.values())
    for iteration in range(1, WL_ITERATIONS + 1):
        labels = {n: _digest((value, sorted(labels[x] for x in incoming[n]),
                              sorted(labels[x] for x in outgoing[n])))
                  for n, value in labels.items()}
        counts.update((iteration, x) for x in labels.values())
    return counts


def histogram_cosine(a: Counter, b: Counter) -> float:
    denominator = np.sqrt(sum(x * x for x in a.values()) * sum(x * x for x in b.values()))
    return sum(x * b.get(k, 0) for k, x in a.items()) / denominator if denominator else 0.0


def matrix_cosine(matrix: np.ndarray) -> np.ndarray:
    """Row-by-row cosine; a zero row has similarity zero with everything."""
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    unit = np.divide(matrix, norm, out=np.zeros_like(matrix, dtype=float), where=norm > 0)
    return unit @ unit.T


def standardise(matrix: np.ndarray, train_ids: Sequence[int]):
    """(standardised matrix, mean, scale) with statistics from train_ids; zero scales become one."""
    center, scale = matrix[train_ids].mean(axis=0), matrix[train_ids].std(axis=0)
    scale[scale == 0] = 1.0
    return (matrix - center) / scale, center, scale


@dataclass
class ProfileRecord:
    """One circuit with its CFS and every profile."""
    model: str
    task: str
    family: str
    path: str
    cfs_path: str
    example: CircuitExample
    components: Dict[str, Dict]
    n_layers: int
    structural: List[float]
    functional: np.ndarray
    wl: Counter = field(repr=False)
    wl_functional: Counter = field(repr=False)


def load_profiles(root: str = ".", cfs_dir: str = "analysis/cfs_scaled",
                  results_template: str = "analysis/{model}-k{kstar}_multi/results",
                  config: Optional[ILPConfig] = None, head_types_dir: Optional[str] = None) -> List[ProfileRecord]:
    """Every CFS record under root/cfs_dir/<model>/<task>.json with its circuit.

    The circuit is the one the record was computed on (meta 'kstar' and
    'split'); every CFS component must be a node of it. Paths are relative
    to root, and records are in sorted path order. With
    config.min_faithfulness, a record whose circuit is below it is left out.
    """
    records = []
    head_types = HeadTypes(head_types_dir and os.path.join(root, head_types_dir), config)
    for cfs_path in sorted(glob.glob(os.path.join(root, cfs_dir, "*", "*.json"))):
        with open(cfs_path) as f:
            cfs = json.load(f)
        meta = cfs["meta"]
        model, task = meta["model"], meta["task"]
        if os.path.basename(os.path.dirname(cfs_path)) != model or os.path.splitext(os.path.basename(cfs_path))[0] != task:
            raise ValueError(f"{cfs_path}: meta names {model}/{task}")
        split = meta["split"]
        variant, index = re.fullmatch(r"v(\d+)_s(\d+)", split).groups()
        path = os.path.join(results_template.format(model=model, kstar=meta["kstar"]), f"{task}_{split}_results.json")
        with open(os.path.join(root, path)) as f:
            record = json.load(f)
        if not faithful(record, config.min_faithfulness if config else None):
            continue
        graph = record["layer1"]["circuit"]
        names = {n["name"] for n in graph["nodes"]}
        missing = set(cfs["components"]) - names
        if missing:
            raise ValueError(f"{cfs_path}: components not in the circuit: {sorted(missing)[:5]}")
        example = CircuitExample.from_record(record, task, int(variant), int(index), path, config,
                                             head_types=head_types.for_model(model))
        n_layers, n_heads = graph["n_layers"], graph["n_heads"]
        records.append(ProfileRecord(
            model=model, task=task, family=model_family(model), path=path,
            cfs_path=os.path.relpath(cfs_path, root), example=example, components=cfs["components"],
            n_layers=n_layers, structural=structural_vector(graph["nodes"], graph["edges"], n_layers, n_heads),
            functional=functional_vector(cfs["components"], n_layers),
            wl=wl_histogram(graph["nodes"], graph["edges"], n_layers),
            wl_functional=wl_histogram(graph["nodes"], graph["edges"], n_layers, components=cfs["components"])))
    return records
