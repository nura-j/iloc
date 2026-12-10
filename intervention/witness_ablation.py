"""Ablating the components a clause names, against matched controls.

A Pool B clause executed on a circuit returns its witnesses: the
assignments of its variables to components that satisfy every atom. For a
target model, each task's registry circuit (the circuit the live matrices
use) is matched against clauses learned without the target model: the
cross-model rules of learning.scripts.compare_cross_model, whose rules for a
held-out model were fitted on the other models only. The witness set W is
every attention head and MLP block that appears in some satisfying
assignment (the input and the readout are never ablated).

The circuit is evaluated on the target's query prompts as in
intervention.live (corrupted-activation patching, CNP at the last token):
once whole and once with W removed, that is, with every circuit edge into
or out of a component of W switched off. The effect of W is the drop in
mean CNP. The same is done for control sets of the same size and kind,
drawn from the circuit's other components:

    random         any other component of the same kind
    same_layer     a component of the same kind in the same layer (else the
                   nearest layer that has one)
    same_type      a head with the same head types in the same depth quarter;
                   an MLP block from the same layer
    top_attribution  the components with the largest summed absolute edge
                   score in the circuit (one set, not drawn); it uses the
                   target's own attribution and is an upper reference, not a
                   control

Random, same-layer and same-type controls are drawn `draws` times each. A
control is left out of a group when some witness has no eligible partner.

Besides the cross-model rules, `source_rules` adds the clauses each other
model learned for the task on its own circuits (learner-comparison rules,
variants one and two): one group per source model, so that a hypothesis
from one model is tested in another. `chain` adds the certified chain of
hierarchy.scripts.verify_hierarchy (H1 most general), run on every task's
circuit, to ask whether more specific clauses name fewer components with
more effect each. A chain body is not tested in a model it was learned in
(its origins in order_results.json): such groups are recorded with status
'learned in target', and the summaries leave out any found in older files.

A separate pass (run_functional, after the witness run) adds two controls
matched on what the circuit's components do rather than where they are,
drawn from the circuit's other components with a CFS record:

    same_function         same kind, DLA sign, DLA mass relative to the
                          circuit's mean and, for heads, dominant attention
                          role and its probability quarter (the node label of
                          the functional WL kernel in retrieval.profiles)
    same_function_coarse  same kind, DLA sign and relative DLA mass

They ask whether the witnesses matter more than components with the same
functional profile, that is, whether the clause adds to what the CFS
already says about the circuit.

Results are written per target after every group and reused on a rerun.
"""

import hashlib
import json
import math
import os
import random
import re
import time
from functools import partial
from itertools import islice
from typing import Dict, Iterable, List, Optional, Sequence, Set

from hierarchy.bank import load_circuit
from ilp.config import rules_config
from ilp.learner import is_pool_b
from ilp.pool_b import iter_witnesses, parse
from learning.cross_model import operation

from .registry import MAX_EXAMPLES, MODEL_IDS, REVISIONS, query_files, registry, select_prompts

SEED = 42
CONTROLS = ("random", "same_layer", "same_type")
_COMPONENT = re.compile(r"(a(\d+)\.h\d+|m(\d+))")


def kind(name: str) -> Optional[str]:
    """'attention', 'mlp', or None for the input, the readout and anything else."""
    m = _COMPONENT.fullmatch(name)
    if not m:
        return None
    return "attention" if m[2] is not None else "mlp"


def layer(name: str) -> int:
    m = _COMPONENT.fullmatch(name)
    if not m:
        raise ValueError(f"{name} is not a head or an MLP block")
    return int(m[2] if m[2] is not None else m[3])


def witness_components(clause: str, graph: Dict, cap: int = 2000) -> Dict:
    """Heads and MLP blocks in any satisfying assignment of a Pool B clause.

    Returns {'components', 'assignments', 'truncated'}; components is empty
    when the circuit does not satisfy the clause. At most `cap` assignments
    are enumerated, in the search order of ilp.pool_b.find_witness.
    """
    if not is_pool_b(clause):
        raise ValueError("only Pool B clauses name components")
    found = list(islice(iter_witnesses(parse(clause), graph), cap + 1))
    kept = found[:cap]
    return {"components": sorted({n for a in kept for n in a.values() if kind(n)}),
            "assignments": len(kept), "truncated": len(found) > cap}


def circuit_components(raw) -> List[str]:
    """Heads and MLP blocks of a stored circuit (nodes, edges)."""
    nodes, _ = raw
    return sorted(n["name"] for n in nodes if kind(n["name"]))


def attribution(raw) -> Dict[str, float]:
    """Summed absolute score of each component's circuit edges."""
    _, edges = raw
    total: Dict[str, float] = {}
    for e in edges:
        parent, child = e["name"].split("->")
        child = child.split("<")[0]
        for n in (parent, child):
            if kind(n):
                total[n] = total.get(n, 0.0) + abs(float(e.get("score", 0.0)))
    return total


def _quarter(depth: Optional[float]) -> Optional[int]:
    return None if depth is None else min(3, int(depth * 4))


def control_sets(witnesses: Sequence[str], components: Sequence[str], graph: Dict,
                 scores: Dict[str, float], draws: int, seed: int) -> Dict[str, List[List[str]]]:
    """Control sets of the witnesses' size and kinds, drawn from the other components."""
    rng = random.Random(seed)
    others = [c for c in components if c not in set(witnesses)]
    headtypes = graph.get("headtypes", {})
    depths = graph.get("depths", {})

    def partners(w: str, name: str) -> List[str]:
        same_kind = [c for c in others if kind(c) == kind(w)]
        if name == "random":
            return same_kind
        if name == "same_layer":
            if not same_kind:
                return []
            gap = min(abs(layer(c) - layer(w)) for c in same_kind)
            return [c for c in same_kind if abs(layer(c) - layer(w)) == gap]
        if kind(w) == "mlp":
            return [c for c in same_kind if layer(c) == layer(w)]
        return [c for c in same_kind if headtypes.get(c, frozenset()) == headtypes.get(w, frozenset())
                and _quarter(depths.get(c)) == _quarter(depths.get(w))]

    out: Dict[str, List[List[str]]] = {}
    for name in CONTROLS:
        pools = [partners(w, name) for w in witnesses]
        if any(not p for p in pools):
            continue
        sets = []
        for _ in range(draws):
            chosen: List[str] = []
            for pool in pools:
                free = [c for c in pool if c not in chosen]
                if not free:
                    break
                chosen.append(rng.choice(free))
            if len(chosen) == len(witnesses):
                sets.append(sorted(chosen))
        if sets:
            out[name] = sets
    ranked = sorted(components, key=lambda c: (-scores.get(c, 0.0), c))
    out["top_attribution"] = [sorted(ranked[:len(witnesses)])]
    return out


def load_clauses(rules_path: str, methods: Sequence[str] = ("B",)) -> Dict:
    """Pool B clauses of a held-out model's cross-model rules (fitted on the other models):
    {'labels', 'config', 'clauses': {label: [(method, clause, source)]}}, source 'others'."""
    with open(rules_path) as f:
        rules = json.load(f)
    out: Dict[str, List] = {}
    for item in rules:
        for method in methods:
            entry = (item.get("methods") or {}).get(method)
            if entry and is_pool_b(entry["clause"]):
                out.setdefault(item["task"], []).append((method, entry["clause"], "others"))
    labels = {item.get("labels", "task") for item in rules}
    if len(labels) != 1:
        raise ValueError(f"{rules_path} mixes label sets {sorted(labels)}")
    return {"labels": labels.pop(), "config": rules_config(rules), "clauses": out}


def load_source_clauses(rules_paths: Sequence[str], target: str, methods: Sequence[str] = ("B",),
                        fold: Optional[int] = None) -> Dict:
    """Pool B clauses that other models learned for each task (learner-comparison rules,
    one file per model; default fold: each file's last, fitted on variants one and two).
    {'labels': 'source', 'config', 'clauses': {task: [(method, clause, source model)]}}."""
    out: Dict[str, List] = {}
    configs = set()
    for path in rules_paths:
        with open(path) as f:
            rules = json.load(f)
        items = [i for i in rules if isinstance(i, dict) and i.get("model") != target]
        if not items:
            continue
        configs.add(rules_config(rules))
        chosen = fold if fold is not None else max(int(i["fold"]) for i in items)
        for item in items:
            if int(item["fold"]) != chosen:
                continue
            for method in methods:
                entry = (item.get("methods") or {}).get(method)
                if entry and is_pool_b(entry["clause"]):
                    out.setdefault(item["task"], []).append((method, entry["clause"], item["model"]))
    if len(configs) != 1:
        raise ValueError("the source rules mix ILP settings" if configs else "no source rules")
    return {"labels": "source", "config": configs.pop(), "clauses": out}


def chain_origins(verification_path: str, order_path: Optional[str] = None) -> Dict[str, List[str]]:
    """{'H1': models the first chain body was learned in, ...}, from the order the chain was
    verified against (default: order_results.json beside the verification file)."""
    with open(verification_path) as f:
        v = json.load(f)
    order_path = order_path or os.path.join(os.path.dirname(verification_path), "order_results.json")
    expected = v.get("order_results_sha256")
    if expected and _sha(order_path) != expected:
        raise ValueError(f"{order_path} is not the order {verification_path} was verified against")
    with open(order_path) as f:
        order = json.load(f)
    bodies = {b["id"]: b for b in order["bodies"]}
    return {f"H{level}": sorted({o["model"] for o in bodies[i].get("origins", [])})
            for level, i in enumerate(v["chain"], 1)}


def load_chain(verification_path: str, config, order_path: Optional[str] = None) -> Dict:
    """The certified chain of hierarchy.scripts.verify_hierarchy as clauses H1, H2, ...
    (most general first), tested on every task's circuit except in the models a body
    was learned in."""
    with open(verification_path) as f:
        v = json.load(f)
    if len(v["bodies"]) != len(v["chain"]):
        raise ValueError(f"{verification_path}: expected one body per chain element")
    clauses = [("chain", f"h(C) :- {body}", f"H{level}") for level, body in enumerate(v["bodies"], 1)]
    return {"labels": "chain", "config": config, "clauses": {"*": clauses},
            "origins": chain_origins(verification_path, order_path)}


def learned_in_target(labels: str, source: Optional[str], target: str, origins: Dict[str, List[str]]) -> bool:
    """Whether a chain group tests a body in a model the body was learned in."""
    if labels != "chain":
        return False
    if source not in origins:
        raise ValueError(f"no origins for chain level {source}")
    return target in origins[source]


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_target(target: str, rules_paths: Sequence[str], out_dir: str, root: str = ".",
               source_rules: Sequence[str] = (), chain: Optional[str] = None,
               results_template: str = "./analysis/{model}-k{kstar}_multi/results",
               splits_template: str = "./analysis/{model}/splits_variants",
               head_types_dir: str = "./analysis/head_types", methods: Sequence[str] = ("B",),
               draws: int = 10, cap: int = 2000, device: str = "cpu", dtype: str = "float32",
               batch_size: int = 2, num_threads: int = 2, max_examples: int = MAX_EXAMPLES,
               model_id: Optional[str] = None, revision: Optional[str] = None,
               local_files_only: bool = True, tasks: Optional[Iterable[str]] = None,
               verbose: bool = True) -> str:
    """Fill (or complete) witness_<target>.json in out_dir; returns its path."""
    import torch
    from torch.utils.data import DataLoader

    from discovery.records import reconstruct_graph
    from eap.cnp import cnp_metric, collate_cnp
    from eap.evaluate import evaluate_graph

    from .live import load_target

    banks = [load_clauses(p, methods) for p in rules_paths]
    if source_rules:
        banks.append(load_source_clauses(source_rules, target, methods))
    if chain:
        if not source_rules:
            raise ValueError("a chain needs source_rules for the ILP settings its bodies were learned with")
        banks.append(load_chain(chain, banks[-1]["config"]))
    candidates, query_tasks = registry(target, os.path.join(root, results_template), root)
    by_task = {e.task: e for e in candidates}
    files, _ = query_files(target, query_tasks, os.path.join(root, splits_template))
    wanted = [t for t in query_tasks if t in files and t in by_task and (tasks is None or t in set(tasks))]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"witness_{target}.json")
    settings = {"target": target,
                "rules": {p: _sha(p) for p in list(rules_paths) + list(source_rules) + ([chain] if chain else [])},
                "methods": list(methods),
                "draws": draws, "cap": cap, "dtype": dtype, "max_examples": max_examples, "seed": SEED,
                "circuits": {by_task[t].path: _sha(os.path.join(root, by_task[t].path)) for t in wanted},
                "prompt_files": {t: _sha(files[t]) for t in wanted}}
    if os.path.exists(path):
        with open(path) as f:
            result = json.load(f)
        if result["settings"] != settings:
            raise ValueError(f"{path} was made with other settings or inputs; move it to start again")
    else:
        result = {"settings": settings, "groups": {}}

    # witnesses first (no model needed); groups with no satisfied clause are recorded and skipped
    plan = []
    for bank in banks:
        config = bank["config"]
        for task in wanted:
            label = "*" if bank["labels"] == "chain" else operation(task) if bank["labels"] == "operation" else task
            example = load_circuit(root, by_task[task].path, config, os.path.join(root, head_types_dir))
            for method, clause, source in bank["clauses"].get(label, []):
                key = f"{bank['labels']}|{method}|{task}|{source}"
                if key in result["groups"]:
                    continue
                if bank["labels"] == "chain" and learned_in_target("chain", source, target, bank["origins"]):
                    result["groups"][key] = {"labels": "chain", "method": method, "task": task, "label": label,
                                             "source": source, "circuit": by_task[task].path, "clause": clause,
                                             "origins": bank["origins"][source], "status": "learned in target"}
                    continue
                found = witness_components(clause, example.graph, cap)
                group = {"labels": bank["labels"], "method": method, "task": task, "label": label,
                         "source": source, "circuit": by_task[task].path, "clause": clause, **found}
                if not found["components"]:
                    group["status"] = "not satisfied"
                    result["groups"][key] = group
                    continue
                components = circuit_components(example.raw)
                group["n_components"] = len(components)
                group["controls"] = control_sets(found["components"], components, example.graph,
                                                 attribution(example.raw), draws,
                                                 SEED + sum(map(ord, key)))
                plan.append((key, group))
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    if not plan:
        if verbose:
            print(f"{target}: nothing left to evaluate", flush=True)
        return path

    torch.set_num_threads(num_threads)
    torch.manual_seed(SEED)
    model = load_target(model_id or MODEL_IDS[target], revision if revision is not None else REVISIONS.get(target),
                        device, dtype, local_files_only)
    metric = partial(cnp_metric, loss=False, mean=False)
    loaders = {}

    def evaluate(circuit_path: str, removed: Set[str], loader) -> float:
        graph = reconstruct_graph(model, os.path.join(root, circuit_path))
        for name in removed:
            node = graph.nodes[name]
            for edge in node.parent_edges | node.child_edges:
                edge.in_graph = False
            node.in_graph = False
        values = evaluate_graph(model, graph, loader, metric, quiet=True, skip_clean=False).tolist()
        if not values or not all(math.isfinite(v) for v in values):
            raise ValueError("empty or non-finite scores")
        return sum(values) / len(values)

    start = time.monotonic()
    for key, group in plan:
        task = group["task"]
        if task not in loaders:
            selected, _, _ = select_prompts(files[task], model.tokenizer, model.cfg.d_vocab, max_examples)
            loaders[task] = DataLoader([(r["clean"], r["corrupted"], r["labels"]) for r in selected],
                                       batch_size=batch_size, shuffle=False, collate_fn=collate_cnp)
        loader = loaders[task]
        tick = time.monotonic()
        whole = evaluate(group["circuit"], set(), loader)
        group["circuit_cnp"] = whole
        group["witness_effect"] = whole - evaluate(group["circuit"], set(group["components"]), loader)
        group["control_effects"] = {name: [whole - evaluate(group["circuit"], set(s), loader) for s in sets]
                                    for name, sets in group["controls"].items()}
        group["status"] = "evaluated"
        group["seconds"] = time.monotonic() - tick
        result["groups"][key] = group
        with open(path, "w") as f:
            json.dump(result, f, indent=1)
        if verbose:
            means = {n: round(sum(v) / len(v), 3) for n, v in group["control_effects"].items()}
            print(f"{target} {key}: {len(group['components'])} of {group['n_components']} components, effect "
                  f"{group['witness_effect']:.3f}, controls {means}, {time.monotonic() - start:.0f}s", flush=True)
    return path


def summarise(paths: Sequence[str], origins: Optional[Dict[str, List[str]]] = None) -> Dict:
    """Per label set and method: how often and by how much the witnesses beat each control.
    origins (chain_origins): chain groups that test a body in a model it was learned in are
    left out; required when the files hold chain groups."""
    from scipy.stats import binomtest, wilcoxon

    rows = []
    excluded = []
    for p in paths:
        with open(p) as f:
            result = json.load(f)
        target = result["settings"]["target"]
        for g in result["groups"].values():
            if g["labels"] == "chain" and g.get("status") in ("evaluated", "learned in target"):
                if origins is None:
                    raise ValueError("the witness files hold chain groups; pass the chain's origins")
                if learned_in_target("chain", g["source"], target, origins):
                    excluded.append(f"{target}|{g['task']}|{g['source']}")
                    continue
            if g.get("status") != "evaluated":
                continue
            row = {"target": result["settings"]["target"], "labels": g["labels"], "method": g["method"],
                   "task": g["task"], "source": g.get("source"), "size": len(g["components"]),
                   "circuit_size": g["n_components"],
                   "circuit_cnp": g["circuit_cnp"], "witness": g["witness_effect"]}
            for name, values in g["control_effects"].items():
                row[name] = sum(values) / len(values)
                if name == "random":
                    row["random_percentile"] = sum(v < g["witness_effect"] for v in values) / len(values)
            rows.append(row)
    out: Dict = {"groups": rows, "summary": {}, "chain_learned_in_target": sorted(excluded)}
    for labels in sorted({r["labels"] for r in rows}):
        for method in sorted({r["method"] for r in rows if r["labels"] == labels}):
            rr = [r for r in rows if r["labels"] == labels and r["method"] == method]
            entry = {"n_groups": len(rr), "n_targets": len({r["target"] for r in rr}),
                     "mean_size": sum(r["size"] for r in rr) / len(rr),
                     "mean_witness_effect": sum(r["witness"] for r in rr) / len(rr), "controls": {}}
            for name in CONTROLS + ("top_attribution",):
                paired = [(r["witness"], r[name]) for r in rr if name in r]
                if not paired:
                    continue
                diffs = [a - b for a, b in paired]
                wins, losses = sum(d > 1e-12 for d in diffs), sum(d < -1e-12 for d in diffs)
                entry["controls"][name] = {
                    "n": len(paired), "mean_control_effect": sum(b for _, b in paired) / len(paired),
                    "mean_difference": sum(diffs) / len(diffs), "witness_ahead": wins, "witness_behind": losses,
                    "sign_p": binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
                    "wilcoxon_p": float(wilcoxon(diffs).pvalue) if any(abs(d) > 1e-12 for d in diffs) else 1.0}
            pct = [r["random_percentile"] for r in rr if "random_percentile" in r]
            if pct:
                entry["mean_random_percentile"] = sum(pct) / len(pct)
            out["summary"][f"{labels}|{method}"] = entry
    levels = sorted({r["source"] for r in rows if r["labels"] == "chain"}, key=lambda x: int(x[1:]))
    if levels:
        out["chain_levels"] = {}
        for level in levels:
            rr = [r for r in rows if r["labels"] == "chain" and r["source"] == level]
            out["chain_levels"][level] = {
                "n_groups": len(rr), "mean_size": sum(r["size"] for r in rr) / len(rr),
                "mean_witness_effect": sum(r["witness"] for r in rr) / len(rr),
                "mean_effect_per_component": sum(r["witness"] / r["size"] for r in rr) / len(rr),
                "mean_random_effect": sum(r["random"] for r in rr if "random" in r) / max(1, sum("random" in r for r in rr))}
    return out


def run_specificity(target: str, out_dir: str, root: str = ".",
                    splits_template: str = "./analysis/{model}/splits_variants", draws: int = 3,
                    device: str = "cpu", dtype: str = "float32", batch_size: int = 2, num_threads: int = 2,
                    max_examples: int = MAX_EXAMPLES, model_id: Optional[str] = None,
                    revision: Optional[str] = None, local_files_only: bool = True, verbose: bool = True) -> str:
    """Whether the witness sets of witness_<target>.json matter for their own task more than for others.

    Each distinct witness set (one per task and set, whatever clause named it)
    is removed from the whole model, not just from the circuit: every edge into
    or out of its components is switched off and the rest of the model is left
    in place. The drop in mean CNP is measured on the query prompts of every
    task of the target. The set's specificity is its own task's drop minus the
    mean drop on the other tasks; `draws` random sets of the same size and
    kinds from the same circuit give the reference. Each set also gets the
    attribution percentile of its components within the circuit (1 = the
    circuit's top component) and its overlap with the circuit's top components
    of the same number. Results go to specificity_<target>.json in out_dir.
    """
    with open(os.path.join(out_dir, f"witness_{target}.json")) as f:
        witness = json.load(f)
    sets: Dict[str, Dict] = {}
    for key, g in witness["groups"].items():
        if g.get("status") != "evaluated":
            continue
        skey = f"{g['task']}|{','.join(g['components'])}"
        sets.setdefault(skey, {"task": g["task"], "circuit": g["circuit"], "components": g["components"],
                               "groups": []})["groups"].append(key)
    files, _ = query_files(target, sorted(witness["settings"]["prompt_files"]), os.path.join(root, splits_template))
    path = os.path.join(out_dir, f"specificity_{target}.json")
    settings = {"target": target, "witness": _sha(os.path.join(out_dir, f"witness_{target}.json")), "draws": draws,
                "dtype": dtype, "max_examples": max_examples, "seed": SEED,
                "prompt_files": {t: _sha(p) for t, p in sorted(files.items())}}
    if os.path.exists(path):
        with open(path) as f:
            result = json.load(f)
        if result["settings"] != settings:
            raise ValueError(f"{path} was made with other settings or inputs; move it to start again")
    else:
        result = {"settings": settings, "baseline": {}, "sets": {}}

    todo = []
    for skey, s in sorted(sets.items()):
        if skey in result["sets"]:
            continue
        example = load_circuit(root, s["circuit"])
        components = circuit_components(example.raw)
        scores = attribution(example.raw)
        ranked = sorted(components, key=lambda c: (-scores.get(c, 0.0), c))
        pos = {c: i for i, c in enumerate(ranked)}
        n = len(ranked)
        s["percentiles"] = [1.0 - pos[c] / max(1, n - 1) for c in s["components"]]
        s["top_overlap"] = len(set(s["components"]) & set(ranked[:len(s["components"])])) / len(s["components"])
        # empty when a component has no other component of its kind in the circuit (e.g. its only MLP)
        s["random_sets"] = control_sets(s["components"], components, example.graph, scores, draws,
                                        SEED + sum(map(ord, skey))).get("random", [])
        todo.append((skey, s))
    if not todo:
        if verbose:
            print(f"{target}: nothing left to evaluate", flush=True)
        return path

    import torch
    from torch.utils.data import DataLoader

    from eap.cnp import cnp_metric, collate_cnp
    from eap.evaluate import evaluate_graph
    from eap.graph import Graph

    from .live import load_target

    torch.set_num_threads(num_threads)
    torch.manual_seed(SEED)
    model = load_target(model_id or MODEL_IDS[target], revision if revision is not None else REVISIONS.get(target),
                        device, dtype, local_files_only)
    metric = partial(cnp_metric, loss=False, mean=False)
    loaders = {}
    for task, file in sorted(files.items()):
        selected, _, _ = select_prompts(file, model.tokenizer, model.cfg.d_vocab, max_examples)
        if selected:
            loaders[task] = DataLoader([(r["clean"], r["corrupted"], r["labels"]) for r in selected],
                                       batch_size=batch_size, shuffle=False, collate_fn=collate_cnp)

    def model_cnp(removed: Iterable[str], loader) -> float:
        graph = Graph.from_model(model)
        graph.reset(empty=False)
        for name in removed:
            node = graph.nodes[name]
            for edge in node.parent_edges | node.child_edges:
                edge.in_graph = False
        values = evaluate_graph(model, graph, loader, metric, quiet=True, skip_clean=False).tolist()
        if not values or not all(math.isfinite(v) for v in values):
            raise ValueError("empty or non-finite scores")
        return sum(values) / len(values)

    for task, loader in loaders.items():
        if task not in result["baseline"]:
            result["baseline"][task] = model_cnp((), loader)
    start = time.monotonic()
    for skey, s in todo:
        own = s["task"]

        def drops(removed):
            d = {t: result["baseline"][t] - model_cnp(removed, loader) for t, loader in loaders.items()}
            others = [v for t, v in d.items() if t != own]
            return {"drops": d, "own": d.get(own),
                    "specificity": d[own] - sum(others) / len(others) if own in d and others else None}

        s["witness"] = drops(s["components"])
        s["random"] = [drops(r) for r in s["random_sets"]]
        result["sets"][skey] = s
        with open(path, "w") as f:
            json.dump(result, f, indent=1)
        if verbose:
            rnd = [r["specificity"] for r in s["random"] if r["specificity"] is not None]
            print(f"{target} {own} ({len(s['components'])} components): own drop {s['witness']['own']}, "
                  f"specificity {s['witness']['specificity']}, random {sum(rnd) / len(rnd) if rnd else None}, "
                  f"attribution percentile {sum(s['percentiles']) / len(s['percentiles']):.2f}, "
                  f"{time.monotonic() - start:.0f}s", flush=True)
    return path


def summarise_specificity(paths: Sequence[str], origins: Optional[Dict[str, List[str]]] = None) -> Dict:
    """Per target, then over targets: own-task drop, specificity and attribution percentile.
    origins (chain_origins): a set named only by chain groups that test a body in a model it
    was learned in is left out."""
    from scipy.stats import binomtest

    rows = []
    no_random = 0
    excluded = 0
    for p in paths:
        with open(p) as f:
            result = json.load(f)
        target = result["settings"]["target"]
        for s in result["sets"].values():
            keys = [k.split("|") for k in s.get("groups", [])]
            if any(k[0] == "chain" for k in keys) and origins is None:
                raise ValueError("the specificity files hold chain sets; pass the chain's origins")
            if keys and all(k[0] == "chain" and learned_in_target("chain", k[3], target, origins) for k in keys):
                excluded += 1
                continue
            rnd = [r for r in s["random"] if r["specificity"] is not None]
            if not s["random"]:
                no_random += 1
            if s["witness"]["specificity"] is None or not rnd:
                continue
            rows.append({"target": result["settings"]["target"], "task": s["task"], "size": len(s["components"]),
                         "own": s["witness"]["own"], "own_random": sum(r["own"] for r in rnd) / len(rnd),
                         "specificity": s["witness"]["specificity"],
                         "specificity_random": sum(r["specificity"] for r in rnd) / len(rnd),
                         "own_rank": 1 + sum(v > s["witness"]["own"] for t, v in s["witness"]["drops"].items()
                                             if t != s["task"]),
                         "n_tasks": len(s["witness"]["drops"]),
                         "percentile": sum(s["percentiles"]) / len(s["percentiles"]),
                         "top_overlap": s["top_overlap"]})
    out: Dict = {"sets": rows, "by_target": {},
                 "summary": {"sets without a random control": no_random,
                             "sets named only by a chain body learned in the target": excluded}}
    targets = sorted({r["target"] for r in rows})
    for t in targets:
        rr = [r for r in rows if r["target"] == t]
        out["by_target"][t] = {k: sum(r[k] for r in rr) / len(rr) for k in
                               ("own", "own_random", "specificity", "specificity_random", "own_rank", "percentile",
                                "top_overlap")}
        out["by_target"][t]["n_sets"] = len(rr)
    for measure, ref in (("own", "own_random"), ("specificity", "specificity_random")):
        diffs = [v[measure] - v[ref] for v in out["by_target"].values()]
        ahead, behind = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        out["summary"][f"{measure} vs random"] = {
            "targets_ahead": ahead, "targets_behind": behind,
            "sign_p": binomtest(ahead, ahead + behind).pvalue if ahead + behind else 1.0,
            "mean_witness": sum(r[measure] for r in rows) / len(rows) if rows else None,
            "mean_random": sum(r[ref] for r in rows) / len(rows) if rows else None}
    if rows:
        out["summary"]["own task rank"] = {"mean_rank": sum(r["own_rank"] for r in rows) / len(rows),
                                           "first": sum(r["own_rank"] == 1 for r in rows), "sets": len(rows),
                                           "mean_tasks": sum(r["n_tasks"] for r in rows) / len(rows)}
        out["summary"]["attribution"] = {"mean_percentile": sum(r["percentile"] for r in rows) / len(rows),
                                         "mean_top_overlap": sum(r["top_overlap"] for r in rows) / len(rows)}
    return out


FUNCTIONAL = ("same_function", "same_function_coarse")


def functional_labels(cfs_components: Dict[str, Dict]) -> Dict[str, Dict[str, tuple]]:
    """{control: {component: label}} for the components of one CFS record."""
    from retrieval.profiles import functional_label

    mean_mass = (sum(abs(float(c["dla_score"])) for c in cfs_components.values()) / len(cfs_components)
                 if cfs_components else 0.0)
    out: Dict[str, Dict[str, tuple]] = {name: {} for name in FUNCTIONAL}
    for n, c in cfs_components.items():
        if not kind(n):
            continue
        full = (kind(n),) + functional_label(n, c, mean_mass)
        out["same_function"][n] = full
        out["same_function_coarse"][n] = full[:3]
    return out


def functional_controls(witnesses: Sequence[str], components: Sequence[str], cfs_components: Dict[str, Dict],
                        draws: int, seed: int) -> Dict[str, List[List[str]]]:
    """Control sets of the witnesses' size whose members share each witness's functional label.

    A control is left out when some witness has no CFS record or no other component with its label.
    """
    rng = random.Random(seed)
    labels = functional_labels(cfs_components)
    others = [c for c in components if c not in set(witnesses)]
    out: Dict[str, List[List[str]]] = {}
    for name in FUNCTIONAL:
        lab = labels[name]
        if any(w not in lab for w in witnesses):
            continue
        pools = [[c for c in others if c in lab and lab[c] == lab[w]] for w in witnesses]
        if any(not p for p in pools):
            continue
        sets = []
        for _ in range(draws):
            chosen: List[str] = []
            for pool in pools:
                free = [c for c in pool if c not in chosen]
                if not free:
                    break
                chosen.append(rng.choice(free))
            if len(chosen) == len(witnesses):
                sets.append(sorted(chosen))
        if sets:
            out[name] = sets
    return out


def _split_of(circuit_path: str) -> Optional[str]:
    m = re.search(r"_(v\d+_s\d+)_results\.json$", circuit_path)
    return m[1] if m else None


def run_functional(target: str, out_dir: str, root: str = ".", cfs_dir: str = "./analysis/cfs_scaled",
                   splits_template: str = "./analysis/{model}/splits_variants", draws: int = 10,
                   device: str = "cpu", dtype: str = "float32", batch_size: int = 2, num_threads: int = 2,
                   max_examples: int = MAX_EXAMPLES, model_id: Optional[str] = None,
                   revision: Optional[str] = None, local_files_only: bool = True, verbose: bool = True) -> str:
    """Add the functional controls to every evaluated group of witness_<target>.json.

    Each control set is removed from the group's circuit and its drop in mean
    CNP is measured on the same query prompts as the witnesses. The CFS record
    of a group is <cfs_dir>/<target>/<task>.json and must describe the same
    circuit (its meta split equals the circuit's). Results go to
    functional_<target>.json in out_dir after every group.
    """
    witness_path = os.path.join(out_dir, f"witness_{target}.json")
    with open(witness_path) as f:
        witness = json.load(f)
    files, _ = query_files(target, sorted(witness["settings"]["prompt_files"]), os.path.join(root, splits_template))
    for task, sha in witness["settings"]["prompt_files"].items():
        if task in files and _sha(files[task]) != sha:
            raise ValueError(f"{files[task]} differs from the prompts the witness run used")
    path = os.path.join(out_dir, f"functional_{target}.json")
    settings = {"target": target, "witness": _sha(witness_path), "draws": draws, "dtype": dtype,
                "max_examples": max_examples, "seed": SEED, "cfs_dir": cfs_dir, "controls": list(FUNCTIONAL)}
    if os.path.exists(path):
        with open(path) as f:
            result = json.load(f)
        if result["settings"] != settings:
            raise ValueError(f"{path} was made with other settings or inputs; move it to start again")
    else:
        result = {"settings": settings, "groups": {}}

    plan = []
    for key, g in sorted(witness["groups"].items()):
        if g.get("status") != "evaluated" or key in result["groups"]:
            continue
        entry = {k: g[k] for k in ("labels", "method", "task", "source", "circuit", "components", "witness_effect",
                                   "circuit_cnp")}
        cfs_path = os.path.join(root, cfs_dir, target, f"{g['task']}.json")
        if not os.path.exists(cfs_path):
            entry["status"] = "no CFS record"
            result["groups"][key] = entry
            continue
        with open(cfs_path) as f:
            cfs = json.load(f)
        if cfs.get("meta", {}).get("split") != _split_of(g["circuit"]):
            entry["status"] = "CFS of another circuit"
            result["groups"][key] = entry
            continue
        example = load_circuit(root, g["circuit"])
        entry["controls"] = functional_controls(g["components"], circuit_components(example.raw),
                                                cfs["components"], draws, SEED + sum(map(ord, key)))
        if not entry["controls"]:
            entry["status"] = "no functional match"
            result["groups"][key] = entry
            continue
        plan.append((key, entry))
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    if not plan:
        if verbose:
            print(f"{target}: nothing left to evaluate", flush=True)
        return path

    import torch
    from torch.utils.data import DataLoader

    from discovery.records import reconstruct_graph
    from eap.cnp import cnp_metric, collate_cnp
    from eap.evaluate import evaluate_graph

    from .live import load_target

    torch.set_num_threads(num_threads)
    torch.manual_seed(SEED)
    model = load_target(model_id or MODEL_IDS[target], revision if revision is not None else REVISIONS.get(target),
                        device, dtype, local_files_only)
    metric = partial(cnp_metric, loss=False, mean=False)
    loaders = {}

    def evaluate(circuit_path: str, removed: Set[str], loader) -> float:
        graph = reconstruct_graph(model, os.path.join(root, circuit_path))
        for name in removed:
            node = graph.nodes[name]
            for edge in node.parent_edges | node.child_edges:
                edge.in_graph = False
            node.in_graph = False
        values = evaluate_graph(model, graph, loader, metric, quiet=True, skip_clean=False).tolist()
        if not values or not all(math.isfinite(v) for v in values):
            raise ValueError("empty or non-finite scores")
        return sum(values) / len(values)

    start = time.monotonic()
    for key, entry in plan:
        task = entry["task"]
        if task not in loaders:
            selected, _, _ = select_prompts(files[task], model.tokenizer, model.cfg.d_vocab, max_examples)
            loaders[task] = DataLoader([(r["clean"], r["corrupted"], r["labels"]) for r in selected],
                                       batch_size=batch_size, shuffle=False, collate_fn=collate_cnp)
        loader = loaders[task]
        whole = evaluate(entry["circuit"], set(), loader)
        entry["circuit_cnp_recomputed"] = whole
        entry["control_effects"] = {name: [whole - evaluate(entry["circuit"], set(s), loader) for s in sets]
                                    for name, sets in entry["controls"].items()}
        entry["status"] = "evaluated"
        result["groups"][key] = entry
        with open(path, "w") as f:
            json.dump(result, f, indent=1)
        if verbose:
            means = {n: round(sum(v) / len(v), 3) for n, v in entry["control_effects"].items()}
            print(f"{target} {key}: witnesses {entry['witness_effect']:.3f}, functional controls {means}, "
                  f"{time.monotonic() - start:.0f}s", flush=True)
    return path


def summarise_functional(paths: Sequence[str], origins: Optional[Dict[str, List[str]]] = None) -> Dict:
    """Witnesses against the functional controls, per label set: groups ahead and behind, and target models
    ahead and behind on their mean difference (sign tests); chain groups learned in the target are left out."""
    from scipy.stats import binomtest, wilcoxon

    rows, status = [], {}
    for p in paths:
        with open(p) as f:
            result = json.load(f)
        target = result["settings"]["target"]
        for g in result["groups"].values():
            status[g.get("status")] = status.get(g.get("status"), 0) + 1
            if g.get("status") != "evaluated":
                continue
            if g["labels"] == "chain":
                if origins is None:
                    raise ValueError("the functional files hold chain groups; pass the chain's origins")
                if learned_in_target("chain", g["source"], target, origins):
                    continue
            row = {"target": target, "labels": g["labels"], "task": g["task"], "witness": g["witness_effect"]}
            for name, effects in g["control_effects"].items():
                row[name] = sum(effects) / len(effects)
            rows.append(row)

    def test(pairs):
        diffs = [w - c for w, c in pairs]
        ahead, behind = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        try:
            wp = float(wilcoxon(diffs).pvalue) if any(diffs) else 1.0
        except ValueError:
            wp = 1.0
        return {"n": len(diffs), "mean_witness": sum(w for w, _ in pairs) / len(pairs),
                "mean_control": sum(c for _, c in pairs) / len(pairs), "ahead": ahead, "behind": behind,
                "sign_p": float(binomtest(ahead, ahead + behind).pvalue) if ahead + behind else 1.0,
                "wilcoxon_p": wp}

    out: Dict = {"status": status, "groups": rows, "summary": {}}
    for labels in sorted({r["labels"] for r in rows}) + ["all"]:
        sub = [r for r in rows if labels == "all" or r["labels"] == labels]
        out["summary"][labels] = {}
        for name in FUNCTIONAL:
            have = [r for r in sub if name in r]
            if not have:
                continue
            by_target: Dict[str, List] = {}
            for r in have:
                by_target.setdefault(r["target"], []).append(r)
            model_pairs = [(sum(r["witness"] for r in v) / len(v), sum(r[name] for r in v) / len(v))
                           for v in by_target.values()]
            out["summary"][labels][name] = {"groups": test([(r["witness"], r[name]) for r in have]),
                                            "models": test(model_pairs)}
    return out

