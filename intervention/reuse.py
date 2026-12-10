"""Selected-candidate reuse: a source model's signature picks a target circuit to test.

For a source and a target model, every task's signature is learned from all
of that model's stored circuits at k* (every prompt variant and split;
positives the task's circuits, negatives the other tasks'). For each task
the two models share, the source signature's syntactic summary selects the
nearest target-task signature (d_syn, ties by task name). The target's
circuit for that task with the highest stored extraction faithfulness is
then evaluated in the target model on the requested task's prompts.

A selection recovers when its CNP exceeds the empty circuit's by at least
0.1, and is accepted when it also reaches CNP 0.5; 'same_task' records
whether the selected circuit was extracted for the requested task.
"""

import glob
import json
import os
from functools import partial
from typing import Dict, List, Optional, Sequence, Tuple

from ilp.clauses import clause_summary, nearest_summary
from ilp.config import ILPConfig
from ilp.learner import SignatureLearner, select
from ilp.records import load_examples
from hierarchy.bank import model_family

from .registry import BEHAVIOURAL, CAUSAL

# Each target with one source from its family and two from other families.
SOURCES = {
    "pythia14m": ("pythia1b", "gpt2", "Qwen2.51.5B"),
    "gpt2": ("gpt2large", "pythia410m", "Llama3.21B"),
    "Qwen2.50.5B": ("Qwen2.51.5B", "pythia410m", "gpt2"),
    "pythia410m": ("pythia1b", "Qwen2.51.5B", "gpt2large"),
    "gpt2large": ("gpt2", "pythia6.9b", "Qwen2.53B"),
    "pythia1b": ("pythia410m", "Llama3.21B", "Qwen2.51.5B"),
    "Qwen2.51.5B": ("Qwen2.50.5B", "pythia410m", "Llama3.21B"),
    "Llama3.21B": ("Llama3.23B", "pythia1b", "Qwen2.51.5B"),
    "Qwen2.53B": ("Qwen2.57B", "Llama3.23B", "gpt2large"),
    "Llama3.23B": ("Llama3.21B", "pythia6.9b", "Qwen2.53B"),
    "pythia6.9b": ("pythia1b", "Qwen2.57B", "Llama3.23B"),
    "Qwen2.57B": ("Qwen2.53B", "pythia6.9b", "Llama3.23B"),
}
ACCEPT_DISTANCE = 0.30


def signature_registry(results_dir: str, pool: str = "A", config: Optional[ILPConfig] = None,
                       path_root: Optional[str] = None) -> Dict[str, Dict]:
    """{task: {'clause', 'summary'}} learned from every stored circuit of a model.

    pool is 'A', 'B' or 'A+B' (the clause the summary describes). The motif
    set of a summary is every motif of the task's circuits, in file order.
    """
    data = load_examples(results_dir, "all", path_root, config)
    circuits = {t: [e for _, es in sorted(vs.items()) for e in es] for t, vs in data.items()}
    learner = SignatureLearner(config or ILPConfig())
    out = {}
    for task in sorted(circuits):
        pos = circuits[task]
        neg = [e for other in sorted(circuits) if other != task for e in circuits[other]]
        if not pos or not neg:
            continue
        truth = [True] * len(pos) + [False] * len(neg)
        if pool == "A":
            clause = select(learner.candidates(task, pos, neg)[0], "A", pos + neg, truth).clause
        else:
            sig = learner.fit(task, pos, neg)
            clause = (sig.B if pool == "B" else sig.best).clause
        motifs = list(dict.fromkeys(m for e in pos for m in e.features.get("motifs", [])))
        out[task] = {"clause": clause, "summary": clause_summary(clause, motifs)}
    return out


def best_circuit(results_dir: str, task: str) -> Optional[str]:
    """The task's stored circuit with the highest extraction faithfulness (first in file order on ties)."""
    best, best_f = None, -1e9
    for path in sorted(glob.glob(os.path.join(results_dir, f"{task}_v*_s*_results.json"))):
        with open(path) as f:
            value = json.load(f)["layer1"]["metrics"].get("faithfulness", -1e9)
        if value is not None and value > best_f:
            best, best_f = path, value
    return best


def selections(source: Dict[str, Dict], target: Dict[str, Dict]) -> Dict[str, Tuple[str, float]]:
    """{shared task: (nearest target task, d_syn)}."""
    summaries = {t: s["summary"] for t, s in target.items()}
    return {task: nearest_summary(source[task]["summary"], summaries)
            for task in sorted(set(source) & set(target))}


def evaluate_selection(model, prompt_file: str, circuit_path: str, batch_size: int = 8,
                       cache: Optional[Dict] = None) -> Dict:
    """Full-model, empty-circuit and candidate CNP means on a prompt file (cache keyed by file)."""
    from discovery.records import reconstruct_graph
    from eap import Graph
    from eap.cnp import PairDataset, cnp_metric
    from eap.evaluate import evaluate_baseline, evaluate_graph

    metric = partial(cnp_metric, loss=False, mean=False)
    cache = {} if cache is None else cache
    if prompt_file not in cache:
        loader = PairDataset(prompt_file).to_dataloader(batch_size)
        full = evaluate_baseline(model, loader, metric, quiet=True).mean().item()
        empty = Graph.from_model(model)
        empty.reset(empty=True)
        ablated = evaluate_graph(model, empty, loader, metric, quiet=True, skip_clean=False).mean().item()
        cache[prompt_file] = (loader, full, ablated)
    loader, full, ablated = cache[prompt_file]
    graph = reconstruct_graph(model, circuit_path)
    cnp = evaluate_graph(model, graph, loader, metric, quiet=True).mean().item()
    return {"tgt_baseline": full, "tgt_ablated": ablated, "acc_t": cnp, "delta_t": cnp - ablated,
            "passed_behav": cnp >= BEHAVIOURAL, "passed_causal": cnp - ablated >= CAUSAL,
            "accepted": cnp >= BEHAVIOURAL and cnp - ablated >= CAUSAL}


def summarise_reuse(results: Dict[str, Dict[str, Dict]]) -> Dict:
    """Per target: queries, recovered (delta >= 0.1), accepted, rate and accepted same-task selections."""
    per_target: Dict[str, Dict] = {}
    by_relation: Dict[str, List[Dict]] = {"within_family": [], "cross_family": []}
    for pair, tasks in results.items():
        source, target = pair.split("_to_")
        relation = "within_family" if model_family(source) == model_family(target) else "cross_family"
        row = per_target.setdefault(target, {"queries": 0, "recovered": 0, "accepted": 0, "same_task": 0})
        for e in tasks.values():
            row["queries"] += 1
            row["recovered"] += bool(e["passed_causal"])
            row["accepted"] += bool(e["accepted"])
            row["same_task"] += bool(e["accepted"] and e["same_task"])
            by_relation[relation].append(e)
    for row in per_target.values():
        row["rate"] = row["accepted"] / row["queries"] if row["queries"] else 0.0
    total = {k: sum(r[k] for r in per_target.values()) for k in ("queries", "recovered", "accepted", "same_task")}
    total["rate"] = total["accepted"] / total["queries"] if total["queries"] else 0.0
    relations = {rel: {"queries": len(rows), "accepted": sum(bool(e["accepted"]) for e in rows),
                       "rate": (sum(bool(e["accepted"]) for e in rows) / len(rows)) if rows else 0.0}
                 for rel, rows in by_relation.items()}
    return {"per_target": per_target, "total": total, "by_relation": relations}


def entry(task: str, chosen: str, distance: float, circuit: str, scores: Dict) -> Dict:
    """One stored selection, values rounded to four decimals."""
    return {"candidate_task": chosen, "same_task": chosen == task, "d_ilp": round(distance, 4),
            "within_delta": distance < ACCEPT_DISTANCE,
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in scores.items()},
            "candidate_json": circuit}


def pairs(targets: Optional[Sequence[str]] = None) -> List[Tuple[str, str]]:
    return [(s, t) for t in (targets or SOURCES) for s in SOURCES[t]]
