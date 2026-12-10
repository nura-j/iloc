"""Live evaluation of every registry circuit on every query task of a target model.

For each query task, the full model, the empty circuit and every registry
circuit are evaluated on the selected prompts. A circuit is evaluated by
corrupted-activation patching: along every edge outside the circuit, the
clean contribution at the receiving component is replaced by its
counterpart from the corrupted prompt, including at the readout. The score
of a prompt is its CNP, log P(correct) - log P(incorrect) at the last token.

A candidate passes the behavioural gate when its mean CNP is at least 0.5,
and the causal gate when it exceeds the empty circuit's mean CNP by at least
0.1; it is accepted when it passes both.

The matrix is written after every evaluation to live_<target>.json and
reused on a rerun when its contract (model revision, settings, prompt files,
circuit files and code) is unchanged.
"""

import hashlib
import importlib.metadata
import json
import math
import os
import time
from functools import partial
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from discovery.models import prepare_for_eap
from discovery.records import reconstruct_graph
from eap import Graph
from eap.cnp import cnp_metric, collate_cnp
from eap.evaluate import evaluate_baseline, evaluate_graph

from .registry import (BEHAVIOURAL, CAUSAL, MAX_EXAMPLES, MODEL_IDS, REVISIONS, query_files, registry,
                       select_prompts)

SEED = 42
CODE = ("eap/graph.py", "eap/evaluate.py", "eap/utils.py", "eap/cnp.py", "intervention/live.py")


def sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _save(path: str, obj: Dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def _stats(values) -> Dict:
    vv = [float(x) for x in values]
    if not vv or not all(math.isfinite(x) for x in vv):
        raise ValueError("empty or non-finite scores")
    return {"values": vv, "mean": sum(vv) / len(vv)}


def load_target(model_id: str, revision: Optional[str] = None, device: str = "cpu", dtype: str = "float32",
                local_files_only: bool = True):
    """HookedTransformer with the EAP hooks on (grouped-query attention ungrouped)."""
    from transformer_lens import HookedTransformer
    kwargs = {"device": device, "dtype": getattr(torch, dtype)}
    if revision:
        kwargs["revision"] = revision
    if local_files_only:
        kwargs["local_files_only"] = True
    model = HookedTransformer.from_pretrained(model_id, **kwargs)
    prepare_for_eap(model)
    model.eval()
    return model


def run_target(target: str, out_dir: str, root: str = ".", model_id: Optional[str] = None,
               revision: Optional[str] = None, device: str = "cpu", dtype: str = "float32",
               batch_size: int = 2, num_threads: int = 2, max_examples: int = MAX_EXAMPLES,
               results_template: str = "./analysis/{model}-k{kstar}_multi/results",
               splits_template: str = "./analysis/{model}/splits_variants", local_files_only: bool = True,
               max_queries: Optional[int] = None, verbose: bool = True) -> str:
    """Fill (or complete) live_<target>.json in out_dir; returns its path.

    Paths in the matrix are relative to root, where the circuits and prompt
    files are looked up (the templates are relative to root too).
    """
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_id = model_id or MODEL_IDS[target]
    revision = revision if revision is not None else REVISIONS.get(target)
    candidates, tasks = registry(target, os.path.join(root, results_template), root)
    files, missing = query_files(target, tasks, os.path.join(root, splits_template))
    queries = [t for t in tasks if t in files]
    rel = lambda p: os.path.normpath(os.path.relpath(p, root))
    contract = {"target": target, "model": model_id, "revision": revision, "dtype": dtype,
                "batch_size": batch_size, "num_threads": num_threads, "max_examples": max_examples,
                "prompt_files": {t: {"path": rel(files[t]), "sha256": sha(files[t])} for t in queries},
                "candidates": {e.path: sha(os.path.join(root, e.path)) for e in candidates},
                "code": {p: sha(os.path.join(here, p)) for p in CODE},
                "missing_prompt_tasks": missing,
                "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformer-lens", "transformers")}}
    fingerprint = digest(contract)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"live_{target}.json")
    if os.path.exists(path):
        with open(path) as f:
            result = json.load(f)
        if result["fingerprint"] != fingerprint:
            raise ValueError(f"{path} was made with other settings, inputs or code; move it to start again")
    else:
        result = {"contract": contract, "fingerprint": fingerprint, "queries": {}}
    if all(t in result["queries"] and len(result["queries"][t]["candidates"]) == len(candidates) for t in queries):
        if verbose:
            print(f"{target}: matrix complete", flush=True)
        return path

    torch.set_num_threads(num_threads)
    torch.manual_seed(SEED)
    start = time.monotonic()
    model = load_target(model_id, revision, device, dtype, local_files_only)
    metric = partial(cnp_metric, loss=False, mean=False)
    result["model_load_seconds"] = time.monotonic() - start
    tok = model.tokenizer
    result["tokenizer"] = {"name": tok.name_or_path, "cls": type(tok).__name__,
                           "vocab_digest": digest(tok.get_vocab()), "bos_id": tok.bos_token_id,
                           "pad_id": tok.pad_token_id}
    full = Graph.from_model(model)
    for e in candidates:
        nodes, edges = e.raw
        if not all(n["name"] in full.nodes for n in nodes) or not all(x["name"] in full.edges for x in edges):
            raise ValueError(f"{e.path} does not fit {model_id}")
    done = 0
    for task in queries:
        q = result["queries"].get(task)
        if q and len(q["candidates"]) == len(candidates):
            continue
        selected, rejected, total = select_prompts(files[task], tok, model.cfg.d_vocab, max_examples)
        loader = DataLoader([(r["clean"], r["corrupted"], r["labels"]) for r in selected],
                            batch_size=batch_size, shuffle=False, collate_fn=collate_cnp)
        if q is None:
            tick = time.monotonic()
            baseline = _stats(evaluate_baseline(model, loader, metric, quiet=True).tolist())
            empty = Graph.from_model(model)
            empty.reset(empty=True)
            ablated = _stats(evaluate_graph(model, empty, loader, metric, quiet=True, skip_clean=False).tolist())
            q = {"prompts": selected, "rejected_before_cutoff": rejected, "available_rows": total,
                 "baseline": baseline, "empty": ablated, "baseline_seconds": time.monotonic() - tick,
                 "candidates": {}}
            result["queries"][task] = q
            _save(path, result)
        elif [p["row"] for p in q["prompts"]] != [p["row"] for p in selected]:
            raise ValueError(f"{task}: the stored prompts differ from the selection")
        for e in candidates:
            key = e.path
            if key in q["candidates"]:
                continue
            tick = time.monotonic()
            graph = reconstruct_graph(model, os.path.join(root, e.path))
            before = {"nodes": int(graph.count_included_nodes()), "edges": int(graph.count_included_edges())}
            value = _stats(evaluate_graph(model, graph, loader, metric, quiet=True, skip_clean=False).tolist())
            delta = value["mean"] - q["empty"]["mean"]
            q["candidates"][key] = {
                "task": e.task, **value, "delta": delta, "passed_behav": value["mean"] >= BEHAVIOURAL,
                "passed_causal": delta >= CAUSAL, "accepted": value["mean"] >= BEHAVIOURAL and delta >= CAUSAL,
                "seconds": time.monotonic() - tick, "before_prune": before,
                "after_prune": {"nodes": int(graph.count_included_nodes()),
                                "edges": int(graph.count_included_edges())}}
            _save(path, result)
        done += 1
        if verbose:
            accepted = sum(c["accepted"] for c in q["candidates"].values())
            print(f"{target} {task}: {len(selected)} prompts, {accepted} accepted, "
                  f"{time.monotonic() - start:.0f}s", flush=True)
        if max_queries and done >= max_queries:
            break
    return path
