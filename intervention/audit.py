"""Audit of the query prompts of a live matrix.

Two checks per target and query task:

    overlap   query prompts whose base example also occurs in the prompt
              split from which the same-task candidate was extracted
    lengths   clean and corrupted token counts of every query prompt (one
              added for the BOS token); unequal pairs are counted

checkpoint_files records the size and SHA-256 of a cached model snapshot.
The sensitivity analysis (intervention.concordance with audits) drops the
overlapping prompts and the unequal pairs.
"""

import csv
import hashlib
import os
from typing import Dict, Optional


def audit_matrix(matrix: Dict, tokenizer, root: str = ".",
                 splits_template: str = "analysis/{model}/splits_variants") -> Dict:
    """{'tasks': {task: n, unequal_lengths, lengths, candidate_prompt_file, overlap}} of one live matrix."""
    target = matrix["contract"]["target"]
    report = {"tasks": {}}
    for task, q in matrix["queries"].items():
        lengths = [(len(tokenizer.encode(p["clean"], add_special_tokens=False)) + 1,
                    len(tokenizer.encode(p["corrupted"], add_special_tokens=False)) + 1) for p in q["prompts"]]
        own = next(p for p, c in q["candidates"].items() if c["task"] == task)
        split = os.path.basename(own)[:-len("_results.json")]
        rel = os.path.join(splits_template.format(model=target), f"{split}.csv")
        path = os.path.join(root, rel)
        base_ids = None
        if os.path.exists(path):
            with open(path, newline="") as f:
                base_ids = {r["base_id"] for r in csv.DictReader(f) if r.get("base_id")}
        overlap = [p["base_id"] for p in q["prompts"] if base_ids is not None and p.get("base_id") in base_ids]
        report["tasks"][task] = {"n": len(lengths), "unequal_lengths": sum(a != b for a, b in lengths),
                                 "lengths": [list(x) for x in lengths],
                                 "candidate_prompt_file": rel if base_ids is not None else None,
                                 "selected_query_base_id_overlap_with_own_candidate": overlap}
    return report


def checkpoint_files(snapshot: Optional[str]) -> Dict:
    """Size and SHA-256 of the weight, config and vocabulary files of a model snapshot folder."""
    out = {}
    if not snapshot or not os.path.isdir(snapshot):
        return out
    for name in sorted(os.listdir(snapshot)):
        if os.path.splitext(name)[1] not in (".safetensors", ".bin", ".json", ".txt"):
            continue
        path = os.path.join(snapshot, name)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        out[name] = {"bytes": os.path.getsize(path), "sha256": h.hexdigest()}
    return out
