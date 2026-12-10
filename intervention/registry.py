"""Target registries and query prompts for intervention.

A target model's registry holds one circuit per task: the variant-1 circuit
at the lowest stored split, at k*. It is fixed before any intervention
outcome is seen. A query task needs a variant-3 circuit and a variant-3
prompt file; the prompts come from split 2 when it exists and otherwise
from the lowest variant-3 split. The first rows whose answer ids are valid,
distinct tokens of the target vocabulary (and decode to the stored answer
words, when present) are kept, up to max_examples.
"""

import csv
import glob
import os
import re
from typing import Dict, List, Optional, Tuple

from learning.compare import inventory, results_dir

MODEL_IDS = {
    "gpt2": "gpt2", "gpt2large": "gpt2-large",
    "pythia14m": "EleutherAI/pythia-14m", "pythia410m": "EleutherAI/pythia-410m",
    "pythia1b": "EleutherAI/pythia-1b", "pythia6.9b": "EleutherAI/pythia-6.9b",
    "Qwen2.50.5B": "Qwen/Qwen2.5-0.5B", "Qwen2.51.5B": "Qwen/Qwen2.5-1.5B",
    "Qwen2.53B": "Qwen/Qwen2.5-3B", "Qwen2.57B": "Qwen/Qwen2.5-7B",
    "Llama3.21B": "meta-llama/Llama-3.2-1B", "Llama3.23B": "meta-llama/Llama-3.2-3B",
}
# Hub commits used for the stored live matrices.
REVISIONS = {
    "gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "pythia410m": "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f",
    "pythia14m": "cf967c0a9a04383db6f7b1108d86b2962634b4ac",
    "pythia1b": "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2",
    "Qwen2.50.5B": "060db6499f32faf8b98477b0a26969ef7d8b9987",
}
REGISTRY_FOLD = 0      # variant 1
QUERY_FOLD = 2         # variant 3
QUERY_VARIANT = 3
PREFERRED_SPLIT = 2
MAX_EXAMPLES = 16
BEHAVIOURAL = 0.5      # candidate CNP needed to pass the behavioural gate
CAUSAL = 0.1           # candidate minus empty-circuit CNP needed to pass the causal gate


def registry(model: str, template: str = "./analysis/{model}-k{kstar}_multi/results",
             path_root: str = ".") -> Tuple[List, List[str]]:
    """(registry circuits in task order, tasks with a variant-3 circuit)."""
    data = inventory(results_dir(model, template), path_root)
    candidates = [folds[REGISTRY_FOLD] for task, folds in sorted(data.items()) if REGISTRY_FOLD in folds]
    queries = [task for task, folds in sorted(data.items()) if QUERY_FOLD in folds]
    return candidates, queries


def query_file(model: str, task: str, splits_template: str = "./analysis/{model}/splits_variants") -> Optional[str]:
    """Variant-3 prompt file: split 2 if present, else the lowest split; None if there is none."""
    folder = splits_template.format(model=model)
    preferred = os.path.join(folder, f"{task}_v{QUERY_VARIANT}_s{PREFERRED_SPLIT}.csv")
    if os.path.exists(preferred):
        return preferred
    found = sorted(glob.glob(os.path.join(folder, f"{task}_v{QUERY_VARIANT}_s*.csv")),
                   key=lambda p: int(re.search(r"_s(\d+)\.csv$", p)[1]))
    return found[0] if found else None


def same_word(decoded: str, word: str) -> bool:
    """Whether a decoded answer token spells the stored word. Numbers are
    compared without leading zeros, which a CSV round trip drops: the
    greater-than foil '01' is stored as '1'."""
    decoded, word = decoded.strip(), word.strip()
    if decoded.isdigit() and word.isdigit():
        return int(decoded) == int(word)
    return decoded == word


def select_prompts(path: str, tokenizer, vocab_size: int, max_examples: int = MAX_EXAMPLES):
    """(selected prompts, rejected rows, number of rows) of a prompt file."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    selected, rejected = [], []
    for index, row in enumerate(rows):
        try:
            labels = [int(row["correct_idx"]), int(row["incorrect_idx"])]
            if not all(0 <= v < vocab_size for v in labels) or labels[0] == labels[1]:
                raise ValueError("answer ids outside the vocabulary or equal")
            if not row["clean"].strip() or not row["corrupted"].strip():
                raise ValueError("empty prompt")
            for key, token in zip(("target_word", "incorrect_word"), labels):
                if row.get(key) and not same_word(tokenizer.decode([token]), row[key]):
                    raise ValueError(f"{key} does not decode from {token}")
        except (ValueError, KeyError) as exc:
            rejected.append({"row": index, "reason": str(exc)})
            continue
        selected.append({"row": index, "base_id": row.get("base_id"), "clean": row["clean"],
                         "corrupted": row["corrupted"], "labels": labels})
        if len(selected) == max_examples:
            break
    if not selected:
        raise ValueError(f"no valid prompts in {path}")
    return selected, rejected, len(rows)


def query_files(model: str, tasks: List[str], splits_template: str) -> Tuple[Dict[str, str], List[str]]:
    """({task: prompt file}, tasks without a variant-3 prompt file)."""
    files = {t: query_file(model, t, splits_template) for t in tasks}
    return {t: p for t, p in files.items() if p}, [t for t, p in files.items() if not p]
