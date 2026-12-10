"""Learning one architectural signature per task from labelled circuits.

Pool A and Pool B propose candidate clauses from the training circuits of a
task (positives) and of the other tasks (negatives). Each pool's clause is
the one with the highest training F1, ties going to the shorter clause and
then to the clause text; A+B takes the better of the two the same way, or,
with config.selection='validation', the pool whose clauses do better on
held-out groups of the training circuits (models when there are several,
prompt variants otherwise).
"""

import re

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .clauses import evaluate_pool_a, rule_length
from .config import ILPConfig
from .pool_a import generate_pool_a
from .pool_b import find_witness, generate_pool_b, is_pool_b, parse
from .records import CircuitExample

EMPTY_CLAUSE = "arch_empty(C) :- size(C,N), N < 0."


def covers(clause: str, example: CircuitExample) -> bool:
    """Whether the circuit satisfies the clause (it is in the clause's class)."""
    if is_pool_b(clause):
        return find_witness(parse(clause), example.graph) is not None
    return evaluate_pool_a(clause, example.features, example.raw)


def witness(clause: str, example: CircuitExample) -> Optional[Dict[str, str]]:
    """Components that satisfy a Pool B clause ({variable: node}); {} for a
    satisfied Pool A clause; None if the circuit does not satisfy it."""
    if is_pool_b(clause):
        return find_witness(parse(clause), example.graph)
    return {} if covers(clause, example) else None


def coverage(clause: str, examples: Sequence[CircuitExample]) -> np.ndarray:
    return np.array([covers(clause, e) for e in examples], dtype=bool)


def f1_counts(truth, predicted) -> Dict[str, float]:
    y, p = np.asarray(truth, dtype=bool), np.asarray(predicted, dtype=bool)
    tp, fp = int(np.sum(y & p)), int(np.sum(~y & p))
    fn, tn = int(np.sum(y & ~p)), int(np.sum(~y & ~p))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0}


_MODEL_DIR = re.compile(r"([^/\\]+)-k\d+_multi")


def group_key(example: CircuitExample):
    """(model folder, prompt variant) of a circuit."""
    m = _MODEL_DIR.search(example.path or "")
    return (m[1] if m else "", example.variant)


@dataclass
class LearnedClause:
    clause: str
    pool: str
    train_f1: float
    length: int

    def to_dict(self) -> Dict:
        return asdict(self)


def select(candidates: Sequence[str], pool: str, examples: Sequence[CircuitExample],
           truth) -> LearnedClause:
    """Candidate with the best training F1, then the fewest atoms, then the smallest text."""
    best = None
    for clause in candidates:
        f1 = f1_counts(truth, coverage(clause, examples))["f1"]
        key = (-f1, rule_length(clause), clause, pool)
        if best is None or key < best[0]:
            best = (key, LearnedClause(clause, pool, f1, rule_length(clause)))
    return best[1] if best else LearnedClause(EMPTY_CLAUSE, "empty", 0.0, 2)


def better(a: LearnedClause, b: LearnedClause) -> LearnedClause:
    return min((a, b), key=lambda r: (-r.train_f1, r.length, r.clause, r.pool))


@dataclass
class Signature:
    """The learned clauses of one task: Pool A, Pool B and the better of the two."""
    task: str
    A: LearnedClause
    B: LearnedClause
    best: LearnedClause
    candidates_A: List[str] = field(default_factory=list)
    candidates_B: List[str] = field(default_factory=list)
    search: Dict = field(default_factory=dict)   # Pool B search statistics

    def to_dict(self, with_candidates: bool = False) -> Dict:
        out = {"task": self.task, "A": self.A.to_dict(), "B": self.B.to_dict(),
               "A+B": self.best.to_dict(), "n_A": len(self.candidates_A),
               "n_B": len(self.candidates_B), "search": self.search}
        if with_candidates:
            out.update(candidates_A=self.candidates_A, candidates_B=self.candidates_B)
        return out


class SignatureLearner:
    """Learns a task's signature from positive and negative circuits.

    Example:
        learner = SignatureLearner(ILPConfig.paper())
        sig = learner.fit("ioi", positives, negatives)
        sig.best.clause, sig.best.pool, witness(sig.best.clause, circuit)
    """

    def __init__(self, config: Optional[ILPConfig] = None):
        self.config = config or ILPConfig()

    def candidates(self, task: str, positives: Sequence[CircuitExample],
                   negatives: Sequence[CircuitExample], stats: Optional[Dict] = None):
        """(Pool A clauses, Pool B clauses) for a task."""
        pool_a = generate_pool_a(task, [e.features for e in positives],
                                 [e.features for e in negatives], self.config)
        pool_b = generate_pool_b(task, [e.graph for e in positives],
                                 [e.graph for e in negatives], self.config, stats)
        return pool_a, pool_b

    def fit(self, task: str, positives: Sequence[CircuitExample],
            negatives: Sequence[CircuitExample]) -> Signature:
        stats: Dict = {}
        pool_a, pool_b = self.candidates(task, positives, negatives, stats)
        examples = list(positives) + list(negatives)
        truth = [True] * len(positives) + [False] * len(negatives)
        a = select(pool_a, "A", examples, truth)
        b = select(pool_b, "B", examples, truth)
        best = better(a, b)
        if self.config.selection == "validation":
            scores = self.validate(task, positives, negatives)
            stats["validation"] = scores
            if scores["folds"]:
                best = a if (scores["A"], -a.length) >= (scores["B"], -b.length) else b
        return Signature(task, a, b, best, pool_a, pool_b, stats)

    def validate(self, task: str, positives: Sequence[CircuitExample],
                 negatives: Sequence[CircuitExample]) -> Dict:
        """Pooled held-out F1 of the Pool A and Pool B clauses learned with one group of
        training circuits left out at a time (config.validation_folds folds of groups)."""
        examples = list(positives) + list(negatives)
        truth = np.array([True] * len(positives) + [False] * len(negatives))
        keys = [group_key(e) for e in examples]
        if len({k[0] for k in keys}) > 1:
            keys = [k[0] for k in keys]                  # models
        else:
            keys = [k[1] for k in keys]                  # prompt variants
        groups = sorted(set(keys))
        fold_of = {g: i % self.config.validation_folds for i, g in enumerate(groups)}
        counts = {"A": np.zeros(3), "B": np.zeros(3)}
        used = 0
        for fold in sorted(set(fold_of.values())):
            held = np.array([fold_of[k] == fold for k in keys])
            tr_pos = [e for e, h, y in zip(examples, held, truth) if not h and y]
            tr_neg = [e for e, h, y in zip(examples, held, truth) if not h and not y]
            if not tr_pos or not held.any() or held.all():
                continue
            used += 1
            pool_a, pool_b = self.candidates(task, tr_pos, tr_neg)
            inner = tr_pos + tr_neg
            inner_truth = [True] * len(tr_pos) + [False] * len(tr_neg)
            test = [e for e, h in zip(examples, held) if h]
            for name, pool in (("A", pool_a), ("B", pool_b)):
                clause = select(pool, name, inner, inner_truth).clause
                c = f1_counts(truth[held], coverage(clause, test))
                counts[name] += (c["tp"], c["fp"], c["fn"])
        f1 = {k: (2 * v[0] / (2 * v[0] + v[1] + v[2]) if 2 * v[0] + v[1] + v[2] else 0.0) for k, v in counts.items()}
        return {"A": f1["A"], "B": f1["B"], "folds": used}
