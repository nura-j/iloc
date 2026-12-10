"""The discovery tasks and their labels."""

from dataclasses import dataclass, replace
from typing import Iterable, List, Optional, Sequence

SEMANTIC_ROLES = "SemanticRoles"


@dataclass(frozen=True)
class Task:
    """A task and the labels stored with each of its circuits.

    name is the split-file stem (lower-cased) and the record name; for a
    prompt variant it carries the suffix, e.g. 'Goal_v1'.
    """

    name: str
    family: str
    role: str
    operation_type: str
    logical_category: str

    @property
    def key(self) -> str:
        return self.name.lower()

    def variant(self, v: str) -> "Task":
        return replace(self, name=f"{self.name}_{v}")


def _role(name: str) -> Task:
    return Task(name, SEMANTIC_ROLES, name, "binding", "ROLE")


TASKS: List[Task] = [
    Task("IOI", "IOI", "IOI", "selection", "PREDICATE"),
    Task("GreaterThan", "GreaterThan", "GreaterThan", "comparison", "OPERATOR"),
    Task("SVA", "SVA", "SVA", "agreement", "FEATURE"),
    *[_role(r) for r in ("Location", "Time", "Path", "Beneficiary",
                         "Goal", "Instrument", "Source", "Topic")],
]

TASK_NAMES = [t.name for t in TASKS]


def get_task(name: str) -> Task:
    for t in TASKS:
        if t.key == name.lower():
            return t
    raise KeyError(f"unknown task {name!r}; choose from {TASK_NAMES}")


def select_tasks(names: Optional[Iterable[str]] = None,
                 variants: Sequence[str] = ()) -> List[Task]:
    """Tasks by name (all tasks when names is None), expanded to one task per variant."""
    tasks = TASKS if names is None else [get_task(n) for n in names]
    if variants:
        tasks = [t.variant(v) for t in tasks for v in variants]
    return list(tasks)
