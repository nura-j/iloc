"""Containment certificates between clause bodies.

A body G is more general than a body S (every circuit satisfying S satisfies
G) when there is a one-way homomorphism from G's relational atoms into S's
that keeps the head variable fixed, and every numeric bound of G, once its
variables are mapped, is implied by a single bound of S on the same term.
Such a mapping is a certificate. It is sufficient, not complete: a failed
search does not show that G and S are incomparable.

The language is the positive clause language of both pools:

    relational atoms   has_motif, component_ratio, layer_span, size, rel_size,
                       has_skip_connections, has_hub_node, skip_connections,
                       hub_count, edge, type, layer, node,
                       pb_edge, pb_type, pb_distinct, pb_port, pb_dla, pb_role,
                       pb_headtype, pb_readout, pb_strong
    numeric bounds     X op number (op: > >= < =< <=; = and == give two bounds),
                       pb_depth_ge/le(U, d), pb_gap_ge/le(U, V, g)

Disequalities and comparisons between two variables are outside the
language and raise ValueError. Thresholds are compared as exact decimals.
"""

import re
from decimal import Decimal
from itertools import product
from typing import Dict, List, Optional, Sequence, Tuple

ARITY = {
    # Pool A
    "has_motif": 2, "component_ratio": 3, "layer_span": 3, "size": 2, "rel_size": 2,
    "has_skip_connections": 1, "has_hub_node": 1, "skip_connections": 2, "hub_count": 2,
    "edge": 3, "type": 2, "layer": 2, "node": 2,
    # Pool B
    "pb_edge": 3, "pb_type": 2, "pb_distinct": 2, "pb_port": 3, "pb_dla": 2, "pb_role": 2,
    "pb_headtype": 2, "pb_readout": 1, "pb_strong": 2,
    "pb_depth_ge": 2, "pb_depth_le": 2, "pb_gap_ge": 3, "pb_gap_le": 3,
}
BOUND_ATOMS = ("pb_depth_ge", "pb_depth_le", "pb_gap_ge", "pb_gap_le")
HEAD_VARIABLE = "C"

Atom = Tuple[str, Tuple[str, ...]]
Bound = Tuple[Tuple[str, ...], str, Decimal]     # (term, op, threshold)
Body = Tuple[Tuple[Atom, ...], Tuple[Bound, ...], str]   # atoms, bounds, head variable

_VAR = re.compile(r"[A-Z][A-Za-z0-9_]*")
_TERM = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
_FLIP = {">": "<", ">=": "<=", "<": ">", "<=": ">="}


def is_variable(term: str) -> bool:
    return bool(_VAR.fullmatch(term))


def split_clause(text: str) -> Tuple[str, str]:
    """(head variable, body) of 'head(C) :- body.' or of a bare body."""
    text = text.strip()
    if ":-" in text:
        head, body = text.split(":-", 1)
        m = re.fullmatch(r"\s*[a-z]\w*\(\s*([A-Z]\w*)\s*\)\s*", head)
        if not m:
            raise ValueError("Unsupported head: " + head.strip())
        return m[1], body.strip()
    return HEAD_VARIABLE, text


def parse(text: str, arity: Optional[Dict[str, int]] = None) -> Body:
    """Relational atoms and numeric bounds of a clause or body, in body order.
    arity replaces the predicate table (ARITY) when given."""
    arity = ARITY if arity is None else arity
    head, body = split_clause(text)
    body = body.strip()
    if body.endswith("."):
        body = body[:-1]
    atoms: List[Atom] = []
    bounds: List[Bound] = []
    for part in re.split(r",\s*(?![^()]*\))", body):
        part = part.strip()
        c = re.fullmatch(rf"(\w+|{_NUMBER})\s*(>=|=<|<=|=>|==|=|>|<|!=|\\=)\s*(\w+|{_NUMBER})", part)
        if c:
            left, op, right = c[1], c[2].replace("=<", "<=").replace("=>", ">="), c[3]
            if op in ("!=", "\\="):
                raise ValueError("Disequalities are outside the certificate language: " + part)
            if is_variable(left) and re.fullmatch(_NUMBER, right):
                var, value = left, right
            elif is_variable(right) and re.fullmatch(_NUMBER, left):
                var, value, op = right, left, _FLIP.get(op, op)
            else:
                raise ValueError("Comparisons must be between a variable and a number: " + part)
            if op in ("=", "=="):
                bounds += [(("value", var), ">=", Decimal(value)), (("value", var), "<=", Decimal(value))]
            else:
                bounds.append((("value", var), op, Decimal(value)))
            continue
        m = re.fullmatch(r"([a-z][a-z0-9_]*)\(([^()]*)\)", part)
        if not m:
            raise ValueError("Unsupported syntax: " + part)
        name, args = m[1], tuple(x.strip() for x in m[2].split(","))
        if name not in arity or len(args) != arity[name]:
            raise ValueError("Unsupported predicate: " + part)
        if name in BOUND_ATOMS:
            term = ("depth", args[0]) if name.startswith("pb_depth_") else ("gap", *args[:2])
            if not all(is_variable(x) for x in term[1:]) or not re.fullmatch(_NUMBER, args[-1]):
                raise ValueError("Unsupported bound: " + part)
            bounds.append((term, ">=" if name.endswith("_ge") else "<=", Decimal(args[-1])))
        else:
            if not all(_TERM.fullmatch(x) for x in args):
                raise ValueError("Unsupported term: " + part)
            atoms.append((name, args))
    bound_vars = {a for _, args in atoms for a in args if is_variable(a)}
    if any(x not in bound_vars for term, _, _ in bounds for x in term[1:]):
        raise ValueError("Unbound numeric variable in: " + text)
    return tuple(atoms), tuple(bounds), head


def implies(specific_op: str, specific_value: Decimal, general_op: str, general_value: Decimal) -> bool:
    """Whether x specific_op specific_value implies x general_op general_value for every real x."""
    if specific_op in (">", ">=") and general_op in (">", ">="):
        return specific_value > general_value or (
            specific_value == general_value and (specific_op == ">" or general_op == ">="))
    if specific_op in ("<", "<=") and general_op in ("<", "<="):
        return specific_value < general_value or (
            specific_value == general_value and (specific_op == "<" or general_op == "<="))
    return False


def _extend(general_args, specific_args, mapping):
    new = dict(mapping)
    for g, s in zip(general_args, specific_args):
        if is_variable(g):
            if g in new and new[g] != s:
                return None
            new[g] = s
        elif g != s:
            return None
    return new


def certify(general: Body, specific: Body) -> Optional[Dict]:
    """A certificate that general contains specific, or None.

    The certificate is {'substitution': {general variable: specific term},
    'bound_support_indices': [index into specific's bounds, one per general
    bound]}. The search is depth-first, most constrained atom first, and the
    first certificate found is returned.
    """
    general_atoms, general_bounds, general_head = general
    specific_atoms, specific_bounds, specific_head = specific
    options = [[a for a in specific_atoms if a[0] == name] for name, _ in general_atoms]
    if any(not x for x in options):
        return None
    order = sorted(range(len(general_atoms)), key=lambda i: len(options[i]))

    def visit(k, mapping):
        if k == len(order):
            supports = []
            for term, op, value in general_bounds:
                mapped = (term[0], *(mapping[x] for x in term[1:]))
                hits = [j for j, (st, so, sv) in enumerate(specific_bounds)
                        if st == mapped and implies(so, sv, op, value)]
                if not hits:
                    return None
                supports.append(hits[0])
            return {"substitution": mapping, "bound_support_indices": supports}
        i = order[k]
        for _, args in options[i]:
            new = _extend(general_atoms[i][1], args, mapping)
            if new is not None:
                found = visit(k + 1, new)
                if found is not None:
                    return found
        return None

    return visit(0, {general_head: specific_head})


def contains(general: str, specific: str, arity: Optional[Dict[str, int]] = None) -> bool:
    """Whether a certificate shows that general contains specific."""
    return certify(parse(general, arity), parse(specific, arity)) is not None


REGRESSIONS: Sequence[Tuple[str, str, bool]] = (
    ("p(X), q(X).", "p(Y), q(Z).", False),
    ("p(X), q(Y).", "p(Z), q(Z).", True),
    ("r(C, X), p(X).", "r(D, Y), p(Y).", False),
    ("r(C, X), p(X).", "r(C, Y), p(Y).", True),
    ("component_ratio(C, attention, R), R > 0.63.",
     "component_ratio(C, attention, S), S > 0.35, size(C, N), N < 36.", False),
    ("component_ratio(C, attention, R), R > 0.35.", "component_ratio(C, attention, S), S > 0.63.", True),
    ("size(C, N), N < 36.", "size(C, M), M < 42.", False),
    ("size(C, N), N < 42.", "size(C, M), M < 36.", True),
    ("size(C, N), N > 3.", "size(C, M), M >= 3.", False),
    ("size(C, N), N >= 3.", "size(C, M), M > 3.", True),
    ("size(C, N), N >= 3.", "size(C, M), 3 < M.", True),
    ("size(C, N), N >= 3.", "size(C, M), M = 3.", True),
    ("pb_edge(C, U, V), pb_depth_ge(U, 0.5).",
     "pb_edge(C, X, Y), pb_depth_ge(X, 0.75), pb_type(Y, attn).", True),
    ("pb_edge(C, U, V), pb_gap_ge(U, V, 0.5).", "pb_edge(C, X, Y), pb_gap_ge(Y, X, 0.75).", False),
    ("pb_edge(C, U, V), pb_role(V, subject).", "pb_edge(C, X, Y), pb_role(Y, object).", False),
    ("arch_a(C) :- pb_edge(C, U, V).", "arch_b(D) :- pb_edge(D, X, Y), pb_dla(Y, pos).", True),
)

# p, q and r are only used by the regression checks.
_TEST_ARITY = {"p": 1, "q": 1, "r": 2}


def self_test() -> Dict:
    """Run the regression pairs and check implies() against sampled reals."""
    arity = {**ARITY, **_TEST_ARITY}
    for general, specific, expected in REGRESSIONS:
        got = contains(general, specific, arity)
        if got != expected:
            raise AssertionError(f"certificate regression: {general} / {specific}: {got}")
    ops = (">", ">=", "<", "<=")
    holds = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
             "<": lambda a, b: a < b, "<=": lambda a, b: a <= b}
    thresholds = [Decimal(x) for x in ("-1", "0", ".5", "1")]
    points = [Decimal(x) for x in ("-2", "-1", "-.5", "0", ".25", ".5", ".75", "1", "2")]
    tested = 0
    for so, go, sv, gv in product(ops, ops, thresholds, thresholds):
        if implies(so, sv, go, gv):
            for x in points:
                if holds[so](x, sv) and not holds[go](x, gv):
                    raise AssertionError(f"implies({so} {sv}, {go} {gv}) fails at {x}")
                tested += 1
    return {"regressions": [{"general": g, "specific": s, "expected": e} for g, s, e in REGRESSIONS],
            "numeric_implication_checks": tested}
