"""Pool B: bounded search for relational clauses over the circuit graph.

The clause language has existential conjunctive semantics over the circuit's
nodes:

    pb_edge(C, U, V)        a stored edge from U to V
    pb_type(U, t)           U is an attention head (attn) or an MLP block (mlp)
    pb_depth_ge(U, d)       relative depth layer/L of U is at least d (also _le)
    pb_gap_ge(U, V, g)      depth(V) - depth(U) is at least g (also _le)
    pb_distinct(U, V)       U and V are different nodes

With ILPConfig(ports=True) or (functional=True) three more atoms are searched:

    pb_port(U, V, p)        an edge from U into input p (q, k or v) of head V
    pb_dla(U, s)            U's direct logit attribution is positive (pos) or
                            negative (neg) with |DLA| >= functional_epsilon
    pb_role(U, r)           U is a profiled head whose attention goes mostly to
                            shared role r (subject, object, verb, function, ...)

With head_types=True, readout=True or strong_edges > 0:

    pb_headtype(U, t)       U is a head of type t (previous_token, induction, ...)
    pb_readout(U)           U has an edge into the logits
    pb_strong(U, V)         the edge U -> V is among the circuit's strongest edges

Different variables may denote the same node unless pb_distinct says
otherwise. Every node variable must occur in an edge. Edges whose ends are
not both stored nodes (the readout) are ignored. Depth predicates need the
model's number of layers (features['model_n_layers']).

The search starts from one edge and refines it one atom at a time (a new
edge, a type, a depth bound, a gap bound or an inequality), keeping a beam of
the best clauses by training F1. Ties prefer fewer false positives, then
fewer atoms, then the canonical form.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import permutations
import math
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from .config import ILPConfig

Atom = Tuple[str, ...]
Pattern = Tuple[Atom, ...]
_VAR = re.compile(r"[A-Z][A-Za-z0-9_]*\Z")
_TYPE = re.compile(r"[a-z][A-Za-z0-9_]*\Z")
_BINARY = {"edge", "gap_ge", "gap_le", "distinct", "port", "strong"}
_ARITY = {"edge": 2, "type": 2, "depth_ge": 2, "depth_le": 2,
          "gap_ge": 3, "gap_le": 3, "distinct": 2, "port": 3, "dla": 2, "role": 2,
          "headtype": 2, "readout": 1, "strong": 2}
_PORTS = ("q", "k", "v")
_SIGNS = ("neg", "pos")
_PORT_NAME = re.compile(r"<([qkv])>$")


def _variables(pattern: Pattern) -> Tuple[str, ...]:
    """The node variables of the pattern's positive atoms (a negated pattern has its own)."""
    return tuple(sorted({v for a in pattern if a[0] != "not"
                         for v in (a[1:3] if a[0] in _BINARY else a[1:2])}))


@lru_cache(maxsize=32768)
def canonical(pattern: Pattern) -> Pattern:
    """The pattern under the variable renaming that sorts first (alpha-equivalence)."""
    best = None
    for order in permutations(_variables(pattern)):
        rename = {v: f"V{i}" for i, v in enumerate(order)}
        atoms = []
        for atom in pattern:
            if atom[0] == "not":
                atoms.append(atom)
                continue
            kind, args = atom[0], list(atom[1:])
            for i in range(2 if kind in _BINARY else 1):
                args[i] = rename[args[i]]
            if kind == "distinct":
                args.sort()
            atoms.append((kind, *args))
        candidate = tuple(sorted(set(atoms)))
        if best is None or candidate < best:
            best = candidate
    return best or ()


def _atom_text(a: Atom) -> str:
    if a[0] == "not":
        return "\\+ (" + ", ".join(_atom_text(b) for b in a[1]) + ")"
    return f"pb_{a[0]}({', '.join((('C',) + a[1:]) if a[0] == 'edge' else a[1:])})"


def to_clause(pattern: Pattern, target: str) -> str:
    """Clause text; the target name only names the head. A negated pattern comes last."""
    head = re.sub(r"[^A-Za-z0-9_]", "_", str(target)) or "target"
    ordered = [a for a in pattern if a[0] != "not"] + [a for a in pattern if a[0] == "not"]
    return f"arch_{head}(C) :- {', '.join(_atom_text(a) for a in ordered)}."


def _split(body: str) -> List[str]:
    """Top-level comma-separated parts of a clause body."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(body):
        depth += (ch == "(") - (ch == ")")
        if depth < 0:
            raise ValueError("Unbalanced clause")
        if ch == "," and depth == 0:
            parts.append(body[start:i])
            start = i + 1
    if depth:
        raise ValueError("Unbalanced clause")
    parts.append(body[start:])
    return parts


def is_pool_b(clause: str) -> bool:
    return re.search(r"\bpb_", clause) is not None


def _parse_atom(part: str, circuit_var: str) -> Atom:
    parsed = re.fullmatch(r"\s*pb_([a-z_]+)\(([^()]*)\)\s*", part)
    if not parsed:
        raise ValueError(f"Unsupported atom in Pool B clause: {part!r}")
    kind, arg_text = parsed.groups()
    args = tuple(a.strip() for a in arg_text.split(","))
    if kind == "edge":
        if not args or args[0] != circuit_var:
            raise ValueError("pb_edge must refer to the head circuit")
        args = args[1:]
    if kind not in _ARITY or len(args) != _ARITY[kind]:
        raise ValueError(f"Unsupported Pool B predicate or arity: {kind}")
    nvars = 2 if kind in _BINARY else 1
    if any(not _VAR.fullmatch(v) for v in args[:nvars]):
        raise ValueError("Pool B node arguments must be variables")
    if circuit_var in args[:nvars]:
        raise ValueError("Circuit and node variables must differ")
    if kind in ("type", "role", "headtype") and not _TYPE.fullmatch(args[1]):
        raise ValueError(f"pb_{kind} needs a lower-case name")
    if kind == "port" and args[2] not in _PORTS:
        raise ValueError("pb_port needs q, k or v")
    if kind == "dla" and args[1] not in _SIGNS:
        raise ValueError("pb_dla needs pos or neg")
    if kind in ("depth_ge", "depth_le", "gap_ge", "gap_le"):
        try:
            value = float(args[-1])
        except ValueError as exc:
            raise ValueError("Pool B bound must be numeric") from exc
        if not math.isfinite(value):
            raise ValueError("Pool B bound must be finite")
    return (kind, *args)


@lru_cache(maxsize=4096)
def parse(clause: str) -> Pattern:
    """Pattern of a Pool B clause; raises ValueError for anything outside the language."""
    match = re.fullmatch(r"\s*[A-Za-z_]\w*\(([A-Z]\w*)\)\s*:-\s*(.*?)\s*\.\s*", clause, re.DOTALL)
    if not match or not is_pool_b(clause):
        raise ValueError("Malformed Pool B clause")
    circuit_var, body = match.groups()
    atoms: List[Atom] = []
    for part in _split(body):
        negated = re.fullmatch(r"\s*\\\+\s*\((.*)\)\s*", part, re.DOTALL)
        if negated:
            inner = tuple(sorted(set(_parse_atom(p, circuit_var) for p in _split(negated[1]))))
            inner_vars = set(_variables(inner))
            if not any(a[0] == "edge" for a in inner) or inner_vars - {v for a in inner if a[0] == "edge"
                                                                         for v in a[1:3]}:
                raise ValueError("Every node variable of a negated pattern must occur in its edge")
            atoms.append(("not", inner))
            continue
        atoms.append(_parse_atom(part, circuit_var))
    negations = [a for a in atoms if a[0] == "not"]
    if len(negations) > 1:
        raise ValueError("At most one negated pattern")
    if negations and set(_variables(negations[0][1])) & set(_variables(tuple(atoms))):
        raise ValueError("A negated pattern must use its own variables")
    pattern = tuple(sorted(set(atoms)))
    bound = {v for a in pattern if a[0] == "edge" for v in a[1:3]}
    if not bound or set(_variables(pattern)) - bound:
        raise ValueError("Every Pool B node variable must occur in an edge")
    return pattern


def circuit_graph(features: Dict[str, Any], raw: Optional[Tuple[List, List]],
                  functional: Optional[Dict[str, Dict]] = None, epsilon: float = 0.05,
                  roles: bool = True, head_types: Optional[Dict[str, List[str]]] = None,
                  strong_fraction: float = 0.0) -> Dict:
    """Nodes, types, stored edges (with the receiving head's input when the
    edge name records it), relative depths, the nodes with an edge into the
    readout and, with the components of a Causal Functional Signature, the
    sign of each component's DLA and each profiled head's dominant shared
    role. head_types ({head name: types}) gives each head's types;
    strong_fraction marks that fraction of the edges between stored nodes
    (by largest |score|, at least one) as strong."""
    nodes, edges = raw if raw is not None else ([], [])
    by_name: Dict[str, Dict] = {}
    for node in nodes:
        name = node.get("name")
        if name is None:
            raise ValueError("circuit nodes need names")
        name = str(name)
        if name in by_name and by_name[name] != node:
            raise ValueError(f"conflicting records for node {name}")
        by_name[name] = node
    pairs = {(str(e.get("source")), str(e.get("target"))) for e in edges
             if str(e.get("source")) in by_name and str(e.get("target")) in by_name}
    ports = set()
    for e in edges:
        s, t = str(e.get("source")), str(e.get("target"))
        m = _PORT_NAME.search(str(e.get("name", "")))
        if m and s in by_name and t in by_name:
            ports.add((s, t, m[1]))
    out = {n: set() for n in by_name}
    inc = {n: set() for n in by_name}
    for s, t in pairs:
        out[s].add(t)
        inc[t].add(s)
    layers = features.get("model_n_layers")
    if isinstance(layers, bool) or not isinstance(layers, (int, float)) \
            or not math.isfinite(layers) or int(layers) != layers or layers <= 0:
        layers = None
    depths = {}
    if layers:
        for name, node in by_name.items():
            layer = node.get("layer")
            if isinstance(layer, (int, float)) and not isinstance(layer, bool) \
                    and math.isfinite(layer) and 0 <= layer < layers:
                depths[name] = layer / layers
    dla, roles = {}, {}
    for name, c in (functional or {}).items():
        if name not in by_name:
            continue
        score = float(c.get("dla_score", 0.0))
        if abs(score) >= epsilon:
            dla[name] = "pos" if score > 0 else "neg"
        profile = c.get("attention_profile") or {}
        if roles and sum(profile.values()) > 0:
            roles[name] = max(profile, key=lambda r: (profile[r], r))
    readout = {str(e.get("source")) for e in edges
               if str(e.get("source")) in by_name and str(e.get("target")) not in by_name}
    strong = set()
    if strong_fraction > 0 and pairs:
        best: Dict[Tuple[str, str], float] = {}
        for e in edges:
            key = (str(e.get("source")), str(e.get("target")))
            if key in pairs:
                best[key] = max(best.get(key, 0.0), abs(float(e.get("score", 0.0))))
        ranked = sorted(best, key=lambda k: (-best[k], k))
        strong = set(ranked[:max(1, math.ceil(Fraction(str(strong_fraction)) * len(ranked)))])
    headtypes = {n: frozenset(head_types.get(n, ())) for n in by_name} if head_types is not None else {}
    return {"nodes": tuple(sorted(by_name)), "types": {n: by_name[n].get("type") for n in by_name},
            "edges": pairs, "out": out, "in": inc, "depths": depths,
            "ports": ports, "dla": dla, "roles": roles, "readout": readout, "strong": strong,
            "headtypes": headtypes}


def find_witness(pattern: Pattern, graph: Dict) -> Optional[Dict[str, str]]:
    """An assignment of the pattern's variables to nodes that satisfies every
    atom, or None. Exact finite-domain search with forward checking. A
    negated pattern fails the clause when the circuit contains it."""
    return next(iter_witnesses(pattern, graph), None)


def iter_witnesses(pattern: Pattern, graph: Dict) -> Iterator[Dict[str, str]]:
    """Every satisfying assignment, in the search order of find_witness (whose
    answer is the first one)."""
    if any(a[0] == "not" for a in pattern):
        if any(find_witness(a[1], graph) is not None for a in pattern if a[0] == "not"):
            return
        pattern = tuple(a for a in pattern if a[0] != "not")
    variables = _variables(pattern)
    domains = {v: set(graph["nodes"]) for v in variables}
    binary = []
    for atom in pattern:
        kind = atom[0]
        if kind in _BINARY:
            binary.append(atom)
            continue
        var = atom[1]
        if kind == "readout":
            domains[var] &= set(graph.get("readout", ()))
            continue
        value = atom[2]
        if kind == "headtype":
            domains[var] &= {n for n in domains[var] if value in graph.get("headtypes", {}).get(n, ())}
        elif kind == "type":
            domains[var] &= {n for n in domains[var] if graph["types"][n] == value}
        elif kind == "dla":
            domains[var] &= {n for n in domains[var] if graph.get("dla", {}).get(n) == value}
        elif kind == "role":
            domains[var] &= {n for n in domains[var] if graph.get("roles", {}).get(n) == value}
        else:
            limit = float(value)
            domains[var] &= {n for n in domains[var] if n in graph["depths"]
                             and (graph["depths"][n] >= limit if kind == "depth_ge"
                                  else graph["depths"][n] <= limit)}
    if any(not values for values in domains.values()):
        return

    def allowed(atom, left, right):
        kind = atom[0]
        if kind == "edge":
            return (left, right) in graph["edges"]
        if kind == "distinct":
            return left != right
        if kind == "port":
            return (left, right, atom[3]) in graph.get("ports", ())
        if kind == "strong":
            return (left, right) in graph.get("strong", ())
        if left not in graph["depths"] or right not in graph["depths"]:
            return False
        gap = graph["depths"][right] - graph["depths"][left]
        return gap >= float(atom[3]) if kind == "gap_ge" else gap <= float(atom[3])

    def narrowed(var, assignment):
        values = domains[var].copy()
        for atom in binary:
            left, right = atom[1:3]
            if left == right == var:
                values = {n for n in values if allowed(atom, n, n)}
            elif left == var and right in assignment:
                other = assignment[right]
                values = values & graph["in"][other] if atom[0] == "edge" else \
                    {n for n in values if allowed(atom, n, other)}
            elif right == var and left in assignment:
                other = assignment[left]
                values = values & graph["out"][other] if atom[0] == "edge" else \
                    {n for n in values if allowed(atom, other, n)}
            if not values:
                break
        return values

    def solve(assignment):
        if len(assignment) == len(variables):
            yield dict(assignment)
            return
        options = [(len(vals), var, vals) for var in variables if var not in assignment
                   for vals in [narrowed(var, assignment)]]
        _, var, values = min(options, key=lambda item: (item[0], item[1]))
        for value in sorted(values):
            assignment[var] = value
            yield from solve(assignment)
            del assignment[var]

    yield from solve({})


def matches(pattern: Pattern, graph: Dict) -> bool:
    return find_witness(pattern, graph) is not None


def _grid(values) -> Tuple[str, ...]:
    return tuple(f"{float(v):g}" for v in values)


def refinements(pattern: Pattern, types: Tuple[str, ...], config: ILPConfig, relative: bool,
                roles: Tuple[str, ...] = (), headtypes: Tuple[str, ...] = ()):
    """Every pattern with one more atom: a new or joining edge (up to max_edges),
    a type, a depth bound, an inequality or a gap bound on an edge; with ports,
    the input of an edge; with functional, a DLA sign or a dominant role; with
    head_types, a head type; with readout, a readout node; with strong_edges,
    a strong edge."""
    variables = _variables(pattern)
    atoms = set(pattern)
    edges = [a for a in pattern if a[0] == "edge"]
    depth_cuts, gap_cuts = _grid(config.depth_grid), _grid(config.gap_grid)
    additions = []
    if len(edges) < config.max_edges:
        fresh = f"V{len(variables)}"
        for var in variables:
            additions.extend([("edge", var, fresh), ("edge", fresh, var)])
        for left in variables:
            for right in variables:
                if left != right:
                    additions.append(("edge", left, right))
    for var in variables:
        if not any(a[0] == "type" and a[1] == var for a in pattern):
            additions.extend(("type", var, kind) for kind in types)
        if relative:
            for kind in ("depth_ge", "depth_le"):
                if not any(a[0] == kind and a[1] == var for a in pattern):
                    additions.extend((kind, var, cut) for cut in depth_cuts)
    for i, left in enumerate(variables):
        for right in variables[i + 1:]:
            additions.append(("distinct", left, right))
    if relative:
        for _, left, right in edges:
            for kind in ("gap_ge", "gap_le"):
                if not any(a[0] == kind and a[1:3] == (left, right) for a in pattern):
                    additions.extend((kind, left, right, cut) for cut in gap_cuts)
    if config.ports:
        for _, left, right in edges:
            if not any(a[0] == "port" and a[1:3] == (left, right) for a in pattern):
                additions.extend(("port", left, right, p) for p in _PORTS)
    if config.functional:
        for var in variables:
            if not any(a[0] == "dla" and a[1] == var for a in pattern):
                additions.extend(("dla", var, sign) for sign in _SIGNS)
            if not any(a[0] == "role" and a[1] == var for a in pattern):
                additions.extend(("role", var, r) for r in roles)
    if config.head_types:
        for var in variables:
            additions.extend(("headtype", var, t) for t in headtypes)
    if config.readout:
        additions.extend(("readout", var) for var in variables)
    if config.strong_edges > 0:
        additions.extend(("strong", left, right) for _, left, right in edges)
    for atom in sorted(set(additions) - atoms):
        yield canonical(tuple(sorted((*pattern, atom))))


class _EdgeTable:
    """The edges of many circuit graphs as flat arrays, to test closed one-edge
    patterns (an edge and constraints on its two ends) on every graph at once.
    Agrees with find_witness on such patterns."""

    def __init__(self, graphs: List[Dict]):
        src, dst, owner = [], [], []
        for i, g in enumerate(graphs):
            for u, v in sorted(g["edges"]):
                src.append((g, u))
                dst.append((g, v))
                owner.append(i)
        self.n_graphs = len(graphs)
        self.owner = np.asarray(owner, dtype=np.int64)
        self.src, self.dst = src, dst
        self.graphs = graphs
        self._masks: Dict[Atom, np.ndarray] = {}
        self._presence: Dict[Tuple[Atom, ...], np.ndarray] = {}

    def _end(self, var: str):
        return self.src if var == "W0" else self.dst

    def mask(self, atom: Atom) -> np.ndarray:
        if atom not in self._masks:
            kind = atom[0]
            if kind in ("port", "strong"):
                key = "ports" if kind == "port" else "strong"
                values = [((u, v, atom[3]) if kind == "port" else (u, v)) in g.get(key, ())
                          for (g, u), (_, v) in zip(self.src, self.dst)]
            else:
                ends = self._end(atom[1])
                if kind == "type":
                    values = [g["types"][n] == atom[2] for g, n in ends]
                elif kind == "headtype":
                    values = [atom[2] in g.get("headtypes", {}).get(n, ()) for g, n in ends]
                elif kind == "readout":
                    values = [n in g.get("readout", ()) for g, n in ends]
                else:
                    limit = float(atom[2])
                    values = [n in g["depths"] and (g["depths"][n] >= limit if kind == "depth_ge"
                                                    else g["depths"][n] <= limit) for g, n in ends]
            self._masks[atom] = np.asarray(values, dtype=bool)
        return self._masks[atom]

    def presence(self, constraints: Tuple[Atom, ...]) -> np.ndarray:
        """Per graph: whether some edge satisfies every constraint."""
        if constraints not in self._presence:
            m = np.ones(len(self.owner), dtype=bool)
            for atom in constraints:
                m &= self.mask(atom)
            self._presence[constraints] = np.bincount(self.owner[m], minlength=self.n_graphs) > 0
        return self._presence[constraints]


def _negation_constraints(types, config: ILPConfig, relative: bool, headtypes) -> List[Atom]:
    out: List[Atom] = [("type", w, t) for w in ("W0", "W1") for t in types]
    if relative:
        out += [(k, w, x) for w in ("W0", "W1") for k in ("depth_ge", "depth_le") for x in _grid(config.depth_grid)]
    if config.ports:
        out += [("port", "W0", "W1", p) for p in _PORTS]
    if config.strong_edges > 0:
        out.append(("strong", "W0", "W1"))
    if config.head_types:
        out += [("headtype", w, h) for w in ("W0", "W1") for h in headtypes]
    if config.readout:
        out += [("readout", w) for w in ("W0", "W1")]
    return out


def _negations(pattern: Pattern, covered: np.ndarray, n_pos: int, table: _EdgeTable,
               constraints: List[Atom], config: ILPConfig):
    """Negated one-edge patterns N for which pattern and not N has a better training F1
    than pattern: a beam search over N's constraints. Yields (rank, pattern + not N)."""
    def rank(cov, length):
        tp, fp = int(cov[:n_pos].sum()), int(cov[n_pos:].sum())
        f1 = 2 * tp / (n_pos + tp + fp) if tp else 0.0
        return (-f1, fp, length)

    base = rank(covered, len(pattern))
    frontier, seen, found = [()], set(), []
    for _ in range(config.negation_literals):
        scored = []
        for parent in frontier:
            for atom in constraints:
                child = tuple(sorted(set(parent + (atom,))))
                if child in seen or len(child) == len(parent):
                    continue
                seen.add(child)
                cov = covered & ~table.presence(child)
                r = rank(cov, len(pattern) + 1 + len(child))
                scored.append((r, child))
                if r[:2] < base[:2]:
                    found.append((r, child))
        frontier = [c for _, c in sorted(scored)[:config.beam_width]]
    for r, child in sorted(found)[:2]:
        yield r, tuple(sorted(pattern + (("not", (("edge", "W0", "W1"),) + child),)))


def generate_pool_b(target: str, positives: List[Dict], negatives: List[Dict],
                    config: Optional[ILPConfig] = None, stats: Optional[Dict] = None) -> List[str]:
    """Up to max_candidates clauses, best training F1 first.

    positives and negatives are circuit graphs (circuit_graph). Depth atoms
    are used only if every training circuit has relative depths. Clauses that
    cover no positive are pruned (adding atoms cannot help them). If `stats`
    is a dict, it receives the number of clauses scored, the number of beam
    levels and whether the evaluation budget ran out.
    """
    config = config or ILPConfig()
    if not positives:
        return []
    graphs = positives + negatives
    types = tuple(sorted({t for g in graphs for t in g["types"].values()
                          if isinstance(t, str) and _TYPE.fullmatch(t)}))
    relative = all(g["depths"] for g in graphs)
    roles = tuple(sorted({r for g in graphs for r in g.get("roles", {}).values()}))
    headtypes = tuple(sorted({t for g in graphs for ts in g.get("headtypes", {}).values() for t in ts}))
    evaluated, scored = set(), {}
    levels, exhausted = 0, False

    def score(pattern):
        tp = sum(matches(pattern, g) for g in positives)
        fp = sum(matches(pattern, g) for g in negatives) if tp else 0
        f1 = 2 * tp / (len(positives) + tp + fp) if tp else 0.0
        return (-f1, fp, len(pattern), pattern)

    frontier = [(("edge", "V0", "V1"),)]
    for _ in range(config.max_literals):
        levels += 1
        current = []
        for pattern in frontier:
            if pattern in evaluated:
                continue
            if len(evaluated) >= config.max_evaluations:
                exhausted = True
                break
            evaluated.add(pattern)
            rank = score(pattern)
            if rank[0] < 0:
                scored[pattern] = rank
                current.append(pattern)
        if not current or len(evaluated) >= config.max_evaluations:
            exhausted = exhausted or len(evaluated) >= config.max_evaluations
            break
        beam = sorted(current, key=lambda p: scored[p])[:config.beam_width]
        # Children are taken round-robin from the beam members, so that each
        # member can refine even if the budget runs out on the next level.
        children = [iter(sorted(set(refinements(p, types, config, relative, roles, headtypes))))
                    for p in beam if len(p) < config.max_literals]
        frontier, seen = [], set()
        while children:
            remaining = []
            for it in children:
                child = next(it, None)
                if child is None:
                    continue
                remaining.append(it)
                if child not in evaluated and child not in seen:
                    seen.add(child)
                    frontier.append(child)
            children = remaining
    negated = 0
    if config.negation and scored:
        table = _EdgeTable(graphs)
        constraints = _negation_constraints(types, config, relative, headtypes)
        for pattern in sorted(scored, key=lambda p: scored[p])[:config.beam_width]:
            covered = np.array([matches(pattern, g) for g in graphs], dtype=bool)
            for (f1, fp, length), full in _negations(pattern, covered, len(positives), table, constraints, config):
                scored[full] = (f1, fp, length, full)
                negated += 1
    if stats is not None:
        stats.update(evaluations=len(evaluated), levels=levels, budget_exhausted=exhausted,
                     scored=len(scored), negated=negated)
    winners = sorted(scored, key=lambda p: scored[p])[:config.max_candidates]
    return [to_clause(p, target) for p in winners]
