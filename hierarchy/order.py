"""The certified containment order over a bank of clause bodies.

Given the bodies and their activation table (which circuits satisfy which
body), every ordered pair is tried for a certificate (certificates.certify).
A certified pair whose coverage contradicts it (a circuit satisfies the
specific body but not the general one) is an error. The order is the
transitive, reflexive closure of the certified pairs; its strongly connected
components are the equivalence groups and the transitive reduction of the
group graph gives the Hasse diagram. A certified pair is strict, with
witnesses, when some circuit satisfies the general body but not the specific
one.
"""

import hashlib
import json
from typing import Dict, List, Optional, Sequence

import networkx as nx
import numpy as np

from .certificates import certify, parse, self_test

SEMANTICS = ("Sufficient positive-body containment with common anchored circuit argument; "
             "exact atoms and single-bound arithmetic implication. "
             "Failed proofs are not logical incomparability.")


def is_pool_b(body: str) -> bool:
    return "pb_" in body


def build_order(bodies: Sequence[str], values, origins: Optional[Dict[str, List]] = None,
                paths: Optional[Sequence[str]] = None, source_sha256: Optional[str] = None,
                input_type: str = "mlp", facts: Optional[Dict] = None) -> Dict:
    """Certificates, closure, groups, reduction and summary of a clause bank.

    values: (circuits x bodies) booleans, values[i][j] whether circuit i
    satisfies body j. Returns a JSON-ready dictionary with 'summary',
    'bodies' (id, body, origins, covered_rows), 'proofs', 'equivalence_groups',
    'reduced_edges' and 'paths'. input_type is the type the circuits' input
    node was read with (ILPConfig.input_type); 'input' is recorded in the
    output so that verification reads the circuits the same way; so are the
    further fact settings in facts (strong_edges, head_type_thresholds).
    """
    tests = self_test()
    bodies = list(bodies)
    n = len(bodies)
    values = np.asarray(values, dtype=bool)
    if values.ndim != 2 or values.shape[1] != n:
        raise ValueError(f"values must be circuits x {n} bodies, got {values.shape}")
    parsed = [parse(b) for b in bodies]
    relation = nx.DiGraph()
    relation.add_nodes_from(range(n))
    proofs = []
    for g in range(n):
        for s in range(n):
            certificate = certify(parsed[g], parsed[s])
            if certificate is None:
                continue
            if np.any(values[:, s] & ~values[:, g]):
                raise AssertionError(f"coverage contradicts certificate {g} -> {s}")
            relation.add_edge(g, s)
            if g != s:
                separating = np.flatnonzero(values[:, g] & ~values[:, s]).tolist()
                proofs.append({"general": g, "specific": s, **certificate,
                               "strict_witness_rows": separating})
    closed = nx.transitive_closure(relation, reflexive=True)
    for g, s in closed.edges:
        if np.any(values[:, s] & ~values[:, g]):
            raise AssertionError(f"coverage contradicts closure {g} -> {s}")
    quotient = nx.condensation(closed)
    reduced = nx.transitive_reduction(quotient)
    groups = {str(k): sorted(v["members"]) for k, v in quotient.nodes(data=True)}
    strict = [p for p in proofs if p["strict_witness_rows"]]
    related = sum(closed.has_edge(i, j) or closed.has_edge(j, i)
                  for i in range(n) for j in range(i + 1, n))
    pool_b = {i for i, b in enumerate(bodies) if is_pool_b(b)}
    pool_b_strict = [p for p in strict if p["general"] in pool_b and p["specific"] in pool_b]
    strict_graph = nx.DiGraph()
    strict_graph.add_nodes_from(pool_b)
    strict_graph.add_edges_from((p["general"], p["specific"]) for p in pool_b_strict)
    longest = nx.dag_longest_path(strict_graph)
    summary = {
        "bodies": n, "graphs": len(values), "pool_b_bodies": len(pool_b),
        "direct_nonreflexive_certificates": len(proofs), "related_unordered_pairs": related,
        "equivalence_groups": len(groups), "mutual_groups": sum(len(v) > 1 for v in groups.values()),
        "reduced_edges": reduced.number_of_edges(), "strict_witness_pairs": len(strict),
        "pool_b_strict_witness_pairs": len(pool_b_strict),
        "pool_b_longest_witnessed_chain": longest, "coverage_violations": 0,
        "unknown_unordered_pairs": n * (n - 1) // 2 - related,
    }
    origins = origins or {}
    out = {"status": "PASS", "semantics": SEMANTICS}
    if source_sha256:
        out["source_sha256"] = source_sha256
    if input_type != "mlp":
        out["input_type"] = input_type
    out.update(facts or {})
    out.update({
        "tests": tests, "summary": summary,
        "bodies": [{"id": i, "body": b, "origins": origins.get(b, []),
                    "covered_rows": np.flatnonzero(values[:, i]).tolist()}
                   for i, b in enumerate(bodies)],
        "proofs": proofs, "equivalence_groups": groups,
        "reduced_edges": [list(e) for e in reduced.edges], "paths": list(paths or []),
    })
    return out


def proof(order: Dict, general: int, specific: int) -> Optional[Dict]:
    """The stored certificate general -> specific, or None."""
    for p in order["proofs"]:
        if p["general"] == general and p["specific"] == specific:
            return p
    return None


def chain(order: Dict, ids: Sequence[int]) -> Dict:
    """Check that ids form a strict chain, most general first: every step has
    a direct certificate and at least one strictness witness.

    Returns the bodies, their coverage counts, and for each step the
    certificate and the separating circuits; raises ValueError otherwise.
    """
    ids = list(ids)
    if len(ids) < 2:
        raise ValueError("a chain needs at least two bodies")
    steps = []
    for g, s in zip(ids, ids[1:]):
        p = proof(order, g, s)
        if p is None:
            raise ValueError(f"no certificate {g} -> {s}")
        if not p["strict_witness_rows"]:
            raise ValueError(f"{g} -> {s} is certified but has no strictness witness")
        steps.append(p)
    bodies = order["bodies"]
    return {"chain": ids, "bodies": [bodies[i]["body"] for i in ids],
            "coverage": [len(bodies[i]["covered_rows"]) for i in ids], "steps": steps}


def write_order(order: Dict, path: str) -> None:
    with open(path, "w") as f:
        f.write(json.dumps(order, indent=2) + "\n")


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
