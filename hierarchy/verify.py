"""Independent checks of a containment order and of chains in it.

check_certificates re-reads every body with its own decoder and checks each
stored certificate: the substitution maps every relational atom of the
general body onto an atom of the specific body, each general bound is
implied by its supporting specific bound (tested at both thresholds, between
them and beyond them, where the truth of a single bound cannot change), the
specific coverage is a subset of the general coverage, and the strictness
witnesses are exactly the difference.

exact_witness evaluates a structural Pool B body on a stored circuit
without the ILP evaluator: it joins the body's edges over the stored edges
in sorted order and compares relative depths as exact fractions. It covers
pb_edge, pb_type, pb_distinct, pb_port and the depth and gap bounds; bodies
with pb_dla or pb_role need a circuit's CFS and raise ValueError.
verify_chain re-runs it for each body of a chain on every circuit and checks
the result against the stored coverage.
"""

import hashlib
import json
import os
import re
from decimal import Decimal
from fractions import Fraction
from typing import Dict, List, Optional, Sequence

_PORT = re.compile(r"<([qkv])>$")
_BOUNDS = ("pb_depth_ge", "pb_depth_le", "pb_gap_ge", "pb_gap_le")


def _decode(body: str):
    atoms, bounds = [], []
    if ":-" in body:
        body = body.split(":-", 1)[1]
    for part in re.split(r",\s*(?![^()]*\))", body.strip().rstrip(".")):
        part = part.strip()
        if "(" in part:
            name, rest = part.split("(", 1)
            args = tuple(x.strip() for x in rest[:-1].split(","))
            if name in _BOUNDS:
                key = ("depth", args[0]) if name.startswith("pb_depth") else ("gap", *args[:2])
                bounds.append((key, ">=" if name.endswith("ge") else "<=", Decimal(args[-1])))
            else:
                atoms.append((name, args))
            continue
        left, op, right = re.fullmatch(r"(\S+?)\s*(>=|=<|<=|=>|==|=|>|<)\s*(\S+)", part).groups()
        op = {"=<": "<=", "=>": ">="}.get(op, op)
        if left[0].isupper():
            var, value = left, right
        else:
            var, value = right, left
            op = {">": "<", ">=": "<=", "<": ">", "<=": ">="}.get(op, op)
        if op in ("=", "=="):
            bounds += [(("value", var), ">=", Decimal(value)), (("value", var), "<=", Decimal(value))]
        else:
            bounds.append((("value", var), op, Decimal(value)))
    return atoms, bounds


def _holds(x, op, k):
    if op == ">":
        return x > k
    if op == ">=":
        return x >= k
    if op == "<":
        return x < k
    if op == "<=":
        return x <= k
    raise ValueError(op)


def _head(text: str) -> str:
    if ":-" in text:
        return re.search(r"\(\s*([A-Z]\w*)\s*\)", text.split(":-", 1)[0])[1]
    return "C"


def check_certificates(order: Dict) -> int:
    """Re-check every stored certificate; returns how many were checked."""
    bodies = [b["body"] for b in order["bodies"]]
    decoded = [_decode(b) for b in bodies]
    covered = [set(b["covered_rows"]) for b in order["bodies"]]
    checked = 0
    for proof in order["proofs"]:
        g, s = proof["general"], proof["specific"]
        general_atoms, general_bounds = decoded[g]
        specific_atoms, specific_bounds = decoded[s]
        mapping = proof["substitution"]
        if mapping.get(_head(bodies[g])) != _head(bodies[s]):
            raise AssertionError(f"{g} -> {s}: head variable not fixed")
        rename = lambda t: mapping[t] if t[0].isupper() else t
        for name, args in general_atoms:
            if (name, tuple(map(rename, args))) not in specific_atoms:
                raise AssertionError(f"{g} -> {s}: {name}{args} has no image")
        if len(general_bounds) != len(proof["bound_support_indices"]):
            raise AssertionError(f"{g} -> {s}: one support per general bound expected")
        for (key, op, t), j in zip(general_bounds, proof["bound_support_indices"]):
            skey, sop, st = specific_bounds[j]
            if skey != (key[0], *(rename(x) for x in key[1:])):
                raise AssertionError(f"{g} -> {s}: bound {key} supported by {skey}")
            points = {t, st, min(t, st) - 1, max(t, st) + 1, (t + st) / 2}
            if any(_holds(x, sop, st) and not _holds(x, op, t) for x in points):
                raise AssertionError(f"{g} -> {s}: {sop} {st} does not imply {op} {t}")
        if not covered[s] <= covered[g]:
            raise AssertionError(f"{g} -> {s}: coverage not nested")
        if set(proof["strict_witness_rows"]) != covered[g] - covered[s]:
            raise AssertionError(f"{g} -> {s}: strictness witnesses differ")
        checked += 1
    return checked


def circuit_structure(record: Dict, input_type: str = "mlp", strong_fraction: float = 0.0,
                      head_types: Optional[Dict[str, List[str]]] = None) -> Dict:
    """Stored nodes (the input node typed input_type), exact relative depths, edges between
    stored nodes, ports, the nodes with an edge into the readout, the strongest
    strong_fraction of the edges (when > 0) and the head types (when given)."""
    g = record["layer1"]["circuit"]
    n_layers = g["n_layers"]
    nodes = {str(n["name"]): ({**n, "type": input_type} if n["name"] == "input" else n) for n in g["nodes"]}
    depth = {name: Fraction(n["layer"], n_layers) for name, n in nodes.items()
             if isinstance(n.get("layer"), int) and 0 <= n["layer"] < n_layers}
    edges = sorted({(str(e["source"]), str(e["target"])) for e in g["edges"]
                    if str(e["source"]) in nodes and str(e["target"]) in nodes})
    ports = set()
    for e in g["edges"]:
        m = _PORT.search(str(e.get("name", "")))
        if m and str(e["source"]) in nodes and str(e["target"]) in nodes:
            ports.add((str(e["source"]), str(e["target"]), m[1]))
    readout = {str(e["source"]) for e in g["edges"] if str(e["source"]) in nodes and str(e["target"]) not in nodes}
    strong = None
    if strong_fraction > 0:
        best = {}
        for e in g["edges"]:
            key = (str(e["source"]), str(e["target"]))
            if key[0] in nodes and key[1] in nodes:
                best[key] = max(best.get(key, Fraction(0)), abs(Fraction(str(e.get("score", 0)))))
        ranked = sorted(best, key=lambda k: (-best[k], k))
        strong = set(ranked[:max(1, -(-len(ranked) * Fraction(str(strong_fraction)) // 1))])
    return {"nodes": nodes, "depth": depth, "edges": edges, "ports": ports, "readout": readout,
            "strong": strong, "head_types": head_types}


def exact_witness(body: str, structure: Dict) -> Optional[Dict[str, str]]:
    """First assignment (in sorted edge order) satisfying a structural Pool B body, or None."""
    edge_atoms, checks = [], []
    if ":-" in body:
        body = body.split(":-", 1)[1]
    for part in re.split(r",\s*(?![^()]*\))", body.strip().rstrip(".")):
        name, rest = part.strip().split("(", 1)
        args = [x.strip() for x in rest[:-1].split(",")]
        if name == "pb_edge":
            edge_atoms.append((args[1], args[2]))
        elif name in ("pb_type", "pb_distinct", "pb_port", "pb_readout", "pb_strong", "pb_headtype") + _BOUNDS:
            checks.append((name, args))
        else:
            raise ValueError(f"exact_witness does not evaluate {name}")
    if not edge_atoms:
        raise ValueError("a Pool B body needs at least one pb_edge")
    nodes, depth, ports = structure["nodes"], structure["depth"], structure["ports"]
    out: Dict[str, List[str]] = {}
    for u, v in structure["edges"]:
        out.setdefault(u, []).append(v)

    def true(name, args, a):
        if any(x[0].isupper() and x not in a for x in args):
            return True          # decided once every variable is assigned
        if name == "pb_type":
            return nodes[a[args[0]]].get("type") == args[1]
        if name == "pb_distinct":
            return a[args[0]] != a[args[1]]
        if name == "pb_port":
            return (a[args[0]], a[args[1]], args[2]) in ports
        if name == "pb_readout":
            return a[args[0]] in structure["readout"]
        if name == "pb_strong":
            if structure.get("strong") is None:
                raise ValueError("pb_strong needs the strong-edge fraction")
            return (a[args[0]], a[args[1]]) in structure["strong"]
        if name == "pb_headtype":
            if structure.get("head_types") is None:
                raise ValueError("pb_headtype needs the model's head types")
            return args[1] in structure["head_types"].get(a[args[0]], ())
        if name.startswith("pb_depth"):
            d = depth.get(a[args[0]])
            if d is None:
                return False
            t = Fraction(args[1])
            return d >= t if name.endswith("ge") else d <= t
        du, dv = depth.get(a[args[0]]), depth.get(a[args[1]])
        if du is None or dv is None:
            return False
        t = Fraction(args[2])
        return dv - du >= t if name.endswith("ge") else dv - du <= t

    def join(k, a):
        if not all(true(name, args, a) for name, args in checks):
            return None
        if k == len(edge_atoms):
            return dict(a)
        x, y = edge_atoms[k]
        if x in a:
            candidates = [(a[x], v) for v in out.get(a[x], [])]
        else:
            candidates = structure["edges"]
        for u, v in candidates:
            if (x in a and a[x] != u) or (y in a and a[y] != v) or (x == y and u != v):
                continue
            b = dict(a)
            b[x], b[y] = u, v
            found = join(k + 1, b)
            if found is not None:
                return found
        return None

    return join(0, {})


def verify_chain(order: Dict, chain: Sequence[int], root: str, head_types_dir: Optional[str] = None) -> Dict:
    """Re-evaluate each body of the chain on every circuit of the order (head_types_dir:
    the head-type files, when the order was built with head types)."""
    bodies = order["bodies"]
    rows, hashes = [], {}
    for row, path in enumerate(order["paths"]):
        with open(os.path.join(root, path), "rb") as f:
            raw = f.read()
        hashes[path] = hashlib.sha256(raw).hexdigest()
        record = json.loads(raw)
        types = None
        if "head_type_thresholds" in order:
            model = re.search(r"([^/\\]+)-k\d+_multi", path)[1]
            with open(os.path.join(head_types_dir or os.path.join(root, "analysis/head_types"), f"{model}.json")) as f:
                scores = json.load(f)
            types = _head_type_map(scores, order["head_type_thresholds"])
        structure = circuit_structure(record, order.get("input_type", "mlp"), order.get("strong_edges", 0.0), types)
        matches = [exact_witness(bodies[i]["body"], structure) for i in chain]
        for i, m in zip(chain, matches):
            if (m is not None) != (row in bodies[i]["covered_rows"]):
                raise AssertionError(f"body {i} on {path}: exact {m is not None}, stored "
                                     f"{row in bodies[i]['covered_rows']}")
        meta = record.get("meta", {})
        rows.append({"row": row, "path": path, "model": meta.get("model_name"), "task": meta.get("role"),
                     "matches": matches,
                     "match_depths": [{v: str(structure["depth"].get(n)) for v, n in m.items()} if m else None
                                      for m in matches]})
    coverage = [sum(r["matches"][j] is not None for r in rows) for j in range(len(chain))]
    strictness = []
    for j in range(len(chain) - 1):
        r = next((r for r in rows if r["matches"][j] and not r["matches"][j + 1]), None)
        if r is None:
            raise AssertionError(f"no circuit separates {chain[j]} from {chain[j + 1]}")
        strictness.append({"general": chain[j], "specific": chain[j + 1], "row": r["row"], "path": r["path"]})
    return {"chain": list(chain), "bodies": [bodies[i]["body"] for i in chain],
            "fresh_graph_clause_evaluations": len(rows) * len(chain), "coverage": coverage,
            "strictness_witnesses": strictness, "source_graph_sha256": hashes, "rows": rows}


def _head_type_map(record: Dict, thresholds) -> Dict[str, List[str]]:
    """Head types from the stored scores, recomputed here with exact comparisons."""
    scores = record["scores"]
    return {f"a{l}.h{h}": [t for t, cut in thresholds if t in scores
                           and Fraction(str(scores[t][l][h])) >= Fraction(str(cut))]
            for l in range(record["meta"]["n_layers"]) for h in range(record["meta"]["n_heads"])}


def verify(order: Dict, chain: Sequence[int], root: str, head_types_dir: Optional[str] = None) -> Dict:
    """check_certificates and verify_chain together."""
    checked = check_certificates(order)
    result = verify_chain(order, chain, root, head_types_dir)
    return {"status": "PASS", "certificates_independently_checked": checked, **result}
