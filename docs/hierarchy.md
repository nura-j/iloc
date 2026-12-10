# Hierarchy of architectural signatures

`hierarchy` orders learned clauses by containment: a clause G is more general than a clause S when every circuit that satisfies S also satisfies G. The order is built from certificates, which are checked syntactic proofs of containment, and the circuits give witnesses that a step is strict. An independent checker re-verifies every certificate and re-evaluates a chain on the stored circuits.

## Concepts

**Clause bank.** The bank is the set of distinct clause bodies (heads removed) that the ILP learned in one fold, from Pool A and Pool B, over all models and tasks. Bodies are sorted, and a body's id is its position in that order. `origins` records every model, task and pool that learned each body.

**Activation table.** For each circuit (by default the variant-1, split-0 circuit of every task of every model, at k*), the table records which bodies the circuit satisfies, evaluated with `ilp.learner.covers`.

**Certificate.** A certificate maps the general body's relational atoms one-way into the specific body's atoms, with the head variable `C` fixed. It also shows that each numeric bound of the general body is implied by one bound of the specific body on the same mapped term. For example, `R > 0.35` is implied by `S > 0.63` once `R` is mapped to `S`, and `pb_depth_ge(U, 0.5)` by `pb_depth_ge(X, 0.75)`. Thresholds are compared as exact decimals. Certificates are sound: a certified pair always holds. They are not complete: a failed search does not show that two clauses are incomparable.

| Language | Atoms |
| --- | --- |
| Pool A | `has_motif`, `component_ratio`, `layer_span`, `size`, `rel_size`, `has_skip_connections`, `has_hub_node`, `skip_connections`, `hub_count`, `edge`, `type`, `layer`, `node`; comparisons `X op number` |
| Pool B | `pb_edge`, `pb_type`, `pb_distinct`, `pb_port`, `pb_dla`, `pb_role`; bounds `pb_depth_ge/le`, `pb_gap_ge/le` |

Disequalities and comparisons between two variables are outside the language and raise an error.

**Order.** The order is the reflexive, transitive closure of the certified pairs. A certified pair is checked against the table: a circuit that satisfies the specific body but not the general one is an error. The strongly connected components are equivalence groups, and the transitive reduction of the group graph is the Hasse diagram. A pair is **strict** when some circuit satisfies the general body but not the specific one; those circuits are its strictness witnesses. `pool_b_longest_witnessed_chain` is the longest chain of strict steps between Pool B bodies.

## Building the order

```bash
python -m hierarchy.scripts.build_hierarchy --rules path/to/ablation_rules.json
```

| Argument | Purpose |
| --- | --- |
| `--rules` | One or more rules files: the list format (`model`, `task`, `fold`, `methods`) of the paper and of `learning.scripts.compare_learners` (`<out_dir>/<model>/rules.json`), or `ilp.scripts.evaluate_heldout` outputs (`heldout_<preset>.json`). |
| `--fold` | Fold of the list format, or held-out variant of the `evaluate_heldout` format. Default: the last. |
| `--pools` | Pools whose clauses enter the bank (default `A B`). |
| `--activations` | Use an existing activation table instead of evaluating the bodies. |
| `--root` | Folder that the circuit paths are relative to (default `.`). |
| `--results_template` | Circuit folder, default `analysis/{model}-k{kstar}_multi/results`. |
| `--models` | Models whose circuits form the table (default: the models of the rules). |
| `--variant`, `--split` | Which circuit of each task (default 1 and 0). |
| `--table_out`, `--out` | Activation table and order, default `analysis/hierarchy/clause_activations.json` and `order_results.json`. |

The circuits are read with the ILP settings the rules were learned with (`ilp.config.rules_config`: the file's configuration, or the preset of its items; files with neither are the paper's), and rules files learned with different settings are refused. With the improved settings the input node is typed `input`; the table and the order record this as `input_type`, and the verification reads the circuits the same way.

Certificates cover clauses without negation: bodies with a negated pattern or motif (rules learned with `--negation`, see [ilp](ilp.md#settings)) are left out of the bank, and `build_hierarchy` reports how many; an activation table that contains such bodies is refused.

Bodies with `pb_dla` or `pb_role` need the circuits' CFS. The script stops on them; build their table from `ilp.records.load_examples` with `config.functional`.

## Verifying a chain

```bash
python -m hierarchy.scripts.verify_hierarchy --chain 189 137 155
```

First, every stored certificate is re-checked with a separate decoder. The check confirms that the substitution maps each general atom onto a specific atom and that each supporting bound implies its general bound. It also confirms that coverage is nested and that the strictness witnesses are exactly the difference in coverage.

Then each body of the chain is evaluated afresh on every circuit, without the ILP evaluator. The checker joins the body's edges over the stored edges in sorted order and compares relative depths `layer / n_layers` as exact fractions. Each result must agree with the stored coverage. The report gives, for every circuit, the first witness of each body and its depths, and for every step a circuit that separates it. `--chain` defaults to the order's longest strict Pool B chain. The fresh evaluator covers the structural Pool B atoms (`pb_edge`, `pb_type`, `pb_distinct`, `pb_port` and the depth and gap bounds).

## Python API

```python
import json
from hierarchy import build_order, chain, contains, verify

contains("pb_edge(C, U, V).", "pb_edge(C, X, Y), pb_type(X, attn).")        # True

table = json.load(open("analysis/hierarchy/clause_activations.json"))
order = build_order(table["bodies"], table["values"], table["origins"], table["paths"])
order["summary"]
chain(order, [189, 137, 155])["coverage"]                                    # [115, 45, 16]
report = verify(order, [189, 137, 155], root=".")
```

`hierarchy.bank` builds tables: `collect_bodies(rule_sets, fold, pools)`, `circuit_paths(root, models, template)` and `activation_table(root, paths, bodies, origins)`. `hierarchy.verify.exact_witness(body, circuit_structure(record))` evaluates a single body on a single record.

## Reproducing the paper

The stored ablation rules are read with the paper's settings. The paper's bank is fold 2 of them (Pool A and Pool B, 12 models). Its table covers the 115 variant-1, split-0 circuits at k*. Both steps reproduce the stored files exactly: the 194 bodies, their origins, all 115 × 194 activations, and `order_results.json`, including every certificate, group and reduced edge.

| Quantity | Value |
| --- | --- |
| Bodies / Pool B bodies | 194 / 85 |
| Circuits | 115 |
| Direct non-reflexive certificates | 697 |
| Strict pairs (with witnesses) | 659 |
| Strict pairs between Pool B bodies | 134 |
| Equivalence groups (mutual) | 194 (0) |
| Hasse edges | 249 |
| Pairs left unresolved | 18,024 |

The paper's chain H1 → H2 → H3 is bodies 189 → 137 → 155. Body 137 was learned for GPT-2 Location and body 155 for GPT-2 Goal.

| | Body | Circuits |
| --- | --- | --- |
| H1 | `pb_edge(C, V0, V1).` | 115 |
| H2 | `pb_depth_ge(V0, 0.25), pb_depth_ge(V1, 0.75), pb_depth_le(V2, 0.75), pb_edge(C, V0, V1), pb_edge(C, V1, V2), pb_type(V0, attn).` | 45 |
| H3 | `pb_depth_ge(V0, 0.5), pb_depth_ge(V1, 0.75), pb_depth_le(V0, 0.5), pb_depth_le(V2, 0.75), pb_edge(C, V0, V1), pb_edge(C, V1, V2), pb_type(V0, attn).` | 16 |

Llama-3.2-1B Goal satisfies H3 with `V0 = a8.h16` (depth 1/2), `V1 = a12.h3` and `V2 = m12` (both 3/4). Llama-3.2-1B Beneficiary satisfies H2 through `a11.h16` at depth 11/16 ≈ 0.69 but not H3, which needs the head at depth exactly 1/2. The verification checks 697 certificates and makes 345 fresh evaluations (115 circuits × 3 bodies), all in agreement.

The stored `verification.json` of the thesis checks a different chain: the longest strict Pool B chain, 189 → 135 → 133 → 132 (115, 46, 32 and 27 circuits). `verify_hierarchy` with no `--chain` reproduces it, with the same witnesses and depths for all 460 evaluations.

`hierarchy/subsumption.py` is an earlier, plain θ-subsumption check without numeric bounds. It is not used by the order.
