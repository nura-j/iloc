# Architectural Signatures (ILP)

This module learns, for each task, a Horn clause that describes what the task's circuits look like structurally, from positive circuits (the task's) and negative circuits (the other tasks'). A learned clause is an executable hypothesis: it can be run on any circuit, returns the components that satisfy it, and can be compared with other clauses.

The module is imported as `ilp`. It reads the circuit records of [discovery](discovery.md).

## Version

`ILPConfig()` is the improved learner (version 1.2): it learns from every prompt split and reads the query, key and value inputs of edges and the input node correctly (see [Settings](#settings)). `ILPConfig.paper()` is the learner of the paper. With the stored paper circuits it gives the same clauses as the paper run for every fold and task, and it does not change between versions. Every file the module writes records `ilp_version` and the full configuration, and the scripts take `--preset improved` (default) or `--preset paper`.

| Version | Changes |
| --- | --- |
| 1.0 | The learner of the paper, in modules, with configurable limits and the witness. |
| 1.1 | Opt-in extensions: more training circuits (`train_splits="all"`), query/key/value inputs of edges (`ports`), facts from the Causal Functional Signature (`functional`); the held-out evaluation `ilp.evaluate`; Prolog export `ilp.prolog`. `paper()` is unchanged. |
| 1.2 | `ILPConfig()` is the improved setting: all splits, ports, the input node as its own type (`input_type`), skip connections between components only (`readout_skips`), constant motifs left out of the Pool A templates (`drop_constant_motifs`). `paper()` is unchanged. |

## Command line

```bash
python -m ilp.scripts.learn_signatures --model pythia1b
python -m ilp.scripts.learn_signatures --model pythia1b --preset paper --variants 1 2
```

The script reads `analysis/<model>-k<k*>_multi/results/` and writes `analysis/<model>-k<k*>_multi/signatures.json` (`signatures_paper.json` with `--preset paper`), with the Pool A, Pool B and A+B clause of every task, the Pool B search statistics, the training circuits and the configuration.

| Argument | Purpose |
| --- | --- |
| `--model` | Model name or folder name. |
| `--kstar` | Edge budget of the circuits (default: the single `<model>-k*_multi` folder). |
| `--preset` | `improved` (default) or `paper`. |
| `--variants` | Prompt variants to learn from (default: all). |
| `--tasks` | Task keys (default: all). |
| `--splits` | Override the preset: `first` (the first split of each variant) or `all`. |
| `--head_types`, `--head_types_dir`, `--head_type_names`, `--readout`, `--strong_edges`, `--negation`, `--selection`, `--min_faithfulness` | The opt-in facts and options (see [Settings](#settings)); the output is `signatures_<preset>.json`. |
| `--results_dir`, `--out` | Input and output paths (`{model}` and `{kstar}` are replaced). |

The held-out evaluation (train on two variants, test on the first split of the third) is also available here, for the Pool A, Pool B and A+B clauses; the controls are in the [learning](learning.md) module.

```bash
python -m ilp.scripts.evaluate_heldout --model pythia1b                     # improved
python -m ilp.scripts.evaluate_heldout --model pythia1b --preset paper      # the paper
python -m ilp.scripts.evaluate_heldout --model pythia1b --preset paper --train_splits all --ports
```

It writes `analysis/<model>-k<k*>_multi/heldout_<name>.json` with the macro-F1 of each pool, per-task counts and every fold (the learned clauses, their training and test counts, the Pool B search statistics). The name is the preset followed by the changed settings, unless `--name` is given.

| Argument | Purpose |
| --- | --- |
| `--preset` | `improved` (default) or `paper`; the flags below change single settings on top of it. |
| `--train_splits` | `first` or `all` splits of the training variants. |
| `--test_splits` | `first` (keeps the test set fixed) or `all`. |
| `--ports`, `--no_ports` | Query/key/value inputs of edges on or off. |
| `--functional`, `--cfs_dir`, `--no_roles` | Facts from each circuit's Causal Functional Signature, read from `<cfs_dir>/<task>_v<i>_s<j>.json`; `--no_roles` keeps the DLA facts only. |
| `--head_types`, `--head_types_dir`, `--head_type_names`, `--readout`, `--strong_edges`, `--negation`, `--selection`, `--min_faithfulness` | The opt-in facts and options (see [Settings](#settings)). |
| `--name` | Name stored with the results. |

## Learning a signature

```python
from ilp import ILPConfig, SignatureLearner, load_examples, witness

data = load_examples("./analysis/pythia1b-k200_multi/results", splits="all")   # {task: {variant: [examples]}}
examples = [e for vs in data.values() for es in vs.values() for e in es]
positives = [e for e in examples if e.task == "ioi"]
negatives = [e for e in examples if e.task != "ioi"]

sig = SignatureLearner(ILPConfig()).fit("ioi", positives, negatives)
sig.best.clause, sig.best.pool, sig.best.train_f1    # the A+B clause
sig.A, sig.B                                         # the best clause of each pool
witness(sig.best.clause, positives[0])               # {"V0": "a10.h7", "V1": "a14.h2", ...}
```

Each pool proposes candidate clauses from the training circuits. A pool's clause is the candidate with the highest training F1; ties go to the clause with fewer atoms, then to the clause text. A+B takes the better of the two clauses in the same way.

`covers(clause, example)` tests membership, `coverage(clause, examples)` gives a boolean array, and `witness` returns the components that satisfy a Pool B clause (`{}` for a satisfied Pool A clause, `None` if the circuit is not in the clause's class). `CircuitExample.from_record(record, task)` turns any circuit record into an example.

## Pool A

Pool A fills fixed templates with thresholds from the positive circuits, and adds one template per discriminative motif:

```
arch_t(C) :- size(C, N), N < max_size + 5.
arch_t(C) :- layer_span(C, Lmin, Lmax), Lmin >= lo - 1, Lmax =< hi + 1, size(C, N), N < ...
arch_t(C) :- layer_span(...), component_ratio(C, attention, R), R > mean_ratio - 0.10.
arch_t(C) :- rel_size(C, S), S =< max_rel_size + 0.05, component_ratio(C, attention, R), R > ...
arch_t(C) :- has_motif(C, m), layer_span(...), component_ratio(...), size(...).    # top 4 motifs
arch_t(C) :- has_motif(C, m), component_ratio(C, attention, R), R > ...           # 2 shared motifs
arch_t(C) :- has_skip_connections(C), size(C, N), N < ...
arch_t(C) :- has_hub_node(C), layer_span(...).
arch_t(C) :- has_motif(C, m1), has_motif(C, m2), layer_span(...), component_ratio(...), size(...).
```

Motifs are ranked by information gain over the training circuits, weighted by the motif's mean edge attribution in the positives (`motif_metric="attr_ig"`; `ig`, `gain_ratio` and `gini_drop` are the alternatives). `evaluate_pool_a(clause, features, raw)` evaluates the language; it also accepts graph atoms (`edge`, `type`, `layer`, `node`) under one existential assignment.

### Features and motifs

`circuit_features(circuit)` computes, from a record's `layer1.circuit`, over its components (nodes of type `attn` or `mlp`): node and edge counts, attention and MLP counts, relative depths (layer / n_layers: minimum, maximum, mean, span), the attention share, the relative size (nodes / (n_layers × n_heads)), the density (edges / nodes), the number of layer-skipping edges, the number of hub nodes (degree ≥ mean + one standard deviation), mean edge attribution per edge-type pair and path, and the motifs:

| Motif | Condition |
| --- | --- |
| `attn_to_attn` | at least two attention → attention edges |
| `attn_feeds_mlp`, `mlp_gates_attn` | an attention → MLP edge; an MLP → attention edge |
| `attn_chain_3`, `attn_mlp_attn_sandwich`, `scaffold_event_entity` | a path attention → attention → attention; attention → MLP → attention; attention → attention → MLP |
| `early_circuit`, `late_circuit` | minimum depth below 0.33; maximum depth above 0.67 |
| `deep_span`, `shallow_span` | depth span above 0.5; below 0.33 |
| `attn_dominant`, `balanced_mix`, `mlp_heavy` | attention share above 0.75; 0.33 to 0.67; below 0.5 with at least two MLPs |
| `has_skip_connections`, `has_hub_node` | a layer-skipping edge; a hub node |
| `early_attn_peak`, `mid_layer_attn_peak`, `late_attn_peak` | the layer with most heads at (layer + 1) / n_layers ≤ 0.3, in (0.3, 0.7), or ≥ 0.7 |

## Pool B

Pool B searches relational clauses over the circuit graph:

| Atom | Meaning |
| --- | --- |
| `pb_edge(C, U, V)` | a stored edge from U to V |
| `pb_type(U, t)` | U is an attention head (`attn`), an MLP block (`mlp`) or, with `input_type="input"`, the input node (`input`) |
| `pb_depth_ge(U, d)`, `pb_depth_le(U, d)` | relative depth of U at least / at most d |
| `pb_gap_ge(U, V, g)`, `pb_gap_le(U, V, g)` | depth(V) − depth(U) at least / at most g |
| `pb_distinct(U, V)` | U and V are different nodes |
| `pb_port(U, V, p)` | with `ports`: the edge U → V enters input p (`q`, `k`, `v`) of head V |
| `pb_headtype(U, t)` | with `head_types`: U is a head of type t (`previous_token`, `induction`, …) |
| `pb_readout(U)` | with `readout`: U has an edge into the logits |
| `pb_strong(U, V)` | with `strong_edges`: the edge U → V is among the circuit's strongest |

A clause holds if some assignment of nodes to its variables satisfies every atom; different variables may take the same node unless `pb_distinct` says otherwise. Every node variable must occur in an edge, and edges whose ends are not both stored nodes (edges into the readout) are ignored.

The search starts from one edge and refines a beam of clauses one atom at a time: a new or joining edge, a type, a depth bound from `depth_grid`, a gap bound on an edge from `gap_grid`, or an inequality. Clauses are scored by training F1 (ties: fewer false positives, fewer atoms, canonical form), and clauses that cover no positive are dropped. Alpha-equivalent clauses are identified. `generate_pool_b(..., stats=d)` reports the clauses scored, the beam levels and whether the evaluation budget ran out.

```python
from ilp import circuit_graph, find_witness, parse

pattern = parse("arch_ioi(C) :- pb_edge(C, U, V), pb_type(U, attn), pb_type(V, attn), pb_depth_ge(V, 0.75).")
find_witness(pattern, positives[0].graph)
```

## Settings

`ILPConfig()` and `ILPConfig.paper()` differ in five settings, which combine freely, e.g. `ILPConfig.paper().with_(train_splits="all", ports=True)`. The search limits, the selection rule and the evaluation are the same in both.

| Setting | `paper()` | `ILPConfig()` |
| --- | --- | --- |
| `train_splits` | `first` | `all` |
| `ports` | off | on |
| `input_type` | `mlp` | `input` |
| `readout_skips` | on | off |
| `drop_constant_motifs` | off | on |

**More training circuits** (`train_splits="all"`). The paper learns from the first split of each training variant, which leaves two positive circuits per task. Every split of the training variants gives up to six, from different prompt sets of the same variants. The test set is unchanged.

**Query, key and value inputs** (`ports=True`). An edge into an attention head enters through its query, key or value input, which the circuit records keep in the edge name (`a0.h1->a1.h2<k>`). Pool A gets six motifs: `q_composition`, `k_composition`, `v_composition` (at least one attention → attention edge into that input) and `q_dominant`, `k_dominant`, `v_dominant` (the most frequent of the three). Pool B can add `pb_port(U, V, p)` to an edge U → V: the edge enters input p of head V. Q- and K-composition are the classic inputs of induction and name-mover circuits.

**The input node** (`input_type="input"`). The circuit records store the input (embedding) node with type `mlp` at layer 0. Read as stored, it counts as an MLP block in the sizes, ratios and depths, input → head edges count as MLP → attention edges (in `mlp_gates_attn` and the path motifs), and `pb_type(U, mlp)` can bind it. With `input_type="input"` it is not a component, and Pool B can name it with `pb_type(U, input)`.

**Readout edges** (`readout_skips=False`). Edges into the logits end at a node that is not stored. Read as stored, the readout counts as layer 0 in the skip-connection check, so nearly every edge into the readout counts as a skip. Without it, only edges between components are checked.

**Constant facts** (`drop_constant_motifs=True`). A motif that holds for every training circuit, positive and negative, cannot separate them. The ranked motifs already leave such motifs out (their information gain is 0), but the templates for motifs shared by all positives, skip connections and hubs did not. With the setting, those templates are dropped when the fact holds for every training circuit. On the 344 first-split circuits of the twelve models, eight motifs hold for every circuit under both readings (`attn_feeds_mlp`, `attn_mlp_attn_sandwich`, `deep_span`, `early_circuit`, `has_hub_node`, `has_skip_connections`, `late_circuit`, `mlp_gates_attn`): large circuits have them regardless of the input node and the readout.

**Head types** (`head_types=True`, off in both). Each head's types from [cfs](cfs.md#head-types) (`cfs.scripts.compute_head_types`): previous-token, current-token, sink, duplicate-token, induction and copying, defined the same way in every model and measured on random tokens, so they carry over between models and do not encode the task prompts. Pool B can add `pb_headtype(U, t)`; Pool A gets `has_<type>` (a head of that type in the circuit) and `previous_to_induction` (an edge from a previous-token head into an induction head). The induction mechanism is then one clause: `pb_edge(C, U, V), pb_headtype(U, previous_token), pb_headtype(V, induction), pb_port(U, V, k)`. `head_type_thresholds` sets the score each type needs.

**Readout** (`readout=True`, off in both). `pb_readout(U)`: U has an edge into the logits, i.e. it writes to the output directly.

**Strong edges** (`strong_edges=f`, off in both). The fraction f of a circuit's edges between components with the largest |score| (at least one) are strong: `pb_strong(U, V)`. All k\* edges count equally otherwise, so in circuits with thousands of edges a small pattern exists almost everywhere.

`head_type_names` restricts the head types used. Across the ten models up to 3B, previous-token (0–5% of heads), duplicate-token (1–4%) and induction (2–8%) are about as frequent in every family, while copying (0–1% in Pythia-410M and 1B, 27–43% in GPT-2, Llama and Qwen) and sink (0% in Qwen2.5-3B, 29–41% in Llama) depend on the family; leaving those two out keeps the types comparable.

**Negation** (`negation=True`, off in both). A clause can say what a circuit does not contain. A Pool B clause may end in `\+ (P)`, P a pattern of one edge and up to `negation_literals` (3) constraints on its two ends, over its own variables: `arch_t(C) :- pb_edge(C, V0, V1), pb_type(V0, attn), \+ (pb_edge(C, W0, W1), pb_headtype(W1, induction))` holds for circuits with an attention → anything edge and no edge into an induction head. After the beam search, the best patterns are each tried with negated patterns found by a second beam search over the constraints; a negated version is kept when it raises the training F1. Pool A templates are also tried with `\+ has_motif(C, m)` for the five motifs that no positive has and most negatives have. Prolog runs these clauses as they are (negation as failure); Python and SWI-Prolog agree on all 4,402 checks of 40 such clauses. The hierarchy's containment certificates do not cover negated clauses.

On held-out prompt variants, depth-two trees on the propositionalised Pool B patterns need a pattern to be absent for 227 of their 288 positive predictions (79%); single clauses without negation could not say this. With one model held out at a time, negation lowers A+B slightly in every setting (by 0.007 to 0.020): the learned absences do not carry over to other models ([improved](improved.md#baselines-and-the-cross-model-test)).

**Faithful circuits only** (`min_faithfulness=f`, off in both). Only circuits whose faithfulness at their edge budget is at least f are used, for every task and model alike: in training, as held-out circuits and in retrieval (`retrieval.profiles.load_profiles`). A variant whose circuits all fall below f has no fold, and a task without any circuit drops out. At k*, chosen so that the median circuit of a model reaches 0.5, many circuits fall below it: of the 788 circuits of the paper's ten tasks, 640 reach 0.3 and 458 reach 0.5; at 0.5 IOI keeps circuits only in GPT-2 (4) and Pythia-410M (1).

**Selection** (`selection="validation"`, off in both). A+B normally takes the pool whose clause fits the training circuits best. With `validation` it takes the pool whose clauses, learned with one group of training circuits left out at a time, do better on that group: models when the training circuits come from several models, prompt variants otherwise (`validation_folds`, 3, folds of groups). The clauses themselves are still learned on all training circuits.

The scripts turn these on with `--head_types` (with `--head_types_dir`, default `analysis/head_types`), `--readout` and `--strong_edges f`; the preset name records them (e.g. `improved_headtypes_readout_strong0.1`), with `--head_type_names`, `--negation`, `--selection validation` and `--min_faithfulness f` for the options above (names end in `-prev-dup-ind`, `_neg`, `_val`, `_faith<f>`). `ilp.with_facts(config, head_types, readout, strong_edges, head_type_names, negation, selection, min_faithfulness)` does the same in code.

**Functional facts** (`functional=True`, off in both). From each circuit's Causal Functional Signature ([cfs](cfs.md), computed with `--all_circuits`), Pool A gets `dla_attn_dominant` (attention heads carry more than half of the total |DLA|), `dla_negative_mass` (at least a quarter of it is negative) and `role_peak_<r>` (the shared role with most |DLA|-weighted attention). Pool B can add `pb_dla(U, pos|neg)` (|DLA| ≥ `functional_epsilon` with that sign) and `pb_role(U, r)` (a profiled head attending mostly to shared role r). Role facts describe the tokens a head attends to, so they also carry how each task's prompts are worded: in greater-than prompts spaCy tags the years as entities, which other tasks' prompts lack. `functional_roles=False` (`--no_roles`) keeps only the DLA facts.

### Measured effect

**Twelve models.** The learner comparison of the paper ([learning](learning.md): seven methods, 342 class folds, the model as the unit, exact sign test), with every method fitted on the improved facts and all splits, against the paper run. Same held-out circuits and class folds; the greater-than circuits are those of the paper.

| Model-mean macro-F1 | Paper | Improved | Improved − paper: wins / losses / ties, p |
| --- | ---: | ---: | --- |
| Pool A | 0.2588 | 0.2770 | 7 / 3 / 2, p = 0.344 |
| Pool B | 0.2816 | 0.3758 | 10 / 2 / 0, p = 0.039 |
| A+B | 0.3144 | **0.3872** | 9 / 3 / 0, p = 0.146 |
| Pool A without motifs | 0.2263 | 0.2290 | 2 / 0 / 10, p = 0.5 |
| Best single condition | 0.2935 | 0.2962 | 7 / 5 / 0, p = 0.774 |
| Best single scalar condition | 0.3009 | 0.2963 | 6 / 6 / 0, p = 1 |
| Depth-two decision tree | 0.3206 | 0.3271 | 6 / 6 / 0, p = 1 |

Only GPT-2 and Pythia-14M have more than one split per variant (80 and 71 circuits); for the other ten models the stored circuits are one per task and variant, so `train_splits="all"` changes nothing there and their difference comes from the facts (ports, input node, constant facts) alone. Within the improved run, A+B beats the depth-two tree in 9 models and loses in 3 (p = 0.146), and beats the best single condition in 10 and loses in 2 (p = 0.039). In the paper run it beat both in 5 models and lost in 7 (p = 0.774). A+B is lower than in the paper run for Qwen2.5-0.5B, Qwen2.5-7B and Pythia-1B.

**Single settings.** Held-out macro-F1 of the ILP clauses (`evaluate_heldout`), Pythia-14M at k\*=100 and GPT-2 at k\*=500, 27 class folds each (29 for GPT-2 with all splits, since its IOI circuits cover two variants and reach two training positives only with all splits). The housekeeping rows add one setting to all splits + ports:

| Setting | Pythia-14M A / B / A+B | GPT-2 A / B / A+B |
| --- | --- | --- |
| Paper | 0.253 / 0.307 / 0.312 | 0.151 / 0.229 / 0.221 |
| All splits | 0.286 / 0.408 / 0.399 | 0.298 / 0.332 / 0.336 |
| Ports | 0.267 / 0.352 / 0.337 | 0.159 / 0.162 / 0.169 |
| All splits + ports | 0.307 / 0.450 / 0.441 | 0.332 / 0.359 / 0.377 |
| + input node type | 0.286 / 0.474 / 0.474 | 0.332 / 0.423 / 0.423 |
| + readout edges | 0.307 / 0.450 / 0.441 | 0.332 / 0.359 / 0.377 |
| + constant facts | 0.307 / 0.450 / 0.441 | 0.331 / 0.359 / 0.377 |
| Improved (all five) | 0.286 / 0.474 / **0.474** | 0.331 / 0.423 / **0.423** |
| Functional | 0.421 / 0.483 / 0.483 | (needs model weights) |
| Functional without roles | 0.309 / 0.278 / 0.280 | |
| All splits + ports + functional | 0.429 / 0.563 / 0.563 | |
| All splits + ports + functional without roles | 0.362 / 0.412 / 0.412 | |

- More training circuits help most. Ports alone raise the training fit (GPT-2 Pool B training F1 0.36 to 0.60) but overfit two positives per task; with all splits they add 0.04 to 0.05.
- The housekeeping settings change which facts are true more than the scores: the input node type raises Pool B (0.450 to 0.474 and 0.359 to 0.423), and the other two change Pool A by at most 0.001.
- The functional gain comes from the role facts; DLA signs alone do not help. Because role facts partly encode prompt wording, it is not evidence of better structural description, and `functional` stays off.

## Running clauses in Prolog

Learned clauses are Prolog. `ilp.prolog` writes circuits as facts in the vocabulary of both pools, with rules for the Pool B bounds, so a clause can be run in any Prolog system:

```python
from ilp import write_program

circuits = {"goal_v1_s0": data["goal"][1][0], "ioi_v1_s0": data["ioi"][1][0]}
write_program("circuits.pl", circuits, clauses=[sig.best.clause])
```

```bash
swipl -g "forall((circuit(C), once(arch_ioi(C))), writeln(C))" -t halt circuits.pl
```

Without `once`, Prolog returns a circuit once for every satisfying assignment of the clause's variables. Node atoms are qualified by the circuit (`'goal_v1_s0/a3.h2'`), so many circuits share one database. Negated parts are written as `\+ (...)` and `\+ has_motif(C, m)`. Facts: `circuit/1`, `size/2`, `rel_size/2`, `component_ratio/3`, `layer_span/3`, `has_motif/2`, `skip_connections/2`, `hub_count/2`, `has_skip_connections/1`, `has_hub_node/1`, `node/2`, `type/2`, `layer/2`, `edge/3`, `pb_edge/3`, `pb_type/2`, `depth/2`, and with the settings `pb_port/3`, `pb_dla/2`, `pb_role/2`, `pb_headtype/2`, `pb_readout/1`, `pb_strong/2`. `pb_depth_ge/le`, `pb_gap_ge/le` and `pb_distinct` are rules over `depth/2`. In the program, the edge atoms of a Pool B clause come first, so that Prolog binds nodes through the circuit's edges; the meaning is unchanged.

In SWI-Prolog 9, every stored paper clause and every extension clause of Pythia-14M and GPT-2 (430 clauses on 151 circuits, 32,177 checks) holds for exactly the circuits for which the Python evaluator returns true.

## Configuration

```python
from ilp import ILPConfig

ILPConfig()                             # improved
ILPConfig.paper()                       # the paper
ILPConfig.preset_named("paper")         # by name, as the scripts' --preset
ILPConfig(beam_width=16, max_literals=9, preset="wider_search")
```

| Field | `paper()` | Meaning |
| --- | --- | --- |
| `motif_metric` | `attr_ig` | Ranking of discriminative motifs |
| `max_ranked_motifs`, `template_motifs`, `common_motif_templates` | 8, 4, 2 | Motifs ranked; motifs with their own template; shared motifs with a template |
| `layer_margin`, `size_margin`, `ratio_margin`, `rel_size_margin` | 1, 5, 0.10, 0.05 | Margins of the Pool A thresholds |
| `beam_width` | 8 | Clauses kept per search level |
| `max_evaluations` | 1,200 | Clauses scored per search |
| `max_candidates` | 64 | Clauses returned, best first (only the best is selected) |
| `max_edges`, `max_literals` | 3, 7 | Size limits of a Pool B clause |
| `depth_grid`, `gap_grid` | (0.25, 0.5, 0.75), (0, 0.25, 0.5) | Bounds used by depth and gap atoms |
| `train_splits` | `first` | Splits of the training variants learned from (improved: `all`) |
| `ports` | off | Query/key/value inputs (improved: on) |
| `input_type` | `mlp` | Type of the input node (improved: `input`) |
| `readout_skips` | on | Edges into the readout count in the skip check (improved: off) |
| `drop_constant_motifs` | off | Leave out templates of facts every training circuit has (improved: on) |
| `head_types`, `head_type_thresholds` | off; 0.4, 0.4, 0.8, 0.4, 0.4, 0.7 | Head-type facts and the score each type needs (previous-token, current-token, sink, duplicate-token, induction, copying) |
| `readout` | off | `pb_readout` |
| `strong_edges` | 0 | Fraction of edges marked strong (`pb_strong`) |
| `head_type_names` | all six | Head types used |
| `negation`, `negation_literals` | off, 3 | Negated patterns and motifs, and the constraints of a negated pattern |
| `selection`, `validation_folds` | `train`, 3 | Choice between the Pool A and Pool B clause |
| `min_faithfulness` | `None` | Leave out circuits below this faithfulness |
| `functional`, `functional_roles` | off, on | Facts from the Causal Functional Signature |
| `functional_epsilon` | 0.05 | \|DLA\| from which a component is signed |
| `preset` | `paper` | Name stored with the outputs (improved: `improved`) |

`config.to_dict()` (with `ilp_version`) is what the outputs record, and `ILPConfig.from_dict` reads it back; fields missing from older files take their paper values. `rules_config(rules)` gives the configuration a rules or signatures file was learned with, which the hierarchy, retrieval and export scripts use to read the circuits the same way.

## Syntactic summary and distance

```python
from ilp import clause_summary, nearest_summary, syntactic_distance

s1 = clause_summary(sig.best.clause, motifs=["attn_to_attn"])
s2 = clause_summary("arch_goal(C) :- pb_edge(C, U, V), pb_type(U, attn).")
syntactic_distance(s1, s2)
nearest_summary(s1, {"goal": s2})                  # ("goal", distance)
```

A summary is (n, d, P, ℓ, M, c): one clause, the nesting depth of the body, the predicate set, the body length, the given motif identifiers, and complexity ℓd/10. The distance is

d_syn = 0.10 |n₁ − n₂| + 0.10 Δ(d₁, d₂) + 0.20 [1 − J(P₁, P₂)] + 0.10 Δ(ℓ₁, ℓ₂) + 0.10 Δ(c₁, c₂) + 0.40 [1 − J(M₁, M₂)],

with Δ(a, b) = |a − b| / max(a, b, 1) and J the Jaccard similarity, J(∅, ∅) = 1. `syntactic_distance_terms` gives the six terms, and `weights` changes their weights.

## Reproducing the paper

Use `ILPConfig.paper()` (`--preset paper` in the scripts). With the stored k* circuits it reproduces the paper run exactly for Pythia-14M and GPT-2 (27 fold–task cases each, train on two variants and test on the third): the same Pool A and Pool B candidate lists, the same A, B, A+B and A-without-motifs clauses with the same training F1, and the same descriptive refit on all variants. Clause summaries and d_syn equal the original on all 558 distinct stored clauses.

Things to know about the paper version (kept in `paper()`; the first three are settings of `ILPConfig()`):

- The circuit records store the input node with type `mlp` at layer 0, so it counts as an MLP block in the features, input → head edges count as MLP → attention edges, and `pb_type(U, mlp)` can bind it (`input_type`).
- Edges into the readout count in the density and the degrees, and the readout counts as layer 0 for skip connections, which inflates `skip_connections` (Pythia-14M: mean 58.6, against 45.1 without the input node and the readout edges) (`readout_skips`).
- On the 344 k* circuits of the twelve models (the first split of each task and variant), 15 of the 18 motifs occur; eight hold for every circuit (`attn_feeds_mlp`, `attn_mlp_attn_sandwich`, `deep_span`, `early_circuit`, `has_hub_node`, `has_skip_connections`, `late_circuit`, `mlp_gates_attn`) and `attn_to_attn` for all but three. The minimum depth is 0 for every circuit, also without the input node. These motifs and the `Lmin` bound do not discriminate; `drop_constant_motifs` leaves out their templates.
- The attention-peak motifs place a layer at (layer + 1) / n_layers, the other depth features at layer / n_layers.
- Learning uses the first split of each variant, so each training fold has two positive circuits per task (`train_splits`).

## Differences from the original code

- One module per part (features, Pool A, Pool B, clause language, learner, records) instead of one 2,000-line file that also held an older OWL-based learner and a learner class the paper does not use; the semantic-ILP pipeline (`ilp_integration`, `predicate_extraction`, `task_config`, the CSV adapter and the missing `ilp_sem`) is not part of the module.
- All search limits and template margins are fields of `ILPConfig`, and the Pool B search reports its statistics.
- The matcher returns the satisfying assignment (`witness`), not only whether one exists.
- The loader groups circuits by variant number, so a task with variants 1 and 3 only no longer stops the run.
- The syntactic distance is computed by the same function as in the original, with named weights.
- Version 1.1 adds the extensions and the held-out evaluation; with them off, the learner is unchanged.
- Version 1.2 makes the improved setting the default; `paper()` is unchanged.
