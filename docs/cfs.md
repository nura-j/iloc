# Causal Functional Signature (CFS)

This module describes what the components of a circuit do. For every attention head and MLP block in the circuit it records

- the **direct logit attribution** δv: the component's final-position output projected through the unembedding onto the answer token;
- for heads with |δv| ≥ ε, an **attention-role profile**: where the head attends from the final position, grouped into shared token roles (six simple roles or thirteen detailed ones) and into the roles of the task.

The **logit lens** gives the same projection for the residual stream after each layer. The comparison vector f(G) summarises a signature in 16 numbers that are comparable across circuits and models.

The module is imported as `cfs`. It reads the circuit records and split files of [discovery](discovery.md).

## Command line

```bash
python -m cfs.scripts.compute_cfs --model EleutherAI/pythia-1b --device cuda --logit_lens
```

For each task this takes the k* circuit of variant `v1`, split 0 (`analysis/<model>-k<k*>_multi/results/<task>_v1_s0_results.json`) and the first 50 prompts of the same split, and writes `analysis/cfs_scaled/<model>/<task>.json`. Existing files are kept unless `--overwrite` is given.

| Argument | Purpose |
| --- | --- |
| `--model` | Hugging Face model name. |
| `--kstar` | Edge budget of the circuits (default: the single `<model>-k*_multi` folder). |
| `--tasks` | Task keys, for example `goal ioi` (default: every task with a record). |
| `--variant`, `--split` | Which circuit of each task (default: `v1`, `0`). |
| `--all_circuits` | Every variant and split instead, written as `<task>_v<i>_s<j>.json` (needed by the functional facts of [ILP](ilp.md)). |
| `--max_examples` | Prompts per circuit (default: `50`). |
| `--epsilon` | \|δv\| from which a head gets attention-role profiles (default: `0.05`). |
| `--answer` | `token` scores the stored answer token (`correct_idx`); `word` encodes `target_word` without a leading space, as the stored records do. |
| `--contrast` | Score the correct minus the incorrect answer logit. |
| `--linguistic_level` | `simple` (six shared roles, default) or `detailed` (thirteen subtypes). |
| `--no_task_profiles` | Shared roles only. |
| `--logit_lens` | Also store the logit lens. |
| `--device`, `--dtype` | Model loading. |
| `--records_dir`, `--splits_dir`, `--out` | Input and output folders (`{model}` and `{kstar}` are replaced). |

## Direct logit attribution

```python
from cfs import compute_dla, load_examples
from discovery import load_model, reconstruct_graph

model = load_model("EleutherAI/pythia-1b")
graph = reconstruct_graph(model, "./analysis/pythia1b-k200_multi/results/goal_v1_s0_results.json")
examples = load_examples("./analysis/pythia1b/splits_variants/goal_v1_s0.csv", max_examples=50)

dla = compute_dla(model, graph, examples, model.tokenizer, epsilon=0.05, answer="token")
dla.scores["a10.h3"]          # mean over the prompts
dla.causal_components()       # |delta| >= epsilon, largest first
dla.per_layer[10]             # {"attn": mean delta of the layer's heads, "mlp": ...}
```

For a component v and prompts D,

δv = mean over x in D of [hv(x) W_U + b_U] at the answer token,

where hv(x) is the head's output (`blocks.<l>.attn.hook_result`) or the MLP output (`blocks.<l>.hook_mlp_out`) at the final position, in a clean forward pass of the full model. No final layer norm is applied, so δv is a direct-effect proxy, not an intervention. With `contrast=True` the incorrect answer's logit is subtracted. Components with |δv| < ε stay in the signature with `causally_marginal=True`.

## Logit lens

```python
from cfs import compute_logit_lens

ll = compute_logit_lens(model, examples, model.tokenizer, answer="token")
ll.per_layer          # answer logit of resid_post after each layer
ll.per_layer_dla      # [{"attn": ..., "mlp": ...}] DLA of each layer's attention and MLP output
ll.crossing_layer()   # first layer with a positive mean (meaningful with contrast=True)
ll.curves             # one curve per prompt
```

## Attention-role profiles and labellers

```python
from cfs import LINGUISTIC_ROLES, compute_attention_profiles, get_task_labeller

profiles = compute_attention_profiles(model, graph, examples, model.tokenizer,
                                      dla_scores=dla.scores, epsilon=0.05)
profiles.profiles["a10.h3"]          # {"subject": 0.1, "object": 0.6, ...}

roles, labeller = get_task_labeller("SemanticRoles")
task_profiles = compute_attention_profiles(model, graph, examples, model.tokenizer,
                                           dla_scores=dla.scores, roles=roles, labeller=labeller)
```

A head's profile is its attention from the final position, summed by token role, normalised to one and averaged over the prompts. Token strings are the decoded model tokens, BOS included.

| Labeller | Roles |
| --- | --- |
| `linguistic_labeller` (all tasks, simple) | subject, object, verb, function, entity, other |
| `detailed_linguistic_labeller` (all tasks, detailed) | subject_agent, subject_experiencer, object_patient, object_theme, verb_action, verb_stative, function_prep, function_det, function_aux, function_conj, function_other, entity, other |
| `semrole_labeller` (SemanticRoles) | role_filler, scaffold_prep, scaffold_det, predicate_verb, agent, theme, modifier, other |
| `ioi_labeller` (IOI) | repeated_name, first_occurrence, distractor_name, io_position, context_verb, context_setting, other |
| `gt_labeller` (GreaterThan) | first_number, second_number, comparison_from, comparison_to, year_marker, subject_noun, predicate_verb, other |
| `sva_labeller` (SVA) | subject_det, subject_head, attractor_link (the word opening the modifier: *of*, *about*, *who*, *that*, ...), attractor (the modifier's last word), other |

The linguistic labellers use spaCy (`en_core_web_sm`) dependency and part-of-speech tags with explicit function words, aligned to model tokens through character offsets; without spaCy they fall back to function words and capitalisation.

The detailed level splits each simple role, so every detailed label maps to the simple label of the same token (`SIMPLE_ROLE`), and `to_simple_profile` sums a detailed profile into the simple one exactly:

| Simple | Detailed |
| --- | --- |
| subject | `subject_experiencer` when the governing word is a stative verb (be, have, last, remain, seem, know, ...), a copula, an adjective or has an adjectival or nominal complement; otherwise `subject_agent` |
| object | `object_patient` for direct objects; `object_theme` for objects of prepositions and indirect objects |
| verb | `verb_stative` for the stative lemmas; otherwise `verb_action` |
| function | `function_prep` (ADP), `function_det` (DET), `function_aux` (AUX), `function_conj` (CCONJ, SCONJ), `function_other` (particles such as infinitival *to* and *not*, and other listed function words) |
| entity, other | unchanged |

```python
from cfs import get_linguistic_labeller, to_simple_profile

roles, labeller = get_linguistic_labeller("detailed")
detailed = compute_attention_profiles(model, graph, examples, model.tokenizer,
                                      dla_scores=dla.scores, roles=roles, labeller=labeller)
to_simple_profile(detailed.profiles["a10.h3"])     # equals the simple profile
```

The task labellers mark spans from the prompt and the row's `target_word` and `incorrect_word`. A labeller is a function `(prompt, token_strings, row) -> roles`; a new task family is added with `register_task_labeller(family, roles, labeller)`.

## The signature

```python
from cfs import compute_cfs

cfs = compute_cfs(model, graph, examples, model.tokenizer, epsilon=0.05,
                  task_family="SemanticRoles", answer="token", logit_lens=True,
                  linguistic_level="simple")
c = cfs.components["a10.h3"]
c.dla_score, c.attention_profile, c.task_profile, c.causally_marginal, c.dominant_role()
cfs.to_dict()            # what the runner writes
cfs.to_prolog_facts()    # dla_score/2, attends_to/3, causally_marginal/1
```

The runner can also be used from Python:

```python
from cfs import CFSConfig, CFSRunner

config = CFSConfig(tasks=["goal", "ioi"], logit_lens=True)
paths = CFSRunner(config).run(model, "pythia1b")      # {"goal": ".../goal.json", ...}
```

| `CFSConfig` field | Default | Meaning |
| --- | --- | --- |
| `epsilon`, `max_examples` | `0.05`, `50` | Profiling threshold and prompts per circuit |
| `answer`, `contrast` | `token`, `False` | Answer token and contrast, as above |
| `linguistic_level` | `simple` | Shared roles: `simple` or `detailed` |
| `task_profiles`, `logit_lens` | `True`, `False` | Extra parts of the signature |
| `variant`, `split`, `tasks`, `kstar` | `v1`, `0`, `None`, `None` | Which circuits |
| `all_circuits` | `False` | Every variant and split, one file per circuit |
| `records_dir`, `splits_dir`, `out_dir` | see the command line | Folders |
| `overwrite` | `False` | Recompute existing signatures |

`CFSConfig.stored()` gives the settings of the stored records: `answer="word"`, simple shared roles only. `DEFAULT_EPSILON` (0.05) is the default threshold everywhere.

## Comparison vector

```python
import json
from cfs import FUNCTIONAL_FEATURES, functional_vector

record = json.load(open("./analysis/cfs_scaled/pythia1b/goal.json"))
f = functional_vector(record["components"], n_layers=16)     # 16 values in [0, 1]
dict(zip(FUNCTIONAL_FEATURES, f))
f23 = functional_vector(record["components"], n_layers=16, level="detailed")  # detailed records
```

f(G) holds the attention share of the total |δv|, the share of attention and of MLP |δv| in each quarter of relative depth (quarter `min(3, floor(4 * layer / n_layers))`), the six shared-role proportions over the profiled heads, |δv|-weighted after per-head normalisation, and the share of |δv| with a negative sign. A block with no mass is all zeros. Records written by the runner keep `n_layers` in `meta`.

With `level="simple"` (16 entries) a detailed record is first summed into the simple roles, so simple and detailed signatures of the same circuit give the same vector. `level="detailed"` (23 entries, names from `functional_features("detailed")`) uses the thirteen detailed roles and needs a detailed record.

## Head types

`cfs.head_types` scores every attention head for six kinds of behaviour that are defined the same way in every model and do not depend on any task's prompts. The attention scores are measured on random token sequences repeated once after a sink token (`[sink] r1 … rT r1 … rT`, 64 sequences, T = 50); the copying score comes from the weights.

| Type | Score | Threshold |
| --- | --- | ---: |
| `previous_token` | attention from rᵢ to rᵢ₋₁ in the first half | 0.4 |
| `current_token` | attention from rᵢ to itself in the first half | 0.4 |
| `sink` | attention from rᵢ to the sink token in the first half | 0.8 |
| `duplicate_token` | attention from the second rᵢ to the first rᵢ | 0.4 |
| `induction` | attention from the second rᵢ to the first rᵢ₊₁ | 0.4 |
| `copying` | Σλ / Σ\|λ\| over the eigenvalues of the head's W_E W_V W_O W_U (layer norms ignored) | 0.7 |

A head has every type whose score reaches its threshold, or none. The copying eigenvalues are those of the d_head × d_head matrix W_O W_U W_E W_V, so the vocabulary-sized map is never formed.

```bash
python -m cfs.scripts.compute_head_types --model EleutherAI/pythia-14m --device cpu
```

It writes `analysis/head_types/<model>.json` with every head's six scores and its types at the thresholds above. ILP reads the scores with `ILPConfig(head_types=True)` and applies its own thresholds (`head_type_thresholds`, the same by default). For Pythia-14M (24 heads): previous-token a2.h2 (0.90), induction a3.h1 and a3.h3 (0.89 each), duplicate-token a0.h3, copying a3.h0 and a3.h1, sink a3.h1 and a3.h3, current-token seven heads. The previous-token head sits one layer below the two induction heads, as in the induction circuit.

```python
from cfs.head_types import compute_head_types, head_types
from discovery import load_model

record = compute_head_types(load_model("EleutherAI/pythia-14m", "cpu"), "pythia14m")
head_types(record["scores"], {"induction": 0.3})        # types with another threshold
```

## Storage and figures

```python
from cfs.utils import (add_cfs_to_record, load_cfs_json, load_cfs_records,
                       save_cfs_json, save_cfs_prolog, save_logit_lens_json)
from cfs.utils.plotting import (plot_attention_profiles, plot_cfs_summary, plot_dla,
                                plot_dla_comparison, plot_logit_lens, plot_logit_lens_overlay)

cfs = load_cfs_json("./analysis/cfs_scaled/pythia1b/goal.json")
records = load_cfs_records("./analysis/cfs_scaled")      # {model: {task: saved dict}}
save_cfs_prolog(cfs, "goal_cfs.pl")
add_cfs_to_record("./analysis/pythia1b-k200_multi/results/goal_v1_s0_results.json", cfs)  # layer2.cfs

plot_dla(cfs, "goal_dla.png")
plot_attention_profiles(cfs, "goal_roles.png")
plot_attention_profiles(cfs, "goal_task_roles.png", task=True)
plot_logit_lens(cfs.logit_lens, "goal_logit_lens.png")
```

`plot_cfs_summary` colours the DLA bars by each head's dominant role, `plot_dla_comparison` sets several signatures side by side, and `plot_logit_lens_overlay` draws several logit lenses against relative depth.

## Reproducing the stored records

The 115 records behind the paper's CFS results were computed with `answer="word"` and shared roles only (`CFSConfig.stored()`, or `--answer word --no_task_profiles`). For the nine Pythia-14M circuits, this rebuilds the stored records on CPU with the same components and causally marginal flags. DLA scores agree to within 8e-6, role profiles to within 2e-4 and f(G) to within 2e-5. On the same machine, DLA, shared-role and task-role profiles are identical to the original code.

`word` encodes `target_word` without a leading space and takes the first token. For semantic roles and IOI this is not the token the model is scored on: `doctor` rather than ` doctor`, which is the `correct_idx` used by filtering and discovery. `token` scores `correct_idx`. On Pythia-14M the two choices give rank correlations of δv between 0.06 and 0.73 per task, and f(G) moves by an L1 distance of 0.1 to 2.0.

New records use `token` (the default). To keep them apart from the stored ones, write them to their own folder and pass that folder to retrieval:

```bash
python -m cfs.scripts.compute_cfs --model EleutherAI/pythia-14m --out ./analysis/cfs_token/{model}
python -m retrieval.scripts.compare_retrieval --rules analysis/learning_improved/*/rules.json --cfs_dir analysis/cfs_token
```

For Pythia-14M (nine tasks, CPU), against the stored records:

| Task | Spearman ρ of DLA scores | DLA sign flips | L1 change of f(G) |
| --- | ---: | ---: | ---: |
| beneficiary | 0.07 | 0 / 23 | 0.33 |
| goal | 0.10 | 1 / 19 | 0.73 |
| instrument | 0.07 | 0 / 22 | 0.72 |
| location | 0.47 | 20 / 22 | 1.59 |
| path | 0.35 | 19 / 24 | 2.01 |
| source | 0.35 | 0 / 20 | 0.57 |
| time | 0.06 | 3 / 20 | 0.80 |
| topic | 0.42 | 17 / 20 | 2.00 |
| greaterthan | 0.99 | 0 / 20 | 0.32 |

Greater-than is computed on its rediscovered circuit (unspaced answer token, see [variants](variants.md)); its stored record scored the unspaced token already, since `target_word` has no space.

## Differences from the original code

- One labeller module with two levels. The simple level is the six-role labeller of the stored records. The detailed level replaces the earlier twelve-role fine labeller. It now refines the simple level exactly: particles that were `other` or `function_prep` become `function_other`. Its stative test now compares lemmas; before, it compared lemmas with inflected forms ("lasted", "was"), so "last" and "be" were never stative. The older five-role labellers in the attention module are removed.
- The answer token is a setting (`token` or `word`), and task-role profiles are part of the signature. Before, they were written to separate files by a separate script.
- spaCy is loaded once instead of at every labeller call; the labels are unchanged.
- `dominant_role` is `None` for components without a profile (MLPs and heads below ε) instead of the first role.
- Attention patterns are converted to float32 before NumPy, so bfloat16 models work.
- Storage and figures are in `cfs.utils`. The figure titles no longer name one model, and the TTL export moves to the export module.
- The comparison vector `functional_vector` moves here from the retrieval scripts, unchanged.
