# Intervention

`intervention` tests circuits in a target model by patching. A target model's registry holds one circuit per task: the variant-1 circuit at the lowest stored split, at k*. The registry is fixed before any outcome is seen. Each registry circuit is evaluated on a requested task, and the outcomes are related to the retrieval rankings.

## Live evaluation

For each query task (a task with a variant-3 circuit and a variant-3 prompt file), the prompts are the first valid rows of the variant-3 file. Split 2 is used when it exists, otherwise the lowest split, up to 16 rows. A row is valid when its answer ids are two distinct tokens of the target vocabulary that decode to the stored answer words; numbers are compared without leading zeros, which the split files drop (the greater-than foil `01` is stored as `1`). Before this was allowed, most greater-than rows were rejected: the matrices of Llama-3.2-1B, Llama-3.2-3B and Pythia-14M stopped at the greater-than query, and GPT-2 and GPT-2-large skipped 3 and 6 rows. The full model, the empty circuit and every registry circuit are then evaluated by corrupted-activation patching: along every edge outside the circuit, the clean contribution at the receiving component is replaced by its counterpart from the corrupted prompt, including at the readout. Each prompt's score is its CNP, log P(correct) − log P(incorrect) at the last token.

A candidate passes the behavioural gate at mean CNP ≥ 0.5 and the causal gate at mean CNP minus the empty circuit's ≥ 0.1. It is accepted when it passes both. The matrix (per-prompt values for the full model, the empty circuit and every candidate) is saved after every evaluation to `live_<target>.json`. A rerun completes a matrix whose contract is unchanged; the contract covers the model revision, settings, prompt and circuit files, code and package versions.

```bash
python -m intervention.scripts.run_interventions --targets gpt2 pythia410m
python -m intervention.scripts.run_interventions --targets Qwen2.50.5B --device cuda --online
```

| Argument | Purpose |
| --- | --- |
| `--targets` | Model folder names (any of the twelve). |
| `--root` | Folder the circuit and prompt paths are relative to (default `.`). |
| `--device`, `--dtype` | Default `cpu` and `float32`. |
| `--batch_size`, `--num_threads`, `--max_examples` | Default 2, 2 and 16. |
| `--revision` | Model revision; default the pinned commit when known, `''` for the cached default. |
| `--online` | Download the model if it is not cached (offline otherwise). |
| `--max_queries` | Stop after this many query tasks. |

Grouped-query attention (Qwen2.5, Llama 3.2) is ungrouped after loading, as in circuit discovery.

## Prompt audit

`audit_prompts` checks each target and query task for two problems:
- query prompts whose base example also occurs in the split the same-task candidate was extracted from;
- clean/corrupted pairs whose token counts differ.

`--hf_cache` also records the size and SHA-256 of the model snapshot.

```bash
python -m intervention.scripts.audit_prompts --targets gpt2 pythia410m
```

## Profiles and outcomes

`relate_profiles` joins the retrieval scores (`analysis/retrieval/predictions.csv`) with the live matrices for each target's source queries. The default pair set, `--pair_set paper`, is GPT-2, with sources GPT-2-large and Pythia-1B, and Pythia-410M, with sources Pythia-1B and Llama-3.2-1B. `--pair_set up_to_3b` takes all ten models up to 3B as targets, each with one source from its own family and one from another (`PAIRS_UP_TO_3B`; the two paper targets keep their sources):

| Target | Same family | Other family |
| --- | --- | --- |
| GPT-2 | GPT-2-large | Pythia-1B |
| GPT-2-large | GPT-2 | Qwen2.5-3B |
| Pythia-14M | Pythia-1B | GPT-2 |
| Pythia-410M | Pythia-1B | Llama-3.2-1B |
| Pythia-1B | Pythia-410M | Llama-3.2-1B |
| Qwen2.5-0.5B | Qwen2.5-1.5B | Pythia-410M |
| Qwen2.5-1.5B | Qwen2.5-0.5B | Llama-3.2-1B |
| Qwen2.5-3B | Qwen2.5-1.5B | Llama-3.2-3B |
| Llama-3.2-1B | Llama-3.2-3B | Pythia-1B |
| Llama-3.2-3B | Llama-3.2-1B | Qwen2.5-3B |

Every target needs its live matrix, and the retrieval predictions must come from the same circuits as the matrices (the candidate paths are checked).

- **Concordance:** within a query, the share of candidate pairs with unequal mean CNP whose score order matches their CNP order. Equal scores (within 1e-12) count half, and chance is 0.5.
- **Spearman correlation:** uses scores rounded to 12 decimals, and is 0 for a constant score.
- **Filtered:** both are repeated after dropping the audited overlaps and unequal lengths.
- **Same-task comparison:** for each target and task, the same-task candidate against the mean of the other candidates, the empty circuit and the full model.
- **Intervals:** cluster-bootstrap intervals that resample the target–task outcome matrices (2,000 draws, seed 0), since source queries reuse them.

```bash
python -m intervention.scripts.relate_profiles
python -m intervention.scripts.relate_profiles --pair_set up_to_3b --out_dir ./analysis/intervention/up_to_3b
python -m intervention.scripts.relate_profiles --pairs pythia14m:pythia410m,gpt2 gpt2:gpt2large,pythia1b
```

Writes `concordance_queries.csv` and `concordance.json`.

## Selected-candidate reuse

For each target model and its three source models (one from the same family, two from others), each model's signatures are learned from all of its stored circuits at k*. For every shared task, the source signature's syntactic summary selects the nearest target-task signature by d_syn (ties by task name). The target's highest-faithfulness circuit for that task is then evaluated in the target model on the requested task's prompts (`<task>_v1_s0.csv`).

A selection is recovered when its CNP exceeds the empty circuit's by at least 0.1, and accepted when it also reaches CNP 0.5. The summary counts queries, recovered selections, accepted selections and accepted selections that are same-task, per target and by family relation.

```bash
python -m intervention.scripts.reuse_candidates --select_only
python -m intervention.scripts.reuse_candidates --targets pythia14m gpt2 --device cuda
```

| Argument | Purpose |
| --- | --- |
| `--pool` | Clause a signature is summarised from: `A` (default, as in the stored run), `B` or `A+B`. |
| `--preset` | ILP settings of the signatures: `improved` (default) or `paper`. |
| `--out_dir` | Default `./analysis/intervention/reuse_improved`, or `./analysis/intervention/reuse` with `--preset paper`. |
| `--select_only` | Write the selections without loading any model. |
| `--prompt_split` | Prompt file of the requested task (default `v1_s0`). |
| `--unpinned` | Use the cached default revision instead of the pinned commits. |

Signatures are cached in `signatures_<model>.json`, results in `reuse_<target>.json` (finished pairs are skipped on a rerun) and the summary in `reuse_summary.json`.

## Ablating the components clauses name

`ablate_witnesses` asks whether the components a clause names in a model it was not learned on matter for the task there. For each target, each task's registry circuit is matched against Pool B clauses learned without the target. A Pool B clause executed on a circuit returns its satisfying assignments (`ilp.pool_b.iter_witnesses`); the witness set is every head and MLP block in any of them (the input and the readout are never ablated). The circuit is evaluated on the target's query prompts as in the live matrices, once whole and once with every circuit edge into or out of the witness set switched off; the effect is the drop in mean CNP.

The same is done for control sets of the same size and kind, drawn from the circuit's other components:

| Control | Drawn from |
| --- | --- |
| `random` | Any other component of the same kind |
| `same_layer` | The same kind in the same layer (else the nearest layer that has one) |
| `same_type` | A head with the same head types in the same depth quarter; an MLP block from the same layer |
| `top_attribution` | The components with the largest summed absolute edge score in the circuit (one set). It uses the target's own attribution, so it is an upper reference, not a control |

The first three are drawn `--draws` times; a control is left out of a group when some witness has no eligible partner.

Three sources of clauses can be combined:

| Argument | Clauses | Group label |
| --- | --- | --- |
| `--rules_dirs` | `compare_cross_model` output folders: for each target, `<dir>/<target>/rules.json` holds the clauses fitted on the other models (task or operation labels) | `task`, `operation` |
| `--source_rules` | Learner-comparison rules, one file per model: the clause each other model learned for the task on its own circuits (last fold, variants one and two) | `source`, one group per source model |
| `--chain` | `verification.json` of `verify_hierarchy`: the certified chain H1 (most general) to Hn, run on every task's circuit | `chain`, one group per level |

```bash
M="gpt2 gpt2large pythia14m pythia410m pythia1b Qwen2.50.5B Qwen2.51.5B Qwen2.53B Llama3.21B Llama3.23B"
python -m intervention.scripts.ablate_witnesses --targets $M --device cuda \
    --rules_dirs analysis/v2/results/cross_model_types_val_task analysis/v2/results/cross_model_types_val_operation \
    --source_rules analysis/v2/results/learning/*/rules.json \
    --chain analysis/v2/results/hierarchy/verification.json \
    --results_template "analysis/v2/{model}-k{kstar}_multi/results" --out_dir analysis/v2/results/witness
python -m intervention.scripts.ablate_witnesses --summarise --out_dir analysis/v2/results/witness
```

| Argument | Purpose |
| --- | --- |
| `--targets` | Target models |
| `--tasks` | Only these tasks (default: every query task) |
| `--methods` | Rule methods to read (default `B`; only Pool B clauses name components) |
| `--draws` | Control sets per control (default 10) |
| `--cap` | Most satisfying assignments enumerated per clause (default 2,000; the group records whether it was reached) |
| `--root`, `--results_template`, `--splits_template`, `--head_types_dir` | Where circuits, prompt files and head types are read, as for the live matrices |
| `--device`, `--dtype`, `--batch_size`, `--num_threads`, `--max_examples`, `--revision`, `--online` | As for `run_interventions` |
| `--out_dir` | Default `./analysis/witness` |
| `--specificity`, `--specificity_draws` | Remove each witness set from the whole model and measure every task (after the witness run); random sets per witness set (default 3) |
| `--summarise` | Write `summary.json` and `table.md` (and, with specificity files, `specificity_summary.json`) from the files in `out_dir` and stop |

**Specificity and attribution.** After the witness run, `--specificity` takes each distinct witness set of `witness_<target>.json` (one per task and set, whichever clause named it) and removes it from the whole model rather than from the circuit: every edge into or out of its components is switched off and the rest of the model stays in place. The drop in mean CNP is measured on the query prompts of every task of the target. The set's specificity is its own task's drop minus the mean drop on the other tasks, with `--specificity_draws` random sets (default 3) of the same size and kinds from the same circuit as the reference. Each set also gets the attribution percentile of its components within the circuit (1 = the circuit's top component) and its overlap with the circuit's top components of the same number. Results go to `specificity_<target>.json`; `--summarise` then also writes `specificity_summary.json` and adds a per-target table to `table.md`.

```bash
python -m intervention.scripts.ablate_witnesses --specificity --targets $M --device cuda --out_dir analysis/v2/results/witness
```

`witness_<target>.json` is written after every group and reused on a rerun with the same settings and inputs; clauses the circuit does not satisfy are recorded as `not satisfied`. The summary gives, per label set, the mean witness effect, each control's mean effect, how many groups the witnesses are ahead of and behind each control (sign and Wilcoxon tests) and the share of random draws below the witness effect; for the chain it gives, per level, the mean number of components, the mean effect and the mean effect per component.

## Python API

```python
import json
from intervention import relate, candidate_rows, same_task_summary, selections, signature_registry

live = {m: json.load(open(f"analysis/intervention/live/live_{m}.json")) for m in ("gpt2", "pythia410m")}
same_task_summary(candidate_rows(live))["mean_own_minus_other"]      # 1.0814...
```

## Reproducing the paper

**Live matrices.** The live matrices of GPT-2 and Pythia-410M cover 19 target–task groups, 304 prompts and 190 candidate evaluations. They are reused by 38 model-excluded and 19 family-excluded source queries.

**Same-task and concordance figures.** From these matrices and the retrieval scores, `relate_profiles` reproduces every value of Table 3 and every same-task figure:

| Score | Model held out | Family held out | Filtered |
| --- | ---: | ---: | ---: |
| CFS | 0.7012 | 0.6760 | 0.6643 |
| CFS + ILP | 0.6977 | 0.6889 | 0.6819 |
| Membership profile (ILP) | 0.5503 | 0.5368 | 0.5439 |
| Functional WL | 0.6746 | 0.6485 | 0.6392 |
| Directed depth-aware WL | 0.5421 | 0.4573 | 0.4667 |
| Decision tree on CFS | 0.5673 | 0.5404 | 0.5404 |

- **Same-task candidate:** mean CNP 0.3080 against −0.7733 for the other candidates, a paired gap of 1.0814, positive in all 19 groups. It is above the empty circuit in all 19 and 1.8470 below the full model on average.
- **Filtered:** 285 prompts, gap 1.1342.

This holds with the stored retrieval scores and with the scores rebuilt by `retrieval`.

**Prompt audit.** It finds 15 overlapping prompts (3 for GPT-2, 12 for Pythia-410M) and 4 Pythia-410M IOI pairs of unequal length. The Pythia-410M part was rerun here and matches exactly.

**Live runner.** The live runner reproduces the stored Pythia-14M matrix: the same prompts, gates and graph sizes for all 81 candidate evaluations. Per-prompt CNP agrees to within 0.0015 (float32 on another machine and library version).

**Selected-candidate reuse.** The stored reuse run gives 338 queries over 36 pairs (115 within families and 223 across), 253 recovered, 57 accepted (17%) and 27 accepted same-task selections. The per-target counts match the paper's table. Re-evaluating the stored Pythia-14M selections gives the same gates and values to the fourth decimal.

The stored run learned its signatures before the learner was revised. On the pair checked here (GPT-2 → Pythia-14M), Pool A signatures from the current learner reproduce 8 of its 9 selections and distances, and A+B reproduces 4. The ninth is a tie in d_syn (0.0533) that the stored run resolved differently. `--pool A` is therefore the default.
