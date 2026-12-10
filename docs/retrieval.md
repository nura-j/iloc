# Cross-model retrieval

`retrieval` asks whether a circuit's profile picks out the circuit for the same task in another model. Each model has one circuit per task, the one its Causal Functional Signature (CFS) was computed on. Each circuit is used as a query against every other model's set of task circuits (its registry). The circuit for the same task is the positive, and every other circuit in that registry is a negative.

## Representations

| Score | Profile | Fitted on |
| --- | --- | --- |
| `CFS` | The 16-entry comparison vector f(G) (`cfs.functional_vector`), compared by cosine after standardisation | Permitted circuits (mean and SD) |
| `ILP_bank` | Membership profile: which clauses of the bank the circuit satisfies, compared by cosine | The bank (permitted origins) |
| `CFS_ILP_equal` | Mean of the CFS and membership scores | Nothing |
| `structural_profile` | Six structural features plus motif indicators, compared by cosine after standardisation | Permitted circuits |
| `WL_depth` | Directed Weisfeiler–Leman histogram over three refinements, starting from component type and relative-depth quarter, compared by cosine | Nothing |
| `WL_functional` | The same, with each node's initial label extended by its DLA sign, its DLA mass relative to the circuit mean (cuts 0.5, 1 and 2) and its dominant attention role | Nothing |
| `tree_*` | Unrestricted-depth multiclass trees (balanced, seed 42) on CFS, structural, membership features or combinations; the score is the probability of the queried task | Permitted circuits |
| `CFS_plus_*` | Equal-weight CFS + `WL_depth`, `WL_functional` or `structural_profile` (post-hoc combinations, not swept) | Nothing |

The six structural features are:
1. the number of components over model capacity;
2. the attention fraction;
3. the minimum relative depth;
4. the maximum relative depth;
5. the mean relative depth;
6. edges per stored node.

WL histograms only use edges between stored nodes, as the ILP evaluator does.

The clause bank is collected from one held-out fold of the learned rules. These are the fits on prompt variants one and two: `learning.compare_learners` outputs, or the stored ablation rules. Every body is evaluated on every circuit (`hierarchy.bank.activation_values`).

**Exclusion.** For each target model, a regime removes either the target model (`leave_target_model_out`) or its whole family (`leave_target_family_out`) from everything that is fitted. That covers clause origins, standardisation, the motif vocabulary and the trees. A body stays in the bank if at least one of its origins is permitted. Queries are the permitted circuits whose task the target also has.

**Score.** The score of a query is its pairwise AUROC: the share of negatives that the positive outscores. Differences within 1e-12 count as half. Means are taken over queries (`all_different_models`), and separately within and across families.

## Running the comparison

```bash
python -m retrieval.scripts.compare_retrieval --rules analysis/learning_improved/*/rules.json --cfs_dir analysis/cfs_token
python -m retrieval.scripts.summarise_retrieval
python -m retrieval.scripts.source_only_retrieval --rules analysis/learning_improved/*/rules.json
```

| Argument | Purpose |
| --- | --- |
| `--rules` | Rules files in the learner-comparison format (one per model, or the stored list). |
| `--fold` | Held-out fold whose clauses form the bank (default: the last, fitted on variants one and two). |
| `--root`, `--cfs_dir` | CFS records are read from `<root>/<cfs_dir>/<model>/<task>.json`, default `analysis/cfs_scaled`. |
| `--results_template` | Circuit folder; the record's `meta.kstar` and `meta.split` name the circuit. |
| `--no_combinations` | Skip the post-hoc `CFS_plus_*` scores. |

The circuits are read with the ILP settings the rules were learned with (`ilp.config.rules_config`), so the clause bank is evaluated on the same facts it was learned from; rules files learned with different settings are refused. Rules learned with `--min_faithfulness f` also leave out of retrieval every candidate whose circuit is below f. The paper's run uses `--rules analysis/learning/*/rules.json` (or the stored ablation rules) and the stored CFS records in `analysis/cfs_scaled`.
| `--out_dir` | Default `./analysis/retrieval`. |

`compare_retrieval` writes the following files:
- `queries.csv`: per-query AUROC.
- `predictions.csv`: every candidate score.
- `summary.json`: means by regime, by relation, per target and per task.
- `banks.json`: per target and regime, the permitted clauses with their origins, the standardisation statistics and the tree sizes.
- `profiles.json` and `clause_activations.json`.

`summarise_retrieval` adds two files:
- `bootstrap.json`: 95% intervals from resampling the twelve target models (2,000 draws, seed 42), and paired contrasts on the same draws.
- `complementarity.json`: for each representation, the queries whose same-task candidate ranks first, and how far these overlap. It also covers three fixed ways of combining CFS with the membership profile: equal-weight scores, mean normalised rank, and CFS with the membership rank as a tie-break. Scores are rounded to 12 decimals before ranking, so values equal up to floating-point noise tie. `--raw_ties` ranks the raw scores.

**Source-only retrieval** restricts the bank to the clauses learned in one source model. It scores each target's variant-3 circuits against the mean profile of the source task's two training circuits, over all circuits (344 for the twelve models). It compares the membership profiles of the Pool A, Pool B and joint banks with scalar, motif, identity, tree and WL baselines, and reports same-model, within-family and cross-family queries separately.

## Python API

```python
import json
from hierarchy.bank import activation_values, collect_bodies
from retrieval import load_profiles, compare, cluster_bootstrap, complementarity

records = load_profiles(".")                                   # 115 circuits with CFS
bodies, origins = collect_bodies([json.load(open("analysis/ablation_rules.json"))])
out = compare(records, bodies, origins, activation_values(bodies, [r.example for r in records]))
out["summary"]["leave_target_model_out"]["all_different_models"]["CFS"]["query_mean_auc"]   # 0.6988...
boot = cluster_bootstrap(out["queries"])
```

## Reproducing the paper

The tables below use the 115 stored CFS records, their circuits, and fold 2 of the stored ablation rules (194 bodies). The rebuilt activation table is identical to the stored one, and every CFS, membership, structural, WL and combination score matches the stored scores.

| Representation | Model held out | Family held out |
| --- | --- | --- |
| CFS | 0.6988 [0.673, 0.723] | 0.6795 [0.656, 0.700] |
| Functional WL | 0.6409 [0.621, 0.659] | 0.6216 [0.602, 0.642] |
| Depth-aware WL | 0.5867 [0.564, 0.606] | 0.5789 [0.557, 0.601] |
| Structural profile | 0.5583 [0.542, 0.573] | 0.5533 [0.535, 0.570] |
| ILP membership profile | 0.5313 [0.516, 0.546] | 0.5264 [0.505, 0.545] |
| CFS + depth-aware WL | 0.7095 [0.688, 0.728] | 0.6858 [0.664, 0.703] |
| CFS + functional WL | 0.7081 [0.685, 0.729] | 0.6905 [0.667, 0.711] |
| CFS + ILP | 0.7000 [0.673, 0.723] | 0.6790 [0.655, 0.701] |
| CFS + structural profile | 0.6696 [0.650, 0.689] | 0.6568 [0.633, 0.678] |

Further results:
- **Paired contrasts:** CFS + ILP minus CFS is +0.0012 [−0.0054, +0.0071] with the model held out and −0.0005 [−0.0101, +0.0085] with the family held out.
- **Within and across families:** with the model held out, CFS + ILP scores 0.7801 within families and 0.6782 across families.
- **First-ranked successes:** with the model held out, CFS ranks the same-task candidate first on 412 of 1,222 queries, the membership profile on 149 and functional WL on 289. Of the membership profile's 149, 86 are queries the CFS misses and 104 are queries functional WL misses. Taking the better of CFS and the membership profile on each query gives 498, and 363 with the family held out.
- **Source-only retrieval:** the joint membership profile reaches 0.6787 on same-model queries, 0.5724 within families and 0.5263 across families. Depth-aware WL reaches 0.5725 across families.

**Decision tree on CFS:** with the model held out, the rebuilt score is 0.7131 against the stored 0.7030, and the interval is [0.665, 0.764]. With the family held out it matches exactly (0.6348). The unrestricted trees have many exactly tied best splits: for example, 31 of the 43 internal nodes of the Qwen2.5-3B tree. Which tied split is chosen depends on floating-point detail, and so on the machine. Three other trees differ for a few targets for the same reason (`tree_structural` and `tree_ILP_structural`). No other score is affected. Every scikit-learn version from 1.3 to 1.7 gives the same trees on Linux. The stored values came from a Mac.

The stored complementarity figures use raw scores. Rebuilt membership scores differ from them by about 3e-15 and change the order of a few exact ties, which is why the default rounds to 12 decimals. With rounding, all the counts above hold for both the stored and the rebuilt scores. The mean-rank combination gives 0.6404 with the model held out; the paper reports 0.6406, from the raw stored scores (`--raw_ties`).
