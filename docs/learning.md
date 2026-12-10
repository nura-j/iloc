# Learner comparison

`learning` compares the ILP learner with simpler, interpretable controls on held-out prompt variants. For each model, the held-out circuit of each task and prompt variant is the lowest split, at k*. Each fold holds out one variant. For every task with at least two training positives and a held-out circuit, seven methods are fitted on the other variants, with the task's circuits as positives and the other tasks' circuits as negatives. Each method is then applied to every held-out circuit.

With the improved settings (`--preset improved`, the default) every method, the controls included, is fitted on all splits of the training variants and on the improved facts of `ILPConfig()` ([ilp](ilp.md#settings)). With `--preset paper` they are fitted on the lowest split only, with `ILPConfig.paper()`, as in the paper. The held-out circuits are the same in both. With all splits, a task whose circuits cover only two variants can reach two training positives in folds that the paper skips (GPT-2 IOI: 29 class folds instead of 27).

| Method | What is fitted |
| --- | --- |
| `A` | The Pool A clause with the best training F1 (`ilp`) |
| `B` | The Pool B clause with the best training F1 (`ilp`) |
| `A+B` | The better of the two: training F1, then fewer atoms, then text |
| `A_without_motifs` | Pool A candidates with their `has_motif` atoms removed, selected as Pool A is |
| `single_condition` | One threshold on a scalar feature, or the presence of one named motif |
| `scalar_only` | One threshold on a scalar feature |
| `tree_depth2` | A depth-two decision tree on the scalar features and motif indicators: Gini, balanced class weights, seed 42 |

Further baselines are added with `--extras` (or `--extras all`):

| Method | What is fitted |
| --- | --- |
| `all_positive` | Nothing: every held-out circuit is predicted positive (the floor) |
| `conjunction` | The best conjunction of up to three single conditions (beam search of width 8, by training F1, then fewer false positives, fewer conditions, text): one rule over the aggregate features, the propositional counterpart of a clause |
| `prop_tree` | A depth-two tree on propositionalised Pool B patterns: typed nodes and readout nodes by depth bin, typed edges by depth bins and input port, typed two-edge paths (and head types with `head_types`) |
| `prop_conjunction` | The best conjunction of up to three such patterns |
| `wl_svm` | A linear SVM (balanced class weights) on L2-normalised Weisfeiler-Lehman subtree counts of the circuit graph, node labels type and depth bin; the iterations (0–2) and C (0.1, 1, 10) are chosen inside the training circuits by holding out each of their variants |
| `nearest_circuit` | The class of the training circuit with the most edges in common (Jaccard on component names); within a model only |

Depth bins cut relative depth at 0.25, 0.5 and 0.75, as the Pool B depth grid. The propositionalised baselines test whether the relational search adds anything to its own vocabulary; the WL-kernel SVM is a standard graph classifier without a readable rule; the nearest circuit uses the component names, which carry no meaning across models.

The scalar features are `num_nodes`, `rel_size`, `component_ratio_float`, `depth_min`, `depth_max`, `depth_mean`, `density`, `skip_connections` and `hub_count` (see `ilp.features`). Thresholds are the midpoints between consecutive distinct training values, plus a cut just below the smallest value and one just above the largest, in both directions. A single condition is chosen by training F1, then fewer false positives, then its JSON description.

Prediction counts are pooled over the folds before the task F1. A model's macro-F1 averages its tasks, and the reported score averages the models. Contrasts use the model as the unit, through an exact two-sided sign test over the models whose scores differ.

The refit learns A, B and A+B once per task on all variants. It describes the selected patterns and is not a held-out result.

## Running the comparison

```bash
python -m learning.scripts.compare_learners --models pythia14m gpt2 --refit
python -m learning.scripts.summarise_learning
python -m learning.scripts.compare_learners --models pythia14m gpt2 --preset paper
python -m learning.scripts.summarise_learning --in_dir analysis/learning
```

| Argument | Purpose |
| --- | --- |
| `--models` | Model folder names. |
| `--results_template` | Circuit folder, default `./analysis/{model}-k{kstar}_multi/results`. |
| `--kstar` | Edge budget, with a single model (default: the single matching folder). |
| `--path_root` | Folder that the stored circuit paths are relative to (default `.`). |
| `--preset` | `improved` (default) or `paper`. |
| `--out_dir` | Default `./analysis/learning_improved`, or `./analysis/learning` with `--preset paper`. Each model gets a folder `<out_dir>/<model>/`. |
| `--refit` | Also learn A, B and A+B on all variants. |
| `--extras` | Further baselines (names above, or `all`). A rerun adds missing ones to stored fits without refitting the others. |
| `--head_types`, `--head_types_dir`, `--head_type_names`, `--readout`, `--strong_edges`, `--negation`, `--selection` | The opt-in ILP facts and options ([ilp](ilp.md#settings)); every method is fitted on the same circuits, and the output folder is `analysis/learning_<preset>`. |
| `--min_faithfulness` | Use only circuits with at least this faithfulness, for every method, as training and as held-out circuits ([ilp](ilp.md#settings)). A variant without such circuits has no fold. |

Each model's folder holds `rules.json`, `folds.csv` (one row per fold, task and method), `predictions.csv` (one row per held-out circuit) and, with `--refit`, `refit_rules.json`. `rules.json` is a checkpoint: a rerun reuses the fits whose training and held-out circuits and preset are unchanged. Its items record the preset (items without one are the paper's). It is also the rules format that `hierarchy.scripts.build_hierarchy --rules` reads.

`summarise_learning` reads every model folder of `--in_dir` (default `./analysis/learning_improved`), or `--models` only. `--class_folds_of <folder>` keeps only the class folds that another comparison also has, so that two settings are compared on the same folds. It writes `summary.json` with the following:
- the task F1 averaged over eligible models, and the per-model macro-F1 with its model mean and sample standard deviation;
- A+B against every other method, plus Pool A against Pool A without motifs (mean difference, wins, losses, ties and sign-test p);
- how often A+B took the Pool B clause, by a strict training win or on a tie;
- the tie-policy check, which keeps Pool A on every training-F1 tie without refitting;
- the refit's selected pools and the edge counts of its Pool B clauses.

`compare_presets` compares two summaries model by model, for example the improved run (restricted to the paper's folds) against the paper run:

```bash
python -m learning.scripts.summarise_learning --class_folds_of analysis/learning \
    --out analysis/learning_improved/summary_paper_folds.json
python -m learning.scripts.compare_presets --first analysis/learning_improved/summary_paper_folds.json \
    --second analysis/learning/summary.json
```

It prints, for every method, both model-mean macro-F1s, their difference and a sign test over the models, and writes them to `vs_learning.json` next to `--first`.

## Across models

`compare_cross_model` holds out each model in turn: every method is fitted on the other models' circuits (`--regime model`) or on the models of other families (`--regime family`), with the task's circuits as positives, and applied to the held-out model's circuits (the lowest split of each variant). Component names do not carry over between models, so this is where a description that abstracts from them should pay off; `nearest_circuit` is left out.

```bash
python -m learning.scripts.compare_cross_model --models gpt2 gpt2large pythia14m pythia410m pythia1b pythia6.9b \
    Llama3.21B Llama3.23B Qwen2.50.5B Qwen2.51.5B Qwen2.53B Qwen2.57B --extras all
python -m learning.scripts.summarise_learning --in_dir analysis/cross_model_improved
```

| Argument | Purpose |
| --- | --- |
| `--models` | Every model whose circuits take part. |
| `--held_out` | Models to hold out (default: all), e.g. to split a run over machines. |
| `--regime` | `model` (default) or `family`. |
| `--labels` | `task` (default), or `operation`: the eight semantic-role tasks form one class, IOI, greater-than and SVA one each. |
| `--preset`, `--extras`, `--head_types`, `--head_type_names`, `--readout`, `--strong_edges`, `--negation`, `--selection`, `--min_faithfulness` | As for `compare_learners`. |
| `--balance_seed` | With `--labels operation`: per model and prompt variant, keep a random sample of the role circuits as large as one task's (normally 3), drawn across the eight roles, so that the role class is no larger than the others. The seed fixes the sample; several seeds give several samples. |
| `--out_dir` | Default `./analysis/cross_<regime>_<preset>`, with `_operation` for `--labels operation` and `_balanced<seed>` for `--balance_seed`. |

With the improved facts and one model held out at a time (12 models, 115 class folds):

| Learner | Model-mean macro-F1 | A+B wins / losses / ties | Sign test p |
| --- | ---: | --- | ---: |
| Pool A | 0.2068 | 7 / 5 / 0 | 0.774 |
| Pool B | 0.2273 | 7 / 0 / 5 | 0.016 |
| A+B | 0.2422 | | |
| Pool A without motifs | 0.1807 | 10 / 2 / 0 | 0.039 |
| Best single condition | 0.1613 | 10 / 2 / 0 | 0.039 |
| Best single scalar condition | 0.1738 | 9 / 3 / 0 | 0.146 |
| Depth-two decision tree | 0.2373 | 5 / 7 / 0 | 0.774 |
| All positive | 0.1894 | 10 / 2 / 0 | 0.039 |
| Best conjunction (≤ 3 conditions) | 0.1311 | 11 / 1 / 0 | 0.006 |
| Depth-two tree on Pool B patterns | 0.2805 | 3 / 9 / 0 | 0.146 |
| Best conjunction of Pool B patterns | 0.1752 | 10 / 2 / 0 | 0.039 |
| WL-kernel SVM | 0.2522 | 6 / 6 / 0 | 1 |

Only IOI carries over well (A+B 0.87, tree on Pool B patterns 0.75, WL-kernel SVM 0.73, tree 0.63); greater-than and time carry over in part, the semantic-role tasks hardly at all.

Most errors are between semantic roles: of the false positives of A+B on the role tasks (ten models up to 3B), 611 of 707 are circuits of another role task, and so are 1,023 of 1,107 for the tree on Pool B patterns and 425 of 464 for the WL-kernel SVM. Without component names the eight role tasks look alike, which bounds every method: if they cannot be told apart and IOI and greater-than are found perfectly, the macro-F1 over ten tasks is at most (1 + 1 + 8 × 0.22) / 10 ≈ 0.38, 0.22 being the F1 of a role class that takes all 24 role circuits for its 3 positives. `--labels operation` asks the question the descriptions can answer: which operation a circuit performs. With the head-type subset and validation-based selection, A+B reaches 0.274 with task labels and 0.812 with operation labels, the highest mean of all methods with operation labels ([improved](improved.md#baselines-and-the-cross-model-test)).

Each held-out model gets a folder with `rules.json` (a checkpoint), `folds.csv` and `predictions.csv` in the format above (fold 0), so `summarise_learning` and `compare_presets` apply, with the held-out model as the unit of the sign tests. On a CPU, one task of one held-out model takes one to four minutes with all twelve models.

## Python API

```python
from ilp import ILPConfig
from learning import compare_model, results_dir, summarise
from learning.compare import inventory_splits, training_inventory

config = ILPConfig()                                                     # or ILPConfig.paper()
circuits = inventory_splits(results_dir("pythia14m"), ".", config)       # {task: {fold: [circuits]}}
held = {t: {f: es[0] for f, es in folds.items()} for t, folds in circuits.items()}
rules, rows, predictions = compare_model("pythia14m", held, config, training=training_inventory(circuits, config))
summary = summarise(rules, predictions)
summary["methods"]["A+B"]["per_model"]                                   # {'pythia14m': 0.474...}
```

`learning.baselines` has the controls on their own: `best_condition(examples, truth)`, `fit_tree(train, truth, held)` and `without_motifs(candidates_a, examples, truth)`. `learning.summary` has `sign_test(differences)`, `contrast(table, first, second)`, `compare_summaries(first, second)` and `format_table(summary)`. `inventory(results_dir, path_root, config)` gives the lowest split only, `{task: {fold: circuit}}`.

## Improved settings

On the same 12 models and 342 class folds, fitted on all splits with the improved facts (see [ilp](ilp.md#measured-effect) for the comparison with the paper run):

| Learner | Model-mean macro-F1 | A+B wins / losses / ties | Sign test p |
| --- | ---: | --- | ---: |
| Pool A | 0.2770 | 11 / 1 / 0 | 0.006 |
| Pool B | 0.3758 | 5 / 4 / 3 | 1 |
| A+B | 0.3872 | | |
| Pool A without motifs | 0.2290 | 11 / 1 / 0 | 0.006 |
| Best single condition | 0.2962 | 10 / 2 / 0 | 0.039 |
| Best single scalar condition | 0.2963 | 10 / 2 / 0 | 0.039 |
| Depth-two decision tree | 0.3271 | 9 / 3 / 0 | 0.146 |
| All positive | 0.1899 | 12 / 0 / 0 | 0.0005 |
| Best conjunction (≤ 3 conditions) | 0.2807 | 10 / 2 / 0 | 0.039 |
| Depth-two tree on Pool B patterns | 0.4383 | 5 / 7 / 0 | 0.774 |
| Best conjunction of Pool B patterns | 0.4067 | 6 / 6 / 0 | 1 |
| WL-kernel SVM | 0.3988 | 6 / 6 / 0 | 1 |
| Nearest circuit (shared edges) | 0.9713 | 0 / 12 / 0 | 0.0005 |

A+B beats every learner on the aggregate features, but not the learners on its own vocabulary: a depth-two tree or a conjunction over the propositionalised Pool B patterns does as well or better, and so does the WL-kernel SVM. Within a model the component names identify the task almost perfectly (nearest circuit), so this setting measures what the model-independent descriptions give up rather than what they gain; the [cross-model comparison](#across-models) tests the latter. With the paper's facts the further baselines give 0.2631 (conjunction), 0.3809 (tree on Pool B patterns), 0.3530 (conjunction of Pool B patterns), 0.3936 (WL-kernel SVM) and 0.9583 (nearest circuit), against 0.3144 for A+B (A+B against the WL-kernel SVM: 2 wins, 10 losses, p = 0.039).

Only GPT-2 and Pythia-14M have more than one split per variant; for the other ten models the training circuits are the same in both settings and only the facts differ. With all 344 class folds (GPT-2 IOI included) A+B gives 0.3907 and the tree 0.3295, with the same wins and losses. The greater-than circuits are those of the paper, discovered with the spaced answer token (see [variants](variants.md)).

## Reproducing the paper

Use `--preset paper`. The paper's comparison covers 12 models and 342 class folds. Summarising the stored rules and predictions with `learning.summary` gives every number below. Rerunning `compare_learners` on Pythia-14M and GPT-2 reproduces their stored rules exactly: every clause, condition, threshold, tree and candidate count, and all 3,528 held-out predictions.

| Learner | Model-mean macro-F1 | Mean IOI F1 | A+B wins / losses / ties | Sign test p |
| --- | ---: | ---: | --- | ---: |
| Pool A | 0.2588 | 0.6071 | 10 / 1 / 1 | 0.012 |
| Pool B | 0.2816 | 0.4859 | 8 / 4 / 0 | 0.388 |
| A+B | 0.3144 | 0.7603 | | |
| Pool A without motifs | 0.2263 | 0.4799 | 10 / 2 / 0 | 0.039 |
| Best single condition | 0.2935 | 0.6917 | 5 / 7 / 0 | 0.774 |
| Best single scalar condition | 0.3009 | 0.6817 | 5 / 7 / 0 | 0.774 |
| Depth-two decision tree | 0.3206 | 0.7583 | 5 / 7 / 0 | 0.774 |

Further results:
- Per-model standard deviations are 0.081 for A+B and 0.076 for Pool A.
- Pool A beats Pool A without motifs in 8 models and loses in 4 (p = 0.388).
- A+B takes the Pool B clause in 206 of the 342 folds: 178 by a strictly higher training F1 and 28 on a tie.
- Keeping Pool A on every training-F1 tie gives 0.3084.
- The refit selects Pool B for 72 of 115 model–task pairs, and 62 of those 72 clauses contain two or three edges.
