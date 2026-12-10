# Improved settings

This branch fixes three issues of the paper version and makes the fixes the defaults. Each step keeps a switch that reproduces the paper.

| Fix | Default | Paper |
| --- | --- | --- |
| ILP learns from every prompt split and reads query/key/value inputs ([ilp](ilp.md#settings)) | `ILPConfig()`, `--preset improved` | `ILPConfig.paper()`, `--preset paper` |
| ILP reads the input node as its own type, checks skip connections between components only, and drops facts that hold for every training circuit | `ILPConfig()` | `ILPConfig.paper()` |
| The Causal Functional Signature scores the answer token the model is evaluated on ([cfs](cfs.md#reproducing-the-stored-records)) | `--answer token` | `--answer word --no_task_profiles` |
| Greater-than answers are the unspaced two-digit tokens that continue "... the year 17" ([variants](variants.md#2-filter)) | `filter_variants` | `filter_variants --gt_space_first` |

Outputs of the improved runs go to their own folders (`analysis/learning_improved`, `analysis/cfs_token`, `analysis/intervention/reuse_improved`, `signatures.json`), so the stored paper outputs stay as they are.

## Results so far

**ILP, twelve models.** Fitted on the stored circuits (with the paper's greater-than circuits). Same held-out circuits and class folds as the paper:

| Model-mean macro-F1 | Paper | Improved |
| --- | ---: | ---: |
| A+B | 0.3144 | 0.3872 |
| Depth-two decision tree (refitted on the same circuits) | 0.3206 | 0.3271 |
| Best single condition | 0.2935 | 0.2962 |
| A+B vs tree: models won / lost | 5 / 7 (p = 0.774) | 9 / 3 (p = 0.146) |
| A+B vs best single condition: models won / lost | 5 / 7 (p = 0.774) | 10 / 2 (p = 0.039) |

Only GPT-2 and Pythia-14M have more than one split per variant, so for the other ten models the difference comes from the facts alone. The full table is in [ilp](ilp.md#measured-effect) and [learning](learning.md#improved-settings).

**Pythia-14M pilot of the whole pipeline (CPU).**

1. Refiltering greater-than with the unspaced token kept 713, 723 and 723 of 960 rows per variant (paper: 669, 696, 659). The other pools and splits are unchanged.
2. The nine greater-than circuits were rediscovered (faithfulness at k = 100 from 0.60 to 0.90). k\* stays 100, and the 62 other trimmed circuits are byte-identical to the stored ones.
3. CFS with the answer token changed f(G) by an L1 distance of 0.3 to 2.0 per task (see [cfs](cfs.md#reproducing-the-stored-records)).
4. The improved learner comparison on the new circuits gives A+B 0.4695 (0.4737 with the paper's greater-than circuits); greater-than keeps an F1 of 1.00.

## Baselines and the cross-model test

Within a model, the circuits of a task share many of their components across prompt variants, so the task can be read off the component names: the training circuit with the most edges in common has the same task in 97% of cases (macro-F1 0.971 over the twelve models). The ILP language leaves names out on purpose, so that a description can be run on any model. The within-model comparison therefore measures what that costs; the [cross-model comparison](learning.md#across-models), with a model or a whole family held out, measures what it gains.

Within a model (improved facts, [learning](learning.md#improved-settings)), A+B (0.387) beats every learner on aggregate features, but not the learners on its own vocabulary: a depth-two tree on the propositionalised Pool B patterns gives 0.438, a conjunction of them 0.407 and a WL-kernel SVM 0.399.

With one model held out at a time (improved facts, 115 class folds; [learning](learning.md#across-models)), every method stays close to the all-positive floor:

| Model-mean macro-F1 | Held-out model | IOI F1 |
| --- | ---: | ---: |
| All positive | 0.189 | 0.18 |
| Best single condition | 0.161 | 0.45 |
| Depth-two tree (aggregates) | 0.237 | 0.63 |
| **ILP A+B** | **0.242** | **0.87** |
| WL-kernel SVM | 0.252 | 0.73 |
| Depth-two tree on Pool B patterns | 0.281 | 0.75 |

A+B beats the floor and the single conditions in 10 of 12 held-out models (p = 0.039 each), ties the tree (5 / 7) and the WL-kernel SVM (6 / 6), and loses to the tree on Pool B patterns in 9 of 12 (p = 0.146). IOI is the exception: its circuits share a structure that a clause learned on other models recognises (F1 0.87, higher than every other method), and greater-than and time carry over in part. The eight semantic-role tasks do not carry over with any representation tried here. Head types are the facts meant for this setting; they need the GPU run below.

Three further facts are available ([ilp](ilp.md#settings)): head types, readout nodes and strong edges. On Pythia-14M (within the model, rediscovered greater-than circuits) A+B is 0.470 with the improved facts, 0.433 with head types, 0.464 with readout nodes, 0.504 with the strongest 10% of edges marked, and 0.518 with all three. Head types need a GPU run per model:

```bash
for M in $MODELS; do
  python -m cfs.scripts.compute_head_types --model $M --device cuda
done
python -m learning.scripts.compare_cross_model --models gpt2 gpt2large pythia14m pythia410m pythia1b pythia6.9b \
    Llama3.21B Llama3.23B Qwen2.50.5B Qwen2.51.5B Qwen2.53B Qwen2.57B --extras all --head_types --strong_edges 0.1
```

**Ten models up to 3B, with head types.** Same comparison without Pythia-6.9B and Qwen2.5-7B (96 class folds):

| Model-mean macro-F1 | Improved facts | + head types and strong edges |
| --- | ---: | ---: |
| All positive | 0.189 | 0.189 |
| ILP A+B | 0.212 | 0.180 |
| ILP Pool A | 0.238 | 0.241 |
| Depth-two tree | 0.250 | 0.254 |
| WL-kernel SVM | 0.257 | 0.257 |
| Depth-two tree on Pool B patterns | 0.296 | 0.307 |

With head types, 90 of the 96 A+B clauses use `pb_headtype` and their training F1 rises from 0.36 to 0.40, but their held-out F1 falls: copying and sink are not comparable across families (see [ilp](ilp.md#settings)). A+B also does worse than Pool A alone, because it takes Pool B whenever Pool B fits the training circuits better (in 87 to 91 of 96 folds). Most errors are between semantic roles (see [learning](learning.md#across-models)). Negation, the head-type subset, validation-based selection and operation labels address these points; the runs:

**Fixes for the cross-model test.** Three options target the gap above ([ilp](ilp.md#settings)): `--head_type_names` keeps the four head types that are comparable across families (previous-token, current-token, duplicate-token, induction), `--negation` lets a clause say what a circuit does not contain, and `--selection validation` chooses between Pool A and Pool B on held-out training models instead of training F1. `--labels operation` changes the classes instead of the learner: the eight semantic-role tasks become one class (binding a role), IOI (selecting a name) and greater-than (comparing numbers) one each, so a circuit is classified by the operation it performs rather than by the role it binds ([learning](learning.md#across-models)).

Ten models up to 3B, one model held out at a time; "head types" is the four-type subset with 10% strong edges:

| Model-mean macro-F1 | Task labels (10 classes) | Operation labels (3 classes) |
| --- | ---: | ---: |
| ILP A+B, improved facts | 0.212 | 0.601 |
| + negation | 0.192 | |
| + negation, validation | 0.239 | 0.587 |
| + head types | 0.240 | 0.797 |
| + head types, negation | 0.225 | 0.790 |
| **+ head types, validation** | **0.274** | **0.812** |
| + head types, negation, validation | 0.260 | 0.793 |
| All positive | 0.189 | 0.478 |
| Depth-two tree (aggregates, with head types) | 0.248 | 0.614 |
| WL-kernel SVM | 0.257 | 0.618 |
| Depth-two tree on Pool B patterns (same run as the bold row) | 0.286 | 0.738 |

The head-type subset carries most of the gain (0.212 to 0.240, and 0.601 to 0.797); with all six head types A+B falls to 0.180 instead. Validation-based selection adds 0.034 and 0.015. Negation lowers A+B in every pairing (by 0.007 to 0.020): within a model it gains a little (Pythia-14M +0.005, GPT-2 +0.001), but the absences it learns do not carry over to other models.

With head types and validation, A+B beats the decision tree on 7 of 10 held-out models with either labelling, the WL-kernel SVM on 5 (tasks) and 7 (operations), and the tree on Pool B patterns on 7 and 6, the latter despite that tree's higher task mean (its lead comes from IOI, 0.80 against 0.75, and time, 0.52 against 0.13). None of these differences is significant: with ten held-out models, a sign test needs 9 wins for p < 0.05. Greater-than carries over at F1 0.79 (tree 0.43, WL-kernel SVM 0.10) with clauses such as `arch_greaterthan(C) :- pb_edge(C, V1, V0), pb_headtype(V0, induction), pb_port(V1, V0, v), pb_depth_le(V1, 0.25), pb_depth_ge(V0, 0.25), pb_depth_le(V0, 0.5)`: a node in the first quarter of the model feeds the value input of an induction head between a quarter and half of the depth. Under operation labels the semantic-role class is easy for every method (0.75 to 0.96; all positive 0.91), so the differences there come from IOI and greater-than. Strong edges were on in every head-type run; their separate effect is not measured.

```bash
ALL="gpt2 gpt2large pythia14m pythia410m pythia1b Llama3.21B Llama3.23B Qwen2.50.5B Qwen2.51.5B Qwen2.53B"
TYPES="--head_types --head_type_names previous_token current_token duplicate_token induction --strong_edges 0.1"
for LABELS in "" "--labels operation"; do
  for OPTS in "" "--negation" "--negation --selection validation" "$TYPES" "$TYPES --negation" \
              "$TYPES --selection validation" "$TYPES --negation --selection validation"; do
    for H in $ALL; do
      python -m learning.scripts.compare_cross_model --models $ALL --held_out $H --extras all $LABELS $OPTS \
          > cross_${H}_$(echo $LABELS $OPTS | tr -d ' -').log 2>&1 &
    done
    wait
  done
done
for d in analysis/cross_model_*; do python -m learning.scripts.summarise_learning --in_dir $d > $d/table.md; done
```

Each `OPTS` runs ten held-out models in parallel; the settings with `--selection validation` take about four times as long. Build the tables only once every run has finished (an unfinished folder gives an empty `table.md`).

## Subject-verb agreement and more intervention targets

**SVA as an eleventh task.** Subject-verb agreement from BLiMP ([variants](variants.md#subject-verb-agreement)) adds a fourth operation (agreement) next to binding, selection and comparison, so that the operation labels of the cross-model test have more than one class that is not a single easy majority. It is added to each model's circuit pool at the model's existing k*, so the other circuits do not change: `select_kstar --kstar <k*> --tasks sva`. Pythia-14M pilot (CPU): 1,081, 429 and 168 filtered pairs (v1 to v3); the 71 existing split files and circuit records are unchanged; SVA circuits at k = 100 have a median faithfulness of 0.82; in the live matrix the SVA circuit is the only candidate with a positive CNP on the SVA prompts (+0.76, the others −0.72 to −1.23, the empty circuit −1.14).

**Intervention targets.** The paper evaluates live matrices for GPT-2 and Pythia-410M. `relate_profiles --pair_set up_to_3b` relates retrieval scores to live matrices for all ten models up to 3B, each with a same-family and an other-family source ([intervention](intervention.md#profiles-and-outcomes)).

Per model, on its own GPU (models with greater-than circuits, as in the paper; Qwen2.5 has none):

```bash
python -m data_generation.scripts.generate_variants --tasks sva       # once; downloads BLiMP
K=$(ls -d analysis/${S}-k*_multi | sed -E 's/.*-k([0-9]+)_multi/\1/')
python -m data_generation.scripts.filter_variants --model $M --tasks sva --device cuda
python -m data_generation.scripts.split_variants --model $S
python -m discovery.scripts.discover --model $M --tasks SVA --device cuda
python -m discovery.scripts.select_kstar --model $S --kstar $K --tasks sva
python -m cfs.scripts.compute_cfs --model $M --kstar $K --tasks sva --device cuda --out ./analysis/cfs_token/{model}
python -m intervention.scripts.run_interventions --targets $S --device cuda --online \
    --out_dir ./analysis/intervention/live_up_to_3b
```

Then, on CPU, the retrieval comparison on the same circuits and the concordance over the ten targets:

```bash
python -m retrieval.scripts.compare_retrieval --rules analysis/learning_improved/*/rules.json \
    --cfs_dir analysis/cfs_token --out_dir analysis/retrieval_improved
python -m intervention.scripts.audit_prompts --targets $TARGETS --live_dir ./analysis/intervention/live_up_to_3b \
    --online --out ./analysis/intervention/up_to_3b/prompt_audit.json
python -m intervention.scripts.relate_profiles --pair_set up_to_3b --live_dir ./analysis/intervention/live_up_to_3b \
    --predictions analysis/retrieval_improved/predictions.csv \
    --audit ./analysis/intervention/up_to_3b/prompt_audit.json --out_dir ./analysis/intervention/up_to_3b
```

## Faithfulness of the circuits

k* is the smallest budget at which a model's median circuit reaches faithfulness 0.5, the same budget for every task, so many circuits stay below 0.5 (330 of the 788 circuits of the paper's ten tasks). Median faithfulness at k* (paper circuits; greater-than before the rerun):

| Model | IOI | GT | Ben | Goal | Inst | Loc | Path | Src | Time | Top | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-2 | 0.52 | 0.80 | 0.62 | 0.55 | 0.52 | 0.59 | 0.57 | 0.26 | 0.87 | 0.57 | 0.56 |
| GPT-2-large | 0.18 | 0.98 | 0.44 | 0.43 | 0.49 | 0.63 | 0.54 | 0.36 | 0.85 | 0.35 | 0.53 |
| Pythia-14M | | 0.71 | 0.90 | 0.79 | 0.69 | 0.68 | 0.86 | 0.78 | 1.07 | 0.71 | 0.73 |
| Pythia-410M | 0.34 | 0.65 | 0.57 | 0.55 | 0.53 | 0.55 | 0.61 | 0.30 | 0.78 | 0.55 | 0.56 |
| Pythia-1B | 0.11 | 0.82 | 0.46 | 0.57 | 0.59 | 0.68 | 0.29 | 0.33 | 0.82 | 0.60 | 0.57 |
| Llama-3.2-1B | 0.08 | 0.30 | 0.55 | 0.66 | 0.59 | 0.75 | 0.37 | 0.46 | 0.86 | 0.60 | 0.57 |
| Llama-3.2-3B | 0.16 | 0.73 | 0.60 | 0.67 | 0.48 | 0.63 | 0.45 | 0.44 | 0.89 | 0.53 | 0.59 |
| Qwen2.5-0.5B | 0.14 | | 0.77 | 0.78 | 0.62 | 0.64 | 0.50 | 0.36 | 0.91 | 0.58 | 0.60 |
| Qwen2.5-1.5B | 0.05 | | 0.26 | 0.42 | 0.25 | 0.42 | 0.32 | 0.26 | 0.86 | 0.40 | 0.33 |
| Qwen2.5-3B | 0.31 | | 0.23 | 0.38 | 0.51 | 0.42 | 0.29 | 0.16 | 0.60 | 0.42 | 0.39 |

The SVA circuits are among the most faithful (median 0.60 to 0.86 except Qwen2.5-3B, 0.39), and fall from the simple subject (v1, 0.75 to 0.95 in nine models) to the relative-clause attractor (v3, 0.26 to 0.85; Qwen2.5-3B 0.04 to 0.23). Every circuit is a small part of its model: at most k* edges, 0.2 to 1.5% of the full graph (Pythia-14M: 9% of 1,084 edges).

The stored sweeps show two causes. For GPT-2-large, Llama-3.2-3B and the Qwen2.5 models faithfulness still rises at the largest budget of the sweep (Qwen2.5-1.5B: sweep up to 1,000 edges, 0.5% of its graph). IOI stays near zero even at large budgets outside GPT-2 (Llama-3.2-1B 0.08 at 1,000 edges, GPT-2-large 0.18 at 4,000) and is not monotone in Qwen2.5-0.5B (0.10 at 100 edges, 0.05 at 200), which points at the attribution itself (3 integrated-gradient steps).

**Faithful circuits only.** `--min_faithfulness f` ([ilp](ilp.md#settings)) uses only circuits that reach f, as training, held-out and retrieval circuits, for every task and model. Of the paper's 788 circuits, 640 reach 0.3 and 458 reach 0.5; at 0.5 IOI keeps circuits only in GPT-2 and Pythia-410M, Qwen2.5-1.5B and Qwen2.5-3B keep 16 and 20 of their 76.

```bash
ALL="gpt2 gpt2large pythia14m pythia410m pythia1b Llama3.21B Llama3.23B Qwen2.50.5B Qwen2.51.5B Qwen2.53B"
FINAL="--head_types --head_type_names previous_token current_token duplicate_token induction --strong_edges 0.1 --selection validation"
for F in 0.5 0.3; do
  OUT=analysis/faith$F
  for M in $ALL; do
    python -m learning.scripts.compare_learners --models $M --extras all $FINAL --min_faithfulness $F --out_dir $OUT/learning &
  done; wait
  python -m retrieval.scripts.compare_retrieval --rules $OUT/learning/*/rules.json --cfs_dir analysis/cfs_token --out_dir $OUT/retrieval
  for LABELS in task operation; do
    for H in $ALL; do
      python -m learning.scripts.compare_cross_model --models $ALL --held_out $H --extras all --labels $LABELS $FINAL \
          --min_faithfulness $F --out_dir $OUT/cross_model_$LABELS &
    done; wait
  done
done
```

**Better circuits (pilot).** `discover --method --ig_steps --selection` ([discovery](discovery.md#command-line)) and `summarise_faithfulness` compare discovery settings on a few models and tasks before any full rerun. On Pythia-14M, greedy selection raises the SVA circuit at 50 edges from 0.82 to 0.86 and equals top-n from 100 edges.

For GPT-2 small, the heads that Wang et al. (2022) name in the IOI circuit are a check of the scoring: induction heads 5.5 and 6.9, previous-token heads 2.2 and 4.11, duplicate-token heads 0.1 and 3.0 should score high for those types. They do, except duplicate-token head 0.1, which scores as a current-token head (0.27 duplicate-token): induction 5.5 (0.93) and 6.9 (0.92), previous-token 4.11 (0.99) and 2.2 (0.49), duplicate-token 3.0 (0.67); the other top induction heads are 7.10, 5.1 and 7.2.

## Rerunning the other models

Steps 1 to 3 need a GPU for the larger models; the rest runs on CPU. Run from the repository root with the data and analysis folders of the paper in place.

```bash
MODELS="gpt2 gpt2-large EleutherAI/pythia-14m EleutherAI/pythia-410m EleutherAI/pythia-1b EleutherAI/pythia-6.9b \
meta-llama/Llama-3.2-1B meta-llama/Llama-3.2-3B Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B Qwen/Qwen2.5-7B"

# 1. Greater-than pools with the unspaced token. Models whose pool does not change need no new circuits.
for M in $MODELS; do
  S=$(python -c "from data_generation.pool import model_short; print(model_short('$M'))")
  [ -d data/variants_filtered/$S/greaterthan_v1 ] || continue
  cp -r data/variants_filtered/$S data/variants_filtered_paper_$S
  python -m data_generation.scripts.filter_variants --model $M --tasks greaterthan --device cuda
  cp data/variants_filtered_paper_$S/coverage.json data/variants_filtered/$S/coverage_paper.json
  if cmp -s data/variants_filtered/$S/greaterthan_v1/prompts.csv data/variants_filtered_paper_$S/greaterthan_v1/prompts.csv; then
    echo "$S: greater-than unchanged"; continue
  fi
  # 2. New splits (only the greater-than files change) and new greater-than circuits
  python -m data_generation.scripts.split_variants --model $S
  python -m discovery.scripts.discover --model $M --tasks GreaterThan --device cuda --overwrite
  # k* may change; the trimmed pool is written to analysis/<model>-k<k*>_multi
  python -m discovery.scripts.select_kstar --model $S
done

# 3. CFS with the answer token, one circuit per task
for M in $MODELS; do
  python -m cfs.scripts.compute_cfs --model $M --device cuda --out ./analysis/cfs_token/{model}
done
```

The refiltering keeps the token-count check on (the paper filtered greater-than without it), so every new pair can be patched position by position. `filter_variants --tasks greaterthan` rewrites `coverage.json` with the greater-than pools only; the copy keeps the paper's. If `select_kstar` reports another k\* than before, move the old `<model>-k<k*>_multi` folder away so that the scripts find a single one.

```bash
# 4. Learner comparison, summary and comparison with the paper run (CPU)
python -m learning.scripts.compare_learners --models gpt2 gpt2large pythia14m pythia410m pythia1b pythia6.9b \
    Llama3.21B Llama3.23B Qwen2.50.5B Qwen2.51.5B Qwen2.53B Qwen2.57B --refit
python -m learning.scripts.summarise_learning
python -m learning.scripts.summarise_learning --class_folds_of analysis/learning \
    --out analysis/learning_improved/summary_paper_folds.json
python -m learning.scripts.compare_presets --first analysis/learning_improved/summary_paper_folds.json \
    --second analysis/learning/summary.json

# 5. Signatures, hierarchy, retrieval, export (CPU)
for S in gpt2 gpt2large pythia14m pythia410m pythia1b pythia6.9b Llama3.21B Llama3.23B \
         Qwen2.50.5B Qwen2.51.5B Qwen2.53B Qwen2.57B; do
  python -m ilp.scripts.learn_signatures --model $S
done
python -m hierarchy.scripts.build_hierarchy --rules analysis/learning_improved/*/rules.json \
    --table_out analysis/hierarchy_improved/clause_activations.json --out analysis/hierarchy_improved/order_results.json
python -m hierarchy.scripts.verify_hierarchy --order analysis/hierarchy_improved/order_results.json \
    --out analysis/hierarchy_improved/verification.json
python -m retrieval.scripts.compare_retrieval --rules analysis/learning_improved/*/rules.json \
    --cfs_dir analysis/cfs_token --out_dir analysis/retrieval_improved
python -m retrieval.scripts.summarise_retrieval --in_dir analysis/retrieval_improved

# 6. Selected-candidate reuse (GPU for the evaluations)
python -m intervention.scripts.reuse_candidates --device cuda
```

The live intervention matrices (`run_interventions`) do not depend on the ILP settings or the CFS answer; for models with new greater-than circuits, their greater-than rows change and are worth rerunning.
