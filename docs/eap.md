# Circuit Discovery (EAP)

This module finds circuits with edge attribution patching (EAP) and its integrated-gradients variant EAP-IG (Hanna et al., 2024). Every edge between model components is scored by how much it carries the difference between a clean and a corrupted prompt. The highest-scoring edges form the circuit, which is then evaluated by patching every other edge with corrupted activations.

The module is imported as `eap`. It works with TransformerLens `HookedTransformer` models and reads the pair files written by [data_generation](variants.md).

## Model setup

```python
import transformer_lens as tl

model = tl.HookedTransformer.from_pretrained("EleutherAI/pythia-1b", device="cuda")
model.cfg.use_attn_result = True
model.cfg.use_split_qkv_input = True
model.cfg.use_hook_mlp_in = True
model.cfg.ungroup_grouped_query_attention = True    # needed for Qwen2.5 and Llama-3.2
```

`attribute` raises an `AssertionError` if any of these is missing.

## Configuration

```python
from eap import EAPConfig

config = EAPConfig(
    method="EAP-IG-inputs",     # see the methods table below
    ig_steps=3,                 # integrated-gradient steps
    top_k=200,                  # edges in the exported circuit
    batch_size=10,              # pairs per batch
    k_sweep=[100, 200, 500],    # also measure faithfulness at these budgets
    track_last_token_only=False,
    log_dir=None,               # set to write <log_dir>/eap_graphs/<model>_graph_step_<step>.json/.pt
    save_json=True,
    save_pt=True,
    compute_validation=False,   # epsilon-minimality and permutation test (slow)
    epsilon=0.05,
    n_permutations=100,
    validation_verbose=True,
)
```

`EAPConfig()` is the paper setting for the attribution: EAP-IG on the inputs, three steps, batches of ten. The paper runs chose `top_k` and `k_sweep` per model, as described in [discovery](discovery.md).

## Discovering a circuit

```python
from eap import EAPAnalyzer, EAPConfig

analyzer = EAPAnalyzer(EAPConfig(top_k=500, k_sweep=[100, 200, 500]))
results, graph = analyzer.analyze(model, "./analysis/pythia1b/splits_variants/goal_v1_s0.csv",
                                  model_name="pythia1b")

results["faithfulness"]                  # recovered share of the full-minus-empty contrast
results["k_sweep"]["200"]["faithfulness"]
graph.count_included_edges()             # at most 500 after pruning
```

The pair file needs the columns `clean`, `corrupted`, `correct_idx` and `incorrect_idx`. The analyzer:

1. scores every edge with `attribute`, using the CNP metric (the log-probability gap between the correct and incorrect answer at the last token);
2. keeps the `top_k` edges by absolute score, then prunes components that have lost all incoming or all outgoing edges, so a circuit can have fewer than `top_k` edges;
3. evaluates the full model, the circuit and the empty graph on the same pairs, and computes faithfulness as `(circuit - empty) / (full - empty)`;
4. evaluates each budget of `k_sweep`. Scores do not depend on the budget and top-k circuits are nested, so this is one evaluation per budget.

Results:

| Key | Meaning |
| --- | --- |
| `baseline_performance` | Mean CNP of the full model |
| `circuit_performance` | Mean CNP with only the circuit's edges carrying clean activations |
| `ablated_performance` | Mean CNP of the empty graph |
| `faithfulness`, `faithfulness_simple` | `(circuit - empty) / (full - empty)` and `circuit / full` |
| `k_sweep` | `{budget: {circuit_performance, faithfulness}}` when `k_sweep` is set |
| `num_edges_in_circuit`, `num_nodes_in_circuit` | Size of the circuit |
| `performance_drop`, `performance_drop_pct` | `full - circuit`, absolute and in percent |
| `epsilon_minimal`, `permutation_pvalue`, `statistically_significant` | Only with `compute_validation` |

## Lower-level use

```python
from functools import partial
from eap import Graph, PairDataset, attribute, cnp_metric, evaluate_graph, evaluate_baseline

loader = PairDataset("./analysis/pythia1b/splits_variants/goal_v1_s0.csv").to_dataloader(10)
graph = Graph.from_model(model)
attribute(model, graph, loader, partial(cnp_metric, loss=True, mean=True),
          method="EAP-IG-inputs", ig_steps=3)
graph.apply_topn(200, True)                     # by absolute score, then pruned
circuit = evaluate_graph(model, graph, loader, partial(cnp_metric, loss=False, mean=False))
full = evaluate_baseline(model, loader, partial(cnp_metric, loss=False, mean=False))
graph.to_json("goal_v1_s0.json")                # Graph.from_json reloads it
```

`graph.apply_threshold`, `graph.apply_greedy` and `graph.prune` are the other selection rules; `graph.to_image(path)` draws the circuit (needs `pygraphviz`).

## Methods

| Method | Scores |
| --- | --- |
| `EAP-IG-inputs` | Gradients averaged over `ig_steps` interpolations of the input embeddings from corrupted to clean (the paper setting) |
| `EAP-IG-inputs-vary-length` | The same for pairs whose clean and corrupted prompts differ in length, anchored at each prompt's last token |
| `EAP` | One gradient at the clean input times the activation difference |
| `EAP-IG-activations` | Integrated gradients over interpolated activations instead of input embeddings |
| `clean-corrupted` | Gradients averaged over the clean and the corrupted input |
| `information-flow-routes` | Information flow routes (Ferrando et al., 2024); no metric needed |
| `exact` | Patching each edge in turn; slow, for small models |

`intervention` can be `patching` (corrupted activations, the default), `zero`, `mean` or `mean-positional`; the mean interventions need an `intervention_dataloader`.

## Prompt length

Activations are compared position by position, so clean and corrupted prompts are padded to the longest prompt of their batch. With `EAP-IG-inputs`, a batch whose clean and corrupted prompts pad to different lengths is skipped with a message, and the scores average over the remaining batches. Pools filtered with the default token-count check have no such batches. Pools filtered with `--allow_unequal_length`, as for ten of the paper models, can: in Pythia-14M path v2, for example, two of five batches are skipped. `EAP-IG-inputs-vary-length` keeps such batches.

## Validation statistics

```python
from functools import partial
from eap import compute_validation_statistics, cnp_metric

stats = compute_validation_statistics(graph=graph, model=model, dataloader=loader,
                                      metric_fn=partial(cnp_metric, loss=False, mean=False),
                                      baseline_performance=full.mean().item(),
                                      epsilon=0.05, n_permutations=100)
stats["epsilon_minimal"], stats["permutation_pvalue"]
```

Epsilon-minimality removes each circuit edge in turn and checks that performance drops by more than `epsilon`; the permutation test compares the circuit with random circuits of the same size.

## Differences from the original code

- The analyzer no longer exports circuits to OWL; that is done by the export module from the returned results and graph.
- Model calls go straight to the TransformerLens model; the branches for the earlier in-house transformer types are gone.
- `compute_mean_activations` uses the model's device instead of a fixed `cuda`.
- The copies `to_image1` to `to_image4`, the unused `CNPDataset`, the node-attribution module (which did not run with the default graph) and the path-patching methods (which needed a package that is not part of this repository) are removed.
- Debug prints are removed; the message for a skipped batch is kept.
- On four Pythia-14M splits, the edge scores, the selected circuit, every result value and the saved graph JSON are identical to the original code, and faithfulness agrees with the stored paper results (computed on GPU) to within 4e-5 with the same circuit sizes.
