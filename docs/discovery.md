# Circuit Discovery Runs

This module runs [EAP-IG](eap.md) for one model over every task, prompt variant and split, writes one record per circuit, and chooses the edge budget k* from the measured faithfulness.

The module is imported as `discovery`. It reads the split files written by [data_generation](variants.md) and writes the circuit records that the later stages read.

## Command line

```bash
python -m discovery.scripts.discover --model EleutherAI/pythia-1b --device cuda
python -m discovery.scripts.select_kstar --model pythia1b
```

`discover` reads `analysis/<model>/splits_variants/<task>_<variant>_s<i>.csv` and writes `analysis/<model>_multi/results/<task>_<variant>_s<i>_results.json`. A circuit that already has a record is skipped, so an interrupted run continues where it stopped.

| Argument | Purpose |
| --- | --- |
| `--model` | Hugging Face model name. |
| `--tasks` | Tasks to run (default: all; tasks without split files are reported and skipped). |
| `--variants` | Prompt variants (default: `v1 v2 v3`). |
| `--n_splits` | Splits per task and variant (default: `3`). |
| `--top_k` | Edges in the exported circuit (default: the largest budget of the sweep). |
| `--k_sweep` | Comma-separated budgets at which faithfulness is measured (default: per model). |
| `--batch_size`, `--dtype` | Pairs per batch and model dtype (default: per model). |
| `--device` | `auto`, `cpu`, `cuda[:n]` or `mps`. |
| `--splits_dir`, `--out` | Input and output folders; `{model}` is replaced by the model folder name. |
| `--overwrite` | Discover circuits again even if they have a record. |
| `--method`, `--ig_steps` | Attribution method and integrated-gradient steps (default: `EAP-IG-inputs`, 3, as in the paper). |
| `--selection` | How a budget of k edges becomes a circuit: `topn` (default) keeps the k highest \|scores\| and then drops edges that do not connect the input to the logits, so fewer than k can remain; `greedy` grows a connected circuit from the logits upwards until it has k edges. |

Each sweep entry records the number of connected edges the budget gave (`num_edges`), and `layer0` records the method, steps and selection. `select_kstar` trims a circuit to its top-k* edges by score, which is the top-n circuit of that budget but not the greedy one, so it refuses greedy circuits whose budget is not k*.

`summarise_faithfulness` prints, for one or more records folders, the median faithfulness of each task at every budget (with the median number of connected edges where recorded), for example to compare discovery settings:

```bash
python -m discovery.scripts.summarise_faithfulness --dirs analysis/pilot/*/gpt2_multi/results --tasks ioi source
```

`select_kstar` reads the records of one model, prints the median faithfulness at each budget, and writes every circuit trimmed to k* edges to `analysis/<model>-k<k*>_multi/results/`, with the same file names.

| Argument | Purpose |
| --- | --- |
| `--model` | Model name or folder name, for example `pythia1b`. |
| `--tau` | Median faithfulness that k* must reach (default: `0.5`). |
| `--results_dir`, `--out` | Input and output folders (`{model}` and `{kstar}` are replaced). |
| `--dry_run` | Print the curve and k* without writing the trimmed records. |
| `--kstar` | Use this budget instead of choosing k* (it must be in every written circuit's sweep). |
| `--tasks` | Write only these tasks' circuits, for example `--tasks sva`. |

With `--kstar` and `--tasks`, a task discovered later joins an existing pool at the model's k* without changing the other circuits: `select_kstar --model pythia1b --kstar 200 --tasks sva`.

On several GPUs, pin one card (`CUDA_VISIBLE_DEVICES=0`); TransformerLens otherwise spreads the model over the cards.

## Per-model settings

`DiscoveryConfig.for_model(name)` sets the batch size, dtype and budgets by model size. The exported circuit has as many edges as the largest budget, and the smaller budgets are measured within the same run.

| Models | Batch | Dtype | Budgets | k* in the paper |
| --- | --- | --- | --- | --- |
| Pythia-14M | 10 | float32 | 50, 100, 200 | 100 |
| GPT-2, Pythia-410M, Qwen2.5-0.5B | 10 | float32 | 100, 200, 500, 1000 | 500, 500, 1000 |
| GPT-2-large | 10 | float32 | 200, 500, 1000, 2000, 4000 | 4000 |
| Pythia-1B, Qwen2.5-1.5B, Llama-3.2-1B | 8 | float32 | 100, 200, 500, 1000 | 200, 1000, 1000 |
| Qwen2.5-3B | 4 | float32 | 500, 1000, 2000, 4000 | 4000 |
| Llama-3.2-3B | 4 | float32 | 200, 500, 1000, 2000 | 2000 |
| Pythia-6.9B, Qwen2.5-7B | 2 | bfloat16 | 200, 500, 1000, 2000, 4000 | 2000, 4000 |

Other models fall into the same size classes by name (`7B`, `6.9b`, `8B`; `3B`, `2.8b`; `1.5B`, `1B`; the rest). Any setting can be overridden:

```python
from discovery import DiscoveryConfig

config = DiscoveryConfig.for_model("EleutherAI/pythia-6.9b", dtype="float32", batch_size=1)
```

## Python use

```python
from discovery import CircuitDiscovery, DiscoveryConfig, load_model

config = DiscoveryConfig.for_model("EleutherAI/pythia-1b", tasks=["Goal", "IOI"], device="cuda")
model = load_model(config.model, config.device, config.dtype)
paths = CircuitDiscovery(config).run(model)     # {"goal_v1_s0": ".../goal_v1_s0_results.json", ...}
```

`load_model` returns a TransformerLens `HookedTransformer` with the hook points that EAP needs (`prepare_for_eap` sets them on a model you load yourself). All parameters keep `requires_grad`, since freezing them changes the EAP-IG scores.

`DiscoveryConfig` fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `model` | `EleutherAI/pythia-14m` | Hugging Face name |
| `tasks` | `None` | Task names; `None` runs all tasks |
| `variants` | `("v1", "v2", "v3")` | Variant suffixes; empty for unsuffixed split files |
| `n_splits` | `3` | Splits per task and variant |
| `top_k`, `k_sweep` | `200`, `None` | Exported budget and measured budgets |
| `batch_size`, `ig_steps`, `method` | `10`, `3`, `EAP-IG-inputs` | Passed to `EAPConfig` |
| `dtype`, `device` | `float32`, `auto` | Model loading |
| `splits_dir`, `out_dir` | `./analysis/{model}/splits_variants`, `./analysis/{model}_multi/results` | `{model}` is the model folder name |
| `overwrite` | `False` | Discover circuits again even if they have a record |

## Tasks

```python
from discovery import TASKS, get_task, select_tasks

get_task("goal")                     # Task(name='Goal', family='SemanticRoles', role='Goal', ...)
select_tasks(["IOI"], ["v1", "v2"])  # IOI_v1, IOI_v2
```

| Task | Family | Operation type | Logical category |
| --- | --- | --- | --- |
| IOI | IOI | selection | PREDICATE |
| GreaterThan | GreaterThan | comparison | OPERATOR |
| Location, Time, Path, Beneficiary, Goal, Instrument, Source, Topic | SemanticRoles | binding | ROLE |

## Circuit records

Each record is a JSON file:

| Key | Contents |
| --- | --- |
| `meta` | Task (with variant), family, role, model folder name, operation type, logical category, registry id, OWL path |
| `layer0` | The same labels with the attribution method, `top_k` and checkpoint step |
| `layer1.circuit` | `nodes` (`name`, `layer`, `type`: `attn` or `mlp`, sorted by layer) and `edges` (`name`, `source`, `target`, `score`, sorted by score), with counts, `n_layers` and `n_heads` |
| `layer1.metrics` | The [EAP results](eap.md) (`faithfulness`, `baseline_performance`, `circuit_performance`, `ablated_performance`, `k_sweep`, sizes), `AccT` (circuit performance) and `DeltaT` (full model minus empty graph) |
| `layer1.validation` | Epsilon-minimality and permutation p-value (`null` in the paper runs) |
| `layer2`, `layer3` | `null`; filled by the CFS and ILP stages and kept when a circuit is discovered again |

The circuit's node list leaves out the `logits` node, while edges into `logits` are kept.

```python
from discovery import circuit_record, load_records, reconstruct_graph, write_record

records = load_records("./analysis/pythia1b_multi/results")   # {"goal_v1_s0": {...}, ...}
graph = reconstruct_graph(model, records["goal_v1_s0"])        # or the path of a record
```

`reconstruct_graph` builds the model's EAP graph with the stored nodes and edges switched on and the stored edge scores, ready for `eap.evaluate_graph`. `circuit_record(task, model_name, results, graph)` and `write_record(record, path)` write a record for a circuit discovered with `eap` directly.

## Choosing k*

k* is the smallest budget at which the median faithfulness over all circuits of the model reaches `tau`. If no budget does, k* is the largest budget.

```python
from discovery import choose_kstar, derive_pool, median_curve, records_with_sweep

records = records_with_sweep("./analysis/pythia14m_multi/results")
curve = median_curve(records)                   # {50: 0.478, 100: 0.730, 200: 0.836}
kstar, median, reached = choose_kstar(curve, tau=0.5)   # 100, 0.730, True
derive_pool(records, kstar, "./analysis/pythia14m-k100_multi/results")
```

Top-k circuits are nested, so trimming a circuit to its k* edges of highest absolute score gives the circuit that a run at k* would export. In a trimmed record, faithfulness and circuit performance are the values measured at k*. `DeltaT` does not depend on the budget; `delta_t_budget` keeps the size of the exported circuit. `layer3` is cleared so that the ILP stage learns again on the trimmed circuit.

The sweep assumes that evaluation leaves the following attributions unchanged. `check_backend` tests this on a device and exits with a non-zero code if it fails:

```bash
python -m discovery.scripts.check_backend --device cuda
```

The check passes on CPU. On Apple MPS, attributions drift after evaluations, so discover one circuit per process there.

## Reproducing the paper

The paper ran `discover` with the per-model settings on GPU, followed by `select_kstar` with `tau=0.5`. On the stored paper records, `select_kstar` gives the paper's k* for all twelve models and rebuilds the stored Pythia-14M k=100 records exactly. Qwen2.5-1.5B and Qwen2.5-3B do not reach 0.5 at any budget (median faithfulness 0.33 and 0.39), so their k* is the largest budget. GPT-2-large and Qwen2.5-3B were discovered again with the wider sweeps listed above.

On CPU, five Pythia-14M circuits have the same nodes and edges as the stored GPU records, with edge scores and performance values within 6e-3 and faithfulness within 4e-5; two edges with nearly equal scores can swap places in the edge list.

## Differences from the original code

- The run covers the ten paper tasks with prompt variants. The pooled ILP, distance, baseline and random-circuit stages that followed discovery in the original script belong to the ILP and analysis modules; the two extra tasks (ColoredObjects, SVA) are left out.
- Circuits are no longer exported to OWL during discovery; the export module does that from the records, and `owl_path` stays `null` until then.
- The per-model settings of the server scripts are part of `DiscoveryConfig.for_model`.
- On the same results and graph, records are identical to the original export apart from the time stamps and the OWL path.
