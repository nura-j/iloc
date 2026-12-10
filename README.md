# Circuits as Logical Hypotheses: A Representation for Comparing and Reusing Mechanistic Findings

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

Code and stored results for the paper "Circuits as Logical Hypotheses: A Representation for Comparing and Reusing Mechanistic Findings" (under review).

## Overview

**ILoC** (Inductive Logic for Circuits) learns logical hypotheses from discovered circuits by inductive logic programming over model-independent facts: component types, relative depth, connectivity and attention-head types. A learned hypothesis executes on a circuit of any model and returns the components that satisfy it, and containment certificates order hypotheses by generality.

![Animation of the ILoC method](iloc_method.gif)

## Setup

```bash
conda env create -f environment.yml
conda activate iloc
```

or, in an existing Python 3.11 environment,

```bash
pip install -r requirements.txt
```

Graph images of circuits (`eap.graph`) also need Graphviz and `pygraphviz`, which `environment.yml` installs.

## Usage

Every step has a command line inside its package, run from the repository root:

```bash
python -m <package>.scripts.<name> --help
```

| Step | Package | Scripts |
| --- | --- | --- |
| Prompt pools, behavioural filtering and prompt sets | `data_generation` | `generate_variants`, `filter_variants`, `split_variants`, `generate_dataset`, `filter_dataset`, `generate_ioi`, `generate_greater_than` |
| Circuit discovery and the edge budget k* | `discovery` | `discover`, `select_kstar`, `summarise_faithfulness`, `check_backend` |
| Causal Functional Signature and head types | `cfs` | `compute_cfs`, `compute_head_types` |
| Learning hypotheses | `ilp` | `learn_signatures`, `evaluate_heldout` |
| Learner comparison within and across models | `learning` | `compare_learners`, `compare_cross_model`, `summarise_learning`, `compare_presets` |
| Containment certificates and their order | `hierarchy` | `build_hierarchy`, `verify_hierarchy` |
| Retrieval across models | `retrieval` | `compare_retrieval`, `summarise_retrieval`, `source_only_retrieval` |
| Witness ablation and live interventions | `intervention` | `ablate_witnesses`, `run_interventions`, `relate_profiles`, `reuse_candidates`, `audit_prompts` |

## Outputs

The stored results of the paper are under `analysis/`:

| Path | Content |
| --- | --- |
| `analysis/v2/results/cross_model_types_val_task`, `cross_model_types_val_operation` | Transfer to a held-out model with subtask and operation labels: rules and predictions per target model, `table.md` |
| `analysis/v2/results/cross_model_types_val_operation_balanced0` to `balanced4` | Transfer with the binding class subsampled, five seeds |
| `analysis/v2/results/learning` | Learning within each model: rules per model, `summary.json`, `table.md` |
| `analysis/v2/results/hierarchy` | Clause activations, the certified order (`order_results.json`) and its independent check (`verification.json`) |
| `analysis/v2/results/witness` | Witness ablation per target model, the functional-matching control, specificity, `table.md` |
| `analysis/v2/results/retrieval` | Retrieval scores, clause banks, per-query predictions, `table.md` |
| `analysis/v2/results/intervention`, `analysis/v2/intervention/live` | Live intervention matrices and their relation to the retrieval scores |
| `analysis/v2/results/data/split_counts.txt` | Number of prompts per model, subtask, variant and prompt set |
| `analysis/v2/cfs` | Causal Functional Signature records |
| `analysis/head_types` | Head-type scores of every attention head, per model |
| `analysis/v2_tau05/results` | Transfer on circuits selected at faithfulness 0.5 |

The other `cross_model_*` folders under `analysis/v2/results` hold the same comparison with other learner options.

Two results rebuild from the stored files without a model:

```bash
python -m hierarchy.scripts.build_hierarchy \
    --activations analysis/v2/results/hierarchy/clause_activations.json --out order_results.json
cp -r analysis/v2/results/witness witness_check
python -m intervention.scripts.ablate_witnesses --summarise \
    --chain analysis/v2/results/hierarchy/verification.json --out_dir witness_check
```

## Modules

| Module | Import | Guide |
| --- | --- | --- |
| Prompt variants | `data_generation` | [docs/variants.md](docs/variants.md) |
| Lexicon | `data_generation.lexicon` | [docs/lexicon.md](docs/lexicon.md) |
| Semantic-role pairs | `data_generation.semantic_role_generation` | [docs/generation.md](docs/generation.md) |
| IOI pairs | `data_generation.ioi` | [docs/ioi.md](docs/ioi.md) |
| Greater-than prompts | `data_generation.numbers` | [docs/greater_than.md](docs/greater_than.md) |
| Behavioural filtering | `data_generation.filtering` | [docs/filtering.md](docs/filtering.md) |
| Circuit discovery (EAP-IG) | `eap` | [docs/eap.md](docs/eap.md) |
| Discovery runs and k* | `discovery` | [docs/discovery.md](docs/discovery.md) |
| Causal Functional Signature and head types | `cfs` | [docs/cfs.md](docs/cfs.md) |
| Hypothesis learning (ILP) | `ilp` | [docs/ilp.md](docs/ilp.md) |
| Learner comparison | `learning` | [docs/learning.md](docs/learning.md) |
| Certificates and order | `hierarchy` | [docs/hierarchy.md](docs/hierarchy.md) |
| Retrieval | `retrieval` | [docs/retrieval.md](docs/retrieval.md) |
| Intervention | `intervention` | [docs/intervention.md](docs/intervention.md) |

## License

This project is licensed under the GPLv3 License; see [LICENSE](LICENSE).

The `eap` package builds on the EAP-IG code of [Hanna et al. (2024)](https://arxiv.org/abs/2403.17806).

## Contact

For questions about the code or the paper, open an issue in this repository or write to Nura Aljaafari (nuraaljaafari@gmail.com).
