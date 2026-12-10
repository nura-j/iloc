# Prompt Variants

This guide covers the prompt pools used in the paper: ten tasks (eight semantic roles, IOI and greater-than), each in three syntactic framings `v1`, `v2` and `v3`, and subject-verb agreement (SVA), added after the paper. Circuits are discovered per framing and per prompt split, and learning is evaluated on a held-out framing.

The pipeline has three steps:

1. **Generate** model-independent prompt pools for every task and framing.
2. **Filter** each pool for one model, keeping the pairs the model answers correctly.
3. **Split** each filtered pool into disjoint prompt sets for circuit discovery.

The generators are `data_generation.semantic_role_generation.variants`, `data_generation.ioi`, `data_generation.numbers` and `data_generation.sva`, the filter is `data_generation.filtering.VariantFilter`, and the pool layout and splits are in `data_generation.pool` and `data_generation.splits`.

## Examples

| Task | Variant | Clean | Corrupted | Target / incorrect |
| --- | --- | --- | --- | --- |
| Beneficiary | `v1` | `The driver prepared the package for the` | `The driver prepared the package to the` | `buyer` / `farmer` |
| Goal | `v1` | `The chef gave the package to the` | `The chef gave the package about the` | `guard` / `idea` |
| IOI | `v1` | `Afterwards, Sarah and Mary went to the store. Sarah decided to give a book to` | `... Crystal decided to give a book to` | `Mary` / `Sarah` |
| Greater-than | `v1` | `The contract went on from the year 1387 until the year 13` | `... from the year 1301 until the year 13` | `87` / filter decides |
| SVA | `v2` | `The sketch of those trucks` | `Some sketches of those trucks` | `has` / `have` |

## 1. Generate

```bash
python -m data_generation.scripts.generate_variants \
    --source_dirs ./data/semroles_v1_filtered_14m ./data/semroles_v1_filtered_1b \
                  ./data/semroles_v1_Llama_3_2_1B_filtered \
    --out ./data/variants
```

| Argument | Purpose |
| --- | --- |
| `--out` | Pool folder (default: `./data/variants`). |
| `--source_dirs` | Folders with `<Role>/both_correct/prompts.csv`, the filtered role-cross pairs the role lexicons are mined from. |
| `--tasks` | Task families to generate: `roles`, `ioi`, `greaterthan` (default: these three), `sva`. |
| `--roles` | Subset of the eight roles. |
| `--seed` | Base seed (default: `42`). |
| `--n_role` | Rows per role and variant (default: `2000`). |
| `--n_ioi` | IOI rows per variant (default: `992`). |
| `--n_gt` | Greater-than rows per variant (default: `960`). |
| `--blimp_dir` | BLiMP paradigm files for `sva` (default: `./data/blimp`; missing files are downloaded). |

The script prints the pool id at the end. With the paper source pools and the defaults it rebuilds the paper pools exactly: 39,021 rows in 30 files, pool id `4bdfd9012c89`.

IOI and greater-than need no source data; their framings are described in [ioi.md](ioi.md) and [greater_than.md](greater_than.md) and can also be generated on their own with `--prompt_type variants`.

### Subject-verb agreement

`--tasks sva` builds the agreement pools from the BLiMP minimal pairs (Warstadt et al., 2020; CC BY 4.0), six paradigm files that are downloaded from the BLiMP repository into `--blimp_dir` when missing. Each BLiMP item gives a subject that ends before the verb and the verb form that agrees with it:

| Variant | BLiMP paradigms | Example clean / corrupted | Rows |
| --- | --- | --- | ---: |
| `v1` | regular and irregular plural agreement (four paradigms) | `That foot` / `Those feet` | 2,139 |
| `v2` | distractor agreement, relational noun | `The sketch of those trucks` / `Some sketches of those trucks` | 958 |
| `v3` | distractor agreement, relative clause | `This boy that didn't question all guests` / `These boys that didn't question all guests` | 782 |

The corrupted prompt puts the head noun, and a determiner that marks number (*this/these*, *a/some*, *every/all*), in the other number; the target is the agreeing verb and the foil the same verb in the other number. For a contraction the scored token is the auxiliary before *n't* (`isn` / `aren`). A subject without a determiner gets *The* on both sides, so that its singular stays grammatical. Items are dropped when the verb or the head noun has no form of the other number among the forms BLiMP uses (proper-name subjects, for example), and repeated subjects are kept once. The clean side is chosen at random per item (seed 42), so the clean subject is singular in about half of the rows (`target_role` is `singular` or `plural`). The pools are deterministic; with them the pool id changes from the paper's.

```python
from data_generation.sva import SVAVariantConfig, SVAVariantGenerator

generator = SVAVariantGenerator(SVAVariantConfig(blimp_dir="./data/blimp"))
pools = generator.generate()        # {"v1": DataFrame, "v2": ..., "v3": ...}
generator.stats                     # per variant: items, kept, duplicate, no_verb_pair, no_noun_flip
```

On Pythia-14M the filter keeps 1,081, 429 and 168 pairs (v1 to v3), about as many singular as plural subjects, and circuits at k = 100 reach a mean faithfulness of 0.85.

### Semantic-role variants

The role sentences are new, but every contrast in them was validated by a model. For each role, the generator:

1. **Loads the source pairs:** the union of `<source_dir>/<Role>/both_correct/prompts.csv` over the source folders, deduplicated by clean prompt and target. Pairs whose corrupted prompt equals the clean one are dropped.
2. **Mines the lexicon** with spaCy (`en_core_web_sm`): subjects become agents, sentence roots verbs, direct objects themes. Each pair contributes a *binding*: the clean scaffold, the corrupt scaffold, the target and its foils.
3. **Builds new sentences** by sampling a binding and an agent, verb and theme, in three frames:

| Variant | Frame | Example |
| --- | --- | --- |
| `v1` | active | `The {agent} {verb} the {theme} {prep} {det}` |
| `v2` | passive, or an event subject for roles without a theme | `The {theme} was {participle} {prep} {det}` / `The meeting took place at the` |
| `v3` | relative clause | `The {agent} we saw {verb} the {theme} {prep} {det}` |

The corrupted prompt is the same sentence with the binding's corrupt scaffold, so a pair differs only in the role cue.

```python
import spacy
from data_generation.semantic_role_generation.variants import RoleVariantGenerator, RoleVariantConfig

config = RoleVariantConfig(
    source_dirs=["./data/semroles_v1_filtered_14m", "./data/semroles_v1_filtered_1b",
                 "./data/semroles_v1_Llama_3_2_1B_filtered"],
    split="both_correct",
    n_rows=2000,                   # rows per role and variant
    seed=42,
    patience=20,                   # give up after n_rows * patience attempts
    drop_determiner_agents=True,
    spacy_model="en_core_web_sm",
)
generator = RoleVariantGenerator(config)
pools = generator.generate("Goal", spacy.load(config.spacy_model))   # {"v1": DataFrame, ...}
lexicon = generator.lexicon("Goal", spacy.load(config.spacy_model))  # agents, verbs, themes, bindings, ...
```

`RoleVariantConfig()` is the paper setting (the three source folders above, the eight roles); `RoleVariantConfig.small()` gives 20 rows per variant. Each role is seeded with `seed + role_seed_offsets[role]`; the defaults are the offsets of the run that produced the paper pools (`PAPER_ROLE_SEED_OFFSETS`).

### Pool layout

```text
data/variants/
└── <task>/<variant>/prompts_raw.csv     # task: beneficiary, ..., topic, ioi, greaterthan
```

Columns: `clean`, `corrupted`, `target_word`, `incorrect_word`, `target_role`, `base_id`, `variant`, `transform`, and for the roles also `foil_word2`, a second foil from the source pair. `base_id` numbers the rows within a role and variant.

```python
from data_generation.pool import pool_id, write_pool, model_short

pool_id("./data/variants")          # '4bdfd9012c89' for the paper pools
model_short("Qwen/Qwen2.5-7B")      # 'Qwen2.57B', the folder name used below
```

## 2. Filter

```bash
python -m data_generation.scripts.filter_variants --model EleutherAI/pythia-1b --device cuda
```

| Argument | Purpose |
| --- | --- |
| `--model` | Hugging Face model name, loaded as a TransformerLens `HookedTransformer`. |
| `--pool_dir` | Raw pools (default: `./data/variants`). |
| `--out` | Filtered pools, one folder per model (default: `./data/variants_filtered`). |
| `--device` | `auto` (default), `cpu`, `cuda[:n]` or `mps`. |
| `--batch_size` | Prompts per forward pass (default: `16`). |
| `--tasks` | Task folders to filter, for example `--tasks goal ioi`. |
| `--max_rows` | Debug cap on raw rows per pool. |
| `--require_argmax` | Also require the target to be the top token over the whole vocabulary. |
| `--allow_unequal_length` | Skip the token-count check (the filter of ten of the twelve paper models). |
| `--gt_space_first` | Greater-than answers: try the spaced token ` DD` before `DD`, as the paper's pools did. |

A row is kept when:

1. **Tokens:** the clean and corrupted prompts have the same number of tokens for the model's tokenizer, so circuit discovery can compare them position by position without padding one side; ` target` and at least one foil are single tokens. Prompt lengths depend on the tokenizer (a filler or a year can split into one or two tokens), so the check runs per model. `--allow_unequal_length` turns it off.
2. **Behaviour**, read at the last position:
   - semantic roles, IOI and SVA: P(target) > P(foil) on the clean prompt and P(foil) > P(target) on the corrupted prompt, where the foil is the stronger of `incorrect_word` and `foil_word2` on the clean prompt;
   - greater-than: the most probable two-digit continuation is at least YY on the clean prompt and below YY on the corrupted prompt; that corrupted continuation is recorded as the foil.

**Greater-than answer tokens.** The prompts end in the century ("... until the year 17"), so the answer continues the number without a space: the two-digit values are looked up as `DD` first and as ` DD` only when `DD` is not a single token (`two_digit_token_ids(tokenizer)`). The paper's pools tried ` DD` first. For the GPT-2 and Pythia tokenizers both forms are single tokens, so the stored greater-than pools of those six models score the spaced token (` 18`), which does not continue the prompt; `--gt_space_first` reproduces them. Where only one form is a single token, the two orders give the same pool. Qwen2.5 has no greater-than pool. For Pythia-14M the unspaced token keeps 713, 723 and 723 of the 960 rows per variant, against 669, 696 and 659.

```python
from data_generation.filtering import VariantFilter, VariantFilterConfig

config = VariantFilterConfig(
    model_name="EleutherAI/pythia-1b",
    pool_dir="./data/variants",
    filtered_dir="./data/variants_filtered",
    device="auto",
    batch_size=16,
    tasks=None,                  # None filters every pool
    max_rows=None,
    require_argmax=False,
    equal_token_length=True,
)
report = VariantFilter(config).run()      # also writes coverage.json
```

`VariantFilterConfig.unchecked()` turns the token-count check off. `token_count(tokenizer, text)` and `same_length(tokenizer, clean, corrupted)` are the check itself; counts exclude special tokens, since circuit discovery prepends the same BOS token to both prompts. A loaded model and tokenizer can be passed as `VariantFilter(config, model=model, tokenizer=tokenizer)`; `load_hooked_model(name, device)` loads both with right padding. The single filters are importable as `filter_contrastive` and `filter_greater_than`.

Outputs:

```text
data/variants_filtered/<model>/
├── coverage.json                 # model, device, pool id, and per pool: n_raw, n_length_mismatch,
│                                 #   n_single_token, n_clean_only, n_both_correct (and n_argmax_correct);
│                                 #   with --tasks, the counts of the other tasks are kept
└── <task>_<variant>/prompts.csv  # kept rows with correct_idx, incorrect_idx and probabilities
```

`<model>` is `model_short(model_name)`, for example `pythia1b` or `Llama3.21B`.

## 3. Split

```bash
python -m data_generation.scripts.split_variants --model pythia1b
```

| Argument | Purpose |
| --- | --- |
| `--model` | Model folder under the filtered pools, for example `pythia1b`. |
| `--k` | Splits per pool (default: `3`). |
| `--split_size` | Prompts per split (default: `50`). |
| `--min_rows` | Skip pools with fewer rows, and stop at a split with fewer rows (default: `20`). |
| `--seed` | Shuffle seed (default: `42`). |
| `--filtered_dir` | Filtered pools (default: `./data/variants_filtered`). |
| `--out` | Output folder; `{model}` is replaced (default: `./analysis/{model}/splits_variants`). |

Each pool is shuffled once with the seed and cut into consecutive blocks, so the splits of a pool share no prompt. Three splits of 50 over three framings give at most 450 pairs per task and model.

```python
import pandas as pd
from data_generation.splits import SplitConfig, split_frame, split_model

split_model("pythia1b", SplitConfig(k=3, split_size=50, min_split_rows=20, min_pool_rows=20, seed=42))
blocks = split_frame(pd.read_csv("./data/variants_filtered/pythia1b/goal_v1/prompts.csv"), k=3)
```

Outputs: `analysis/<model>/splits_variants/<task>_<variant>_s<i>.csv`, the rows of the filtered pool in split order.

## Reproducing the paper pools

- **Generation** is exact: the paper source pools and the defaults give pool id `4bdfd9012c89`, whatever the Python hash seed.
- **Filtering** checked token counts for Pythia-6.9B and Qwen2.5-7B (roles and IOI) only; the other ten models were filtered without the check, which `--allow_unequal_length` reproduces. Rerunning with the matching setting gives the stored pools, apart from rows whose target and foil probabilities are almost tied, which can switch between CPU and GPU (two of 30 pools differ by one such row for Pythia-14M). Without the check, some pairs differ in length: 98 of 11,089 for Pythia-14M, which make circuit discovery skip 12 of 352 batches; with the check, none do.
- **Splits** are exact for a given filtered pool.
- **Greater-than** pools need `--gt_space_first` (see above).

## Differences from the original scripts

- Each role used to be seeded with `seed + hash(role) % 1000`, which changes with Python's per-process hash seed, so a rerun could not rebuild the pool. The seed offsets are now explicit, with the paper run's offsets as defaults.
- Rows whose mined agent is a determiner ("The the saved the package for the") were removed from the paper pools by hand, 447 rows in all. `drop_determiner_agents` removes them in code, keeping the other rows' base ids.
- The token-count check, added during the paper runs and used there for the two 7B models, is on by default and also covers greater-than.
- Greater-than answers are the unspaced two-digit tokens (`--gt_space_first` for the paper's).
- The splitter no longer imports the earlier single-pool script, and the pilot-only "scaffold" style is gone.
- IOI and greater-than framings are prompt sets of the `ioi` and `numbers` generators, next to the Wang et al. and EAP-IG templates.
