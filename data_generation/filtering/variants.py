"""Per-model filtering of the prompt-variant pools.

For every <pool_dir>/<task>/<variant>/prompts_raw.csv:

1. Token check: clean and corrupted prompts must have the same number of
   tokens for the model's tokenizer, so that the pair can be patched position
   by position without padding one side; " " + target and " " + foil must
   each be one token.
2. Behaviour check (the both-correct rule, Eq. 9 of the paper):
     semantic roles and IOI  clean:     P(target) > P(foil)
                             corrupted: P(foil)   > P(target)
     greater-than            clean:     top two-digit continuation >= YY
                             corrupted: top two-digit continuation <  YY
   For roles and IOI the foil is the stronger of incorrect_word and
   foil_word2 under the clean prompt. For greater-than it is the top
   continuation of the corrupted prompt.
3. Kept rows are written with the model's token ids.

Outputs:
    <filtered_dir>/<model>/<task>_<variant>/prompts.csv
    <filtered_dir>/<model>/coverage.json    counts per pool and the pool id
"""

import glob
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch

from ..pool import RAW_FILE, model_short, pool_id


@dataclass
class VariantFilterConfig:
    model_name: str = "EleutherAI/pythia-1b"
    pool_dir: str = "./data/variants"
    filtered_dir: str = "./data/variants_filtered"
    device: str = "auto"
    batch_size: int = 16
    # Restrict to some tasks (folder names such as "goal" or "ioi"); None keeps all.
    tasks: Optional[List[str]] = None
    # Debug cap on raw rows per pool.
    max_rows: Optional[int] = None
    # Also require the target to be the top token over the whole vocabulary.
    require_argmax: bool = False
    # Require clean and corrupted prompts to have the same token count.
    equal_token_length: bool = True
    # Greater-than answer tokens: "DD" (the continuation of "... the year 17") before " DD".
    # True tries " DD" first, as in the paper's pools.
    gt_space_first: bool = False

    def __post_init__(self):
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.device not in ("auto", "cpu", "cuda", "mps") and not self.device.startswith("cuda:"):
            raise ValueError(f"device must be auto, cpu, cuda[:n] or mps, got {self.device!r}")

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @classmethod
    def unchecked(cls, **kwargs) -> 'VariantFilterConfig':
        """No token-count check: clean and corrupted prompts may differ in length."""
        defaults = {'equal_token_length': False}
        defaults.update(kwargs)
        return cls(**defaults)


# ── token helpers ───────────────────────────────────────────────────────

def token_count(tokenizer, text: str) -> int:
    """Number of tokens of `text` without special tokens.

    Circuit discovery prepends the same BOS token to both prompts of a pair, so
    equal counts here mean equal sequence lengths there.
    """
    return len(tokenizer.encode(str(text), add_special_tokens=False))


def same_length(tokenizer, clean: str, corrupted: str) -> bool:
    return token_count(tokenizer, clean) == token_count(tokenizer, corrupted)

def single_token_id(tokenizer, word: str) -> Optional[int]:
    """Token id of ' word' if it is a single token, else None."""
    ids = tokenizer.encode(" " + str(word), add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def two_digit_token_ids(tokenizer, space_first: bool = False) -> Dict[str, int]:
    """'00'..'99' -> token id; multi-token values are left out.

    The prompts end in the century ("... until the year 17"), so the answer
    continues the number without a space: 'DD' is tried first. space_first
    tries ' DD' first, as the paper's filtered pools did (for GPT-2 and
    Pythia both are single tokens, so those pools score the spaced token)."""
    mapping = {}
    for i in range(100):
        d = str(i).zfill(2)
        for prefix in ((" ", "") if space_first else ("", " ")):
            ids = tokenizer.encode(prefix + d, add_special_tokens=False)
            if len(ids) == 1:
                mapping[d] = ids[0]
                break
    return mapping


@torch.no_grad()
def last_token_logprobs(model, tokenizer, prompts: List[str], device: str, batch_size: int = 16):
    """Log-softmax over the vocabulary at the last real position of each prompt."""
    out = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True)
        tokens = enc["input_ids"].to(device)
        lengths = enc["attention_mask"].sum(dim=1).to(device)
        logits = model(tokens)
        idx = torch.arange(len(batch), device=device)
        out.append(torch.log_softmax(logits[idx, lengths - 1].float(), dim=-1).cpu())
    return torch.cat(out, dim=0)


# ── filters ─────────────────────────────────────────────────────────────
def filter_contrastive(df: pd.DataFrame, model, tokenizer, device: str, batch_size: int = 16,
                       require_argmax: bool = False,
                       equal_token_length: bool = False) -> Tuple[pd.DataFrame, Dict]:
    """Semantic roles and IOI: target against the strongest foil on clean and corrupted prompts.

    Full-vocabulary argmax accuracy on the clean prompt is counted in the
    statistics; with require_argmax it is also required.
    """
    stats = {"n_raw": len(df), "n_single_token": 0, "n_both_correct": 0,
             "n_clean_only": 0, "n_argmax_correct": 0}
    if equal_token_length:
        stats["n_length_mismatch"] = 0
    tid, foil_ids, foil_words, keep_idx = [], [], [], []
    for i, r in df.iterrows():
        if equal_token_length and not same_length(tokenizer, r["clean"], r["corrupted"]):
            stats["n_length_mismatch"] += 1
            continue
        t = single_token_id(tokenizer, r["target_word"])
        if t is None:
            continue
        cands = {}
        for col in ("incorrect_word", "foil_word2"):
            w = str(r.get(col, "") or "").strip()
            if not w or w == str(r["target_word"]):
                continue
            f = single_token_id(tokenizer, w)
            if f is not None and f != t:
                cands[f] = w
        if not cands:
            continue
        keep_idx.append(i)
        tid.append(t)
        foil_ids.append(list(cands.keys()))
        foil_words.append(cands)
    stats["n_single_token"] = len(keep_idx)
    if not keep_idx:
        return pd.DataFrame(), stats

    sub = df.loc[keep_idx].reset_index(drop=True)
    lp_clean = last_token_logprobs(model, tokenizer, list(sub["clean"]), device, batch_size)
    lp_corr = last_token_logprobs(model, tokenizer, list(sub["corrupted"]), device, batch_size)

    rows = []
    for j, r in sub.iterrows():
        t = tid[j]
        f = max(foil_ids[j], key=lambda fi: lp_clean[j, fi].item())   # strongest foil, clean prompt
        cpt, cpf = lp_clean[j, t].item(), lp_clean[j, f].item()
        opt, opf = lp_corr[j, t].item(), lp_corr[j, f].item()
        argmax_correct = int(lp_clean[j].argmax()) == t
        if argmax_correct:
            stats["n_argmax_correct"] += 1
        clean_win = cpt > cpf
        corr_win = opf > opt
        if require_argmax:
            clean_win = clean_win and argmax_correct
        if clean_win:
            stats["n_clean_only"] += 1
        if clean_win and corr_win:
            stats["n_both_correct"] += 1
            rows.append({
                "clean": r["clean"], "corrupted": r["corrupted"],
                "correct_idx": t, "incorrect_idx": f,
                "target_word": r["target_word"],
                "incorrect_word": foil_words[j][f],
                "target_role": r["target_role"],
                "base_id": r["base_id"], "variant": r["variant"],
                "transform": r["transform"],
                "clean_p_target": float(torch.tensor(cpt).exp()),
                "clean_p_foil": float(torch.tensor(cpf).exp()),
                "corr_p_target": float(torch.tensor(opt).exp()),
                "corr_p_foil": float(torch.tensor(opf).exp()),
                "clean_win": True, "corr_win": True,
                "clean_argmax_correct": argmax_correct,
            })
    return pd.DataFrame(rows), stats


def filter_greater_than(df: pd.DataFrame, model, tokenizer, device: str, batch_size: int = 16,
                        equal_token_length: bool = False, space_first: bool = False) -> Tuple[pd.DataFrame, Dict]:
    """Greater-than: top two-digit continuation >= YY on clean and < YY on corrupted.

    The start years CCYY and CC01 can split into different numbers of tokens,
    so with equal_token_length such pairs are dropped first. space_first: see
    two_digit_token_ids.
    """
    stats = {"n_raw": len(df), "n_single_token": 0, "n_both_correct": 0, "n_clean_only": 0}
    if equal_token_length:
        same = [same_length(tokenizer, r["clean"], r["corrupted"]) for _, r in df.iterrows()]
        stats["n_length_mismatch"] = len(same) - sum(same)
        df = df[same]
    digit_ids = two_digit_token_ids(tokenizer, space_first)
    if len(digit_ids) < 100:
        print(f"    warning: only {len(digit_ids)}/100 two-digit values are single tokens")
    id_list, d_list = list(digit_ids.values()), list(digit_ids.keys())

    keep = [i for i, r in df.iterrows() if str(r["target_word"]).zfill(2) in digit_ids]
    stats["n_single_token"] = len(keep)
    if not keep:
        return pd.DataFrame(), stats
    sub = df.loc[keep].reset_index(drop=True)
    lp_clean = last_token_logprobs(model, tokenizer, list(sub["clean"]), device, batch_size)
    lp_corr = last_token_logprobs(model, tokenizer, list(sub["corrupted"]), device, batch_size)

    rows = []
    for j, r in sub.iterrows():
        label = int(str(r["target_word"]))
        clean_pred = d_list[int(lp_clean[j, id_list].argmax())]
        corr_pred = d_list[int(lp_corr[j, id_list].argmax())]
        clean_ok, corr_ok = int(clean_pred) >= label, int(corr_pred) < label
        if clean_ok:
            stats["n_clean_only"] += 1
        if clean_ok and corr_ok:
            stats["n_both_correct"] += 1
            label_str = str(label).zfill(2)
            rows.append({
                "clean": r["clean"], "corrupted": r["corrupted"],
                "correct_idx": digit_ids[label_str],
                "incorrect_idx": digit_ids[corr_pred],
                "target_word": label_str, "incorrect_word": corr_pred,
                "target_role": "GreaterThan",
                "base_id": r["base_id"], "variant": r["variant"],
                "transform": r["transform"],
                "clean_p_target": float(lp_clean[j, digit_ids[label_str]].exp()),
                "clean_p_foil": float(lp_clean[j, digit_ids[corr_pred]].exp()),
                "corr_p_target": float(lp_corr[j, digit_ids[label_str]].exp()),
                "corr_p_foil": float(lp_corr[j, digit_ids[corr_pred]].exp()),
                "clean_win": True, "corr_win": True,
                "label": label, "clean_pred": clean_pred, "corr_pred": corr_pred,
            })
    return pd.DataFrame(rows), stats


# ── driver ──────────────────────────────────────────────────────────────
def load_hooked_model(model_name: str, device: str):
    """TransformerLens model and its tokenizer, right-padded with EOS as pad token."""
    import transformer_lens as tl
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = tl.HookedTransformer.from_pretrained(model_name, device=device)
    model.eval()
    return model, tokenizer


class VariantFilter:
    """Filters every pool for one model and writes the coverage report.

    Example:
        VariantFilter(VariantFilterConfig(model_name="gpt2", device="cuda")).run()
    """

    def __init__(self, config: Optional[VariantFilterConfig] = None, model=None, tokenizer=None):
        self.config = config or VariantFilterConfig()
        self.device = self.config.resolved_device()
        if model is None or tokenizer is None:
            print(f"Loading {self.config.model_name} on {self.device} ...")
            model, tokenizer = load_hooked_model(self.config.model_name, self.device)
        self.model, self.tokenizer = model, tokenizer

    def filter_pool(self, task: str, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        cfg = self.config
        if task == "greaterthan":
            return filter_greater_than(df, self.model, self.tokenizer, self.device, cfg.batch_size,
                                       equal_token_length=cfg.equal_token_length,
                                       space_first=cfg.gt_space_first)
        return filter_contrastive(df, self.model, self.tokenizer, self.device, cfg.batch_size,
                                  require_argmax=cfg.require_argmax,
                                  equal_token_length=cfg.equal_token_length)

    def run(self) -> Dict:
        cfg = self.config
        out_root = os.path.join(cfg.filtered_dir, model_short(cfg.model_name))
        os.makedirs(out_root, exist_ok=True)
        wanted = [t.lower() for t in cfg.tasks] if cfg.tasks else None

        coverage = {}
        report_path = os.path.join(out_root, "coverage.json")
        if wanted and os.path.exists(report_path):
            # Refiltering some tasks keeps the counts of the others.
            with open(report_path) as f:
                coverage = {k: v for k, v in json.load(f).get("coverage", {}).items()
                            if k.rsplit("_", 1)[0] not in wanted}
        for raw_path in sorted(glob.glob(os.path.join(cfg.pool_dir, "*", "v*", RAW_FILE))):
            task, vkey = raw_path.split(os.sep)[-3:-1]
            if wanted and task not in wanted:
                continue
            df = pd.read_csv(raw_path)
            if cfg.max_rows:
                df = df.head(cfg.max_rows)
            print(f"\n  {task} {vkey}: {len(df)} raw rows")
            kept, stats = self.filter_pool(task, df)
            coverage[f"{task}_{vkey}"] = stats
            rate = stats["n_both_correct"] / stats["n_raw"] if stats["n_raw"] else 0
            mismatch = f"length mismatch {stats['n_length_mismatch']}, " if "n_length_mismatch" in stats else ""
            print(f"    {mismatch}single-token {stats['n_single_token']}, clean-only {stats['n_clean_only']}, "
                  f"both_correct {stats['n_both_correct']} ({rate:.0%})")
            if len(kept):
                out_dir = os.path.join(out_root, f"{task}_{vkey}")
                os.makedirs(out_dir, exist_ok=True)
                kept.to_csv(os.path.join(out_dir, "prompts.csv"), index=False)

        report = {"model": cfg.model_name, "device": self.device, "gt_space_first": cfg.gt_space_first,
                  "pool_id": pool_id(cfg.pool_dir), "coverage": coverage}
        report["coverage"] = dict(sorted(coverage.items()))
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nCoverage report: {report_path}")
        return report
