"""Head types: what kind of head each attention head is, independently of any task.

The attention scores are measured on random token sequences, each repeated
once after a sink token: [sink] r_1 ... r_T r_1 ... r_T.

    previous_token   attention from r_i to r_{i-1} (first half, i >= 2)
    current_token    attention from r_i to itself (first half)
    sink             attention from r_i to the sink token (first half)
    duplicate_token  attention from the second r_i to the first r_i
    induction        attention from the second r_i to the first r_{i+1}

The copying score comes from the weights: the eigenvalues λ of the
vocabulary-to-vocabulary map W_E W_V W_O W_U of the head (layer norms
ignored), as Σλ / Σ|λ| (1: the head copies the tokens it attends to). The
non-zero eigenvalues are those of the d_head x d_head matrix W_O W_U W_E W_V,
so the vocabulary-sized map is never formed.

A head has every type whose score reaches its threshold; the thresholds are
the same in every model, so a type means the same thing everywhere.
"""

from typing import Dict, List, Optional

import numpy as np
import torch

ATTENTION_TYPES = ("previous_token", "current_token", "sink", "duplicate_token", "induction")
HEAD_TYPES = ATTENTION_TYPES + ("copying",)
THRESHOLDS = {"previous_token": 0.4, "current_token": 0.4, "sink": 0.8, "duplicate_token": 0.4,
              "induction": 0.4, "copying": 0.7}


def node_name(layer: int, head: int) -> str:
    """The name of a head in the circuit records."""
    return f"a{layer}.h{head}"


def sink_token(model) -> int:
    tok = getattr(model, "tokenizer", None)
    for attr in ("bos_token_id", "eos_token_id"):
        value = getattr(tok, attr, None) if tok is not None else None
        if value is not None:
            return int(value)
    return 0


def random_sequences(model, n: int = 64, length: int = 50, seed: int = 0) -> torch.Tensor:
    """[n, 1 + 2 * length] token ids: a sink token, then random tokens repeated once.

    Tokens are drawn from the tokenizer's ordinary vocabulary (no special ids)."""
    tok = getattr(model, "tokenizer", None)
    high = min(model.cfg.d_vocab, len(tok)) if tok is not None else model.cfg.d_vocab
    special = set(getattr(tok, "all_special_ids", []) or []) if tok is not None else set()
    allowed = np.array([i for i in range(high) if i not in special])
    rng = np.random.default_rng(seed)
    first = allowed[rng.integers(0, len(allowed), size=(n, length))]
    tokens = np.concatenate([np.full((n, 1), sink_token(model)), first, first], axis=1)
    return torch.as_tensor(tokens, dtype=torch.long)


@torch.no_grad()
def attention_scores(model, n: int = 64, length: int = 50, seed: int = 0, batch_size: int = 16
                     ) -> Dict[str, np.ndarray]:
    """{type: [n_layers, n_heads] mean attention} for the five attention types."""
    tokens = random_sequences(model, n, length, seed)
    T = length
    first = torch.arange(1, T + 1)
    second = torch.arange(T + 1, 2 * T + 1)
    sums = {t: np.zeros((model.cfg.n_layers, model.cfg.n_heads)) for t in ATTENTION_TYPES}
    count = 0
    names = {f"blocks.{l}.attn.hook_pattern": l for l in range(model.cfg.n_layers)}
    for start in range(0, n, batch_size):
        batch = tokens[start:start + batch_size].to(model.cfg.device)
        _, cache = model.run_with_cache(batch, names_filter=lambda name: name in names)
        for name, layer in names.items():
            p = cache[name].float().cpu()          # [batch, head, query, key]
            per = {
                "previous_token": p[:, :, first[1:], first[:-1]],
                "current_token": p[:, :, first, first],
                "sink": p[:, :, first, 0],
                "duplicate_token": p[:, :, second, first],
                "induction": p[:, :, second[:-1], first[1:]],
            }
            for t, values in per.items():
                sums[t][layer] += values.mean(dim=-1).sum(dim=0).numpy()
        count += batch.shape[0]
        del cache
    return {t: v / count for t, v in sums.items()}


@torch.no_grad()
def copying_scores(model, chunk: int = 8192) -> np.ndarray:
    """[n_layers, n_heads] Σλ / Σ|λ| of each head's W_E W_V W_O W_U."""
    W_E = model.W_E.float()                         # [d_vocab, d_model]
    W_U = model.W_U.float()                         # [d_model, d_vocab]
    UE = torch.zeros(W_U.shape[0], W_E.shape[1], device=W_E.device)
    for s in range(0, W_E.shape[0], chunk):         # W_U W_E without a vocabulary-sized product
        UE += W_U[:, s:s + chunk] @ W_E[s:s + chunk]
    out = np.zeros((model.cfg.n_layers, model.cfg.n_heads))
    for layer, block in enumerate(model.blocks):
        W_V, W_O = block.attn.W_V.float(), block.attn.W_O.float()   # [heads, d_model, d_head], [heads, d_head, d_model]
        for head in range(model.cfg.n_heads):
            k = (W_O[head] @ UE @ W_V[head]).double().cpu().numpy()
            eig = np.linalg.eigvals(k)
            total = np.abs(eig).sum()
            out[layer, head] = float(eig.sum().real / total) if total > 0 else 0.0
    return out


def head_types(scores: Dict[str, List[List[float]]], thresholds: Optional[Dict[str, float]] = None
               ) -> Dict[str, List[str]]:
    """{head name: types whose score reaches the threshold}, every head listed."""
    thresholds = {**THRESHOLDS, **(thresholds or {})}
    some = next(iter(scores.values()))
    out = {}
    for layer in range(len(some)):
        for head in range(len(some[layer])):
            out[node_name(layer, head)] = [t for t in HEAD_TYPES
                                           if t in scores and scores[t][layer][head] >= thresholds[t]]
    return out


def compute_head_types(model, model_name: str = "", n: int = 64, length: int = 50, seed: int = 0,
                       batch_size: int = 16) -> Dict:
    """Scores, the types at the default thresholds, and the settings, as a JSON-ready dict."""
    scores = attention_scores(model, n, length, seed, batch_size)
    scores["copying"] = copying_scores(model)
    scores = {t: np.round(v, 6).tolist() for t, v in scores.items()}
    return {"meta": {"model": model_name, "n_layers": model.cfg.n_layers, "n_heads": model.cfg.n_heads,
                     "sequences": n, "length": length, "seed": seed},
            "thresholds": dict(THRESHOLDS), "scores": scores, "types": head_types(scores)}
