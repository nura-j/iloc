"""Loading a TransformerLens model for EAP."""

import torch


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prepare_for_eap(model):
    """Turn on the hook points EAP needs (split attention heads, MLP inputs)."""
    model.cfg.use_attn_result = True
    model.cfg.use_split_qkv_input = True
    model.cfg.use_hook_mlp_in = True
    model.cfg.ungroup_grouped_query_attention = True
    return model


def load_model(name: str, device: str = "auto", dtype: str = "float32"):
    """HookedTransformer ready for EAP.

    All parameters keep requires_grad: freezing them changes EAP-IG scores.
    On several GPUs, pin one card (CUDA_VISIBLE_DEVICES=0): TransformerLens
    otherwise spreads the modules over cards.
    """
    import transformer_lens as tl

    device = resolve_device(device)
    model = tl.HookedTransformer.from_pretrained(name, device=device, dtype=getattr(torch, dtype))
    param_device = str(next(model.parameters()).device)
    if str(model.cfg.device) != param_device:
        model.cfg.device = param_device
    return prepare_for_eap(model)
