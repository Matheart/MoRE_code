"""Register FlashAttention 4 (CuTe DSL) as the Hugging Face attention "flash_cute".

Usage:
    from train.flash_attn_patch import install_flash_cute_attention
    install_flash_cute_attention()
    model = AutoModelForCausalLM.from_config(config, attn_implementation="flash_cute")

The training scripts call this when run with --attn_implementation flash_cute, which is
how the 40B runs of the paper were trained on B200 GPUs. It needs the flash-attn-4
package (pip install --pre flash-attn-4). PyTorch SDPA has no flash kernel for sm_100 and
falls back to slower kernels there. The attention function computes the same causal
attention as SDPA, so the choice changes speed and memory, not the model.
"""
from typing import Optional

import torch

try:
    from flash_attn.cute import flash_attn_func as _cute_flash_attn_func
    _AVAILABLE = True
except Exception as _e:
    _cute_flash_attn_func = None
    _IMPORT_ERROR = _e
    _AVAILABLE = False


def is_available() -> bool:
    return _AVAILABLE


def flash_cute_attention(
    module,
    query: torch.Tensor,   # (B, H, N, D)
    key: torch.Tensor,     # (B, NKV, N, D)
    value: torch.Tensor,   # (B, NKV, N, D)
    attention_mask: Optional[torch.Tensor] = None,
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    sliding_window=None,
    **kwargs,
):
    """HF attention interface backed by flash-attn-4. Returns (attn_out, attn_weights=None).

    flash_attn_func expects (B, N, H, D); HF calls us with (B, H, N, D), so we transpose.
    GQA is handled natively by flash_attn (k/v can have fewer heads than q).
    """
    # (B, H, N, D) -> (B, N, H, D); cast back to bf16 because HF's RoPE upcasts
    # to fp32 for numerical stability and flash_attn rejects fp32 inputs.
    target_dtype = value.dtype if value.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    q = query.transpose(1, 2).contiguous().to(target_dtype)
    k = key.transpose(1, 2).contiguous().to(target_dtype)
    v = value.transpose(1, 2).contiguous().to(target_dtype)

    out = _cute_flash_attn_func(
        q, k, v,
        causal=True,
        softmax_scale=scaling,
    )
    if isinstance(out, tuple):
        out = out[0]

    # out is (B, N, H, D). HF then reshapes it to (B, N, H*D).
    return out, None


def install_flash_cute_attention(name: str = "flash_cute") -> None:
    """Register flash_cute_attention in HF's ALL_ATTENTION_FUNCTIONS dict.

    Idempotent. Raises ImportError if flash-attn-4 isn't installed.
    """
    if not _AVAILABLE:
        raise ImportError(
            f"flash_attn.cute not available ({_IMPORT_ERROR}). "
            "Install with: uv pip install --prerelease=allow flash-attn-4"
        )
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if name not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS[name] = flash_cute_attention
        print(f"[flash_attn_patch] registered '{name}' in ALL_ATTENTION_FUNCTIONS")
    else:
        print(f"[flash_attn_patch] '{name}' already registered")
