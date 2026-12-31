from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module() -> Module:
    return load_jit(
        "qk_rms_rope",
        cuda_files=["attention/qk_rms_rope.cuh"],
        cuda_wrappers=[("run", "qk_rms_rope")],
        extra_cuda_cflags=["--ftz=false"],
    )


@register_custom_op(mutates_args=["q", "k"])
def _qk_rms_rope_out(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    eps: float,
    scale: float,
    rotate: bool,
) -> None:
    _module().run(qkv, cos, sin, q, k, eps, scale, rotate)


def qk_rms_rope(
    qkv: torch.Tensor,
    q_width: int,
    k_width: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    scale: float,
    rotate: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize packed BF16 D=128 heads, scale Q, and optionally apply NeoX RoPE."""
    q = qkv.new_empty((qkv.shape[0], q_width))
    k = qkv.new_empty((qkv.shape[0], k_width))
    _qk_rms_rope_out(qkv, cos, sin, q, k, eps, scale, rotate)
    return q, k
