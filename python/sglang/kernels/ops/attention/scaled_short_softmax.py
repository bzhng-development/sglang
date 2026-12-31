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
        "scaled_short_softmax",
        cuda_files=["attention/scaled_short_softmax.cuh"],
        cuda_wrappers=[("run", "scaled_short_softmax")],
        extra_cuda_cflags=["--prec-div=true", "--ftz=false"],
    )


@register_custom_op(mutates_args=["out"])
def _scaled_short_softmax_out(x: torch.Tensor, out: torch.Tensor, scale: float) -> None:
    _module().run(x, out, scale)


def scaled_short_softmax(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Scale BF16 scores, use FP32 warp softmax, then round the result to BF16."""
    width = x.shape[-1]
    out = torch.empty_like(x)
    _scaled_short_softmax_out(x.view(-1, width), out.view(-1, width), scale)
    return out
