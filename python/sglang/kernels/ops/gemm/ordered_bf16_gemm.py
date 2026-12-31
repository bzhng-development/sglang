# SPDX-License-Identifier: Apache-2.0
"""BF16 down projection with a single ordered FP32 fold over K."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module() -> Module:
    return load_jit(
        "ordered_bf16_gemm",
        cuda_files=["gemm/ordered_bf16_gemm.cuh"],
        cuda_wrappers=[("run", "ordered_bf16::run")],
        cuda_arch_policy="specific",
    )


def ordered_bf16_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return x @ weight.T on SM103 for up to eight 19968-wide BF16 rows."""
    cuda = current_arch().cuda
    if cuda is None or not cuda.is_sm(10, 3):
        raise ValueError("ordered_bf16_gemm requires SM103")
    if (
        torch.compiler.is_compiling()
        or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
        or x.ndim != 2
        or not 1 <= x.shape[0] <= 8
        or x.shape[1] != 19968
        or weight.shape != (3328, 19968)
        or not x.is_cuda
        or weight.device != x.device
        or x.device.index != torch.cuda.current_device()
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.data_ptr() % 16
        or weight.data_ptr() % 16
    ):
        raise ValueError(
            "expected contiguous, 16-byte aligned BF16 [1..8, 19968] and [3328, 19968] on the current GPU"
        )
    out = x.new_empty((x.shape[0], 3328))
    _module().run(x, weight, out)
    return out
