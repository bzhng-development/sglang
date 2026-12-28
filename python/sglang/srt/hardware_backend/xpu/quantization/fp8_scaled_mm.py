# SPDX-License-Identifier: Apache-2.0
"""FP8 and MXFP8 on Intel XPU through ``torch.nn.functional.scaled_mm``."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.quantization.ops.fp8_block import torch_w8a8_block_fp8_linear
from sglang.srt.utils import is_xpu

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

_is_xpu = is_xpu()


def can_use_xpu_fp8_moe(
    config: MoeRunnerConfig,
    weight_block_size: list[int] | None,
    *,
    use_mxfp8: bool = False,
) -> bool:
    """Check FP8 layouts and runner options supported by native XPU MoE."""
    if _is_xpu:
        from sgl_kernel import is_xe3_arch

        if is_xe3_arch():
            return False
    valid_block = (
        weight_block_size in (None, [1, 32])
        if use_mxfp8
        else weight_block_size in (None, [128, 128])
    )
    supported_act = (config.activation, config.is_gated) in (
        ("silu", True),
        ("gelu_tanh", True),
        ("relu2", False),
    )
    is_ep = (
        config.num_experts is not None
        and config.num_local_experts is not None
        and config.num_experts != config.num_local_experts
    )
    # The kernel takes a SwiGLU clamp only with the GPT-OSS alpha. Its alpha-free
    # clamp op (silu_and_mul_clamp) clamps before SiLU, while gemm1_clamp_limit
    # alone (BailingMoeV3, Step-3.5) clamps after it, as the triton runner does.
    supported_clamp = config.gemm1_clamp_limit is None or config.gemm1_alpha is not None
    hidden_size = config.hidden_size
    intermediate_size = config.intermediate_size_per_partition
    supported_shape = hidden_size is None or intermediate_size is None
    if not supported_shape:
        w13_n = intermediate_size * 2 if config.is_gated else intermediate_size
        supported_shape = (
            w13_n % 64 == 0 and hidden_size % 64 == 0 and intermediate_size % 32 == 0
        )
        if weight_block_size is not None and not use_mxfp8:
            block_n, block_k = weight_block_size
            supported_shape = (
                supported_shape
                and intermediate_size % block_n == 0
                and intermediate_size % block_k == 0
                and hidden_size % block_n == 0
                and hidden_size % block_k == 0
            )
    return (
        config.params_dtype == torch.bfloat16
        and valid_block
        and supported_shape
        and supported_act
        and supported_clamp
        and not config.apply_router_weight_on_input
        and not config.no_combine
        and not is_ep
    )


def prepare_xpu_block_scale_for_scaled_mm(
    weight_scale: torch.Tensor,
    block_size: list[int],
    linear_fn: Callable,
) -> torch.Tensor:
    """Materialize the XPU block scale layout consumed by scaled_mm once."""
    # Keep logical [N-blocks, K-blocks] shape, but use
    # transpose-contiguous storage. For [1, 128], scaled_mm transposes
    # scale_b internally; for [128, 128], the wrapper passes scale_b.t().
    # This avoids a per-forward contiguous/copy in either path.
    if (
        linear_fn is not torch_w8a8_block_fp8_linear
        or not isinstance(block_size, (list, tuple))
        or tuple(block_size) not in ((1, 128), (128, 128))
        or weight_scale.ndim != 2
        or weight_scale.t().is_contiguous()
    ):
        return weight_scale

    reordered = torch.empty_strided(
        weight_scale.shape,
        (1, weight_scale.shape[0]),
        dtype=weight_scale.dtype,
        device=weight_scale.device,
    )
    reordered.copy_(weight_scale)
    return reordered


def xpu_mxfp8_scaled_mm_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """MXFP8 dense linear on Intel XPU via torch scaled_mm BlockWise1x32: weight is
    [N, K] e4m3, weight_scale is row-major [N, K // 32] ue8m0 bytes."""
    group_size = 32
    input_2d = input.reshape(-1, input.shape[-1]).contiguous()
    m, k = input_2d.shape
    if k % group_size != 0:
        raise ValueError(f"K={k} must be divisible by {group_size} for MXFP8.")

    if input_scale is None:
        output_dtype = input.dtype
        if input_2d.dtype not in (torch.bfloat16, torch.float16):
            input_2d = input_2d.to(torch.bfloat16)
        from sgl_kernel import sgl_per_token_group_quant_8bit

        fp8_info = torch.finfo(torch.float8_e4m3fn)
        q_input = torch.empty(m, k, dtype=torch.float8_e4m3fn, device=input.device)
        # Row-major [M, K // 32] e8m0, the layout the BlockWise1x32 probe expects; needs
        # sgl-kernel-xpu row-major ue8m0 output (port of sgl-project/sgl-kernel-xpu#357).
        x_scale = torch.empty(
            m, k // group_size, dtype=torch.float8_e8m0fnu, device=input.device
        )
        sgl_per_token_group_quant_8bit(
            input=input_2d,
            output_q=q_input,
            output_s=x_scale,
            group_size=group_size,
            eps=1e-10,
            fp8_min=fp8_info.min,
            fp8_max=fp8_info.max,
            scale_ue8m0=True,
            enable_v2=True,
        )
    else:
        output_dtype = torch.bfloat16
        q_input = input_2d
        x_scale = input_scale.view(torch.float8_e8m0fnu)

    # A reinterpreting view: the bytes are already e8m0 exponents.
    weight_scale_e8m0 = weight_scale.contiguous().view(torch.float8_e8m0fnu)
    output = torch.nn.functional.scaled_mm(
        q_input,
        weight.t(),
        x_scale,
        torch.nn.functional.ScalingType.BlockWise1x32,
        weight_scale_e8m0,
        torch.nn.functional.ScalingType.BlockWise1x32,
        bias=bias,
        output_dtype=output_dtype,
    )
    return output.view(*input.shape[:-1], weight.shape[0])
