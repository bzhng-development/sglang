# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/mxfp4.py
"""MXFP4 weight encoding, decoding and layout helpers for the MoE methods."""

from __future__ import annotations

import torch

from sglang.srt.layers.quantization.ops.mxfp4 import E2M1_VALUES
from sglang.srt.utils import is_flashinfer_available, is_gfx95_supported, is_hip
from sglang.srt.utils.common import get_bool_env_var

if is_flashinfer_available():
    from flashinfer.fused_moe.core import get_w2_permute_indices_with_cache

_is_hip = is_hip()

# Serialized MXFP4 scales use raw UE8M0 bytes. Keep fresh parameters valid for
# post-load transforms and dummy initialization; 127 is the neutral scale (1.0).
_UE8M0_ONE = 127

_flashinfer_mxfp4_permute_indices_cache: dict[torch.Size, torch.Tensor] = {}
_flashinfer_mxfp4_permute_indices_device_cache: dict[
    tuple[tuple[int, ...], int, int, str, int], torch.Tensor
] = {}


def _aiter_situ_uses_gu_interleaved_weights() -> bool:
    """Match AITER's SiTU activation-mode precedence when choosing weight layout."""
    a8w4 = get_bool_env_var("AITER_SITUV2_A8W4", "false")
    a4w4 = get_bool_env_var("AITER_SITUV2_A4W4", "false")
    return a8w4 or not a4w4


def _aiter_situ_uses_a8w4() -> bool:
    """Match AITER's SiTU activation-mode precedence: A8W4 wins over A4W4, and
    gfx1250 overrides it with fp4 activations."""
    return is_gfx95_supported() and get_bool_env_var("AITER_SITUV2_A8W4", "false")


def _get_flashinfer_mxfp4_device_permute_indices(
    x: torch.Tensor,
    epilogue_tile_m: int,
    num_elts_per_sf: int | None = None,
) -> torch.Tensor:
    extra_args = {} if num_elts_per_sf is None else {"num_elts_per_sf": num_elts_per_sf}
    permute_indices = get_w2_permute_indices_with_cache(
        _flashinfer_mxfp4_permute_indices_cache,
        x,
        epilogue_tile_m,
        **extra_args,
    )

    device_index = -1 if x.device.index is None else x.device.index
    num_elts_per_sf_key = -1 if num_elts_per_sf is None else num_elts_per_sf
    cache_key = (
        tuple(x.shape),
        epilogue_tile_m,
        num_elts_per_sf_key,
        x.device.type,
        device_index,
    )
    cached_device_indices = _flashinfer_mxfp4_permute_indices_device_cache.get(
        cache_key
    )
    if cached_device_indices is None:
        cached_device_indices = permute_indices.to(x.device)
        _flashinfer_mxfp4_permute_indices_device_cache[cache_key] = (
            cached_device_indices
        )

    return cached_device_indices


def quantize_to_mxfp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    *lead, k = weight.shape
    blocks = weight.float().reshape(-1, k // 32, 32)
    m, exp = torch.frexp(blocks.abs().amax(dim=-1).clamp(min=1e-30) / 6.0)
    exp = torch.where(m == 0.5, exp - 1, exp)
    mag = torch.ldexp(blocks.abs(), -exp.unsqueeze(-1))
    code = (mag > 0.25).to(torch.uint8) + (mag >= 0.75) + (mag > 1.25) + (mag >= 1.75)
    code = code + (mag > 2.5) + (mag >= 3.5) + (mag > 5.0)
    code |= ((blocks < 0) & (code != 0)).to(torch.uint8) << 3
    nib = code.reshape(-1, k // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).reshape(*lead, k // 2)
    return packed, (exp + _UE8M0_ONE).to(torch.uint8).reshape(*lead, k // 32)


def _dequant_mxfp4_to_bf16_torch(
    packed: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Eager MXFP4 -> bf16 with the same semantics as the JIT kernel."""
    *lead, packed_k = packed.shape
    k = packed_k * 2
    e2m1 = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)
    bf16_max = torch.finfo(torch.bfloat16).max
    flat_packed = packed.reshape(-1, packed_k)
    flat_scale = scale.reshape(-1, k // 32)
    out = torch.empty(
        (flat_packed.shape[0], k), dtype=torch.bfloat16, device=packed.device
    )
    # Chunk rows so the fp32 intermediate stays small for full expert stacks.
    rows_per_chunk = max(1, (1 << 24) // k)
    for start in range(0, flat_packed.shape[0], rows_per_chunk):
        p = flat_packed[start : start + rows_per_chunk].long()
        s = flat_scale[start : start + rows_per_chunk]
        values = torch.stack((e2m1[p & 0xF], e2m1[p >> 4]), dim=-1).view(
            -1, k // 32, 32
        )
        block_scale = (s.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
        dq = (values * block_scale).clamp(-bf16_max, bf16_max)
        dq = torch.where((s == 0xFF).unsqueeze(-1), float("nan"), dq)
        out[start : start + rows_per_chunk] = dq.view(-1, k).to(torch.bfloat16)
    return out.view(*lead, k)


def _dequant_mxfp4_to_bf16(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """MXFP4 -> bf16 along the last dim for the Triton (bf16) MoE fallback."""
    packed = packed.contiguous()
    scale = scale.contiguous()
    if packed.is_cuda and not _is_hip:
        from sglang.kernels.ops.quantization.mxfp4_dequant import mxfp4_dequant

        return mxfp4_dequant(packed, scale)
    return _dequant_mxfp4_to_bf16_torch(packed, scale)


def _moe_runner_config(layer: torch.nn.Module, method=None):
    return getattr(layer, "moe_runner_config", None) or getattr(
        method, "moe_runner_config", None
    )


def _w13_rows(layer: torch.nn.Module, intermediate_size: int, method=None) -> int:
    config = _moe_runner_config(layer, method)
    return (2 if getattr(config, "is_gated", True) else 1) * intermediate_size
