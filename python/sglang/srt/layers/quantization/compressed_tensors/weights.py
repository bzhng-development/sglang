# Adapted from https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization/compressed_tensors
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from typing import Any

import torch

from sglang.srt.layers.quantization.base import BaseMoEScheme
from sglang.srt.layers.utils.common import set_weight_attrs


def register_w4a16_moe_weights(
    scheme: BaseMoEScheme,
    layer: torch.nn.Module,
    num_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    params_dtype: torch.dtype,
    extra_weight_attrs: dict[str, Any],
    *,
    scale_dtype: torch.dtype,
) -> int:
    """Register packed expert weights and group scales, returning the w13 shard count."""
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

    layer.params_dtype = params_dtype
    layer.intermediate_size_per_partition = intermediate_size_per_partition
    layer.hidden_size = hidden_size

    # Gated experts fuse gate and up into w13; non-gated experts have only up.
    # Marlin repacks the same number of shards.
    w13_num_shards = 2 if layer.moe_runner_config.is_gated else 1

    # Two fp4 items are packed per byte along the input dimension.
    w13_weight = torch.nn.Parameter(
        torch.empty(
            num_experts,
            w13_num_shards * intermediate_size_per_partition,
            hidden_size // 2,
            dtype=torch.uint8,
        ),
        requires_grad=False,
    )
    layer.register_parameter("w13_weight_packed", w13_weight)
    set_weight_attrs(w13_weight, extra_weight_attrs)

    w2_weight = torch.nn.Parameter(
        torch.empty(
            num_experts,
            hidden_size,
            intermediate_size_per_partition // 2,
            dtype=torch.uint8,
        ),
        requires_grad=False,
    )
    layer.register_parameter("w2_weight_packed", w2_weight)
    set_weight_attrs(w2_weight, extra_weight_attrs)

    group_attrs = dict(extra_weight_attrs)
    group_attrs["quant_method"] = FusedMoeWeightScaleSupported.GROUP.value

    # MXFP4 E8M0 exponents arrive as raw uint8 bytes with no float8 dtype attached;
    # _normalize_scale_tensor reinterprets them rather than converting.
    w13_weight_scale = torch.nn.Parameter(
        torch.empty(
            num_experts,
            w13_num_shards * intermediate_size_per_partition,
            hidden_size // scheme.group_size,
            dtype=scale_dtype,
        ),
        requires_grad=False,
    )
    layer.register_parameter("w13_weight_scale", w13_weight_scale)
    set_weight_attrs(w13_weight_scale, group_attrs)

    w2_weight_scale = torch.nn.Parameter(
        torch.empty(
            num_experts,
            hidden_size,
            intermediate_size_per_partition // scheme.group_size,
            dtype=scale_dtype,
        ),
        requires_grad=False,
    )
    layer.register_parameter("w2_weight_scale", w2_weight_scale)
    set_weight_attrs(w2_weight_scale, group_attrs)
    return w13_num_shards
