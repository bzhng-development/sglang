"""A single Glimmer LoRA route over separately quantized Q, K and V."""

import torch

from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedParallelGroup,
)
from sglang.srt.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.utils.common import add_prefix


def split_projections(
    hidden: int,
    q_size: int,
    kv_size: int,
    replicas: int,
    quant_config: QuantizationConfig,
    prefix: str,
):
    kv_group = ReplicatedParallelGroup("tp", replicas) if replicas > 1 else None
    return tuple(
        ColumnParallelLinear(
            hidden,
            size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix(name, prefix),
            parallel_group=group,
        )
        for name, size, group in (
            ("q_proj", q_size, None),
            ("k_proj", kv_size, kv_group),
            ("v_proj", kv_size, kv_group),
        )
    )


class SplitQKVConfig:
    """Bind the physical checkpoint projections to a logical QKVParallelLinear."""

    def __init__(self, base: QuantizationConfig):
        self.base = base

    def get_quant_method(self, layer: QKVParallelLinear, prefix: str):
        return _SplitQKVMethod(self.base, prefix.removesuffix(".qkv_proj"))


class _SplitQKVMethod(QuantizeMethodBase):
    def __init__(self, base: QuantizationConfig, prefix: str):
        self.quant_config = base
        self.prefix = prefix

    def create_weights(self, layer: QKVParallelLinear, **kwargs):
        # The children own their individual loaders, scales and post-load packing.
        layer.q_proj, layer.k_proj, layer.v_proj = split_projections(
            layer.hidden_size,
            layer.total_num_heads * layer.head_size,
            layer.total_num_kv_heads * layer.head_size,
            layer.num_kv_head_replicas,
            self.quant_config,
            self.prefix,
        )

    def apply(self, layer: QKVParallelLinear, x: torch.Tensor, bias=None):
        if bias is not None:
            raise ValueError("Glimmer decoder QKV projections have no bias")
        return torch.cat(
            [proj(x)[0] for proj in (layer.q_proj, layer.k_proj, layer.v_proj)],
            dim=-1,
        )
