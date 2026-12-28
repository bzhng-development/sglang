# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/layers/quantization/base_config.py
from __future__ import annotations

from sglang.srt.layers.quantization.base import (
    QuantizationConfig as SRTQuantizationConfig,
)
from sglang.srt.layers.quantization.base import (
    QuantizeMethodBase as SRTQuantizeMethodBase,
)


class QuantizeMethodBase(SRTQuantizeMethodBase):
    """Base class for diffusion quantize methods."""


class QuantizationConfig(SRTQuantizationConfig):
    checkpoint_uses_native_qkv_layout: bool = False
    checkpoint_uses_comfy_quantization: bool = False
    supports_srt_linear_layers: bool = False
    supports_fsdp: bool = True
    supports_quantized_cpu_load: bool = False
    quantize_weights_on_load: bool = False
    supports_streaming_cpu_offload: bool = True

    def supports_input_partition(
        self, prefix: str, input_size_per_partition: int
    ) -> bool:
        """Whether a row-parallel shard preserves this format's input layout."""
        return True

    def quantizes_embedding(self, prefix: str) -> bool:
        """Whether this checkpoint config owns the named embedding table."""
        return False

    def remap_checkpoint_prefixes(self, param_names_mapping: dict) -> None:
        """Translate checkpoint module names to the native model namespace."""
        return
