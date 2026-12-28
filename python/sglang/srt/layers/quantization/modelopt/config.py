# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/modelopt.py
"""The base of the ModelOpt configs, and helpers their formats share."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

import regex as re
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.parameter import PerTensorScaleParameter
from sglang.srt.layers.quantization.base import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.dense.linear import UnquantizedLinearMethod
from sglang.srt.layers.quantization.kv.scales import CheckpointKVScales
from sglang.srt.layers.quantization.matching import is_layer_skipped, module_path_match
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.utils.common import set_weight_attrs

if TYPE_CHECKING:
    from sglang.srt.model_loader.auto_loader import WeightsMapper

_SUPPORTED_ACT_STRS = ("silu", "relu2", "gelu")


def _make_per_tensor_scale_parameter(
    shape,
    weight_loader,
    *,
    fill_value: float | None = None,
    needs_scalar_to_array: bool = False,
) -> PerTensorScaleParameter:
    data = (
        torch.empty(shape, dtype=torch.float32)
        if fill_value is None
        else torch.full(shape, fill_value, dtype=torch.float32)
    )
    scale = PerTensorScaleParameter(data=data, weight_loader=weight_loader)
    if needs_scalar_to_array:
        set_weight_attrs(scale, {"needs_scalar_to_array": True})
    return scale


def normalize_ignored_layers(ignored_layers: list[str] | None) -> list[str]:
    """List each layer both with and without the ``model.`` prefix."""
    normalized_ignored_layers = []
    for layer in ignored_layers or []:
        base = layer.removeprefix("model.")
        normalized_ignored_layers.append(base)
        normalized_ignored_layers.append(f"model.{base}")
    return list(dict.fromkeys(normalized_ignored_layers))


def source_ignored_layers(config: dict[str, Any]) -> list[str] | None:
    """The modules that the checkpoint quantized as ``config`` left unquantized."""
    ignored_layers = (
        config.get("ignore")
        or config.get("ignored_layers")
        or config.get("modules_to_not_convert")
    )
    if isinstance(ignored_layers, str):
        return [ignored_layers]
    return ignored_layers


def env_fp4_ignored_layers() -> list[str]:
    """The MoE layers that ``SGLANG_FP4_IGNORED_LAYERS`` keeps in source precision."""
    return [
        layer.strip()
        for layer in envs.SGLANG_FP4_IGNORED_LAYERS.get().split(",")
        if layer.strip()
    ]


def _excludes_shared_expert_body(exclude_modules: list[str]) -> bool:
    # A BF16 shared-expert body cannot share the packed FusedMoE buffers; the
    # shared_expert_gate (kept BF16 by e.g. Qwen3-Next NVFP4) is a separate linear.
    return any(
        "shared_expert" in name and "shared_expert_gate" not in name
        for name in exclude_modules
    )


@lru_cache(maxsize=8192)
def _compile_exclusion_pattern(pattern: str) -> re.Pattern[str]:
    # Large checkpoints exceed regex's 500-entry cache. Keep compiled patterns
    # across layer checks without changing the regex module's global cache.
    # Convert glob-style wildcard to regex (e.g., "mtp*" -> "mtp.*").
    return re.compile(pattern.replace(".", r"\.").replace("*", r".*"))


class ModelOptQuantConfig(QuantizationConfig):
    def __init__(
        self,
        kv_cache_quant_algo: str | None,
        exclude_modules: list[str] | None,
        packed_modules_mapping: dict[str, list[str]] | None,
    ):
        super().__init__()
        # Default only when absent: a model may pass an empty dict it fills with
        # fused shard names during construction (e.g. Dots3's
        # `packed_modules_mapping = {}` plus `fused_qkv_a_g_proj_with_mqa`), and
        # `or {}` would swap that reference for a fresh dict the model never
        # populates.
        self.packed_modules_mapping = (
            {} if packed_modules_mapping is None else packed_modules_mapping
        )
        self.exclude_modules = exclude_modules or []
        self.kv_cache_quant_algo = kv_cache_quant_algo
        # MoE layers that load-time NVFP4 conversion keeps in source precision.
        self.fp4_ignored_layers: list[str] = []
        self.use_per_token_activation = False
        # W4A16_NVFP4 checkpoints; set by ModelOptFp4Config.from_config and
        # MIXED_PRECISION's W4A16 sub-config.
        self.is_w4a16 = False

    def _get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
        *,
        Linear: type[LinearMethodBase],
        Moe: type[FusedMoEMethodBase],
    ) -> QuantizeMethodBase | None:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

        if isinstance(layer, (LinearBase, ParallelLMHead)):
            if self._is_module_excluded(prefix):
                return UnquantizedLinearMethod()
            return Linear(self)
        elif self.kv_cache_quant_algo and isinstance(layer, RadixAttention):
            return CheckpointKVScales(self)
        elif isinstance(layer, FusedMoE):
            # Check if MoE layer should be excluded from quantization
            # (e.g., MTP layers that have no quantization scales in checkpoint)
            if self.is_layer_excluded(prefix):
                # Falls back to default unquantized MoE
                return None
            return Moe(self)
        return None

    def is_linear_unquantized(self, prefix: str) -> bool:
        return self._is_module_excluded(prefix)

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["hf_quant_config.json"]

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper):
        # Map excluded module patterns from HF layout to sglang layout.
        # Ref: HF hf_quant_config.json for nvidia/Kimi-K2.5-NVFP4
        # https://huggingface.co/nvidia/Kimi-K2.5-NVFP4/blob/main/hf_quant_config.json
        if self.exclude_modules:
            mapped = hf_to_sglang_mapper.apply_list(self.exclude_modules)
            expanded: list[str] = []
            for name in mapped:
                expanded.append(name)
                if name.startswith("language_model."):
                    expanded.append(name.removeprefix("language_model."))
            # Preserve order, drop duplicates.
            self.exclude_modules = list(dict.fromkeys(expanded))

    def _is_module_excluded(self, prefix: str) -> bool:
        """Like ``is_layer_excluded``, also resolving fused layers to their shards."""
        return is_layer_skipped(
            prefix, self.exclude_modules, self.packed_modules_mapping
        ) or self.is_layer_excluded(prefix)

    def _is_fp4_ignored(self, prefix: str) -> bool:
        return any(
            module_path_match(ignored, prefix) for ignored in self.fp4_ignored_layers
        ) or is_layer_skipped(
            prefix, self.fp4_ignored_layers, self.packed_modules_mapping
        )

    def is_layer_excluded(self, prefix: str) -> bool:
        """Check if a layer should be excluded from quantization.

        Handles:
        - Exact matches (e.g., "lm_head" matching prefix "lm_head")
        - Glob-style wildcards (e.g., "mtp*" matching "mtp_layers")
        - Part-by-part matching (split prefix on "." and check each part)
        - language_model. prefix stripping for vision-language models
        - Fused module patterns (e.g., "q_a_proj" in "fused_qkv_a_proj_with_mqa")
        """
        if not self.exclude_modules:
            return False

        # Build prefix variants: some models wrap layers under "language_model."
        prefixes_to_check = [prefix]
        if prefix.startswith("language_model."):
            prefixes_to_check.append(prefix.removeprefix("language_model."))

        # Fused module patterns: the exclude list may reference a sub-component
        # (e.g., "q_a_proj") that is fused into a combined parameter name
        # (e.g., "fused_qkv_a_proj_with_mqa"). We check if the last segment of
        # the exclude pattern is a substring of the last segment of the prefix.
        fused_patterns = {"q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj"}

        for pattern in self.exclude_modules:
            compiled_pattern = _compile_exclusion_pattern(pattern)

            for pfx in prefixes_to_check:
                if compiled_pattern.fullmatch(pfx):
                    return True
                # Part-by-part check: handles wildcards like "mtp*" matching
                pfx_parts = pfx.split(".")
                for part in pfx_parts:
                    if compiled_pattern.fullmatch(part):
                        return True

            # Check fused patterns: if the last segment of the exclude pattern
            # is a known fused component, check if it appears in the prefix's
            # last segment (handles fused_qkv_a_proj_with_mqa containing q_a_proj)
            pattern_tail = pattern.rsplit(".", maxsplit=1)[-1]
            if pattern_tail in fused_patterns:
                for pfx in prefixes_to_check:
                    if pattern_tail in pfx.rsplit(".", maxsplit=1)[-1]:
                        return True

        return False
