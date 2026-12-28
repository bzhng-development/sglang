# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/utils/quant_utils.py
"""Per-module GPTQ overrides from the checkpoint's ``dynamic`` rules."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import torch

from sglang.srt.layers.quantization.matching import FALLBACK_FUSED_SHARDS

if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base import QuantizationConfig


def reads_scoped_fused_shards(quant_config: QuantizationConfig | None) -> bool:
    # Configs whose fused-layer lookup honors dotted packed_modules_mapping
    # keys (AWQ's is_layer_skipped_awq, AutoRound's first-match fusion loop).
    from sglang.srt.layers.quantization.autoround.config import AutoRoundConfig
    from sglang.srt.layers.quantization.awq.config import AWQConfig, AWQMarlinConfig
    from sglang.srt.layers.quantization.wna16.moe import MoeWNA16Config

    if isinstance(quant_config, MoeWNA16Config):
        return quant_config.linear_quant_method == "awq"
    return isinstance(quant_config, (AWQConfig, AWQMarlinConfig, AutoRoundConfig))


# GPTQ dynamic negative rules reference checkpoint-side shard names, including
# split GDN projections (`in_proj_qkv`/`in_proj_z` and `in_proj_b`/`in_proj_a`)
# that are fused into `in_proj_qkvz` and `in_proj_ba` in SGLang.
_DYNAMIC_FUSED_SHARDS: Mapping[str, Sequence[str]] = {
    **FALLBACK_FUSED_SHARDS,
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}


def resolve_dynamic_fused_shards(
    config: QuantizationConfig | None, proj_name: str
) -> list[str] | None:
    packed_mapping = getattr(config, "packed_modules_mapping", None)
    if isinstance(packed_mapping, Mapping) and proj_name in packed_mapping:
        candidate = packed_mapping[proj_name]
        # Hardware backends (e.g. NPU) may insert nested module-tree dicts
        # into packed_modules_mapping; only flat shard sequences apply here.
        if isinstance(candidate, (list, tuple)):
            return list(candidate)
    shards = _DYNAMIC_FUSED_SHARDS.get(proj_name)
    return list(shards) if shards is not None else None


def override_config(config: QuantizationConfig, prefix: str):
    weight_bits = get_dynamic_override(config, prefix, "bits", config.weight_bits)
    if isinstance(weight_bits, int):
        config.weight_bits = weight_bits
    group_size = get_dynamic_override(config, prefix, "group_size", config.group_size)
    if isinstance(group_size, int):
        config.group_size = group_size
    desc_act = get_dynamic_override(config, prefix, "desc_act", config.desc_act)
    if isinstance(desc_act, bool):
        config.desc_act = desc_act

    config.pack_factor = (
        Fraction(32, config.weight_bits)
        if config.get_name() == "gptq"
        else 32 // config.weight_bits
    )  # packed into int32
    if config.get_name() in ("gptq", "gptq_marlin"):
        is_sym = get_dynamic_override(config, prefix, "sym", config.is_sym)
        if isinstance(is_sym, bool):
            config.is_sym = is_sym

    if config.get_name() == "gptq_marlin":
        if (config.weight_bits, config.is_sym) not in config.TYPE_MAP:
            raise ValueError(
                "Unsupported quantization config: "
                f"bits={config.weight_bits}, sym={config.is_sym}"
            )

        config.quant_type = config.TYPE_MAP[(config.weight_bits, config.is_sym)]
    elif config.get_name() == "gptq":
        if config.weight_bits not in [2, 3, 4, 8]:
            raise ValueError(
                "Currently, only 2/3/4/8-bit weight quantization is "
                f"supported for GPTQ, but got {config.weight_bits} bits."
            )


_DYNAMIC_OVERRIDE_MISSING = object()
_DYNAMIC_DEFAULT_COMPARE_KEYS = ("bits", "group_size", "desc_act", "sym")


def _normalize_dynamic_override_value(value: Any) -> Any:
    if isinstance(value, bool):
        return (bool, value)
    return value


def _get_effective_dynamic_override_value(
    config: QuantizationConfig,
    override_dict: Mapping[str, Any] | None,
    key: str,
) -> Any:
    if override_dict is not None and key in override_dict:
        return _normalize_dynamic_override_value(override_dict[key])
    if key == "bits":
        return _normalize_dynamic_override_value(
            getattr(config, "weight_bits", _DYNAMIC_OVERRIDE_MISSING)
        )
    if key == "sym":
        if hasattr(config, "is_sym"):
            return _normalize_dynamic_override_value(config.is_sym)
        if hasattr(config, "sym"):
            return _normalize_dynamic_override_value(config.sym)
        return _DYNAMIC_OVERRIDE_MISSING
    return _normalize_dynamic_override_value(
        getattr(config, key, _DYNAMIC_OVERRIDE_MISSING)
    )


def _get_single_dynamic_override(
    dynamic: dict[str, dict[str, int | bool]],
    fused_name: str,
    target_name: str,
    key: str | None = None,
    default_value: int | bool | None = None,
) -> dict | int | bool | None:
    for pattern, pattern_dict in dynamic.items():
        # Negative match: matched modules are excluded from quantized init
        if pattern.startswith("-:"):
            regex = pattern.removeprefix("-:")
            if re.match(regex, target_name) or (
                fused_name != target_name and re.match(regex, fused_name)
            ):
                return False
        # Positive match: matched modules have quant properties overrides
        # base quant config
        else:
            regex = pattern.removeprefix("+:")
            if re.match(regex, target_name) or (
                fused_name != target_name and re.match(regex, fused_name)
            ):
                if key is None:
                    return pattern_dict
                return pattern_dict.get(key, default_value)
    return default_value


def get_dynamic_override(
    config: QuantizationConfig,
    layer_name: str,
    key: str | None = None,
    default_value: int | bool | None = None,
) -> dict | int | bool | None:
    dynamic = getattr(config, "dynamic", None) or {}
    proj_name = layer_name.split(".")[-1]
    fused_shards = resolve_dynamic_fused_shards(config, proj_name)
    if not fused_shards:
        return _get_single_dynamic_override(
            dynamic,
            fused_name=layer_name,
            target_name=layer_name,
            key=key,
            default_value=default_value,
        )

    shard_names = [layer_name.removesuffix(proj_name) + shard for shard in fused_shards]
    shard_results = [
        _get_single_dynamic_override(
            dynamic,
            fused_name=layer_name,
            target_name=shard_name,
            key=None,
            default_value=None,
        )
        for shard_name in shard_names
    ]
    shard_skipped = [result is False for result in shard_results]
    if all(shard_skipped):
        return False
    if any(shard_skipped):
        raise ValueError(
            f"Detected some but not all shards of {layer_name} "
            "are excluded in dynamic quantization config. All shards "
            "of fused layers must share the same precision."
        )
    if all(result is None for result in shard_results):
        return default_value

    if any(
        result is not None and not isinstance(result, Mapping)
        for result in shard_results
    ):
        if any(result != shard_results[0] for result in shard_results[1:]):
            raise ValueError(
                f"Detected mixed dynamic quantization overrides across shards of {layer_name}."
            )
        agreed = shard_results[0]
        if key is None:
            return agreed
        return default_value if agreed is None else agreed

    compare_keys = list(_DYNAMIC_DEFAULT_COMPARE_KEYS)
    extra_keys = sorted(
        {
            k
            for result in shard_results
            if isinstance(result, Mapping)
            for k in result
            if k not in _DYNAMIC_DEFAULT_COMPARE_KEYS
        }
    )
    compare_keys.extend(extra_keys)

    normalized_shards = [
        tuple(
            _get_effective_dynamic_override_value(config, result, cmp_key)
            for cmp_key in compare_keys
        )
        for result in shard_results
    ]
    if any(norm != normalized_shards[0] for norm in normalized_shards[1:]):
        raise ValueError(
            f"Detected mixed dynamic quantization overrides across shards of {layer_name}."
        )

    merged_overrides: dict[str, Any] = {}
    for result in shard_results:
        if isinstance(result, Mapping):
            merged_overrides.update(result)
    if key is None:
        return merged_overrides
    return merged_overrides.get(key, default_value)


_QUANTIZED_PARAM_SUFFIXES = ("qweight", "qzeros", "scales", "g_idx")


def validate_quant_param_compatibility(
    name: str,
    params_dict: Mapping[str, torch.nn.Parameter],
) -> None:
    """Reject checkpoint weights whose precision conflicts with model params."""
    if name in params_dict or "." not in name:
        return
    module_prefix, suffix = name.rsplit(".", 1)
    if suffix in _QUANTIZED_PARAM_SUFFIXES:
        dense_param = f"{module_prefix}.weight"
        if dense_param in params_dict:
            raise ValueError(
                f"Incompatible quantized checkpoint shard '{name}' cannot be "
                f"loaded into unquantized dense layer '{module_prefix}'."
            )
    elif suffix == "weight":
        quant_param = f"{module_prefix}.qweight"
        if quant_param in params_dict:
            raise ValueError(
                f"Incompatible dense checkpoint shard '{name}' cannot be "
                f"loaded into quantized layer '{module_prefix}'."
            )


def get_linear_quant_method(
    config: QuantizationConfig,
    layer: torch.nn.Module,
    prefix: str,
    linear_method_cls: type,
):
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.quantization.dense.linear import (
        UnquantizedEmbeddingMethod,
        UnquantizedLinearMethod,
    )
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

    cloned_config = deepcopy(config)
    parallel_lm_head_quantized = (
        isinstance(layer, ParallelLMHead) and cloned_config.lm_head_quantized
    )

    if isinstance(layer, LinearBase) or parallel_lm_head_quantized:
        # False = skip module, None = no override, else = Positive match
        if get_dynamic_override(cloned_config, layer_name=prefix) is False:
            if parallel_lm_head_quantized:
                return UnquantizedEmbeddingMethod()
            return UnquantizedLinearMethod()

        if prefix:
            # Dynamic per module/layer rules may override base config
            override_config(cloned_config, prefix=prefix)

        return linear_method_cls(cloned_config)
    return None
