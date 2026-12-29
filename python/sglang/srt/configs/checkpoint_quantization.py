# SPDX-License-Identifier: Apache-2.0
"""Read the quantization metadata a checkpoint declares and pick its runtime method."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

from transformers import PretrainedConfig

logger = logging.getLogger(__name__)

QuantMetadataSource: TypeAlias = Literal[
    "quantization_config",
    "text_config.quantization_config",
    "compression_config",
]
ConfigMapping: TypeAlias = Mapping[str, Any] | PretrainedConfig
ModelOptQuantMethod: TypeAlias = Literal["modelopt_fp8", "modelopt_fp4", "mxfp8"]

_MODELOPT_QUANT_ALGO_TO_METHOD: dict[str, ModelOptQuantMethod] = {
    "FP8": "modelopt_fp8",
    "MXFP8": "mxfp8",
    "FP4": "modelopt_fp4",
    "NVFP4": "modelopt_fp4",
    "NVFP4_AWQ": "modelopt_fp4",
    "W4A16_NVFP4": "modelopt_fp4",
}
_MLX_PRESETS = {4: "mlx_q4", 8: "mlx_q8"}


@dataclass(slots=True)
class CheckpointQuantSpec:
    """Quantization metadata declared by a checkpoint configuration.

    ``declared_method`` preserves ``quant_method`` verbatim and is never inferred
    from backend-specific fields. This intentionally contains no runtime
    quantization classes, model construction, or layer hierarchy.
    """

    declared_method: str | None
    config: dict[str, Any]
    source: QuantMetadataSource


def _as_config_mapping(value: ConfigMapping, source: str) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, PretrainedConfig):
        return value.to_dict()
    raise TypeError(
        f"{source} must be a mapping or transformers.PretrainedConfig, "
        f"got {type(value).__name__}"
    )


def _select_hf_quant_metadata(
    hf_config: ConfigMapping,
) -> tuple[QuantMetadataSource, object] | None:
    config = _as_config_mapping(hf_config, "HF config")
    value = config.get("quantization_config")
    if value is not None:
        return "quantization_config", value

    text_config = config.get("text_config")
    if text_config is not None:
        text_config_mapping = _as_config_mapping(text_config, "text_config")
        value = text_config_mapping.get("quantization_config")
        if value is not None:
            return "text_config.quantization_config", value

    value = config.get("compression_config")
    if value is not None:
        return "compression_config", value

    return None


def resolve_checkpoint_quant_spec(
    hf_config: ConfigMapping,
) -> CheckpointQuantSpec | None:
    """Resolve quantization metadata from an HF configuration.

    The lookup order matches both serving runtimes: top-level
    ``quantization_config``, the text sub-config used by some multimodal
    checkpoints, then ``compression_config``. Returned metadata is deep-copied
    so callers can attach runtime-only fields without mutating the source config.
    """

    selected = _select_hf_quant_metadata(hf_config)
    if selected is None:
        return None

    source, value = selected
    config = unwrap_modelopt_quant_config(deepcopy(_as_config_mapping(value, source)))
    declared_method = config.get("quant_method")
    return CheckpointQuantSpec(
        declared_method=(declared_method if isinstance(declared_method, str) else None),
        config=config,
        source=source,
    )


def unwrap_modelopt_quant_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten the ``{"quantization": {...}}`` envelope of ``hf_quant_config.json``.

    ``hf_quant_config.json`` nests its settings, the ``quantization_config`` of
    ``config.json`` holds them flat. Every quantization config reads the flat
    form. Fields next to the envelope, such as ``producer``, are kept.
    """
    nested = config.get("quantization")
    if not isinstance(nested, Mapping):
        return dict(config)
    outer = {key: value for key, value in config.items() if key != "quantization"}
    return {**outer, **nested}


def canonicalize_modelopt_quant_algo(quant_algo: object) -> ModelOptQuantMethod | None:
    """Map a known ModelOpt algorithm name to its SGLang runtime family.

    This is intentionally an exact allowlist. In particular, ``MXFP8`` must not
    be mistaken for ordinary ``FP8`` merely because its name contains that
    substring. Runtime-specific capability checks remain with each consumer.
    """

    if not isinstance(quant_algo, str):
        return None
    return _MODELOPT_QUANT_ALGO_TO_METHOD.get(quant_algo.upper())


def parse_modelopt_quant_config(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """The runtime ``quant_method`` and settings of a flat ModelOpt config.

    Returns None when ``config`` names no ModelOpt algorithm SGLang serves.
    """
    if config.get("quant_method") == "inkling2":
        return dict(config)
    quant_algo = config.get("quant_algo")
    if not quant_algo:
        return None

    if quant_algo == "MIXED_PRECISION":
        has_nvfp4_layers = any(
            str(recipe.get("quant_algo", "")).upper() in ("NVFP4", "W4A16_NVFP4")
            for recipe in (config.get("quantized_layers") or {}).values()
            if isinstance(recipe, dict)
        )
        method = "modelopt_mixed" if has_nvfp4_layers else "w4afp8"
        return {"quant_method": method, "quant_algo": quant_algo}
    if "FP4" in quant_algo:
        return {"quant_method": "modelopt_fp4", "quant_algo": quant_algo}
    if quant_algo == "FP8":
        return {"quant_method": "modelopt_fp8", "quant_algo": quant_algo}
    if quant_algo != "MXFP8":
        return None

    parsed = {
        "quant_method": "mxfp8",
        "quant_algo": quant_algo,
        "activation_scheme": "dynamic",
        "weight_block_size": [1, config.get("group_size", 32)],
        "scale_fmt": "ue8m0",
    }
    ignored_layers = config.get("exclude_modules", config.get("ignore"))
    if ignored_layers is not None:
        parsed["modules_to_not_convert"] = ignored_layers
    kv_cache_quant_algo = config.get("kv_cache_quant_algo")
    if kv_cache_quant_algo is None:
        kv_cache_scheme = config.get("kv_cache_scheme")
        if (
            isinstance(kv_cache_scheme, dict)
            and kv_cache_scheme.get("type") == "float"
            and kv_cache_scheme.get("num_bits") == 8
        ):
            kv_cache_quant_algo = "FP8"
    if kv_cache_quant_algo is not None:
        parsed["kv_cache_quant_algo"] = kv_cache_quant_algo
    return parsed


def detect_mlx_preset(config: object) -> str | None:
    """The MLX preset of an mlx-community ``{"group_size": int, "bits": int}`` block.

    These checkpoints declare no ``quant_method``; a block that does belongs to
    the method it names.
    """
    if not isinstance(config, dict) or "quant_method" in config:
        return None
    bits = config.get("bits")
    if not isinstance(bits, int) or not isinstance(config.get("group_size"), int):
        return None
    return _MLX_PRESETS.get(bits)


def resolve_checkpoint_method(
    config: dict[str, Any], requested: str | None
) -> str | None:
    """The method that serves this checkpoint in place of ``requested``.

    ``config`` is the checkpoint's flat quantization metadata, with ModelOpt
    fields already parsed. Returns None to keep the requested or declared method.
    """
    declared = str(config.get("quant_method") or "").lower()

    # An explicit online conversion keeps its method over the source format.
    if declared in ("modelopt_fp8", "modelopt_fp4") and requested != "nvfp4":
        return declared
    if declared == "modelopt_mixed":
        return declared

    if declared == "awq" and requested in (None, "awq", "awq_marlin"):
        from sglang.srt.layers.quantization.awq.config import AWQMarlinConfig

        if AWQMarlinConfig.is_awq_marlin_compatible(config):
            return _prefer_marlin("awq", requested)
    if declared == "gptq" and requested in (None, "gptq", "gptq_marlin"):
        from sglang.srt.layers.quantization.gptq.config import (
            GPTQMarlinConfig,
            check_marlin_format,
        )

        if not check_marlin_format(
            config
        ) and GPTQMarlinConfig.is_gptq_marlin_compatible(config):
            return _prefer_marlin("gptq", requested)
    if requested == "moe_wna16":
        from sglang.srt.layers.quantization.wna16.moe import MoeWNA16Config

        if MoeWNA16Config.is_moe_wna16_compatible(config):
            return requested

    if declared == "modelopt":
        from sglang.srt.layers.quantization.weight_only.petit import PetitNvFp4Config

        if PetitNvFp4Config.is_petit_nvfp4_compatible(config):
            return "petit_nvfp4"
    # gpt-oss MXFP4 checkpoints need the weight loading of the mxfp4 method.
    if requested == "humming" and declared != "mxfp4":
        return requested

    if requested is None:
        from sglang.srt.utils import is_mps

        if is_mps():
            return detect_mlx_preset(config)
    return None


def _prefer_marlin(family: str, requested: str | None) -> str | None:
    marlin = f"{family}_marlin"
    if requested == family:
        logger.info(
            f"Detected that the model can run with {marlin}, however you specified "
            f"quantization={family} explicitly, so forcing {family}. Use "
            f"quantization={marlin} for faster inference"
        )
        return None
    logger.info(
        f"The model is convertible to {marlin} during runtime. Using {marlin} kernel."
    )
    return marlin
