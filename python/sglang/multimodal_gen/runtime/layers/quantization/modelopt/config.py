# Adapted from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/modelopt_quant.py
"""Configs for serialized ModelOpt FP8 and NVFP4 diffusion checkpoints."""

from __future__ import annotations

import logging
import re
from typing import Any

import torch

from sglang.multimodal_gen.runtime.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.base import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.multimodal_gen.runtime.layers.quantization.comfy.fp8 import ComfyFp8Config
from sglang.multimodal_gen.runtime.layers.quantization.convrot.config import (
    ConvRotInt8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.linear import (
    ModelOptFp4LinearMethod,
    ModelOptFp8LinearMethod,
)

logger = logging.getLogger(__name__)


class ModelOptQuantConfig(QuantizationConfig):
    def __init__(
        self,
        exclude_modules: list[str] | None,
        packed_modules_mapping: dict[str, list[str]] | None,
    ):
        super().__init__()
        self.packed_modules_mapping = packed_modules_mapping or {}
        self.exclude_modules = exclude_modules or []

    def _get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
        *,
        Linear: type[LinearMethodBase],
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            if self.is_linear_unquantized(prefix):
                return UnquantizedLinearMethod()
            return Linear(self)
        return None

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["hf_quant_config.json"]

    def is_linear_unquantized(self, prefix: str) -> bool:
        return self.is_layer_excluded(prefix) or self._is_packed_layer_excluded(prefix)

    def is_layer_excluded(self, prefix: str) -> bool:
        for pattern in self.exclude_modules:
            regex_str = re.escape(pattern).replace(r"\*", r".*")
            if re.fullmatch(regex_str, prefix):
                return True
        return False

    def _is_packed_layer_excluded(self, prefix: str) -> bool:
        proj_name = prefix.rsplit(".", 1)[-1]
        shard_names = self.packed_modules_mapping.get(proj_name)
        if shard_names is None:
            return False

        base_prefix = prefix[: -len(proj_name)]
        shard_exclusions = [
            self.is_layer_excluded(base_prefix + shard_name)
            for shard_name in shard_names
        ]
        if any(shard_exclusions) and not all(shard_exclusions):
            raise ValueError(
                f"Detected some but not all shards of {prefix} are quantized. "
                "All shards of fused layers must have the same precision."
            )
        return all(shard_exclusions)


class ModelOptFp8Config(ModelOptQuantConfig):
    """Config class for ModelOpt FP8 diffusion checkpoints."""

    def __init__(
        self,
        is_checkpoint_fp8_serialized: bool = False,
        exclude_modules: list[str] | None = None,
        packed_modules_mapping: dict[str, list[str]] | None = None,
    ) -> None:
        super().__init__(exclude_modules, packed_modules_mapping)
        self.is_checkpoint_fp8_serialized = is_checkpoint_fp8_serialized
        if is_checkpoint_fp8_serialized:
            logger.warning(
                "Detected ModelOpt FP8 checkpoint. The format is experimental and subject to change."
            )

    @classmethod
    def get_name(cls) -> str:
        return "modelopt_fp8"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 89

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        ignore_remap: dict[str, str] | None = None,
    ) -> ModelOptFp8Config:
        quant_method = cls.get_from_keys(config, ["quant_algo"])
        # hf_quant_config.json spells this list ``exclude_modules``.
        exclude_modules = cls.get_from_keys_or(
            config, ["ignore", "exclude_modules"], None
        )

        if quant_method is None or "FP8" not in quant_method:
            raise ValueError(
                "ModelOptFp8Config only supports static FP8 quantization in SGLang diffusion."
            )

        if ignore_remap and exclude_modules:
            exclude_modules = [ignore_remap.get(p, p) for p in exclude_modules]

        return cls(
            is_checkpoint_fp8_serialized=True,
            exclude_modules=exclude_modules,
            packed_modules_mapping=config.get("packed_modules_mapping"),
        )

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        return self._get_quant_method(layer, prefix, Linear=ModelOptFp8LinearMethod)


class ModelOptFp4Config(ModelOptQuantConfig):
    """Config class for NVFP4."""

    def __init__(
        self,
        is_checkpoint_nvfp4_serialized: bool = False,
        group_size: int | None = None,
        exclude_modules: list[str] | None = None,
        packed_modules_mapping: dict[str, list[str]] | None = None,
        checkpoint_uses_packed_qkv: bool = False,
        swap_weight_nibbles: bool = False,
        checkpoint_weight_scale_layout: str = "linear",
        dynamic_input_scale: bool = False,
        checkpoint_uses_comfy_quantization: bool = False,
    ) -> None:
        super().__init__(exclude_modules, packed_modules_mapping)
        self.is_checkpoint_nvfp4_serialized = is_checkpoint_nvfp4_serialized
        if is_checkpoint_nvfp4_serialized:
            logger.info("Detected nvfp4 checkpoint.")
        self.group_size = group_size
        self.checkpoint_uses_packed_qkv = checkpoint_uses_packed_qkv
        self.swap_weight_nibbles = swap_weight_nibbles
        self.checkpoint_weight_scale_layout = checkpoint_weight_scale_layout
        self.dynamic_input_scale = dynamic_input_scale
        self.checkpoint_uses_comfy_quantization = checkpoint_uses_comfy_quantization
        self._comfy_int8_config: ConvRotInt8Config | None = None
        self._comfy_fp8_config: ComfyFp8Config | None = None

    def set_comfy_layer_markers(self, layer_markers: dict[str, dict[str, Any]]) -> None:
        unsupported = {
            str(marker.get("format")) for marker in layer_markers.values()
        } - {"nvfp4", "int8_tensorwise", "float8_e4m3fn"}
        if unsupported:
            raise ValueError(
                "NVFP4 checkpoints cannot dispatch companion Comfy formats: "
                + ", ".join(sorted(unsupported))
            )
        int8_markers = {
            prefix: marker
            for prefix, marker in layer_markers.items()
            if marker.get("format") == "int8_tensorwise"
        }
        self._comfy_int8_config = (
            ConvRotInt8Config(layer_markers=int8_markers) if int8_markers else None
        )
        fp8_markers = {
            prefix: marker
            for prefix, marker in layer_markers.items()
            if marker.get("format") == "float8_e4m3fn"
        }
        self._comfy_fp8_config = ComfyFp8Config(fp8_markers) if fp8_markers else None

    @classmethod
    def get_name(cls) -> str:
        return "modelopt_fp4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half, torch.float8_e4m3fn]

    @classmethod
    def get_min_capability(cls) -> int:
        return 100

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ModelOptFp4Config:
        quant_method = cls.get_from_keys(config, ["quant_algo"])
        group_size = config.get("group_size")
        if group_size is None:
            config_groups = config.get("config_groups", {})
            if config_groups:
                first_group = next(iter(config_groups.values()), {})
                group_size = first_group.get("weights", {}).get("group_size")
        # hf_quant_config.json spells this list ``exclude_modules``.
        exclude_modules = cls.get_from_keys_or(
            config, ["ignore", "exclude_modules"], []
        )
        swap_weight_nibbles = config.get(
            "swap_weight_nibbles",
            config.get("checkpoint_uses_packed_qkv", False),
        )

        if quant_method not in ["NVFP4"]:
            raise ValueError(
                f"Only NVFP4 quantization is supported for diffusion, got '{quant_method}'."
            )

        if group_size is None or exclude_modules is None:
            raise ValueError(
                "NVFP4 quantization requires group_size and exclude_modules "
                "in the quantization config"
            )
        return cls(
            is_checkpoint_nvfp4_serialized=True,
            group_size=group_size,
            exclude_modules=exclude_modules,
            packed_modules_mapping=config.get("packed_modules_mapping"),
            checkpoint_uses_packed_qkv=config.get("checkpoint_uses_packed_qkv", False),
            swap_weight_nibbles=swap_weight_nibbles,
            checkpoint_weight_scale_layout=config.get(
                "checkpoint_weight_scale_layout", "linear"
            ),
            dynamic_input_scale=config.get("dynamic_input_scale", False),
            checkpoint_uses_comfy_quantization=config.get(
                "checkpoint_uses_comfy_quantization", False
            ),
        )

    def _comfy_companion(
        self, prefix: str
    ) -> ConvRotInt8Config | ComfyFp8Config | None:
        """The Comfy INT8 or FP8 config whose layer markers name ``prefix``."""
        for config in (self._comfy_int8_config, self._comfy_fp8_config):
            if config is not None and prefix in config.layer_markers:
                return config
        return None

    def is_linear_unquantized(self, prefix: str) -> bool:
        companion = self._comfy_companion(prefix)
        if companion is not None:
            return companion.is_linear_unquantized(prefix)
        return super().is_linear_unquantized(prefix)

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        companion = self._comfy_companion(prefix)
        if companion is not None:
            return companion.get_quant_method(layer, prefix)
        return self._get_quant_method(layer, prefix, Linear=ModelOptFp4LinearMethod)
