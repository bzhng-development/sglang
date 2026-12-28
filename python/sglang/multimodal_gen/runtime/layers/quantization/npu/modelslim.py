from __future__ import annotations

import logging
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, cast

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
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.srt.layers.quantization.base import (
    BaseLinearScheme,
    SchemeLinearMethodMixin,
)
from sglang.srt.layers.quantization.compressed_tensors.matching import (
    should_ignore_layer,
)
from sglang.srt.layers.quantization.modelslim.w4a4_int4 import ModelSlimW4A4Int4
from sglang.srt.layers.quantization.modelslim.w8a8_int8 import ModelSlimW8A8Int8

logger = logging.getLogger(__name__)


class ModelSlimConfig(QuantizationConfig):
    """
    Config class for ModelSlim Quantization of Diffusion models https://gitcode.com/Ascend/msmodelslim, a NPU-specific quantization type.
    The quantization method (W8A8, W4A4, etc.) will be automatically parsed from the `quant_model_description.json` config.

    ModelSlim for Diffusion models includes support for various quantization schemes, such as:
    - W4A4 dynamic linear
    - W8A8 static linear
    - W8A8 dynamic linear
    """

    def __init__(
        self,
        quant_config: dict[str, Any] | None = None,
        reverse_param_names_mapping: dict | None = None,
    ):
        super().__init__()
        quant_config = {} if quant_config is None else quant_config
        self.quant_description = quant_config
        ignore = cast(list[str], quant_config.get("ignore", []))
        self.ignore = ignore
        packed_modules_mapping = quant_config.get("packed_modules_mapping", {})
        self.packed_modules_mapping = (
            packed_modules_mapping if packed_modules_mapping is not None else {}
        )
        self._name_mapper = (
            get_param_names_mapping(reverse_param_names_mapping)
            if reverse_param_names_mapping is not None
            else None
        )

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.int8, torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_name(cls) -> str:
        return "modelslim"

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        filenames = ["quant_model_description.json"]
        return filenames

    @classmethod
    def from_config(
        cls, config: dict[str, Any], reverse_param_names_mapping: dict | None = None
    ) -> ModelSlimConfig:
        return cls(config, reverse_param_names_mapping)

    def is_linear_unquantized(self, prefix: str) -> bool:
        return should_ignore_layer(
            prefix, ignore=self.ignore, fused_mapping=self.packed_modules_mapping
        ) or self.is_layer_skipped(prefix, self.packed_modules_mapping.get("model", {}))

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            if self.is_linear_unquantized(prefix):
                return UnquantizedLinearMethod()
            packed_modules_mapping_subset = self.packed_modules_mapping.get("model", {})
            prefix_in_quant_config = prefix
            proj_name = prefix.split(".")[-1]
            if proj_name in packed_modules_mapping_subset:
                prefix_in_quant_config = prefix.replace(
                    proj_name, packed_modules_mapping_subset[proj_name][0]
                )

            scheme = self.get_scheme(layer=layer, layer_name=prefix_in_quant_config)
            layer.scheme = scheme
            return ModelSlimLinearMethod(self)
        else:
            return None

    def _get_scheme_from_parts(
        self,
        layer_name: str,
    ) -> BaseLinearScheme:
        full_weight_name = layer_name + ".weight"
        if self._name_mapper is not None:
            mapped_name, _, _ = self._name_mapper(full_weight_name)
        else:
            mapped_name = full_weight_name

        quant_type = self.quant_description.get(mapped_name, "")
        prefix = mapped_name.removesuffix(".weight")
        if quant_type == "W8A8_DYNAMIC" or quant_type == "W8A8":
            return ModelSlimW8A8Int8(quant_config=self.quant_description, prefix=prefix)
        elif quant_type == "W4A4_DYNAMIC":
            return ModelSlimW4A4Int4(quant_config=self.quant_description, prefix=prefix)
        elif quant_type == "W8A8_MXFP8":
            from sglang.multimodal_gen.runtime.layers.quantization.npu.mxfp8_scheme import (
                ModelSlimMXFP8Scheme,
            )

            return ModelSlimMXFP8Scheme()
        elif quant_type in ("W4A4_MXFP4", "W4A4_MXFP4_DUALSCALE"):
            from sglang.multimodal_gen.runtime.layers.quantization.npu.mxfp4_scheme import (
                ModelSlimMXFP4Scheme,
            )

            return ModelSlimMXFP4Scheme(
                quant_config=self.quant_description,
                prefix=prefix,
                quant_type=quant_type,
            )
        raise NotImplementedError(
            f"No modelslim compatible scheme was found for layer '{layer_name}'. "
            f"quant_description['{layer_name}.weight'] = '{quant_type}'"
        )

    def get_scheme(
        self, layer: torch.nn.Module, layer_name: str | None = None
    ) -> BaseLinearScheme | None:
        scheme = self._get_scheme_from_parts(
            layer_name=layer_name,
        )

        # Ascend doesn't support device capability
        logger.debug("Using scheme: %s for %s", scheme.__class__.__name__, layer_name)
        return scheme

    def is_layer_skipped(
        self, prefix: str, fused_mapping: Mapping[str, list[str]] = MappingProxyType({})
    ):
        # adapted from vllm.model_executor.layers.quantization.utils.quant_utils.is_layer_skipped
        proj_name = prefix.split(".")[-1]
        if proj_name in fused_mapping:
            shard_prefixes = [
                prefix.replace(proj_name, shard_proj_name)
                for shard_proj_name in fused_mapping[proj_name]
            ]

            is_skipped = None
            for shard_prefix in shard_prefixes:
                is_shard_skipped = (
                    self.quant_description.get(shard_prefix + ".weight", "") == "FLOAT"
                )

                if is_skipped is None:
                    is_skipped = is_shard_skipped
                elif is_shard_skipped != is_skipped:
                    raise ValueError(
                        f"Detected some but not all shards of {prefix} "
                        "are quantized. All shards of fused layers "
                        "to have the same precision."
                    )
        else:
            is_skipped = self.quant_description.get(prefix + ".weight", "") == "FLOAT"

        assert is_skipped is not None
        return is_skipped


class ModelSlimLinearMethod(SchemeLinearMethodMixin, LinearMethodBase):
    def __init__(self, quantization_config: ModelSlimConfig):
        self.quantization_config = quantization_config
