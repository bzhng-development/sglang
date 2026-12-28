# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/mxfp4.py
"""Config for OCP MXFP4 checkpoints and online MXFP4 experts."""

from __future__ import annotations

from typing import Any

import torch

from sglang.srt.layers.quantization.base import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.matching import is_layer_skipped
from sglang.srt.layers.quantization.mxfp4.moe import Mxfp4MoEMethod
from sglang.srt.layers.quantization.mxfp4.online import (
    Mxfp4DynamicQuantMoEMethod,
    Mxfp4OnlineMoEMethod,
)
from sglang.srt.utils import is_gfx95_supported, is_hip, is_sail

_is_hip = is_hip()
_is_sail = is_sail()


class Mxfp4Config(QuantizationConfig):
    def __init__(
        self,
        ignored_layers: list[str] | None = None,
        is_checkpoint_mxfp4_serialized: bool = False,
        fp8_channelwise_layers: list[str] | None = None,
        packed_modules_mapping: dict[str, list[str]] | None = None,
    ) -> None:
        super().__init__()
        if packed_modules_mapping is not None:
            self.update_packed_modules_mapping(packed_modules_mapping)
        self.is_checkpoint_mxfp4_serialized = is_checkpoint_mxfp4_serialized
        self.ignored_layers = ignored_layers
        self.fp8_channelwise_layers = fp8_channelwise_layers

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Mxfp4Config:
        quant_method = cls.get_from_keys(config, ["quant_method"])
        is_checkpoint_mxfp4_serialized = "mxfp4" in quant_method

        if _is_hip:
            if is_gfx95_supported():
                return cls(
                    is_checkpoint_mxfp4_serialized=is_checkpoint_mxfp4_serialized
                )
            else:
                platform = torch.cuda.get_device_properties(0).gcnArchName
                raise ValueError(
                    f"Current platform {platform} not support mxfp4 computation"
                )

        if _is_sail:
            from sglang.srt.hardware_backend.sail.quantization.mxfp4 import (
                make_mixed_mxfp4_config,
            )

            return make_mixed_mxfp4_config(cls, config, is_checkpoint_mxfp4_serialized)
        return cls(is_checkpoint_mxfp4_serialized=is_checkpoint_mxfp4_serialized)

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_name(cls) -> str:
        return "mxfp4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    def is_static_cfg(self) -> bool:
        return self.is_checkpoint_mxfp4_serialized

    def is_linear_unquantized(self, prefix: str) -> bool:
        if self._is_fp8_channelwise(prefix):
            return False
        if self.ignored_layers and is_layer_skipped(
            prefix=prefix,
            ignored_layers=self.ignored_layers,
            fused_mapping=self.packed_modules_mapping,
        ):
            return True
        return _is_hip

    def _is_fp8_channelwise(self, prefix: str) -> bool:
        return bool(self.fp8_channelwise_layers) and is_layer_skipped(
            prefix=prefix,
            ignored_layers=self.fp8_channelwise_layers,
            fused_mapping=self.packed_modules_mapping,
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization.dense.linear import UnquantizedLinearMethod

        if _is_sail:
            from sglang.srt.hardware_backend.sail.quantization.mxfp4 import (
                resolve_mixed_mxfp4_method,
            )

            return resolve_mixed_mxfp4_method(self, layer, prefix)

        if self._is_fp8_channelwise(prefix):
            from sglang.srt.layers.quantization.fp8.channel import W8A8Fp8Config

            return W8A8Fp8Config(is_checkpoint_fp8_serialized=True).get_quant_method(
                layer, prefix
            )

        if isinstance(layer, LinearBase):
            if self.is_linear_unquantized(prefix):
                return UnquantizedLinearMethod()
            raise NotImplementedError
        elif isinstance(layer, FusedMoE):
            if self.is_checkpoint_mxfp4_serialized:
                return Mxfp4MoEMethod(prefix=prefix)
            elif _is_hip:
                return Mxfp4DynamicQuantMoEMethod()
            else:
                return Mxfp4OnlineMoEMethod(prefix=prefix)
        else:
            if self.is_checkpoint_mxfp4_serialized:
                raise NotImplementedError("Mxfp4 attention layer is not implemented")
        return None
