# SPDX-License-Identifier: Apache-2.0
"""Diffusion quantization names and the config class each one loads on demand."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from sglang.srt.layers.quantization.registry import load_type

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.layers.quantization.base import (
        QuantizationConfig,
    )

_M = "sglang.multimodal_gen.runtime.layers.quantization"

_SPECS: dict[str, str] = {
    "auto-round": f"{_M}.weight_only.auto_round:AutoRoundConfig",
    "fp8": f"{_M}.fp8.fp8:Fp8Config",
    "modelopt_fp8": f"{_M}.modelopt.config:ModelOptFp8Config",
    "modelopt_fp4": f"{_M}.modelopt.config:ModelOptFp4Config",
    "bitsandbytes": f"{_M}.weight_only.bitsandbytes:BitsAndBytesConfig",
    "modelslim": f"{_M}.npu.modelslim:ModelSlimConfig",
    "mxfp8": f"{_M}.mx.mxfp8:MXFP8Config",
    "mxfp4": f"{_M}.mx.mxfp4:Mxfp4Config",
    "mxfp6": f"{_M}.mx.mxfp6:Mxfp6Config",
    "a6w4": f"{_M}.mx.a6w4:A6W4Config",
    "mxfp4_npu": f"{_M}.npu.mxfp4:NPUMXFP4Config",
    "convrot_int8": f"{_M}.convrot.config:ConvRotInt8Config",
    "nvfp4": f"{_M}.modelopt.online:NVFP4OnlineConfig",
}

# Methods whose no-argument config loads BF16/FP16 weights and quantizes them
# after loading; these are the ones that take --quantization-ignored-layers.
ONLINE_QUANTIZATIONS = frozenset(
    {"fp8", "mxfp4", "mxfp6", "mxfp8", "a6w4", "convrot_int8", "nvfp4"}
)

# Formats supported for per-layer overrides.
MIXED_PRECISION_FORMATS = frozenset({"fp8", "mxfp4", "convrot_int8"})


def cli_choices() -> tuple[str, ...]:
    """Valid --quantization strings on every platform."""
    return tuple(_SPECS)


def config_type(name: str) -> type[QuantizationConfig]:
    """Load the config class for a method, or raise ValueError if it is unknown."""
    if name not in _SPECS:
        raise ValueError(
            f"Invalid quantization method: {name}. Available methods: {list(_SPECS)}"
        )
    return cast("type[QuantizationConfig]", load_type(_SPECS[name]))
