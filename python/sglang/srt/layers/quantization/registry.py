# SPDX-License-Identifier: Apache-2.0
"""Quantization method names and the config class each one loads on demand."""

from __future__ import annotations

import functools
import importlib

from sglang.srt.layers.quantization.base import QuantizationConfig

_Q = "sglang.srt.layers.quantization"

_CLI_CHOICES = (
    "awq",
    "fp8",
    "mxfp8",
    "gptq",
    "gptq_marlin",
    "awq_marlin",
    "bitsandbytes",
    "gguf",
    "modelopt_fp8",
    "modelopt_fp4",
    "nvfp4",
    "modelopt_mixed",
    "petit_nvfp4",
    "w8a8_int8",
    "w8a8_fp8",
    "moe_wna16",
    "w4afp8",
    "mxfp4",
    "auto-round",
    "compressed-tensors",
    "modelslim",
    "mxfp_w4a8",
    "mistral5_mx",
    "quark",
    "quark_int4fp8_moe",
    "quark_mxfp4",
    "mlx_q4",
    "mlx_q8",
    "unquant",
    "humming",
)

# Presets that mlx_lm applies itself; they have no QuantizationConfig.
_MLX_PRESETS = ("mlx_q4", "mlx_q8")

_BASE_SPECS: dict[str, str] = {
    "inkling2": (
        "sglang.srt.models.inkling_common.quantization.inkling2:Inkling2QuantConfig"
    ),
    "fp8": f"{_Q}.fp8.config:Fp8Config",
    "mxfp8": f"{_Q}.fp8.config:Fp8Config",
    "minimax_m3_nvfp4": f"{_Q}.modelopt.minimax:MiniMaxM3Nvfp4Config",
    "blockwise_int8": f"{_Q}.int8.block:BlockInt8Config",
    "modelopt_fp8": f"{_Q}.modelopt.fp8:ModelOptFp8Config",
    "modelopt_fp4": f"{_Q}.modelopt.fp4:ModelOptFp4Config",
    "nvfp4": f"{_Q}.modelopt.online:NvFp4OnlineConfig",
    "modelopt_mixed": f"{_Q}.modelopt.mixed:ModelOptMixedPrecisionConfig",
    "w8a8_int8": f"{_Q}.int8.channel:W8A8Int8Config",
    "w8a8_fp8": f"{_Q}.fp8.channel:W8A8Fp8Config",
    "awq": f"{_Q}.awq.config:AWQConfig",
    "awq_marlin": f"{_Q}.awq.config:AWQMarlinConfig",
    "bitsandbytes": f"{_Q}.weight_only.bitsandbytes:BitsAndBytesConfig",
    "gguf": f"{_Q}.gguf.gguf:GGUFConfig",
    "gptq_marlin": f"{_Q}.gptq.config:GPTQMarlinConfig",
    "moe_wna16": f"{_Q}.wna16.moe:MoeWNA16Config",
    "compressed-tensors": f"{_Q}.compressed_tensors.config:CompressedTensorsConfig",
    "w4afp8": f"{_Q}.fp8.w4afp8:W4AFp8Config",
    "petit_nvfp4": f"{_Q}.weight_only.petit:PetitNvFp4Config",
    "quark": f"{_Q}.quark.config:QuarkConfig",
    "quark_mxfp4": f"{_Q}.quark.config:QuarkConfig",
    "auto-round": f"{_Q}.autoround.config:AutoRoundConfig",
    "modelslim": f"{_Q}.modelslim.config:ModelSlimConfig",
    "quark_int4fp8_moe": f"{_Q}.quark.int4fp8:QuarkInt4Fp8Config",
    "humming": f"{_Q}.humming.config:HummingConfig",
    "mxfp_w4a8": f"{_Q}.modelslim.online_w4a8:Mxfp4W4A8Config",
    "mistral5_mx": f"{_Q}.mxfp4.mistral5:Mistral5MxConfig",
}

_CPU_AMX_SPECS: dict[str, str] = {
    "fp8": f"{_Q}.fp8.config:Fp8Config",
    "w8a8_int8": f"{_Q}.int8.channel:W8A8Int8Config",
    "compressed-tensors": f"{_Q}.compressed_tensors.config:CompressedTensorsConfig",
    "awq": f"{_Q}.awq.config:AWQCPUConfig",
    "gptq": f"{_Q}.gptq.config:CPUGPTQConfig",
    "mxfp4": f"{_Q}.mxfp4.config:Mxfp4Config",
    "auto-round": f"{_Q}.autoround.config:AutoRoundConfig",
}

_ROCM_METHODS = frozenset(
    {
        "awq",
        "fp8",
        "gptq",
        "compressed-tensors",
        "w8a8_fp8",
        "petit_nvfp4",
        "quark",
        "mxfp8",
        "auto-round",
        "quark_int4fp8_moe",
        "quark_mxfp4",
        "inkling2",
        "minimax_m3_nvfp4",
    }
)
_ROCM_GFX95_METHODS = frozenset({"mxfp4", "modelopt_fp8"})


def cli_choices() -> tuple[str, ...]:
    """Valid --quantization strings on every platform."""
    return _CLI_CHOICES


def platform_specs() -> dict[str, str]:
    """Config class spec of each method this platform admits."""
    # Deferred: importing sglang.srt.utils probes the device.
    from sglang.srt.utils import (
        cpu_has_amx_support,
        is_cpu,
        is_cuda,
        is_gfx95_supported,
        is_hip,
        is_npu,
        is_xpu,
    )

    if is_cpu() and cpu_has_amx_support():
        return dict(_CPU_AMX_SPECS)

    specs = dict(_BASE_SPECS)
    # Backends without an OCP MXFP4 MoE kernel keep the "unknown quantization
    # method" error rather than falling through to a bf16 upcast.
    if is_cpu() or is_cuda() or is_gfx95_supported() or is_xpu():
        specs["mxfp4"] = f"{_Q}.mxfp4.config:Mxfp4Config"
    if is_npu():
        specs["gptq"] = f"{_Q}.gptq.config:GPTQAscendConfig"
        # On NPU, mxfp4 means single-level W4A4 MXFP4 for dense LLMs.
        specs["mxfp4"] = f"{_Q}.modelslim.online_w4a4:Mxfp4W4A4Config"
    if is_cpu():
        specs["gptq"] = f"{_Q}.gptq.config:CPUGPTQConfig"
    if is_xpu():
        specs["gptq"] = f"{_Q}.gptq.config:GPTQXPUConfig"
        specs["awq"] = f"{_Q}.awq.config:AWQXPUConfig"
    if is_hip():
        specs["gptq"] = f"{_Q}.gptq.config:GPTQConfig"
        admitted = _ROCM_METHODS
        if is_gfx95_supported():
            admitted |= _ROCM_GFX95_METHODS
        specs = {name: spec for name, spec in specs.items() if name in admitted}
    return specs


def available_methods() -> tuple[str, ...]:
    """Method names this platform admits."""
    from sglang.srt.utils import is_mps

    return (*platform_specs(), *(_MLX_PRESETS if is_mps() else ()))


@functools.cache
def load_type(spec: str) -> type[QuantizationConfig]:
    """Import the config class named by a "module.path:ClassName" spec."""
    mod_name, _, cls_name = spec.partition(":")
    if not mod_name or not cls_name:
        raise ValueError(f"Invalid quantization spec {spec!r}; expected 'module:Class'")
    cls = getattr(importlib.import_module(mod_name), cls_name)
    if not (isinstance(cls, type) and issubclass(cls, QuantizationConfig)):
        raise TypeError(f"{spec!r} did not resolve to a QuantizationConfig subclass")
    return cls


def config_type(name: str) -> type[QuantizationConfig]:
    """Load the config class for a method, or raise ValueError if it is unavailable."""
    from sglang.srt.platforms import current_platform

    if name in _MLX_PRESETS:
        raise ValueError(
            f"--quantization {name} is applied by the MLX backend when it loads the "
            "model. Set SGLANG_USE_MLX=1 to use it."
        )
    specs = platform_specs()
    if name not in specs:
        raise ValueError(
            f"Invalid quantization method: {name}. Available methods: {list(specs)}"
        )
    if current_platform.is_out_of_tree():
        config = current_platform.get_quantization_config(name)
        # None means the platform uses the default config.
        if config is not None:
            return config

    return load_type(specs[name])
