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
    "modelopt",
    "modelopt_fp8",
    "modelopt_fp4",
    "nvfp4_online",
    "modelopt_mixed",
    "petit_nvfp4",
    "w8a8_int8",
    "w8a8_fp8",
    "moe_wna16",
    "w4afp8",
    "mxfp4",
    "auto-round",
    "auto-round-int8",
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

# ModelConfig asks these in order whether a checkpoint overrides the method.
_BASE_SPECS: dict[str, str] = {
    "inkling2": f"{_Q}.inkling2:Inkling2QuantConfig",
    "fp8": f"{_Q}.fp8:Fp8Config",
    "mxfp8": f"{_Q}.fp8:Fp8Config",
    "minimax_m3_nvfp4": f"{_Q}.minimax_m3_nvfp4:MiniMaxM3Nvfp4Config",
    "blockwise_int8": f"{_Q}.blockwise_int8:BlockInt8Config",
    "modelopt": f"{_Q}.modelopt_quant:ModelOptFp8Config",
    "modelopt_fp8": f"{_Q}.modelopt_quant:ModelOptFp8Config",
    "modelopt_fp4": f"{_Q}.modelopt_quant:ModelOptFp4Config",
    "nvfp4_online": f"{_Q}.nvfp4_online:NvFp4OnlineConfig",
    "modelopt_mixed": f"{_Q}.modelopt_quant:ModelOptMixedPrecisionConfig",
    "w8a8_int8": f"{_Q}.w8a8_int8:W8A8Int8Config",
    "w8a8_fp8": f"{_Q}.w8a8_fp8:W8A8Fp8Config",
    "awq": f"{_Q}.awq.awq:AWQConfig",
    "awq_marlin": f"{_Q}.awq.awq:AWQMarlinConfig",
    "bitsandbytes": f"{_Q}.bitsandbytes:BitsAndBytesConfig",
    "gguf": f"{_Q}.gguf:GGUFConfig",
    "gptq_marlin": f"{_Q}.gptq.gptq:GPTQMarlinConfig",
    "moe_wna16": f"{_Q}.moe_wna16:MoeWNA16Config",
    "compressed-tensors": (
        f"{_Q}.compressed_tensors.compressed_tensors:CompressedTensorsConfig"
    ),
    "w4afp8": f"{_Q}.w4afp8:W4AFp8Config",
    "petit_nvfp4": f"{_Q}.petit:PetitNvFp4Config",
    "quark": f"{_Q}.quark.quark:QuarkConfig",
    "quark_mxfp4": f"{_Q}.quark.quark:QuarkConfig",
    "auto-round": f"{_Q}.auto_round:AutoRoundConfig",
    "auto-round-int8": f"{_Q}.w8a8_int8:W8A8Int8Config",
    "modelslim": f"{_Q}.modelslim.modelslim:ModelSlimConfig",
    "quark_int4fp8_moe": f"{_Q}.quark_int4fp8_moe:QuarkInt4Fp8Config",
    "humming": f"{_Q}.humming:HummingConfig",
    "mxfp_w4a8": f"{_Q}.npu_mxfp4:Mxfp4W4A8Config",
    "mistral5_mx": f"{_Q}.mistral5_mx:Mistral5MxConfig",
}

_CPU_AMX_SPECS: dict[str, str] = {
    "fp8": f"{_Q}.fp8:Fp8Config",
    "w8a8_int8": f"{_Q}.w8a8_int8:W8A8Int8Config",
    "compressed-tensors": (
        f"{_Q}.compressed_tensors.compressed_tensors:CompressedTensorsConfig"
    ),
    "awq": f"{_Q}.awq.awq:AWQCPUConfig",
    "gptq": f"{_Q}.gptq.gptq:CPUGPTQConfig",
    "mxfp4": f"{_Q}.mxfp4:Mxfp4Config",
    "auto-round": f"{_Q}.auto_round:AutoRoundConfig",
}


def cli_choices() -> tuple[str, ...]:
    """Valid --quantization strings on every platform."""
    return _CLI_CHOICES


def platform_specs() -> dict[str, str]:
    """Config class spec of each method registered on this platform."""
    # Deferred: importing sglang.srt.utils probes the device.
    from sglang.srt.utils import (
        is_cpu,
        is_cuda,
        is_gfx95_supported,
        is_hip,
        is_mps,
        is_npu,
        is_xpu,
    )

    specs = dict(_BASE_SPECS)
    # Backends without an OCP MXFP4 MoE kernel keep the "unknown quantization
    # method" error rather than falling through to a bf16 upcast.
    if is_cpu() or is_cuda() or is_gfx95_supported() or is_xpu():
        specs["mxfp4"] = f"{_Q}.mxfp4:Mxfp4Config"
    if is_npu():
        specs["gptq"] = f"{_Q}.gptq.gptq:GPTQAscendConfig"
        # On NPU, mxfp4 means single-level W4A4 MXFP4 for dense LLMs.
        specs["mxfp4"] = f"{_Q}.npu_mxfp4_w4a4:Mxfp4W4A4Config"
    if is_cpu():
        specs["gptq"] = f"{_Q}.gptq.gptq:CPUGPTQConfig"
    if is_hip():
        specs["gptq"] = f"{_Q}.gptq.gptq:GPTQConfig"
    if is_xpu():
        specs["gptq"] = f"{_Q}.gptq.gptq:GPTQXPUConfig"
        specs["awq"] = f"{_Q}.awq.awq:AWQXPUConfig"
    if is_mps():
        specs["mlx_q4"] = f"{_Q}.mlx:MlxQuantizationConfig"
        specs["mlx_q8"] = f"{_Q}.mlx:MlxQuantizationConfig"
    return specs


def available_methods() -> tuple[str, ...]:
    """Method names ``config_type`` accepts on this platform."""
    from sglang.srt.utils import cpu_has_amx_support, is_cpu

    if is_cpu() and cpu_has_amx_support():
        return tuple(_CPU_AMX_SPECS)
    return tuple(platform_specs())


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
    from sglang.srt.utils import cpu_has_amx_support, is_cpu

    specs = platform_specs()
    if name not in specs:
        raise ValueError(
            f"Invalid quantization method: {name}. Available methods: {list(specs)}"
        )

    if is_cpu() and cpu_has_amx_support():
        if name not in _CPU_AMX_SPECS:
            raise ValueError(
                f"Invalid quantization method on CPU: {name}. "
                f"Available methods on CPU: {list(_CPU_AMX_SPECS)}"
            )
        return load_type(_CPU_AMX_SPECS[name])

    if current_platform.is_out_of_tree():
        config = current_platform.get_quantization_config(name)
        # None means the platform uses the default config.
        if config is not None:
            return config

    return load_type(specs[name])
