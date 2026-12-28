# Adapted from https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization/compressed_tensors
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Map a layer's QuantizationArgs to the scheme that serves it."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from compressed_tensors.config import CompressionFormat
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)

from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe import get_moe_runner_backend
from sglang.srt.layers.quantization.compressed_tensors.matching import (
    is_activation_quantization_format,
)
from sglang.srt.layers.quantization.compressed_tensors.w4a4_mxint4_moe import (
    CompressedTensorsMxInt4MoE,
)
from sglang.srt.layers.quantization.compressed_tensors.w4a4_nvfp4 import (
    CompressedTensorsW4A4Fp4,
)
from sglang.srt.layers.quantization.compressed_tensors.w4a4_nvfp4_moe import (
    CompressedTensorsW4A4Nvfp4MoE,
)
from sglang.srt.layers.quantization.compressed_tensors.w4a8_fp8 import (
    CompressedTensorsW4AFP8,
)
from sglang.srt.layers.quantization.compressed_tensors.w4a8_fp8_moe import (
    CompressedTensorsW4AFP8MoE,
)
from sglang.srt.layers.quantization.compressed_tensors.w4a8_int8_moe import (
    NPUCompressedTensorsW4A8Int8DynamicMoE,
)
from sglang.srt.layers.quantization.compressed_tensors.w4a8_mxfp4_moe import (
    NPUCompressedTensorsW4A8mxfp4MoE,
)
from sglang.srt.layers.quantization.compressed_tensors.w4a16_mxfp4 import (
    CompressedTensorsW4A16Mxfp4,
    XPUCompressedTensorsW4A4Mxfp4,
)
from sglang.srt.layers.quantization.compressed_tensors.w4a16_mxfp4_moe import (
    CompressedTensorsW4A16Mxfp4MoE,
    XPUCompressedTensorsW4A4Mxfp4MoE,
)
from sglang.srt.layers.quantization.compressed_tensors.w4a16_nvfp4 import (
    CompressedTensorsW4A16Fp4,
)
from sglang.srt.layers.quantization.compressed_tensors.w4a16_nvfp4_moe import (
    CompressedTensorsW4A16Nvfp4MoE,
)
from sglang.srt.layers.quantization.compressed_tensors.w8a8_fp8 import (
    CompressedTensorsW8A8Fp8,
)
from sglang.srt.layers.quantization.compressed_tensors.w8a8_fp8_moe import (
    CompressedTensorsW8A8Fp8MoE,
)
from sglang.srt.layers.quantization.compressed_tensors.w8a8_int8 import (
    CompressedTensorsW8A8Int8,
    NPUCompressedTensorsW8A8Int8,
    XPUCompressedTensorsW8A8Int8,
)
from sglang.srt.layers.quantization.compressed_tensors.w8a8_int8_moe import (
    NPUCompressedTensorsW8A8Int8DynamicMoE,
)
from sglang.srt.layers.quantization.compressed_tensors.w8a8_mxfp8 import (
    CompressedTensorsW8A8MXFp8,
)
from sglang.srt.layers.quantization.compressed_tensors.w8a16_fp8 import (
    CompressedTensorsW8A16Fp8,
)
from sglang.srt.layers.quantization.compressed_tensors.w8a16_fp8_moe import (
    CompressedTensorsW8A16Fp8MoE,
)
from sglang.srt.layers.quantization.compressed_tensors.wna16 import (
    WNA16_SUPPORTED_BITS,
    CompressedTensorsWNA16,
    XPUCompressedTensorsWNA16,
)
from sglang.srt.layers.quantization.compressed_tensors.wna16_moe import (
    CompressedTensorsWNA16DeepGemmMoE,
    CompressedTensorsWNA16MoE,
    CompressedTensorsWNA16TritonMoE,
    NPUCompressedTensorsW4A16Int4DynamicMoE,
)
from sglang.srt.layers.quantization.ops.fp4_dispatch import get_fp4_gemm_runner_backend
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import is_cpu, is_hip, is_npu, is_sail, is_xpu

if TYPE_CHECKING:
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.quantization.base import BaseLinearScheme, BaseMoEScheme
    from sglang.srt.layers.quantization.compressed_tensors.config import (
        CompressedTensorsConfig,
    )

_is_cpu = is_cpu()
_is_npu = is_npu()
_is_hip = is_hip()
_is_xpu = is_xpu()
_is_sail = is_sail()

logger = logging.getLogger(__name__)


def is_dynamic_token_w4a8(
    weight_quant: QuantizationArgs, input_quant: QuantizationArgs
) -> bool:
    is_weight_4_bits = weight_quant.num_bits == 4
    is_activation_8_bits = input_quant.num_bits == 8
    weight_strategy = (
        weight_quant.strategy == QuantizationStrategy.GROUP.value
        or weight_quant.strategy == QuantizationStrategy.CHANNEL.value
    )
    is_token = (
        weight_strategy and input_quant.strategy == QuantizationStrategy.TOKEN.value
    )
    is_dynamic = not weight_quant.dynamic and input_quant.dynamic

    return (
        is_weight_4_bits
        and is_activation_8_bits
        and is_token
        and weight_quant.symmetric
        and is_dynamic
    )


def is_wint4afp8(
    weight_quant: QuantizationArgs,
    input_quant: QuantizationArgs,
    quant_format: str | None,
) -> bool:
    """Detect W4AFP8: packed INT4 weights + 8-bit dynamic per-token activations."""
    if weight_quant is None or input_quant is None:
        return False
    return (
        quant_format == CompressionFormat.pack_quantized.value
        and weight_quant.num_bits == 4
        and weight_quant.type == QuantizationType.INT
        and weight_quant.symmetric
        and not weight_quant.dynamic
        and input_quant.num_bits == 8
        and input_quant.type in [QuantizationType.FLOAT, QuantizationType.INT]
        and input_quant.dynamic  # currently not support static input scales
    )


def is_wint4abf16(
    weight_quant: QuantizationArgs,
    input_quant: QuantizationArgs,
    quant_format: str | None,
) -> bool:
    """Detect W4A16: packed INT4 weights with no activation quantization (activations stay BF16)."""
    if weight_quant is None or input_quant is not None:
        return False
    return (
        quant_format == CompressionFormat.pack_quantized.value
        and weight_quant.num_bits == 4
        and weight_quant.type == QuantizationType.INT
        and weight_quant.symmetric
        and not weight_quant.dynamic
    )


def is_static_tensor_w8a8(
    weight_quant: QuantizationArgs, input_quant: QuantizationArgs
) -> bool:
    # A weight-only checkpoint has no input_activations at all; without
    # this guard the num_bits read below raises AttributeError instead of
    # falling through to the weight-only branches.
    if weight_quant is None or input_quant is None:
        return False

    is_8_bits = weight_quant.num_bits == input_quant.num_bits == 8
    weight_strategy = (
        weight_quant.strategy == QuantizationStrategy.TENSOR.value
        or weight_quant.strategy == QuantizationStrategy.CHANNEL.value
    )
    is_tensor = (
        weight_strategy and input_quant.strategy == QuantizationStrategy.TENSOR.value
    )
    is_static = not weight_quant.dynamic and not input_quant.dynamic

    # Both symmetric and asymmetric input quantization supported.
    # Only symmetric weight quantization supported.
    return is_8_bits and is_tensor and weight_quant.symmetric and is_static


def is_dynamic_token_w8a8(
    weight_quant: QuantizationArgs, input_quant: QuantizationArgs
) -> bool:
    # A weight-only checkpoint has no input_activations at all; without
    # this guard the num_bits read below raises AttributeError instead of
    # falling through to the weight-only branches.
    if weight_quant is None or input_quant is None:
        return False

    is_8_bits = weight_quant.num_bits == input_quant.num_bits == 8
    weight_strategy = (
        weight_quant.strategy == QuantizationStrategy.TENSOR.value
        or weight_quant.strategy == QuantizationStrategy.CHANNEL.value
    )
    is_token = (
        weight_strategy and input_quant.strategy == QuantizationStrategy.TOKEN.value
    )
    is_dynamic = not weight_quant.dynamic and input_quant.dynamic

    # Both symmetric and asymmetric input quantization supported.
    # Only symmetric weight quantization supported.
    return is_8_bits and is_token and weight_quant.symmetric and is_dynamic


def is_mxfp8_w8a8(
    weight_quant: QuantizationArgs,
    input_quant: QuantizationArgs,
    quant_format: str | None,
) -> bool:
    """OCP MXFP8: e4m3 weights and dynamic e4m3 activations, both with
    UE8M0 (uint8) scales over 32-element groups along K."""
    if weight_quant is None or input_quant is None:
        return False
    # FLOAT/GROUP/32 alone also describes ordinary grouped FP8, whose scales are
    # floating point; only this format stores UE8M0 exponent bytes.
    if quant_format != CompressionFormat.mxfp8_quantized.value:
        return False
    args = (weight_quant, input_quant)
    return (
        all(a.num_bits == 8 for a in args)
        and all(a.type == QuantizationType.FLOAT for a in args)
        and all(a.strategy == QuantizationStrategy.GROUP for a in args)
        and all(a.group_size == 32 for a in args)
        and all(a.symmetric for a in args)
        # Configs written before scale_dtype existed omit it; the format is
        # then the only record of the UE8M0 encoding.
        and all(a.scale_dtype in (None, torch.uint8) for a in args)
        and not weight_quant.dynamic
        and input_quant.dynamic is True
    )


def is_fp8_w8a8(weight_quant: QuantizationArgs, input_quant: QuantizationArgs) -> bool:
    # Confirm weights and activations quantized.
    if weight_quant is None or input_quant is None:
        return False

    # Confirm weight scheme is supported.
    is_floating_point = (
        weight_quant.type == QuantizationType.FLOAT
        and input_quant.type == QuantizationType.FLOAT
    )
    is_symmetric_weight = weight_quant.symmetric
    is_static_weight = not weight_quant.dynamic
    is_tensor_or_channel_or_block_weight = weight_quant.strategy in [
        QuantizationStrategy.TENSOR,
        QuantizationStrategy.CHANNEL,
        QuantizationStrategy.BLOCK,
    ]
    if not (
        is_floating_point
        and is_symmetric_weight
        and is_static_weight
        and is_tensor_or_channel_or_block_weight
    ):
        return False

    # Dynamic quantization is always supported if weights supported.
    if input_quant.dynamic:
        return True

    # Confirm activation scheme is supported.
    is_symmetric_activation = input_quant.symmetric
    is_per_tensor_activation = input_quant.strategy == QuantizationStrategy.TENSOR
    return is_symmetric_activation and is_per_tensor_activation


def is_xpu_mxfp4_w4a4(input_quant: QuantizationArgs | None) -> bool:
    if not (_is_xpu and is_mxfp4_linear(input_quant) and input_quant.dynamic is True):
        return False
    from sgl_kernel import is_xe3_arch

    try:
        return is_xe3_arch()
    except RuntimeError as error:
        if "Unsupported XPU architecture" not in str(error):
            raise
        raise RuntimeError(
            "AutoRound MXFP4 requires an sglang-kernel-xpu build for the "
            "current device (a CRI-enabled build for Xe3P)."
        ) from error


def is_fp8_w8a16(weight_quant: QuantizationArgs) -> bool:
    # Confirm weights quantized.
    if weight_quant is None:
        return False

    # Confirm we have floating points.
    if weight_quant.type != QuantizationType.FLOAT:
        return False

    # Confirm weight scheme is supported.
    is_symmetric_weight = weight_quant.symmetric
    is_static_weight = not weight_quant.dynamic
    is_per_tensor_or_channel_weight = weight_quant.strategy in [
        QuantizationStrategy.TENSOR,
        QuantizationStrategy.CHANNEL,
    ]
    if not (
        is_symmetric_weight
        and is_static_weight  # noqa: SIM103
        and is_per_tensor_or_channel_weight
    ):
        return False

    # All conditions satisfied.
    return True


def is_fp4a4_nvfp4(
    weight_quant: QuantizationArgs, input_quant: QuantizationArgs
) -> bool:
    if weight_quant is None or input_quant is None:
        return False

    is_tensor_group_quant = (
        weight_quant.strategy == QuantizationStrategy.TENSOR_GROUP.value
        and input_quant.strategy == QuantizationStrategy.TENSOR_GROUP.value
    )
    is_symmetric = weight_quant.symmetric and input_quant.symmetric

    is_group_size_16 = weight_quant.group_size == 16 and input_quant.group_size == 16
    is_float_type = (
        weight_quant.type == QuantizationType.FLOAT
        and input_quant.type == QuantizationType.FLOAT
    )
    is_4_bits = weight_quant.num_bits == 4 and input_quant.num_bits == 4

    return (
        is_tensor_group_quant
        and is_float_type
        and is_4_bits
        and is_group_size_16
        and is_symmetric
    )


def is_fp4a16_nvfp4(
    weight_quant: QuantizationArgs, input_quant: QuantizationArgs
) -> bool:
    """Weight-only NVFP4: fp4 weights, unquantized activations."""
    if weight_quant is None or input_quant is not None:
        return False

    return (
        weight_quant.strategy == QuantizationStrategy.TENSOR_GROUP.value
        and weight_quant.type == QuantizationType.FLOAT
        and weight_quant.num_bits == 4
        and weight_quant.group_size == 16
        and weight_quant.symmetric
    )


def is_mxfp4_linear(weight_quant: QuantizationArgs) -> bool:
    """Recognize the group-32 FP4 layout shared by W4A16 and W4A4."""
    if weight_quant is None:
        return False

    return (
        weight_quant.strategy == QuantizationStrategy.GROUP.value
        and weight_quant.type == QuantizationType.FLOAT
        and weight_quant.num_bits == 4
        and weight_quant.group_size == 32
        and weight_quant.symmetric
    )


def is_wna16_group_channel(
    weight_quant: QuantizationArgs, input_quant: QuantizationArgs
) -> bool:
    input_quant_none = input_quant is None
    is_channel_group = (
        weight_quant.strategy == QuantizationStrategy.CHANNEL.value
        or weight_quant.strategy == QuantizationStrategy.GROUP.value
    )
    is_static = not weight_quant.dynamic
    # GROUP strategy alone does not imply integer weights: the float4
    # weight-only formats (nvfp4a16, mxfp4a16) also match it, and routing
    # them here reports a misleading W4A16Sparse24 error instead of falling
    # through to the fp4 branches below.
    is_int_type = weight_quant.type == QuantizationType.INT

    # Both symmetric and asymmetric weight quant are handled by
    # CompressedTensorsWNA16 via the Marlin kernel path; asymmetric
    # checkpoints carry a weight zero-point.
    return is_channel_group and input_quant_none and is_static and is_int_type


def is_wna16_triton_moe_supported(weight_quant: QuantizationArgs) -> bool:
    return (
        weight_quant.num_bits == 4
        and weight_quant.type == QuantizationType.INT
        and weight_quant.strategy == QuantizationStrategy.GROUP.value
        and weight_quant.group_size in (32, 128)
        and weight_quant.symmetric
        and not weight_quant.actorder
    )


def is_mxint4a16(weight_quant: QuantizationArgs, input_quant: QuantizationArgs) -> bool:
    input_quant_none = input_quant is None
    is_symmetric = weight_quant.symmetric
    is_mxint4 = (
        weight_quant.num_bits == 4
        and weight_quant.type == QuantizationType.INT
        and weight_quant.strategy == QuantizationStrategy.GROUP.value
        and weight_quant.group_size == 32
    )
    is_static = not weight_quant.dynamic

    return is_mxint4 and input_quant_none and is_symmetric and is_static


def is_dynamic_token_w4(
    weight_quant: QuantizationArgs, input_quant: QuantizationArgs
) -> bool:
    is_w4 = weight_quant.num_bits == 4
    weight_strategy = (
        weight_quant.strategy == QuantizationStrategy.TENSOR.value
        or weight_quant.strategy == QuantizationStrategy.CHANNEL.value
        or weight_quant.strategy == QuantizationStrategy.GROUP.value
    )
    if input_quant is not None:
        is_token = (
            weight_strategy and input_quant.strategy == QuantizationStrategy.TOKEN.value
        )
        is_dynamic = not weight_quant.dynamic and input_quant.dynamic
    else:
        is_token = weight_strategy
        is_dynamic = not weight_quant.dynamic

    # Both symmetric and asymmetric input quantization supported.
    # Only symmetric weight quantization supported.
    return is_w4 and weight_quant.symmetric and is_token and is_dynamic


def select_linear_scheme(
    config: CompressedTensorsConfig,
    weight_quant: QuantizationArgs,
    input_quant: QuantizationArgs,
    scheme_format: str | None = None,
) -> BaseLinearScheme:
    # The format of the config_group this layer matched, when it declares
    # one. Falls back to the top-level format, which is "mixed-precision"
    # (i.e. meaningless on its own) for multi-group checkpoints.
    quant_format = scheme_format if scheme_format is not None else config.quant_format

    # Detect If Mixed Precision
    if is_wna16_group_channel(weight_quant, input_quant):
        if (
            quant_format == CompressionFormat.pack_quantized.value
            and weight_quant.num_bits in WNA16_SUPPORTED_BITS
        ):
            scheme_cls = (
                XPUCompressedTensorsWNA16 if _is_xpu else CompressedTensorsWNA16
            )
            return scheme_cls(
                num_bits=weight_quant.num_bits,
                strategy=weight_quant.strategy,
                group_size=weight_quant.group_size,
                symmetric=weight_quant.symmetric,
                actorder=weight_quant.actorder,
            )
        else:
            raise ImportError(
                "Other method (CompressedTensorsW4A16Sparse24) is not supported now"
            )

    # Dispatched ahead of the fp4 branches below: a w4a4 MXFP4 checkpoint
    # would otherwise reach the non-nvfp4 NotImplementedError, which reports
    # an unsupported group_size rather than selecting the weight-only path.
    if is_mxfp4_linear(weight_quant):
        if is_xpu_mxfp4_w4a4(input_quant):
            return XPUCompressedTensorsW4A4Mxfp4()
        if _is_xpu:
            raise NotImplementedError(
                "Dense MXFP4 on Intel XPU requires Xe3P and dynamic "
                "group-32 MXFP4 activations. BMG W4A16 supports MXFP4 experts only."
            )
        if input_quant is not None:
            logger.warning_once(
                "MXFP4 w4a4 has no native kernel; serving this checkpoint "
                "weight-only via FP4 Marlin instead. Activation "
                "quantization is ignored."
            )
        return CompressedTensorsW4A16Mxfp4(
            has_input_activations=input_quant is not None
        )

    if is_activation_quantization_format(quant_format):
        if (
            is_wint4afp8(weight_quant, input_quant, quant_format)
            and input_quant.type == QuantizationType.FLOAT
            and not _is_npu
            and not _is_xpu
        ):
            return CompressedTensorsW4AFP8(
                weight_quant=weight_quant,
                input_quant=input_quant,
            )

        if is_fp4a16_nvfp4(weight_quant, input_quant):
            return CompressedTensorsW4A16Fp4()

        if is_fp4a4_nvfp4(weight_quant, input_quant):
            is_fp4a4_nvfp4_supported = config._check_scheme_supported(
                CompressedTensorsW4A4Fp4.get_min_capability(), error=False
            )
            # FP4 Marlin is weight-only and FlashInfer mm_fp4 has no marlin
            # backend, so a marlin request takes the weight-only path on SM100 too.
            if (
                is_fp4a4_nvfp4_supported
                and not get_fp4_gemm_runner_backend().is_marlin()
            ):
                return CompressedTensorsW4A4Fp4()
            # note: input_global_scale will be present for w4a4 checkpoints;
            # it is dropped post loading and activations stay unquantized.
            if is_fp4a4_nvfp4_supported:
                logger.warning_once(
                    "--fp4-gemm-backend marlin is weight-only; serving NVFP4 "
                    "w4a4 dense linears weight-only via FP4 Marlin, so their "
                    "activation quantization is ignored. MoE layers follow "
                    "--moe-runner-backend and stay w4a4."
                )
            else:
                logger.warning_once(
                    "NVFP4 w4a4 requires compute capability >= 10.0; serving "
                    "this checkpoint weight-only via FP4 Marlin instead. "
                    "Activation quantization is ignored."
                )
            return CompressedTensorsW4A16Fp4(has_input_global_scale=True)

        # Activation-quantized float4 that is not the nvfp4 layout: the
        # branch above returns for every nvfp4 case, native or downgraded,
        # so reaching here means the strategy or group_size is unsupported.
        # Reported explicitly rather than falling through to the generic
        # "no scheme found", which hides which field is at fault.
        is_non_nvfp4_fp4a4 = (
            weight_quant is not None
            and input_quant is not None
            and weight_quant.num_bits == 4
            and weight_quant.type == QuantizationType.FLOAT
        )
        if is_non_nvfp4_fp4a4:
            raise NotImplementedError(
                "Activation-quantized float4 is only supported in the NVFP4 "
                "layout (tensor_group, group_size 16); got "
                f"strategy={weight_quant.strategy}, "
                f"group_size={weight_quant.group_size}."
            )

        if is_mxfp8_w8a8(weight_quant, input_quant, quant_format):
            _is_mxfp8_w8a8_supported = config._check_scheme_supported(
                CompressedTensorsW8A8MXFp8.get_min_capability(), error=False
            )
            if _is_mxfp8_w8a8_supported:
                return CompressedTensorsW8A8MXFp8(
                    weight_quant=weight_quant,
                    input_quant=input_quant,
                )
            else:
                raise NotImplementedError(
                    "Current platform does not support w8a8 mxfp8 quantization."
                )

        if is_fp8_w8a8(weight_quant, input_quant):
            is_fp8_w8a8_supported = config._check_scheme_supported(
                CompressedTensorsW8A8Fp8.get_min_capability(), error=False
            )
            if is_fp8_w8a8_supported:
                return CompressedTensorsW8A8Fp8(
                    weight_quant=weight_quant,
                    is_static_input_scheme=(input_quant and not input_quant.dynamic),
                )
            else:
                # note: input_quant will be present for converted models;
                # will be ignored during inference post loading
                return CompressedTensorsW8A16Fp8(
                    strategy=weight_quant.strategy,
                    is_static_input_scheme=not input_quant.dynamic,
                )

        # note: input_quant can be None
        if is_fp8_w8a16(weight_quant):
            is_static_input_scheme = input_quant and not input_quant.dynamic
            return CompressedTensorsW8A16Fp8(
                strategy=weight_quant.strategy,
                is_static_input_scheme=is_static_input_scheme,
            )

        if is_static_tensor_w8a8(weight_quant, input_quant):
            if not _is_npu:
                return CompressedTensorsW8A8Int8(
                    strategy=weight_quant.strategy,
                    is_static_input_scheme=True,
                    input_symmetric=input_quant.symmetric,
                )
            else:
                return NPUCompressedTensorsW8A8Int8(
                    strategy=weight_quant.strategy,
                    is_static_input_scheme=True,
                    input_symmetric=input_quant.symmetric,
                )

        if is_dynamic_token_w8a8(weight_quant, input_quant):
            if _is_xpu:
                return XPUCompressedTensorsW8A8Int8(
                    strategy=weight_quant.strategy,
                    is_static_input_scheme=False,
                    input_symmetric=input_quant.symmetric,
                )
            if not _is_npu:
                return CompressedTensorsW8A8Int8(
                    strategy=weight_quant.strategy,
                    is_static_input_scheme=False,
                    input_symmetric=input_quant.symmetric,
                )
            else:
                return NPUCompressedTensorsW8A8Int8(
                    strategy=weight_quant.strategy,
                    is_static_input_scheme=False,
                    input_symmetric=input_quant.symmetric,
                )

    raise NotImplementedError("No compressed-tensors compatible scheme was found.")


def select_moe_scheme(
    config: CompressedTensorsConfig,
    scheme_dict: dict[str, QuantizationArgs | str | None] | None,
    runner_config: MoeRunnerConfig | None = None,
) -> BaseMoEScheme | None:
    if scheme_dict is None:
        return None

    weight_quant = scheme_dict.get("weights")
    input_quant = scheme_dict.get("input_activations")
    scheme_format = scheme_dict.get("format")
    quant_format = scheme_format if scheme_format is not None else config.quant_format

    # MXFP4 MoE on NPU is served by NPUCompressedTensorsW4A8mxfp4MoE. Detect
    # it before the WNA16 branch: MXFP4 weights are FP4 (float) group-32 so
    # `is_wna16_group_channel` / `is_dynamic_token_w4a8` would otherwise
    # misroute them to the INT4 WNA16 or W4A8-int8 schemes.
    if is_mxfp4_linear(weight_quant):
        if _is_npu:
            logger.info_once("Using NPUCompressedTensorsW4A8mxfp4MoE")
            return NPUCompressedTensorsW4A8mxfp4MoE()
        has_input_global_scale = input_quant is not None and (
            not _is_xpu or not input_quant.dynamic
        )
        if is_xpu_mxfp4_w4a4(input_quant):
            if runner_config is None or runner_config.swiglu_limit is None:
                return XPUCompressedTensorsW4A4Mxfp4MoE()
            logger.info_once(
                "Using Intel XPU MXFP4 W4A16 MoE to preserve SwiGLU clamping"
            )
        elif _is_xpu and input_quant is not None:
            logger.warning_once(
                "Serving MXFP4 MoE weight-only; activation quantization is ignored."
            )
        elif input_quant is not None:
            logger.warning_once(
                "MXFP4 w4a4 MoE is served weight-only via FP4 Marlin. "
                "Activation quantization is ignored."
            )
        return CompressedTensorsW4A16Mxfp4MoE(
            has_input_global_scale=has_input_global_scale
        )

    if is_wna16_group_channel(weight_quant, input_quant):
        if not _is_npu:
            if (
                is_mxint4a16(weight_quant, input_quant)
                and get_moe_runner_backend().is_flashinfer_trtllm()
            ):
                return CompressedTensorsMxInt4MoE(config, weight_quant=weight_quant)
            elif _is_hip:
                # The Triton runner gets no zero points (get_triton_quant_info), so an
                # asymmetric checkpoint would be dequantized with an implicit -8.
                if not weight_quant.symmetric:
                    raise ValueError(
                        "The ROCm Triton WNA16 MoE path only supports symmetric INT4 "
                        "group quantization; this checkpoint has zero points."
                    )
                logger.info_once("Using CompressedTensorsWNA16TritonMoE (ROCm)")
                return CompressedTensorsWNA16TritonMoE(
                    config, weight_quant=weight_quant, scheme_format=scheme_format
                )
            else:
                moe_backend = get_moe_runner_backend()
                triton_supported = is_wna16_triton_moe_supported(weight_quant)
                use_blackwell_triton = (
                    moe_backend.is_auto()
                    and get_platform().is_sm100
                    and triton_supported
                )
                if moe_backend.is_triton() and not triton_supported:
                    raise ValueError(
                        "The Triton WNA16 MoE backend only supports symmetric "
                        "INT4 group quantization with group_size=32 or 128 and no "
                        "actorder."
                    )
                if moe_backend.is_triton() or use_blackwell_triton:
                    reason = (
                        "SM100/SM103 auto default"
                        if use_blackwell_triton
                        else "moe_runner_backend=triton"
                    )
                    logger.info_once(
                        f"Using CompressedTensorsWNA16TritonMoE ({reason})"
                    )
                    return CompressedTensorsWNA16TritonMoE(
                        config,
                        weight_quant=weight_quant,
                        scheme_format=scheme_format,
                    )
                if (
                    _is_sail
                    and envs.SGLANG_SAIL_DEEPGEMM_MOE.get()
                    and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
                    and weight_quant.type == QuantizationType.INT
                    and weight_quant.num_bits == 4
                    and weight_quant.group_size == 32
                ):
                    if weight_quant.symmetric and not weight_quant.actorder:
                        logger.info_once(
                            "Using CompressedTensorsWNA16DeepGemmMoE "
                            "(moe_runner_backend=deep_gemm)"
                        )
                        return CompressedTensorsWNA16DeepGemmMoE(
                            config,
                            weight_quant=weight_quant,
                            scheme_format=scheme_format,
                        )
                    # The DeepGEMM W4A16 kernel receives only the packed
                    # weights and scales: asymmetric zero points and the
                    # act-order permutation have nowhere to go, so keep the
                    # Marlin path that carries both.
                    logger.warning_once(
                        "SAIL DeepGEMM W4A16 MoE only supports symmetric INT4 "
                        "with no act-order; this checkpoint falls back to "
                        "Marlin."
                    )
                logger.info_once("Using CompressedTensorsWNA16MarlinMoEMethod")
                return CompressedTensorsWNA16MoE(
                    config, weight_quant=weight_quant, scheme_format=scheme_format
                )
        else:
            if is_dynamic_token_w4(weight_quant, input_quant) and input_quant is None:
                logger.info_once("Using NPUCompressedTensorsW4A16Int4DynamicMoE")
                return NPUCompressedTensorsW4A16Int4DynamicMoE(config)
    elif is_fp4a16_nvfp4(weight_quant, input_quant):
        logger.info_once("Using CompressedTensorsW4A16Nvfp4MoE")
        return CompressedTensorsW4A16Nvfp4MoE()
    elif is_fp4a4_nvfp4(weight_quant, input_quant):
        if config._check_scheme_supported(
            CompressedTensorsW4A4Nvfp4MoE.get_min_capability(), error=False
        ):
            logger.info_once("Using CompressedTensorsW4A4Nvfp4MoE")
            return CompressedTensorsW4A4Nvfp4MoE()
        # input_global_scale is present for w4a4 checkpoints; it is dropped
        # post loading and activations stay unquantized.
        logger.warning_once(
            "NVFP4 w4a4 MoE requires compute capability >= 10.0; serving "
            "this checkpoint weight-only via FP4 Marlin instead. "
            "Activation quantization is ignored."
        )
        return CompressedTensorsW4A16Nvfp4MoE(has_input_global_scale=True)
    elif is_fp8_w8a8(weight_quant, input_quant):
        if _is_cpu:
            logger.info_once("Using CompressedTensorsW8A16Fp8MoE (CPU fallback)")
            return CompressedTensorsW8A16Fp8MoE(weight_quant, input_quant)
        logger.info_once("Using CompressedTensorsW8A8Fp8MoE")
        return CompressedTensorsW8A8Fp8MoE(weight_quant, input_quant)
    elif is_dynamic_token_w8a8(weight_quant, input_quant):
        if _is_npu:
            logger.info_once("Using NPUCompressedTensorsW8A8Int8DynamicMoE")
            return NPUCompressedTensorsW8A8Int8DynamicMoE(weight_quant, input_quant)
        elif _is_sail:
            # SAIL uses the generic Triton/DeepGEMM W8A8 INT8 MoE scheme (the
            # weight layout matches the NPU scheme, only the runner differs).
            # Imported here so that no other platform loads the SAIL package.
            from sglang.srt.hardware_backend.sail.quantization.compressed_tensors_w8a8_int8 import (
                CompressedTensorsW8A8Int8MoE,
            )

            logger.info_once("Using CompressedTensorsW8A8Int8MoE (SAIL)")
            return CompressedTensorsW8A8Int8MoE(weight_quant, input_quant)
        else:
            raise NotImplementedError(
                "The W8A8Int8 Fused MoE scheme is implemented only for "
                "NPU and SAIL for now."
            )
    elif is_wint4afp8(weight_quant, input_quant, quant_format) and (
        _is_npu or input_quant.type == QuantizationType.FLOAT
    ):
        # On NPU prefer the dedicated NPU W4A8Int8 path when activations are INT8.
        if _is_npu and is_dynamic_token_w4a8(weight_quant, input_quant):
            logger.info_once("Using NPUCompressedTensorsW4A8Int8DynamicMoE")
            return NPUCompressedTensorsW4A8Int8DynamicMoE(config)
        logger.info_once("Using CompressedTensorsW4AFP8MoE")
        return CompressedTensorsW4AFP8MoE(
            config, weight_quant, input_quant, scheme_format=scheme_format
        )
    elif is_dynamic_token_w4a8(weight_quant, input_quant):
        if _is_npu:
            logger.info_once("Using NPUCompressedTensorsW4A8Int8DynamicMoE")
            return NPUCompressedTensorsW4A8Int8DynamicMoE(config)
        else:
            raise NotImplementedError(
                "The W4A8Int8 Fused MoE scheme is implemented only for NPU for now."
            )
    else:
        raise RuntimeError(
            f"Unsupported FusedMoe scheme: {weight_quant}, {input_quant}"
        )
