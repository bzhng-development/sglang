# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/layers/quantization/fp8.py
"""Linear method for FP8 and MXFP8."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch.nn import Module
from torch.nn.parameter import Parameter

# Import the implementations directly: the registry wrappers resolve lazily,
# which torch.compile cannot trace.
from sglang.kernels.ops.gemm.fused_a_gemm import (
    fp8_small_m_eligible,
    fp8_small_m_linear,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    is_fp8_fnuz,
    per_token_group_quant_fp8,
)
from sglang.kernels.ops.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.srt.configs.load_config import LoadFormat
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.gpu.quantization.fp8_aiter import (
    aiter_mxfp8_gfx1250_block_fp8_linear,
    dense_mxscale_wanted,
    gfx1250_mxfp8_prepare_weight,
    use_aiter_bpreshuffle_gemm,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.hardware_backend.xpu.quantization.fp8_scaled_mm import (
    prepare_xpu_block_scale_for_scaled_mm,
)
from sglang.srt.layers.amx_utils import (
    _amx_process_weight_after_loading,
    dim_is_supported,
)
from sglang.srt.layers.parameter import (
    BlockQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from sglang.srt.layers.quantization.base import LinearMethodBase
from sglang.srt.layers.quantization.fp8.block_convert import (
    _mxfp8_to_block_fp8_required,
)
from sglang.srt.layers.quantization.marlin.fp8 import prepare_fp8_layer_for_marlin
from sglang.srt.layers.quantization.ops.fp8_block import (
    _deepgemm_block_fp8_supported,
    deepgemm_w8a8_block_fp8_linear_with_fallback,
    deepgemm_w8a8_mxfp8_linear_with_fallback,
)
from sglang.srt.layers.quantization.ops.fp8_cast import (
    block_fp8_scale_to_e8m0_128,
    block_fp8_scale_to_mxfp8_e8m0,
    input_to_float8,
    mxfp8_group_quantize,
    normalize_e4m3fn_to_e4m3fnuz,
)
from sglang.srt.layers.quantization.ops.fp8_dispatch import (
    can_auto_enable_marlin_fp8,
    can_serve_block_fp8_as_mxfp8,
    cutlass_fp8_supported,
    dispatch_block_fp8_mxfp8_linear,
    dispatch_w8a8_block_fp8_linear,
    dispatch_w8a8_mxfp8_linear,
    get_fp8_gemm_runner_backend,
    resolve_block_fp8_mxfp8_backend,
    resolve_mxfp8_dense_gemm_backend,
)
from sglang.srt.layers.quantization.ops.fp8_linear import apply_fp8_linear
from sglang.srt.layers.quantization.ops.mx_input import (
    batch_invariant_or_deterministic,
)
from sglang.srt.layers.quantization.ops.ue8m0 import (
    pack_mxfp8_weight_scale_for_deepgemm,
    requant_block_scale_ue8m0_for_deepgemm,
)
from sglang.srt.layers.quantization.ops.weights import (
    convert_to_channelwise,
    requantize_with_max_scale,
)
from sglang.srt.layers.utils import copy_or_rebind_param
from sglang.srt.runtime_context import get_model, get_platform
from sglang.srt.utils import (
    cpu_has_amx_support,
    get_device_capability,
    is_cpu,
    is_cuda,
    is_flashinfer_available,
    is_gfx95_supported,
    is_gfx942_supported,
    is_hip,
    is_npu,
    is_xpu,
    print_warning_once,
    use_intel_amx_backend,
)
from sglang.srt.utils.aiter import use_aiter, use_aiter_bpreshuffle_gfx95

if TYPE_CHECKING:
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.quantization.fp8.config import Fp8Config
    from sglang.srt.layers.quantization.fp8.w4afp8 import W4AFp8Config

_is_hip = is_hip()
_is_cuda = is_cuda()
_is_npu = is_npu()
_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()
_is_xpu = is_xpu()
_is_fp8_fnuz = is_fp8_fnuz()
_is_gfx942_supported = is_gfx942_supported()
_is_gfx95_supported = is_gfx95_supported()

if _is_hip:
    from sglang.srt.hardware_backend.gpu.quantization import fp8_hip
if _is_xpu:
    from sglang.srt.hardware_backend.xpu.quantization.fp8_w8a16 import (
        apply_xpu_fp8_w8a16_linear,
        prepare_xpu_fp8_w8a16_layer,
        xpu_fp8_w8a16_enabled,
    )

_use_aiter = use_aiter()
_use_aiter_gfx942 = _use_aiter and _is_gfx942_supported
_use_aiter_bpreshuffle_gfx95 = use_aiter_bpreshuffle_gfx95()

if _use_aiter:
    from aiter.ops.shuffle import shuffle_weight

    from sglang.srt.hardware_backend.gpu.quantization.fp8_aiter import (
        aiter_w8a8_block_fp8_linear,
        use_aiter_triton_gemm_w8a8_tuned_gfx950,
    )

logger = logging.getLogger(__name__)
_DENSE_MXSCALE_LOGGED: set[tuple[int, int]] = set()


def _use_marlin_fp8() -> bool:
    return _is_cuda and (
        envs.SGLANG_FORCE_FP8_MARLIN.get() or can_auto_enable_marlin_fp8()
    )


def _loading_presharded() -> bool:
    """Whether the weights being processed come from a presharded cache.

    A presharded cache stores the weights in the layout they were dumped with, so
    those loads keep the plain layout and existing caches stay valid.
    """
    try:
        load_format = get_model().load_format
    except ValueError:  # runtime config not published (standalone use)
        return False
    # Normalized as LoadConfig does, so "PRESHARDED" also counts.
    return str(getattr(load_format, "value", load_format)).lower() == (
        LoadFormat.PRESHARDED.value
    )


class Fp8LinearMethod(LinearMethodBase):
    """Linear method for FP8.

    It supports the following quantization schemes:
    - Per-channel weight quantization + per-token activation quantization
    - Per-tensor weight quantization + per-tensor activation quantization
    - Blockwise weight quantization + blockwise activation quantization

    It supports the following checkpoint formats:
    - FP8 checkpoint
    - FP16/BF16 checkpoint. In this case, the weights will be quantized to FP8 during the weight loading.

    Notes:
    - The activation quantization scheme can be static or dynamic. The dynamic activation quantization is more commonly used.
    - On NV platforms, the per-channel weight quantization is used by default, if block quantization is not enabled.

    Args:
        quant_config: The quantization config.
    """

    requires_weight_loader_v2 = True

    def __init__(self, quant_config: Fp8Config | W4AFp8Config):
        # Deferred: fp8.config imports this module.
        from sglang.srt.layers.quantization.fp8.config import Fp8Config

        self.quant_config = quant_config
        self.cutlass_fp8_supported = cutlass_fp8_supported()

        # For GPUs that lack FP8 hardware support, we can leverage the Marlin
        # kernel for fast weight-only FP8 quantization
        self.use_marlin = _use_marlin_fp8()

        # On XPU devices without an FP8 matrix engine, sgl-kernel-xpu runs the
        # dense GEMM weight-only (W8A16), the XPU counterpart of Marlin.
        self.use_xpu_w8a16 = _is_xpu and xpu_fp8_w8a16_enabled(self.quant_config)

        self.use_mxfp8 = getattr(self.quant_config, "use_mxfp8", False)
        self.block_quant = (
            self.use_mxfp8 or self.quant_config.weight_block_size is not None
        )
        per_config = self.quant_config.convert_mxfp8_to_block_fp8
        self.convert_mxfp8_to_block = self.use_mxfp8 and (
            (
                _mxfp8_to_block_fp8_required
                or (_is_hip and envs.SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE.get())
            )
            if per_config is None
            else per_config
        )
        self.weight_block_size = self.quant_config.weight_block_size
        self.use_npu_block_fp8 = (
            is_npu_arch35()
            and self.quant_config.is_checkpoint_fp8_serialized
            and not self.use_mxfp8
            and not getattr(self.quant_config, "is_fp4_experts", False)
            and self.weight_block_size == [128, 128]
            and getattr(self.quant_config, "scale_fmt", None) != "ue8m0"
            and not envs.SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8.get()
        )
        self.w8a8_block_fp8_linear = None
        self.w8a8_mxfp8_linear = None
        self.mxfp8_dense_backend = None
        # Set by a model-owned startup hook after opting into prefill tuning.
        self.mxfp8_prefill_autotune_min_tokens = None
        if self.use_npu_block_fp8:
            from sglang.kernels.ops.gemm import npu_w8a8_block_fp8_linear

            self.w8a8_block_fp8_linear = npu_w8a8_block_fp8_linear
        elif self.use_mxfp8 and not self.convert_mxfp8_to_block:
            self.mxfp8_dense_backend = resolve_mxfp8_dense_gemm_backend()
            self.w8a8_mxfp8_linear = dispatch_w8a8_mxfp8_linear()
        else:
            # Dispatch on the block size the weight will have after loading: an
            # MXFP8 checkpoint converted to block-fp8 ends up as [128, 128].
            effective_block_size = (
                [128, 128] if self.convert_mxfp8_to_block else self.weight_block_size
            )
            self.w8a8_block_fp8_linear = dispatch_w8a8_block_fp8_linear(
                weight_block_size=effective_block_size,
                act_scale_ue8m0=isinstance(self.quant_config, Fp8Config)
                and self.quant_config.scale_fmt == "ue8m0",
            )
        # Method-wide gate; a layer that cannot take the MXFP8 view stays on the
        # block kernel (see _prepare_block_fp8_as_mxfp8).
        self.block_fp8_as_mxfp8 = (
            not self.use_mxfp8
            and not self.use_npu_block_fp8
            and can_serve_block_fp8_as_mxfp8(
                self.weight_block_size, getattr(self.quant_config, "scale_fmt", None)
            )
        )
        if self.block_fp8_as_mxfp8:
            self.mxfp8_dense_backend = resolve_block_fp8_mxfp8_backend()
            self.w8a8_mxfp8_linear = dispatch_block_fp8_mxfp8_linear(
                self.mxfp8_dense_backend
            )
        self.is_checkpoint_fp8_serialized = (
            self.quant_config.is_checkpoint_fp8_serialized
        )
        self.use_aiter_fp8_per_token = envs.SGLANG_USE_AITER_FP8_PER_TOKEN.get()
        self.use_per_token_if_dynamic = False

    @staticmethod
    def validate_block_quant_shapes(
        layer: LinearBase,
        quant_config,
        input_size: int,
        input_size_per_partition: int,
        output_size: int,
        output_size_per_partition: int,
        output_partition_sizes: list[int],
        skip_block_quant_check: bool = False,
    ):
        block_n, block_k = (
            quant_config.weight_block_size[0],
            quant_config.weight_block_size[1],
        )

        if skip_block_quant_check:
            print_warning_once(
                "Skipping block quantization checks for weight partition."
            )
        else:
            tp_group = layer.tp_group
            tp_size = tp_group.world_size if tp_group is not None else 1
            # Required by row parallel
            if tp_size > 1 and input_size // input_size_per_partition == tp_size:
                if input_size_per_partition % block_k != 0:
                    raise ValueError(
                        f"Weight input_size_per_partition = "
                        f"{input_size_per_partition} is not divisible by "
                        f"weight quantization block_k = {block_k}."
                    )
            # Required by column parallel or enabling merged weights
            if (
                tp_size > 1 and output_size // output_size_per_partition == tp_size
            ) or len(output_partition_sizes) > 1:
                for output_partition_size in output_partition_sizes:
                    if output_partition_size % block_n != 0:
                        raise ValueError(
                            f"Weight output_partition_size = "
                            f"{output_partition_size} is not divisible by "
                            f"weight quantization block_n = {block_n}."
                        )

    @staticmethod
    def create_fp8_weight_(
        layer: torch.nn.Module,
        block_quant: bool,
        quant_config,
        use_mxfp8: bool,
        output_size_per_partition: int,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        weight_loader,
        is_checkpoint_fp8_serialized: bool,
        skip_block_quant_check: bool = False,
        **extra_weight_attrs,
    ):
        """
        Registers weights into `layer`. This static method can be reused by other quantization methods that require loading FP8 checkpoints first (e.g. requantization to other formats as MXFP4).
        """
        # Copy the layer attributes
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype

        if block_quant:
            block_n, block_k = quant_config.weight_block_size
            Fp8LinearMethod.validate_block_quant_shapes(
                layer,
                quant_config,
                input_size,
                input_size_per_partition,
                output_size,
                output_size_per_partition,
                output_partition_sizes,
                skip_block_quant_check,
            )
        else:
            block_n, block_k = None, None

        # Create the weight
        weight_dtype = (
            torch.float8_e4m3fn if is_checkpoint_fp8_serialized else params_dtype
        )
        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition, input_size_per_partition, dtype=weight_dtype
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        if is_checkpoint_fp8_serialized:
            if block_quant:
                if hasattr(quant_config, "activation_scheme"):
                    assert quant_config.activation_scheme == "dynamic"
                elif hasattr(quant_config, "linear_activation_scheme"):
                    assert quant_config.linear_activation_scheme == "dynamic"

                scale_dtype = torch.uint8 if use_mxfp8 else torch.float32
                scale_init = torch.zeros if scale_dtype == torch.uint8 else torch.empty
                scale = BlockQuantScaleParameter(
                    data=scale_init(
                        (output_size_per_partition + block_n - 1) // block_n,
                        (input_size_per_partition + block_k - 1) // block_k,
                        dtype=scale_dtype,
                    ),
                    input_dim=1,
                    output_dim=0,
                    weight_loader=weight_loader,
                )
                scale.format_ue8m0 = use_mxfp8
                if scale_dtype != torch.uint8:
                    scale[:] = torch.finfo(torch.float32).min
                layer.register_parameter("weight_scale_inv", scale)
            else:
                scale = PerTensorScaleParameter(
                    data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                    weight_loader=weight_loader,
                )
                scale[:] = torch.finfo(torch.float32).min
                layer.register_parameter("weight_scale", scale)

            # INPUT ACTIVATION SCALE
            if (
                hasattr(quant_config, "activation_scheme")
                and quant_config.activation_scheme == "static"
            ) or (
                hasattr(quant_config, "linear_activation_scheme")
                and quant_config.linear_activation_scheme == "static"
            ):
                scale = PerTensorScaleParameter(
                    data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                    weight_loader=weight_loader,
                )

                scale[:] = torch.finfo(torch.float32).min
                layer.register_parameter("input_scale", scale)
            else:
                layer.register_parameter("input_scale", None)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        skip_block_quant_check: bool = False,
        **extra_weight_attrs,
    ):
        # Models whose fused CPU kernels need 2D W8A16 weights set this to True.
        layer.cpu_w8a16_only = False
        layer.cpu_fp8_packed = False
        Fp8LinearMethod.create_fp8_weight_(
            layer,
            block_quant=self.block_quant,
            quant_config=self.quant_config,
            use_mxfp8=self.use_mxfp8,
            output_size_per_partition=sum(output_partition_sizes),
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            weight_loader=extra_weight_attrs.get("weight_loader"),
            skip_block_quant_check=skip_block_quant_check,
            input_size=input_size,
            output_size=output_size,
            is_checkpoint_fp8_serialized=self.is_checkpoint_fp8_serialized,
            params_dtype=params_dtype,
        )

    def process_weights_after_loading_block_quant(self, layer: Module) -> None:
        # Per layer, not on self: a DCP q_b_proj replica shares this method.
        layer.small_m_w8a16 = False
        if self.use_npu_block_fp8:
            # G-B consumes checkpoint-layout E4M3 weights and FP32 scales.
            return
        use_deepgemm_runner = (
            getattr(self.w8a8_block_fp8_linear, "func", self.w8a8_block_fp8_linear)
            is deepgemm_w8a8_block_fp8_linear_with_fallback
        )
        if self.convert_mxfp8_to_block:
            from sglang.srt.layers.quantization.fp8.block_convert import (
                convert_mxfp8_weight_to_block_fp8,
                dequant_mxfp8_2d_to_bf16,
            )

            mx_weight, mx_scale = layer.weight.data, layer.weight_scale_inv.data
            qweight, scale = convert_mxfp8_weight_to_block_fp8(
                mx_weight, mx_scale, block=128
            )
            layer.weight = Parameter(qweight, requires_grad=False)
            if (
                _use_aiter
                and _is_gfx95_supported
                and self.w8a8_block_fp8_linear is aiter_w8a8_block_fp8_linear
            ):
                # rowwise-fp8 copy for the small-M path of aiter_w8a8_block_fp8_linear;
                # the later bpreshuffle is an in-place copy_, so these attrs survive
                weight_fp32 = dequant_mxfp8_2d_to_bf16(mx_weight, mx_scale).float()
                fp8_max = torch.finfo(torch.float8_e4m3fn).max
                row_scale = (
                    weight_fp32.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
                    / fp8_max
                )
                layer.weight._ptpc_weight = shuffle_weight(
                    (weight_fp32 / row_scale)
                    .clamp(-fp8_max, fp8_max)
                    .to(torch.float8_e4m3fn),
                    (16, 16),
                )
                layer.weight._ptpc_scale = row_scale
            layer.weight_scale_inv = Parameter(scale, requires_grad=False)
            self.use_mxfp8 = False
            self.convert_mxfp8_to_block = False
            self.weight_block_size = [128, 128]
        elif self.use_mxfp8:
            # MXFP8 (e4m3fn + UE8M0) must NOT be fnuz-normalized; check before
            # the fnuz branch since is_fp8_fnuz() is also True on gfx942.
            if not self.is_checkpoint_fp8_serialized:
                self._quantize_mxfp8_weights(layer)
                return
            # MXFP8 scales are stored as UE8M0 uint8; no requantization here.
            # Keep parameter object to preserve weight_loader attrs for hot reload.
            layer.weight_scale_inv.requires_grad_(False)
            layer.weight_scale_inv.format_ue8m0 = True
            self._process_mxfp8_linear_weight_scale(layer)
            return
        elif (
            _is_npu
            and is_npu_arch35()
            and (
                # UE8M0 checkpoints: lossless MXFP8 re-layout. Plain block-FP8
                # (fp32 scales): lossy requant, opt-in via
                # SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=1. Otherwise the generic
                # path below keeps the checkpoint layout and numerics.
                self.quant_config.scale_fmt == "ue8m0"
                or envs.SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8.get()
            )
        ):
            from sglang.srt.hardware_backend.npu.quantization.linear_utils import (
                process_npu_arch35_mxfp8_linear_weights,
            )

            process_npu_arch35_mxfp8_linear_weights(
                layer,
                self.weight_block_size,
                scale_fmt=self.quant_config.scale_fmt,
            )
            return
        # If ROCm, normalize the weights and scales to e4m3fnuz
        if _is_fp8_fnuz:
            # activation_scheme: dynamic
            weight, weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                weight=layer.weight,
                weight_scale=layer.weight_scale_inv,
                input_scale=None,
            )
            layer.input_scale = None
        elif _is_cpu:
            assert _is_cpu_amx_available, (
                "Fp8LinearMethod on CPU requires that CPU has AMX support"
            )
            self._pack_cpu_linear(layer, layer.weight_scale_inv, self.weight_block_size)
            return
        else:
            # Requantize block scales to UE8M0 when DeepGEMM is the active runner.
            requant_block_scale_ue8m0_for_deepgemm(
                layer.weight,
                layer.weight_scale_inv,
                getattr(self.quant_config, "weight_block_size", None),
                use_deepgemm_runner=use_deepgemm_runner,
                output_dtype=getattr(layer, "orig_dtype", None),
                weight_shape=layer.weight.shape,
            )
            weight, weight_scale = layer.weight.data, layer.weight_scale_inv.data

        layer.weight.data = weight.data
        layer.weight_scale_inv.data = weight_scale.data
        if use_deepgemm_runner and self.weight_block_size == [32, 32]:
            from sglang.srt.layers import deep_gemm_wrapper

            if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
                # UE8M0 DeepGEMM casts these fp32 scales in the kernel, which
                # holds only for powers of two; the linear keeps others on Triton.
                layer.weight_scale_inv.power_of_two = bool(
                    (torch.frexp(weight_scale)[0] == 0.5).all().item()
                )
        if hasattr(layer, "_block_fp8_bf16_weight"):
            layer._block_fp8_bf16_weight = None
            layer._derived_weight_cache_error = None
        if (
            _is_cuda
            and get_platform().is_sm90
            and envs.SGLANG_OPT_HOPPER_BLOCK_FP8_BF16.get()
            and not (
                use_deepgemm_runner
                and _deepgemm_block_fp8_supported(
                    weight.shape,
                    self.weight_block_size,
                    getattr(layer, "orig_dtype", None),
                )
            )
            and weight.is_cuda
            and weight.dtype == torch.float8_e4m3fn
            and self.weight_block_size == [32, 32]
            and getattr(self.quant_config, "scale_fmt", None) == "ue8m0"
            and getattr(layer, "orig_dtype", None) == torch.bfloat16
            and not self.use_marlin
            and not getattr(layer, "keep_plain_weight_layout", False)
        ):
            from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
            from sglang.srt.layers.quantization.ops.fp8_cast import block_quant_dequant

            # Keep even the smallest/largest finite E4M3 value representable
            # as normal BF16, and reject mislabeled non-power-of-two scales.
            exact_bf16_scales = (
                (weight_scale >= 2.0**-117)
                & (weight_scale <= 2.0**119)
                & (torch.frexp(weight_scale)[0] == 0.5)
            ).all()
            if not is_batch_invariant_mode_enabled() and exact_bf16_scales.item():
                # Hopper group32 FP8 accumulates each 32-wide block separately.
                # Reuse a BF16 weight expansion for larger GEMMs, keeping the
                # original FP8 weights for decode and weight reloads.
                layer.register_buffer(
                    "_block_fp8_bf16_weight",
                    block_quant_dequant(weight, weight_scale, [32, 32], torch.bfloat16),
                    persistent=False,
                )
                layer._derived_weight_cache_error = (
                    "Online weight updates are not supported while Hopper FP8 "
                    "BF16 weight caches are active: captured CUDA graphs retain "
                    "these derived weights. Restart with "
                    "SGLANG_OPT_HOPPER_BLOCK_FP8_BF16=0 to allow online updates."
                )
        if (
            _is_gfx942_supported
            and weight.is_cuda
            and weight.dtype == torch.float8_e4m3fnuz
            and self.weight_block_size == [32, 32]
            and getattr(self.quant_config, "scale_fmt", None) == "ue8m0"
            and getattr(layer, "orig_dtype", None) == torch.bfloat16
            and not self.use_marlin
            and not getattr(layer, "keep_plain_weight_layout", False)
        ):
            from sglang.srt.layers.quantization.ops.fp8_cast import block_quant_dequant

            # Set from the config alone, so all ranks holding such layers reject
            # together; a reload cannot re-normalize FNUZ weights.
            layer._derived_weight_cache_error = (
                "Online weight updates are not supported for group32 FP8 "
                "weights on gfx942: reloads cannot re-normalize FNUZ weights, "
                "and captured CUDA graphs retain any BF16 expansions."
            )
            # FNUZ normalization halves the E4M3 values and doubles the scales, so the
            # exact range above shifts by one; reject non-power-of-two scales.
            exact_bf16_scales = (
                (weight_scale >= 2.0**-116)
                & (weight_scale <= 2.0**120)
                & (torch.frexp(weight_scale)[0] == 0.5)
            ).all()
            # Built under batch-invariant mode too: that mode routes F.linear through
            # its own mm/addmm, so a later-loaded draft model stays on this path.
            if (
                not get_fp8_gemm_runner_backend().is_triton()
                and exact_bf16_scales.item()
            ):
                # Group32 FP8 GEMMs on gfx942 are K-loop bound; serve BF16 inputs from
                # a BF16 expansion, keeping the FP8 weights for pre-quantized inputs.
                layer.register_buffer(
                    "_block_fp8_bf16_weight",
                    block_quant_dequant(weight, weight_scale, [32, 32], torch.bfloat16),
                    persistent=False,
                )
        if self.block_fp8_as_mxfp8:
            self._prepare_block_fp8_as_mxfp8(layer)

        # The preshuffle rewrites the weight into a layout only
        # aiter_w8a8_block_fp8_linear can read, so it is correct exactly when
        # this quant method is what consumes the weight. A layer whose weight is
        # read directly by the model (DeepSeek-V4 wo_a, whose absorb GEMM takes
        # .weight/.weight_scale_inv and runs its own batched kernel) sets
        # keep_plain_weight_layout and keeps the plain row-major layout.
        # gfx942 preshuffles with the CK path (SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK);
        # the CK bpreshuffle instances need N % 64 == 0.
        bpreshuffle_gfx942 = (
            _use_aiter_gfx942
            and envs.SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK.get()
            and not _loading_presharded()
        )
        if (
            (_use_aiter_bpreshuffle_gfx95 or bpreshuffle_gfx942)
            and self.w8a8_block_fp8_linear is aiter_w8a8_block_fp8_linear
            and not getattr(layer, "keep_plain_weight_layout", False)
        ):
            n, k = layer.weight.shape
            if (
                not use_aiter_triton_gemm_w8a8_tuned_gfx950(n, k)
                if _use_aiter_bpreshuffle_gfx95
                else use_aiter_bpreshuffle_gemm(n)
            ):
                # TODO(1am9trash), to deal with case that this branch chance
                # drops as use_aiter_triton_gemm_w8a8_tuned_gfx950() expands
                t = shuffle_weight(layer.weight, (16, 16))
                layer.weight.copy_(t)
                del t
                # The shuffle is in place and preserves shape, dtype and
                # strides, so nothing downstream can tell it happened. Record
                # it so a consumer that needs the row-major layout can assert
                # instead of silently reading a permuted weight.
                layer.aiter_bpreshuffled = True
                layer.weight.is_shuffled = True
                self._maybe_prepare_dense_mxscale(layer)

        if (
            self.w8a8_block_fp8_linear is aiter_mxfp8_gfx1250_block_fp8_linear
            and not getattr(layer, "keep_plain_weight_layout", False)
            and not getattr(layer, "block_fp8_mxfp8_ready", False)
        ):
            prepared = gfx1250_mxfp8_prepare_weight(
                layer.weight.data,
                layer.weight_scale_inv.data,
                self.weight_block_size,
            )
            if prepared is not None:
                weight, scale = prepared
                layer.weight.copy_(weight)
                layer.weight_scale_inv.data = scale
                layer.aiter_bpreshuffled = True
                layer.weight.is_shuffled = True

        if _is_xpu:
            scale_reordered = prepare_xpu_block_scale_for_scaled_mm(
                layer.weight_scale_inv.data,
                self.weight_block_size,
                self.w8a8_block_fp8_linear,
            )
            if scale_reordered is not layer.weight_scale_inv.data:
                with torch.no_grad():
                    layer.weight_scale_inv.set_(scale_reordered)

        layer.small_m_w8a16 = fp8_small_m_eligible(
            layer=layer, weight_block_size=self.weight_block_size
        )

    def _maybe_prepare_dense_mxscale(self, layer: Module) -> None:
        """SGLANG_DSV4_DENSE_MXSCALE: give a (16, 16)-preshuffled 128x128 block-fp8
        weight an e8m0 copy of its scale, which routes aiter_w8a8_block_fp8_linear
        onto aiter's mxscale bpreshuffle GEMM. Lossless only for power-of-two
        scales (ue8m0 checkpoints); any other layer stays on the fp32 GEMM. The
        weight bytes are shared, the copy costs N*K/16384 bytes."""
        if self.weight_block_size != [128, 128] or self.convert_mxfp8_to_block:
            return
        if layer.weight.dtype != torch.float8_e4m3fn:
            return
        n, k = layer.weight.shape
        if not dense_mxscale_wanted(n, k):
            return
        scale = layer.weight_scale_inv.data
        if tuple(scale.shape) != (n // 128, k // 128) or n % 128 or k % 128:
            return
        e8m0 = block_fp8_scale_to_e8m0_128(scale)
        if e8m0 is None:
            logger.warning(
                "Dense mxscale: %s keeps the fp32 GEMM (scales are not powers of two)",
                getattr(layer, "prefix", tuple(layer.weight.shape)),
            )
            return
        layer.weight._mxscale_w_scale = e8m0
        if (n, k) not in _DENSE_MXSCALE_LOGGED:
            _DENSE_MXSCALE_LOGGED.add((n, k))
            logger.info(
                "Dense mxscale (e8m0 bpreshuffle GEMM) enabled for N=%d K=%d", n, k
            )

    def _prepare_block_fp8_as_mxfp8(self, layer: Module) -> None:
        layer.block_fp8_mxfp8_ready = False
        if getattr(layer, "keep_plain_weight_layout", False):
            # The model reads .weight / .weight_scale_inv directly.
            return
        n, k = layer.weight.shape
        if k % 32 != 0:
            return
        try:
            scale_u8 = block_fp8_scale_to_mxfp8_e8m0(
                layer.weight_scale_inv.data, (n, k), self.weight_block_size
            )
        except ValueError as e:
            logger.warning("Block-fp8 layer stays on the Triton kernel: %s", e)
            return
        # weight_scale_inv stays in place for the Triton fallback and raw readers;
        # the swizzled copy is stored separately.
        self._process_mxfp8_linear_weight_scale(layer, scale_u8=scale_u8)
        layer.block_fp8_mxfp8_ready = True

    def prepare_deepgemm_mxfp8_input(self, layer: Module) -> bool:
        """Pack the weight scale a FlashInfer layer needs for a DeepGEMM-packed input pair."""
        from sglang.srt.layers import deep_gemm_wrapper

        backend = self.mxfp8_dense_backend
        if not (
            _is_cuda
            and get_platform().is_blackwell
            and backend is not None
            and (backend.is_flashinfer_cutedsl() or backend.is_flashinfer_cutlass())
            and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
            and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        ):
            return False
        n, k = layer.weight.shape
        if n % 64 != 0 or k % 128 != 0:
            return False
        if self.use_mxfp8:
            scale_u8 = layer.weight_scale_inv.data.view(torch.uint8).reshape(n, k // 32)
        elif self.block_fp8_as_mxfp8 and layer.block_fp8_mxfp8_ready:
            scale_u8 = block_fp8_scale_to_mxfp8_e8m0(
                layer.weight_scale_inv.data, (n, k), self.weight_block_size
            )
        else:
            return False
        copy_or_rebind_param(
            layer,
            "weight_scale_inv_deepgemm",
            pack_mxfp8_weight_scale_for_deepgemm(scale_u8, n, k),
        )
        return True

    def _process_mxfp8_linear_weight_scale(
        self, layer: Module, scale_u8: torch.Tensor | None = None
    ) -> None:
        if not (self.use_mxfp8 or scale_u8 is not None):
            return

        backend = self.mxfp8_dense_backend
        if backend.is_flashinfer_trtllm():
            from flashinfer import shuffle_matrix_a, shuffle_matrix_sf_a

            weight = layer.weight.data
            if scale_u8 is None:
                scale_u8 = layer.weight_scale_inv.data
            n, k = weight.shape
            epilogue_tile_m = 128
            sf_cols = k // 32

            scale_u8 = scale_u8.contiguous().view(torch.uint8).reshape(n, sf_cols)
            padded_n = ((n + epilogue_tile_m - 1) // epilogue_tile_m) * (
                epilogue_tile_m
            )
            pad_rows = padded_n - n

            if pad_rows:
                scale_u8 = F.pad(
                    scale_u8,
                    (0, 0, 0, pad_rows),
                    mode="constant",
                    value=0,
                )

            copy_or_rebind_param(
                layer,
                "weight",
                shuffle_matrix_a(
                    weight.contiguous().view(torch.uint8), epilogue_tile_m
                ).view(torch.float8_e4m3fn),
            )
            copy_or_rebind_param(
                layer,
                "weight_scale_inv_shuffled",
                shuffle_matrix_sf_a(
                    scale_u8,
                    epilogue_tile_m,
                    num_elts_per_sf=32,
                )
                .reshape_as(scale_u8)
                .contiguous(),
            )
        elif backend.is_flashinfer_cutlass() or backend.is_flashinfer_cutedsl():
            from flashinfer import block_scale_interleave

            if scale_u8 is None:
                scale_u8 = layer.weight_scale_inv.data
            # block_scale_interleave may pad and/or reshape scales,
            # so store swizzled scales separately to keep weight update working
            copy_or_rebind_param(
                layer,
                "weight_scale_inv_swizzled",
                block_scale_interleave(scale_u8.contiguous()).contiguous(),
            )
        elif backend.is_xpu_scaled_mm():
            # torch scaled_mm reads the canonical [N, K // 32] ue8m0 bytes in
            # weight_scale_inv directly; no backend-specific layout to prepare.
            return
        elif backend.is_gfx95():
            fp8_hip.process_dense_weights(self, layer, scale_u8)
        elif backend.is_deep_gemm():
            from sglang.srt.layers.deep_gemm_wrapper.configurer import (
                DEEPGEMM_SCALE_UE8M0,
            )

            n, k = layer.weight.shape
            if scale_u8 is None:
                scale_u8 = layer.weight_scale_inv.data
            layer.weight_scale_inv_swizzled = None
            if n % 64 != 0 or k % 128 != 0:
                if not (get_platform().is_blackwell and is_flashinfer_available()):
                    raise RuntimeError(
                        f"--fp8-gemm-backend=deep_gemm cannot serve MXFP8 weight shape "
                        f"({n}, {k}) (needs N % 64 == 0 and K % 128 == 0), and this "
                        "device has no FlashInfer MXFP8 fallback kernel."
                    )
                from flashinfer import block_scale_interleave

                copy_or_rebind_param(
                    layer,
                    "weight_scale_inv_swizzled",
                    block_scale_interleave(scale_u8.contiguous()).contiguous(),
                )
            if DEEPGEMM_SCALE_UE8M0:
                # Pre-packed; GEMM must be called with disable_ue8m0_cast=True.
                scale_packed = pack_mxfp8_weight_scale_for_deepgemm(scale_u8, n, k)
            else:
                scale_packed = (
                    (scale_u8.contiguous().view(-1).to(torch.int32) << 23)
                    .view(torch.float32)
                    .view(n, k // 32)
                )
            copy_or_rebind_param(layer, "weight_scale_inv_deepgemm", scale_packed)
        elif backend.is_halops():
            from sglang.srt.hardware_backend.gpu.quantization.halops import (
                swizzle_scale_to_sfatom,
                weight_supported,
            )

            n, k = layer.weight.shape
            if not weight_supported(n=n, k=k):
                layer.weight_scale_inv_halops = None
            else:
                if scale_u8 is None:
                    scale_u8 = layer.weight_scale_inv.data
                # Rebuild on every load: a weight update replaces weight_scale_inv,
                # and copy_or_rebind_param keeps the storage CUDA graphs captured.
                copy_or_rebind_param(
                    layer,
                    "weight_scale_inv_halops",
                    swizzle_scale_to_sfatom(scale_u8.contiguous().view(torch.uint8)),
                )

    def _quantize_mxfp8_weights(self, layer: Module) -> None:
        weight = layer.weight.data
        if self.mxfp8_dense_backend.is_halops():
            from sglang.srt.hardware_backend.gpu.quantization.halops import (
                quantize_weight,
                weight_supported,
            )

            if weight_supported(n=weight.shape[0], k=weight.shape[1]):
                qweight, sf_sfatom, weight_scale = quantize_weight(weight)
                copy_or_rebind_param(layer, "weight", qweight)
                if (
                    hasattr(layer, "weight_scale_inv")
                    and layer.weight_scale_inv is not None
                ):
                    copy_or_rebind_param(layer, "weight_scale_inv", weight_scale)
                else:
                    layer.register_parameter(
                        "weight_scale_inv", Parameter(weight_scale, requires_grad=False)
                    )
                layer.weight_scale_inv.format_ue8m0 = True
                copy_or_rebind_param(layer, "weight_scale_inv_halops", sf_sfatom)
                layer.input_scale = None
                return
        qweight, weight_scale = mxfp8_group_quantize(weight)
        # Keep parameter objects to preserve weight_loader attrs for hot reload.
        layer.weight.data = qweight
        layer.weight.requires_grad_(False)
        if hasattr(layer, "weight_scale_inv") and layer.weight_scale_inv is not None:
            layer.weight_scale_inv.data = weight_scale
            layer.weight_scale_inv.requires_grad_(False)
        else:
            # First-time online MXFP8 quantization (no serialized scales).
            layer.register_parameter(
                "weight_scale_inv", Parameter(weight_scale, requires_grad=False)
            )
        layer.weight_scale_inv.format_ue8m0 = True
        self._process_mxfp8_linear_weight_scale(layer)
        layer.input_scale = None

    def _pack_cpu_linear(
        self, layer: Module, scales: torch.Tensor, block_size: list[int]
    ) -> None:
        layer.use_intel_amx_backend = layer.weight.size(0) >= 16 and dim_is_supported(
            layer.weight
        )
        if not layer.use_intel_amx_backend:
            return
        import sgl_kernel  # noqa: F401

        weight, packed_scales = torch.ops.sgl_kernel.fp8_linear_prepack_cpu(
            layer.weight, scales, block_size, layer.cpu_w8a16_only
        )
        layer.weight.data = weight
        scale_param = layer.weight_scale_inv if block_size else layer.weight_scale
        scale_param.data = packed_scales
        layer.cpu_fp8_packed = True

    def restore_weights_before_loading(self, layer: Module) -> None:
        if not _is_cpu or not layer.cpu_fp8_packed:
            return

        # Filtered reloads also repack untouched layers, so invert both VNNI layouts.
        weight = layer.weight.data
        if weight.ndim == 4:
            nc, kc, bk, bn = weight.shape
            n, k = nc * bn, kc * bk
            layer.weight.data = (
                weight.view(nc, kc, bk // 4, bn, 4).permute(0, 3, 1, 2, 4).reshape(n, k)
            )
            if self.block_quant:
                scales = layer.weight_scale_inv.data.transpose(1, 2).reshape(n, -1)
                layer.weight_scale_inv.data = scales[
                    :: self.weight_block_size[0]
                ].contiguous()
        else:
            n, k = weight.shape
            full = n // 32 * 32
            rows = (
                weight[:full]
                .view(full // 32, k // 2, 32, 2)
                .transpose(1, 2)
                .reshape(full, k)
            )
            if full != n:
                tail = (
                    weight[full:]
                    .view(k // 2, n - full, 2)
                    .transpose(0, 1)
                    .reshape(n - full, k)
                )
                rows = torch.cat((rows, tail))
            layer.weight.data = rows
        if not self.block_quant:
            layer.weight_scale.data = layer.cpu_weight_scales
            layer.input_scale.data = layer.cpu_input_scales
        layer.cpu_fp8_packed = False

    def _prepare_xpu_weight_scale(self, layer: Module) -> None:
        # A scale is row-wise iff it carries exactly one value per
        # output channel, regardless of shape ([N], [1, N], [N, 1], ...).
        num_channels = sum(layer.logical_widths)
        is_rowwise = layer.weight_scale.numel() == num_channels
        if is_rowwise and (
            layer.weight_scale.shape != (num_channels, 1)
            or not layer.weight_scale.t().is_contiguous()
        ):
            with torch.no_grad():
                layer.weight_scale.set_(
                    layer.weight_scale.data.reshape(num_channels, 1).contiguous()
                )
        self.use_per_token_if_dynamic = is_rowwise

    def process_weights_after_loading(self, layer: Module) -> None:
        if self.block_quant:
            self.process_weights_after_loading_block_quant(layer)
            # Only LinearBase defines this; an MXFP8 ParallelLMHead does not.
            if getattr(layer, "deepgemm_mxfp8_input", False):
                layer.deepgemm_mxfp8_input = self.prepare_deepgemm_mxfp8_input(layer)
        elif (
            _is_cpu
            and self.quant_config.is_checkpoint_fp8_serialized
            and self.quant_config.activation_scheme == "static"
            and layer.weight.size(0) >= 16
            and dim_is_supported(layer.weight)
        ):
            assert _is_cpu_amx_available, (
                "Fp8LinearMethod on CPU requires that CPU has AMX support"
            )
            # Dequant -> Quant with max scale so we can run per tensor.
            weight_scale, weight = requantize_with_max_scale(
                weight=layer.weight.data,
                weight_scale=layer.weight_scale.data,
                logical_widths=layer.logical_widths,
            )
            # Requantized shards share one scale; retain unset slots for fused checkpoints.
            layer.cpu_weight_scales = torch.where(
                layer.weight_scale == torch.finfo(torch.float32).min,
                layer.weight_scale.data,
                weight_scale,
            )
            layer.cpu_input_scales = layer.input_scale.data
            layer.weight.data = weight
            self._pack_cpu_linear(layer, weight_scale, [])
            layer.input_scale.data = layer.input_scale.max()
            return
        else:
            layer.weight = Parameter(layer.weight.data, requires_grad=False)

            # If checkpoint not serialized fp8, quantize the weights.
            if not self.is_checkpoint_fp8_serialized:
                if (
                    self.cutlass_fp8_supported
                    or _is_xpu
                    or self.use_marlin
                    or (_use_aiter and self.use_aiter_fp8_per_token)
                ):
                    # apply per-channel quantization default as
                    # cutlass sgl-kernel and marlin only support per-channel scale
                    qweight, weight_scale = per_token_group_quant_fp8(
                        layer.weight, layer.weight.shape[-1]
                    )
                    weight_scale = weight_scale.t().contiguous()
                    if _use_aiter and self.use_aiter_fp8_per_token:
                        self.use_per_token_if_dynamic = True
                        if use_aiter_bpreshuffle_gemm(qweight.shape[0]):
                            qweight = shuffle_weight(qweight.contiguous(), (16, 16))
                else:
                    # per-tensor quantization
                    qweight, weight_scale = input_to_float8(layer.weight)

                # Update the layer with the new values.
                layer.weight = Parameter(qweight.t(), requires_grad=False)
                layer.weight_scale = Parameter(weight_scale, requires_grad=False)
                layer.input_scale = None

            # If checkpoint is fp8, handle that there are N scales for N
            # shards in a fused module
            else:
                layer.weight_scale = Parameter(
                    layer.weight_scale.data, requires_grad=False
                )
                is_static_activation = (
                    hasattr(self.quant_config, "activation_scheme")
                    and self.quant_config.activation_scheme == "static"
                ) or (
                    hasattr(self.quant_config, "linear_activation_scheme")
                    and self.quant_config.linear_activation_scheme == "static"
                )
                if is_static_activation:
                    layer.input_scale = Parameter(
                        layer.input_scale.data, requires_grad=False
                    )

                # On SM120, per-tensor torch._scaled_mm beats channelwise
                # CUTLASS, but apply_fp8_linear only takes it for static
                # per-tensor activations and 16-aligned N, K (otherwise dynamic
                # activations hit the FP32 fallback and unaligned dims lose the
                # Triton fallback).
                use_sm120_fp8_pertensor = (
                    self.cutlass_fp8_supported
                    and not self.use_marlin
                    and is_static_activation
                    and layer.weight.shape[0] % 16 == 0
                    and layer.weight.shape[1] % 16 == 0
                    and get_device_capability()[0] == 12
                )
                # cutlass sgl-kernel and marlin only support per-channel scale; aiter supports per-channel scale
                if (
                    (self.cutlass_fp8_supported and not use_sm120_fp8_pertensor)
                    or _is_xpu
                    or self.use_marlin
                    or (_use_aiter and self.use_aiter_fp8_per_token)
                ):
                    weight = layer.weight
                    weight_scale = convert_to_channelwise(
                        layer.weight_scale, layer.logical_widths
                    )
                    if _use_aiter and self.use_aiter_fp8_per_token:
                        # Otherwise, by default, aiter only uses per-tensor quantization
                        self.use_per_token_if_dynamic = True
                        # This path quantizes activations dynamically per token, which
                        # is incompatible with a static per-tensor input_scale. Drop it
                        # so apply_fp8_linear (and the fused RMSNorm+quant path) compute
                        # the activation scale per token instead of reusing a stale one.
                        layer.input_scale = None
                        if _is_fp8_fnuz:
                            weight, weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                                weight=weight,
                                weight_scale=weight_scale,
                            )
                        if use_aiter_bpreshuffle_gemm(weight.shape[0]):
                            weight = shuffle_weight(weight.contiguous(), (16, 16))
                else:
                    # Dequant -> Quant with max scale so we can run per tensor.
                    weight = layer.weight
                    weight_scale = layer.weight_scale
                    # If ROCm, normalize the weights and scales to e4m3fnuz
                    if _is_fp8_fnuz:
                        weight, weight_scale, input_scale = (
                            normalize_e4m3fn_to_e4m3fnuz(
                                weight=weight,
                                weight_scale=weight_scale,
                                input_scale=layer.input_scale,
                            )
                        )
                        if input_scale is not None:
                            layer.input_scale = Parameter(
                                input_scale, requires_grad=False
                            )

                    weight_scale, weight = requantize_with_max_scale(
                        weight=weight,
                        weight_scale=weight_scale,
                        logical_widths=layer.logical_widths,
                    )

                # Update layer with new values.
                layer.weight = Parameter(weight.t(), requires_grad=False)
                layer.weight_scale = Parameter(weight_scale, requires_grad=False)
                # input_scale is None when the per-token path above dropped it.
                if is_static_activation and layer.input_scale is not None:
                    layer.input_scale = Parameter(
                        layer.input_scale.max(), requires_grad=False
                    )

            if _is_xpu:
                self._prepare_xpu_weight_scale(layer)

            if _is_cpu:
                assert _is_cpu_amx_available, (
                    "Fp8LinearMethod on CPU requires that CPU has AMX support"
                )
                layer.weight = Parameter(
                    layer.weight.data.t().contiguous(), requires_grad=False
                )
                _amx_process_weight_after_loading(layer, ["weight"])
                return

        # _is_xpu first: other platforms (and tests that build the method with __new__) never read the XPU flag.
        if _is_xpu and self.use_xpu_w8a16:
            prepare_xpu_fp8_w8a16_layer(layer, self.block_quant)

        if self.use_marlin:
            if self.block_quant:
                layer.weight_block_size = self.weight_block_size
            prepare_fp8_layer_for_marlin(layer, not self.block_quant)
            # Activations not quantized for marlin.
            del layer.input_scale

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_marlin:
            return torch.ops.sglang.apply_fp8_marlin_linear(
                input=x,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                workspace=layer.workspace,
                size_n=layer.output_size_per_partition,
                size_k=layer.input_size_per_partition,
                bias=bias,
            )

        if _is_xpu and self.use_xpu_w8a16 and layer.xpu_fp8_w8a16:
            return apply_xpu_fp8_w8a16_linear(layer, x, bias, self.block_quant)

        if _is_hip and self.block_fp8_as_mxfp8 and self.mxfp8_dense_backend.is_gfx95():
            return fp8_hip.apply_dense(self, layer, x, bias)

        mxfp8_view = self.use_mxfp8 or (
            self.block_fp8_as_mxfp8 and layer.block_fp8_mxfp8_ready
        )
        if isinstance(x, Mxfp8SwizzledInput):
            if not mxfp8_view or not (
                self.mxfp8_dense_backend.is_flashinfer_cutlass()
                or self.mxfp8_dense_backend.is_flashinfer_cutedsl()
            ):
                raise ValueError(
                    "Mxfp8SwizzledInput needs a layer with an MXFP8 view on a "
                    "FlashInfer CUTLASS / CuTe-DSL backend"
                )
        elif (
            mxfp8_view
            and isinstance(x, tuple)
            and x[1].dtype == torch.int32
            and not self.mxfp8_dense_backend.is_deep_gemm()
        ):
            # DeepGEMM-packed activation scales; see LinearBase.deepgemm_mxfp8_input.
            return deepgemm_w8a8_mxfp8_linear_with_fallback(
                x[0],
                layer.weight,
                layer.weight_scale_inv_deepgemm,
                input_scale=x[1],
                bias=bias,
            )
        elif self.block_fp8_as_mxfp8 and isinstance(x, tuple):
            # A legacy (q, scale) block-fp8 pair keeps the block kernel.
            mxfp8_view = False
        if mxfp8_view:
            backend = self.mxfp8_dense_backend
            extra_kwargs = {}
            if self.mxfp8_prefill_autotune_min_tokens is not None:
                input_tensor = x[0] if isinstance(x, tuple) else x
                num_tokens = input_tensor.numel() // input_tensor.shape[-1]
                if num_tokens >= self.mxfp8_prefill_autotune_min_tokens:
                    extra_kwargs["pin_tactic"] = batch_invariant_or_deterministic()
            if backend.is_flashinfer_cutlass() or backend.is_flashinfer_cutedsl():
                weight_scale = layer.weight_scale_inv_swizzled
            elif backend.is_flashinfer_trtllm():
                weight_scale = layer.weight_scale_inv_shuffled
            elif backend.is_deep_gemm():
                weight_scale = layer.weight_scale_inv_deepgemm
                extra_kwargs["weight_scale_swizzled"] = layer.weight_scale_inv_swizzled
            elif backend.is_halops():
                # SfAtom-swizzled weight scale prepared at load time; keep the
                # canonical UE8M0 scale as the FlashInfer fallback scale. None
                # means the shape has no SfAtom layout, so the fallback runs.
                weight_scale = layer.weight_scale_inv_halops
                extra_kwargs["weight_scale_fallback"] = layer.weight_scale_inv
            else:
                weight_scale = layer.weight_scale_inv
            if isinstance(x, tuple):
                return self.w8a8_mxfp8_linear(
                    input=x[0],
                    weight=layer.weight,
                    weight_scale=weight_scale,
                    input_scale=x[1],
                    bias=bias,
                    **extra_kwargs,
                )
            out = self.w8a8_mxfp8_linear(
                input=x,
                weight=layer.weight,
                weight_scale=weight_scale,
                input_scale=None,
                bias=bias,
                **extra_kwargs,
            )
            return out

        if use_intel_amx_backend(layer):
            scales = layer.weight_scale_inv if self.block_quant else layer.weight_scale
            block = self.weight_block_size if self.block_quant else []
            return torch.ops.sgl_kernel.fp8_scaled_mm_cpu(
                x,
                layer.weight,
                scales,
                block,
                bias,
                x.dtype,
                True,
                None if self.block_quant else layer.input_scale,
            )

        if self.block_quant:
            if self.use_npu_block_fp8:
                return self.w8a8_block_fp8_linear(
                    input=x,
                    weight=layer.weight,
                    weight_scale=layer.weight_scale_inv,
                    bias=bias,
                )

            if layer.small_m_w8a16 and bias is None and not isinstance(x, tuple):
                small_m_out = fp8_small_m_linear(layer, x)
                if small_m_out is not None:
                    return small_m_out

            cached_weight = getattr(layer, "_block_fp8_bf16_weight", None)
            extra_kwargs = (
                {"weight_bf16": cached_weight} if cached_weight is not None else {}
            )
            # The layer records the gfx942 preshuffle; the weight tensor can be a copy
            # without its attributes (CPU offload), so read the flag from the layer.
            if _use_aiter_gfx942 and getattr(layer, "aiter_bpreshuffled", False):
                extra_kwargs["bpreshuffled"] = True
            if isinstance(x, tuple):
                return self.w8a8_block_fp8_linear(
                    input=x[0],
                    weight=layer.weight,
                    block_size=self.weight_block_size,
                    weight_scale=layer.weight_scale_inv,
                    input_scale=x[1],
                    bias=bias,
                    **extra_kwargs,
                )

            return self.w8a8_block_fp8_linear(
                input=x,
                weight=layer.weight,
                block_size=self.weight_block_size,
                weight_scale=layer.weight_scale_inv,
                input_scale=None,
                bias=bias,
                **extra_kwargs,
            )

        if isinstance(x, tuple):
            # Pre-quantized activation from a fused RMSNorm+FP8 quant kernel:
            # x = (fp8_input, per_tensor_input_scale[, orig_dtype]).
            # apply_fp8_linear detects the fp8 dtype and skips re-quantizing;
            # orig_dtype (when present) sets the GEMM output dtype.
            qx, x_scale = x[0], x[1]
            out_dtype = x[2] if len(x) > 2 else None
            return apply_fp8_linear(
                input=qx,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                input_scale=x_scale,
                bias=bias,
                cutlass_fp8_supported=self.cutlass_fp8_supported,
                use_per_token_if_dynamic=self.use_per_token_if_dynamic,
                pre_quant_output_dtype=out_dtype,
            )

        return apply_fp8_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            input_scale=layer.input_scale,
            bias=bias,
            cutlass_fp8_supported=self.cutlass_fp8_supported,
            use_per_token_if_dynamic=self.use_per_token_if_dynamic,
        )
