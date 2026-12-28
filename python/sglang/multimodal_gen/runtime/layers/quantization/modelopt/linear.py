# Adapted from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/quantization/modelopt_quant.py
"""Linear methods for serialized ModelOpt FP8 and NVFP4 diffusion checkpoints."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.multimodal_gen.runtime.layers.linear import LinearMethodBase
from sglang.multimodal_gen.runtime.layers.quantization.modelopt.static_fp8 import (
    StaticFp8LinearMethod,
    _can_use_pertensor_fp8_bmm,
)
from sglang.multimodal_gen.runtime.models.parameter import (
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.weight_attrs import set_weight_attrs
from sglang.srt.layers.quantization.ops.fp8_cast import normalize_e4m3fn_to_e4m3fnuz
from sglang.srt.layers.quantization.ops.fp8_dispatch import cutlass_fp8_supported
from sglang.srt.layers.quantization.ops.nvfp4 import (
    pad_nvfp4_activation_for_cutlass,
    pad_nvfp4_weight,
    slice_nvfp4_output,
)
from sglang.srt.layers.quantization.ops.weights import (
    convert_to_channelwise,
    requantize_with_max_scale,
)
from sglang.srt.layers.utils.common import copy_or_rebind_param
from sglang.srt.utils.common import round_up
from sglang.srt.utils.device import is_flashinfer_available

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.layers.quantization.modelopt.config import (
        ModelOptFp4Config,
        ModelOptFp8Config,
    )

if is_flashinfer_available():
    import flashinfer
else:
    flashinfer = None


@lru_cache(maxsize=1)
def _get_fp4_quantize_op():
    return current_platform.get_modelopt_fp4_quantize_op()


@lru_cache(maxsize=1)
def _get_fp4_gemm_op():
    return current_platform.get_modelopt_fp4_gemm_op()


def _prepare_nvfp4_weight_bytes(
    weight: torch.Tensor, *, swap_weight_nibbles: bool
) -> torch.Tensor:
    """Normalize serialized NVFP4 bytes before padding for the runtime kernel."""
    if not swap_weight_nibbles:
        return weight.contiguous()
    return ((weight >> 4) | (weight << 4)).contiguous()


def _swizzled_nvfp4_scales_to_linear(scales: torch.Tensor) -> torch.Tensor:
    """Convert FlashInfer/CUTLASS-swizzled FP4 scales back to row-major layout."""
    scale_ndim = scales.ndim
    if scale_ndim == 2:
        scales = scales.unsqueeze(0)
    assert scales.ndim == 3

    B, M, K = scales.shape
    M_padded = round_up(M, 128)
    K_padded = round_up(K, 4)
    if M != M_padded or K != K_padded:
        padded = torch.zeros(
            (B, M_padded, K_padded), dtype=scales.dtype, device=scales.device
        )
        padded[:B, :M, :K] = scales
        scales = padded

    linear = scales.reshape(B, M_padded // 128, K_padded // 4, 32, 4, 4)
    linear = linear.permute(0, 1, 4, 3, 2, 5).contiguous()
    linear = linear.reshape(B, M_padded, K_padded)[:, :M, :K]
    return linear.squeeze(0) if scale_ndim == 2 else linear


def _prepare_nvfp4_swiglu_fusion_weights(
    layer: torch.nn.Module,
    weight: torch.Tensor,
    scales: torch.Tensor,
) -> None:
    from sglang.kernels.ops.gemm.nvfp4_gemm_swiglu_nvfp4_quant import (
        interleave_linear_and_gate,
        swizzle_blockscale_2d,
    )

    weight, weights_padding_cols = pad_nvfp4_weight(weight)
    if weights_padding_cols != 0:
        raise ValueError(
            "Fused NVFP4 SwiGLU does not support K-padded weights; "
            f"got weights_padding_cols={weights_padding_cols}."
        )
    if scales.ndim != 2:
        raise ValueError(
            "Fused NVFP4 SwiGLU expects a 2D weight scale, "
            f"got shape={tuple(scales.shape)}."
        )
    if scales.shape[0] != weight.shape[0]:
        raise ValueError(
            "Fused NVFP4 SwiGLU does not support N padding; "
            f"scale rows={scales.shape[0]} vs weight rows={weight.shape[0]}."
        )
    if weight.shape[0] % 128 != 0:
        raise ValueError(
            f"Fused NVFP4 SwiGLU requires FC1 N % 128 == 0, got N={weight.shape[0]}."
        )

    # FLUX.2 stores [gate; up].  The kernel consumes 64-row groups in
    # [up; gate] order and applies SiLU to the gate half.
    gate_weight, up_weight = weight.chunk(2, dim=0)
    weight_swiglu_interleaved = interleave_linear_and_gate(
        torch.cat((up_weight, gate_weight), dim=0), group_size=64, dim=0
    )
    gate_scale, up_scale = scales.chunk(2, dim=0)
    weight_scale_swiglu_interleaved = swizzle_blockscale_2d(
        interleave_linear_and_gate(
            torch.cat((up_scale, gate_scale), dim=0), group_size=64, dim=0
        )
    )
    for name, value in (
        ("weight_swiglu_interleaved", weight_swiglu_interleaved),
        ("weight_scale_swiglu_interleaved", weight_scale_swiglu_interleaved),
    ):
        value = value.detach()
        existing = layer._buffers.get(name)
        if (
            existing is not None
            and existing.shape == value.shape
            and existing.dtype == value.dtype
            and existing.device == value.device
        ):
            existing.copy_(value)
        elif name in layer._buffers:
            layer._buffers[name] = value
        else:
            layer.register_buffer(name, value, persistent=False)
    layer._swiglu_fusion_ready = True


def _linear_nvfp4_scales_to_tma(scales: torch.Tensor) -> torch.Tensor:
    """Convert row-major FP4 scales to the CUTLASS/cuDNN 128x4 TMA layout."""
    scale_ndim = scales.ndim
    if scale_ndim == 2:
        scales = scales.unsqueeze(0)
    assert scales.ndim == 3

    B, M, K = scales.shape
    M_padded = round_up(M, 128)
    K_padded = round_up(K, 4)
    padded = torch.zeros(
        (B, M_padded, K_padded), dtype=scales.dtype, device=scales.device
    )
    padded[:B, :M, :K] = scales
    padded = padded.reshape(B, M_padded // 128, 4, 32, K_padded // 4, 4)
    padded = padded.permute(0, 1, 4, 3, 2, 5).contiguous()
    padded = padded.reshape(B, M_padded, K_padded)
    return padded.squeeze(0) if scale_ndim == 2 else padded


def _rebase_partition_weight_scales(
    scales: torch.Tensor,
    logical_widths: list[int],
    partition_scales: torch.Tensor,
    global_scale: torch.Tensor,
) -> torch.Tensor:
    """Fold per-partition tensorwise scales into row-major block scales."""
    rebased = scales.float().clone()
    offset = 0
    for width, partition_scale in zip(logical_widths, partition_scales, strict=True):
        rebased[offset : offset + width].mul_(partition_scale / global_scale)
        offset += width
    return rebased.to(torch.float8_e4m3fn)


def _dynamic_nvfp4_input_scale(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Compute the reference tensorwise activation scale.

    Row-parallel inputs are feature-sharded, so their maximum must be reduced
    across the TP group before each rank quantizes its local input partition.
    """
    amax = x.abs().amax().float().clamp(min=1e-8)
    if getattr(layer, "input_is_parallel", False) and getattr(layer, "tp_size", 1) > 1:
        amax = layer.tp_group.all_reduce(amax, op=torch.distributed.ReduceOp.MAX)
    return (amax / (6.0 * 448.0)).reshape(1)


def _require_flashinfer():
    if flashinfer is None:
        raise RuntimeError(
            "flashinfer is required for the diffusion NVFP4 FlashInfer path."
        )
    return flashinfer


class ModelOptFp8LinearMethod(LinearMethodBase):
    """Linear method for ModelOpt static FP8 checkpoints."""

    requires_weight_loader_v2 = True

    def __init__(self, quant_config: ModelOptFp8Config):
        self.quant_config = quant_config
        self.cutlass_fp8_supported = cutlass_fp8_supported()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del input_size, output_size
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition

        weight_dtype = (
            torch.float8_e4m3fn
            if self.quant_config.is_checkpoint_fp8_serialized
            else params_dtype
        )
        layer.register_parameter(
            "weight",
            ModelWeightParameter(
                data=torch.empty(
                    output_size_per_partition,
                    input_size_per_partition,
                    dtype=weight_dtype,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            ),
        )

        if self.quant_config.is_checkpoint_fp8_serialized:
            for scale_name in ["weight_scale", "input_scale"]:
                layer.register_parameter(
                    scale_name,
                    PerTensorScaleParameter(
                        data=torch.full(
                            (len(output_partition_sizes),),
                            torch.finfo(torch.float32).min,
                            dtype=torch.float32,
                        ),
                        weight_loader=weight_loader,
                    ),
                )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # ROCm gfx942 (MI300X/MI325X) uses e4m3fnuz as its native fp8 dtype, so
        # scaled_fp8_quant() produces e4m3fnuz activations. ModelOpt checkpoints
        # ship e4m3fn weights. hipBLASLt rejects the resulting e4m3fn x e4m3fnuz
        # torch._scaled_mm with HIPBLAS_STATUS_NOT_SUPPORTED. Reinterpreting the
        # weights as e4m3fnuz and doubling the static scales is numerically
        # identical and keeps the GEMM on the native fp8 path.
        weight = layer.weight
        if is_fp8_fnuz():
            weight, weight_scale, input_scale = normalize_e4m3fn_to_e4m3fnuz(
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                input_scale=layer.input_scale,
            )
            copy_or_rebind_param(layer, "weight_scale", weight_scale)
            if input_scale is not None:
                copy_or_rebind_param(layer, "input_scale", input_scale)

        layer.use_flashinfer_bmm = _can_use_pertensor_fp8_bmm(
            weight, layer.weight_scale, layer.input_scale, layer.logical_widths
        )
        complete_shard_scales = (
            self.cutlass_fp8_supported
            and len(layer.logical_widths) > 1
            and bool(
                torch.all(
                    layer.weight_scale > torch.finfo(torch.float8_e4m3fn).min
                ).item()
            )
        )
        if complete_shard_scales:
            # CUTLASS accepts a scale per output channel. Preserve each
            # checkpoint shard's original FP8 values and scale instead of
            # requantizing all packed shards to the largest scale.
            quantized_weight = weight
            processed_weight_scale = convert_to_channelwise(
                layer.weight_scale, layer.logical_widths
            )
        else:
            processed_weight_scale, quantized_weight = requantize_with_max_scale(
                weight, layer.weight_scale, layer.logical_widths
            )
            if self.cutlass_fp8_supported:
                processed_weight_scale = convert_to_channelwise(
                    processed_weight_scale, layer.logical_widths
                )
        if layer.use_flashinfer_bmm and not quantized_weight.is_contiguous():
            quantized_weight = quantized_weight.contiguous()
        # Preserve the parameter subclass metadata while rebinding to the
        # transposed FP8 view expected by the runtime.
        layer.weight.data = quantized_weight.t().detach()
        layer.weight.requires_grad_(False)
        copy_or_rebind_param(layer, "weight_scale", processed_weight_scale)
        copy_or_rebind_param(layer, "input_scale", layer.input_scale.max())

    apply = StaticFp8LinearMethod.apply


def valid_modelopt_fp8_linear(linear: torch.nn.Module) -> bool:
    """Whether ``linear`` is ModelOpt FP8 with one positive fp32 CUDA input scale."""
    input_scale = getattr(linear, "input_scale", None)
    return (
        isinstance(getattr(linear, "quant_method", None), ModelOptFp8LinearMethod)
        and isinstance(input_scale, torch.Tensor)
        and input_scale.is_cuda
        and input_scale.dtype == torch.float32
        and input_scale.numel() == 1
        and input_scale.is_contiguous()
        and bool(torch.isfinite(input_scale).all().item())
        and bool((input_scale > 0).all().item())
    )


def shared_modelopt_fp8_scale(linears: list[torch.nn.Module]) -> bool:
    """Whether every linear is valid ModelOpt FP8 and they share one input scale."""
    if not all(valid_modelopt_fp8_linear(linear) for linear in linears):
        return False
    reference = linears[0].input_scale
    return all(torch.equal(reference, linear.input_scale) for linear in linears[1:])


class ModelOptFp4LinearMethod(LinearMethodBase):
    """NVFP4 linear method using the selected FP4 GEMM backend."""

    requires_weight_loader_v2 = True

    def __init__(self, quant_config: ModelOptFp4Config):
        # the FlashInfer FP4 kernels this method dispatches to are Blackwell-only.
        # without this the load succeeds and the failure surfaces much later as
        # an opaque CUDA error inside the kernel. an undetectable capability is
        # left alone rather than rejected, so this only ever converts a crash
        # into a message and never blocks a card that would have worked.
        capability = current_platform.get_device_capability()
        min_capability = quant_config.get_min_capability()
        if capability is not None and capability.to_int() < min_capability:
            raise RuntimeError(
                f"NVFP4 checkpoints need compute capability "
                f"{min_capability // 10}.{min_capability % 10} or newer "
                f"(Blackwell); this GPU is {capability.as_version_str()}. "
                f"Load an FP8 or BF16 checkpoint instead."
            )
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del input_size, output_size
        if not self.quant_config.is_checkpoint_nvfp4_serialized:
            raise ValueError(
                "NVFP4 quantization was selected, "
                " dynamic quantization is not supported."
            )
        if input_size_per_partition % 16 != 0:
            raise ValueError(
                f"Unsupported model when input features size is {input_size_per_partition}, not multiple of 16, for NVFP4 quantization."
            )

        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        layer.logical_widths = output_partition_sizes

        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition

        weight_dtype = (
            torch.float8_e4m3fn
            if self.quant_config.is_checkpoint_nvfp4_serialized
            else params_dtype
        )

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        input_scale = PerTensorScaleParameter(
            data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
            weight_loader=weight_loader,
        )
        set_weight_attrs(input_scale, {"missing_param_init": "ones"})
        layer.register_parameter("input_scale", input_scale)

        weight_scale_2 = PerTensorScaleParameter(
            data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
            weight_loader=weight_loader,
        )
        set_weight_attrs(weight_scale_2, {"missing_param_init": "ones"})
        layer.register_parameter("weight_scale_2", weight_scale_2)

        serialized_scale_layout = getattr(
            self.quant_config, "checkpoint_weight_scale_layout", "linear"
        )
        scale_weight_loader = weight_loader
        held_scale_layout = serialized_scale_layout
        if serialized_scale_layout == "swizzled" and weight_loader is not None:

            def scale_weight_loader(param, loaded_weight, *args, **kwargs):
                return weight_loader(
                    param,
                    _swizzled_nvfp4_scales_to_linear(loaded_weight),
                    *args,
                    **kwargs,
                )

            held_scale_layout = "linear"

        weight_scale = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // self.quant_config.group_size,
                dtype=weight_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=scale_weight_loader,
        )
        set_weight_attrs(
            weight_scale,
            {
                "missing_param_init": "ones",
                "nvfp4_scale_layout": held_scale_layout,
            },
        )
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        _, weight_scale_2 = self._process_global_scales(layer)
        scales = self._logical_weight_scales(layer)
        # Packed projections may carry one tensorwise decode scale per logical
        # partition. Fold each relative factor into its block scales so the
        # backend can consume one common global scale.
        if layer.weight_scale_2.numel() > 1:
            scales = _rebase_partition_weight_scales(
                scales, layer.logical_widths, layer.weight_scale_2, weight_scale_2
            )
        self._process_backend_weights(layer, scales)

    def _process_global_scales(
        self, layer: torch.nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bind the common tensorwise scales; return ``(input, weight)`` globals."""
        input_scale_2 = layer.input_scale.max().to(torch.float32)
        weight_scale_2 = layer.weight_scale_2.max().to(torch.float32)

        copy_or_rebind_param(
            layer, "alpha", (input_scale_2 * weight_scale_2).to(torch.float32)
        )
        copy_or_rebind_param(
            layer, "input_scale_inv", (1 / input_scale_2).to(torch.float32)
        )

        layer.output_size_per_partition = layer.weight.shape[0]
        return input_scale_2, weight_scale_2

    def _logical_weight_scales(self, layer: torch.nn.Module) -> torch.Tensor:
        """Return the loaded block scales in row-major ``[N, K / group]`` layout."""
        scales = layer.weight_scale
        # ``create_weights`` normalizes swizzled scales in the weight loader, so
        # trust the layout the parameter reports rather than the serialized one.
        if (
            getattr(
                scales,
                "nvfp4_scale_layout",
                getattr(self.quant_config, "checkpoint_weight_scale_layout", "linear"),
            )
            == "swizzled"
        ):
            scales = _swizzled_nvfp4_scales_to_linear(scales)
        return scales

    def _process_backend_weights(
        self, layer: torch.nn.Module, scales: torch.Tensor
    ) -> None:
        """Convert weights and row-major scales to the selected GEMM layout."""
        w_swapped = _prepare_nvfp4_weight_bytes(
            layer.weight.data,
            swap_weight_nibbles=getattr(
                self.quant_config, "swap_weight_nibbles", False
            ),
        )
        if getattr(layer, "_interleave_for_swiglu_fusion", False):
            # The regular GEMM path swizzles this tensor below.  The fused
            # GEMM+SwiGLU epilogue needs the logical row order so gate/up rows
            # can first be paired and then swizzled as one matrix.
            _prepare_nvfp4_swiglu_fusion_weights(
                layer, w_swapped, scales.detach().clone()
            )

        flashinfer_backend = getattr(layer, "fp4_gemm_backend", None)
        if flashinfer_backend is None:
            _, flashinfer_backend = _get_fp4_gemm_op()
        if flashinfer_backend == "trtllm":
            flashinfer_ops = _require_flashinfer()

            weight, _ = pad_nvfp4_weight(w_swapped, n_alignment=128, k_alignment=0)
            if scales.shape[0] != weight.shape[0]:
                pad_n = weight.shape[0] - scales.shape[0]
                scales = torch.nn.functional.pad(scales, (0, 0, 0, pad_n))

            scale_k = scales.shape[1]
            weights_padding_cols = 0
            if scale_k % 4 != 0:
                padded_scale_k = round_up(scale_k, 4)
                pad_scale_k = padded_scale_k - scale_k
                scales = torch.nn.functional.pad(scales, (0, pad_scale_k, 0, 0))
                pad_weight_k = pad_scale_k * 8
                weight = torch.nn.functional.pad(weight, (0, pad_weight_k, 0, 0))
                weights_padding_cols = pad_weight_k

            epilogue_tile_m = 128
            shuffled_scale_shape = scales.shape
            if not weight.is_cuda:
                weight = weight.cuda()
            if scales.device != weight.device:
                scales = scales.to(device=weight.device)
            weight = flashinfer_ops.shuffle_matrix_a(
                weight.view(torch.uint8), epilogue_tile_m
            )
            scales = (
                flashinfer_ops.shuffle_matrix_sf_a(
                    scales.view(torch.uint8), epilogue_tile_m
                )
                .reshape(shuffled_scale_shape)
                .view(torch.float8_e4m3fn)
            )

            layer.weights_padding_cols = weights_padding_cols
            copy_or_rebind_param(layer, "weight", weight)
            copy_or_rebind_param(layer, "weight_scale_interleaved", scales)
            return
        weight, weights_padding_cols = pad_nvfp4_weight(w_swapped)
        layer.weights_padding_cols = weights_padding_cols
        copy_or_rebind_param(layer, "weight", weight)

        scale_ndim = scales.ndim
        if scale_ndim == 2:
            scales = scales.unsqueeze(0)
        assert scales.ndim == 3
        B, M, K = scales.shape
        M_padded = round_up(M, 128)
        K_padded = round_up(K, 4)
        padded_scales = torch.zeros((B, M_padded, K_padded), dtype=scales.dtype)
        padded_scales[:B, :M, :K] = scales

        # Every FP4 GEMM reachable here reads block scales in the 128x4 TMA layout;
        # trtllm, the one backend wanting its own shuffled layout, returned above.
        padded_scales = padded_scales.reshape(
            B, M_padded // 128, 4, 32, K_padded // 4, 4
        )
        padded_scales = padded_scales.permute(0, 1, 4, 3, 2, 5)

        padded_scales = padded_scales.contiguous().cuda()
        padded_scales = (
            padded_scales.reshape(M_padded, K_padded)
            if scale_ndim == 2
            else padded_scales.reshape(B, M_padded, K_padded)
        )
        copy_or_rebind_param(layer, "weight_scale_interleaved", padded_scales)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output_size = layer.output_size_per_partition
        alpha = None
        if getattr(layer, "_accepts_prequantized_fp4", False) and isinstance(x, tuple):
            x_fp4, x_scale_interleaved = x
            output_dtype = layer.params_dtype
            output_shape = [x_fp4.shape[0], output_size]
        else:
            if isinstance(x, tuple):
                raise TypeError(
                    "Prequantized NVFP4 input requires the linear layer to opt in."
                )
            output_dtype = x.dtype
            input_shape = x.shape
            x = x.view(-1, input_shape[-1])
            output_shape = list(input_shape[:-1]) + [output_size]

            fp4_quantize = _get_fp4_quantize_op()
            if fp4_quantize is None:
                raise RuntimeError(
                    "No FP4 quantization kernel available. Install flashinfer."
                )

            input_scale_inv = layer.input_scale_inv
            if self.quant_config.dynamic_input_scale:
                input_scale = _dynamic_nvfp4_input_scale(layer, x)
                input_scale_inv = 1.0 / input_scale
                alpha = input_scale * layer.weight_scale_2.max().to(torch.float32)
            x_fp4, x_scale_interleaved = fp4_quantize(x, input_scale_inv)
        out = apply_nvfp4_gemm_prequantized(
            layer, x_fp4, x_scale_interleaved, output_dtype, bias, alpha=alpha
        )
        return out.view(*output_shape)


def apply_nvfp4_gemm_prequantized(
    layer: torch.nn.Module,
    x_fp4: torch.Tensor,
    x_scale_interleaved: torch.Tensor,
    output_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    alpha: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a ModelOpt NVFP4 GEMM from already packed activations and scales."""
    weights_padding_cols = getattr(layer, "weights_padding_cols", 0)
    x_fp4 = pad_nvfp4_activation_for_cutlass(x_fp4, weights_padding_cols)

    w = layer.weight
    w_scale_interleaved = layer.weight_scale_interleaved
    if x_scale_interleaved.dtype == torch.uint8:
        x_scale_interleaved = x_scale_interleaved.view(torch.float8_e4m3fn)
    if w_scale_interleaved.dtype == torch.uint8:
        w_scale_interleaved = w_scale_interleaved.view(torch.float8_e4m3fn)

    fp4_gemm, flashinfer_backend = _get_fp4_gemm_op()
    flashinfer_backend = getattr(layer, "fp4_gemm_backend", flashinfer_backend)
    if fp4_gemm is None:
        raise RuntimeError("No FP4 GEMM kernel available. Install flashinfer.")
    out = fp4_gemm(
        x_fp4,
        w.T,
        x_scale_interleaved,
        w_scale_interleaved.T,
        layer.alpha if alpha is None else alpha,
        output_dtype,
        backend=flashinfer_backend,
    )
    out = slice_nvfp4_output(out, layer.output_size_per_partition)
    if bias is None:
        return out

    # Wan A14B's large output projections spend a separate pass on the bias.
    if (
        not torch.compiler.is_compiling()
        and out.is_cuda
        and out.ndim == 2
        and out.shape[1] == 5120
        and out.shape[0] >= 4096
        and torch.cuda.get_device_capability(out.device) == (10, 3)
    ):
        from sglang.kernels.ops.diffusion import add_projection_bias

        return add_projection_bias(out, bias)
    return out + bias


def apply_nvfp4_gemm_swiglu_quant(
    linear_in: torch.nn.Module,
    linear_out: torch.nn.Module,
    x: torch.Tensor,
) -> torch.Tensor:
    """Run FLUX.2 FC1 GEMM + SwiGLU + FC2-input NVFP4 quantization."""
    if not getattr(linear_in, "_swiglu_fusion_ready", False):
        raise RuntimeError("NVFP4 SwiGLU weights were not prepared for fusion.")
    if not getattr(linear_out, "_accepts_prequantized_fp4", False):
        raise RuntimeError("NVFP4 output projection did not opt into packed input.")

    fp4_quantize = _get_fp4_quantize_op()
    if fp4_quantize is None:
        raise RuntimeError("No FP4 quantization kernel available. Install flashinfer.")

    from sglang.kernels.ops.gemm.nvfp4_gemm_swiglu_nvfp4_quant import (
        nvfp4_gemm_swiglu_nvfp4_quant,
    )

    input_shape = x.shape
    x_2d = x.view(-1, input_shape[-1])
    x_fp4, x_scale_interleaved = fp4_quantize(x_2d, linear_in.input_scale_inv)
    if x_scale_interleaved.dtype == torch.uint8:
        x_scale_interleaved = x_scale_interleaved.view(torch.float8_e4m3fn)

    out_fp4, out_scale_interleaved = nvfp4_gemm_swiglu_nvfp4_quant(
        x_fp4,
        x_scale_interleaved,
        linear_in.weight_swiglu_interleaved,
        linear_in.weight_scale_swiglu_interleaved,
        linear_in.alpha,
        linear_out.input_scale_inv,
        enable_pdl=True,
    )
    out, _ = linear_out((out_fp4, out_scale_interleaved))
    return out.view(*input_shape[:-1], out.shape[-1])
