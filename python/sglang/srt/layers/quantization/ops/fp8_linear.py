# SPDX-License-Identifier: Apache-2.0
"""Per-tensor, per-channel and per-token FP8 linears."""

from __future__ import annotations

import inspect
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.gemm.fp8_kernel import (
    get_w8a8_channelwise_fp8_config,
    triton_scaled_mm,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    fp8_dtype,
    fp8_max,
    fp8_min,
    per_token_group_quant_fp8,
    scaled_fp8_quant,
    sglang_per_token_quant_fp8,
    static_quant_fp8,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.gpu.quantization.fp8_aiter import (
    _use_aiter_ck,
    use_aiter_bpreshuffle_gemm,
)
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.quantization.ops.fp8_dispatch import (
    cutlass_fp8_supported,
    flashinfer_per_tensor_fp8_supported,
    use_triton_w8a8_fp8_kernel,
)
from sglang.srt.runtime_context import get_exec, get_platform
from sglang.srt.utils import (
    get_bool_env_var,
    get_device_capability,
    is_cuda,
    is_hip,
    is_sail,
    is_xpu,
)
from sglang.srt.utils.common import torch_release
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from sglang.srt.layers.linear import LinearBase

_is_hip = is_hip()
_is_cuda = is_cuda()
_is_xpu = is_xpu()
_sail_channelwise_fp8_linear = None
if is_sail():
    from sglang.srt.hardware_backend.sail.quantization.fp8 import (
        try_channelwise_fp8_linear as _sail_channelwise_fp8_linear,
    )

if _use_aiter_ck:
    import aiter
    from aiter import gemm_a8w8_bpreshuffle

    from sglang.kernels.ops.gemm.smallm_fp8_gfx950 import (
        smallm_fp8_gemm,
        smallm_fp8_gemm_supported,
    )

if _is_cuda:
    from sglang.kernels.ops.gemm import fp8_scaled_mm
    from sglang.srt.utils.patch_torch import register_fake_if_exists

    @register_fake_if_exists("sgl_kernel::fp8_scaled_mm")
    def _fp8_scaled_mm_abstract(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
        # mat_a: [M, K], mat_b: [K, N] or [N, K] depending on callsite layout; output is [M, N].
        M = mat_a.shape[-2]
        N = mat_b.shape[-1]
        return mat_a.new_empty((M, N), dtype=out_dtype)


# Input scaling factors are no longer optional in _scaled_mm starting
# from pytorch 2.5. Allocating a dummy tensor to pass as input_scale
TORCH_DEVICE_IDENTITY = None


def gemm_nt_f8f8bf16_fake(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    C: torch.Tensor,
) -> None:
    return


@register_custom_op(mutates_args=["C"], fake_impl=gemm_nt_f8f8bf16_fake)
def gemm_nt_f8f8bf16(
    A: torch.Tensor,
    As: torch.Tensor,
    B: torch.Tensor,
    Bs: torch.Tensor,
    C: torch.Tensor,
) -> None:
    deep_gemm_wrapper.gemm_nt_f8f8bf16((A, As), (B, Bs), C)


def use_rowwise_torch_scaled_mm():
    if _is_hip:
        # The condition to determine if it is on a platform that supports
        # torch._scaled_mm rowwise feature.
        # The condition is determined once as the operations
        # are time consuming.
        return get_device_capability() >= (9, 4) and torch_release >= (2, 7)
    if _is_xpu:
        # XPU's torch._scaled_mm backend supports rowwise scaling.
        return True
    return False


USE_ROWWISE_TORCH_SCALED_MM = use_rowwise_torch_scaled_mm()


if flashinfer_per_tensor_fp8_supported():
    from flashinfer import bmm_fp8 as _raw_flashinfer_bmm_fp8

    @lru_cache(maxsize=1)
    def _get_flashinfer_bmm_fp8_direct():
        # Bypass FlashInfer's per-call autotuner/validator (~180us) when untuned.
        # "bias" marks FlashInfer >= 0.7.8's 8-arg bmm_fp8_run_with_descriptor ABI.
        try:
            if "bias" not in inspect.signature(_raw_flashinfer_bmm_fp8).parameters:
                return None
            from flashinfer.autotuner import AutoTuner
            from flashinfer.gemm.gemm_base import (
                DEFAULT_WORKSPACE_SIZE,
                gen_gemm_module,
            )
            from flashinfer.utils import _get_stream_cache_buf

            return (
                AutoTuner.get()._has_tune_data,
                gen_gemm_module().build_and_load().bmm_fp8_run_with_descriptor,
                _get_stream_cache_buf,
                DEFAULT_WORKSPACE_SIZE,
            )
        except (ImportError, AttributeError):
            return None

    @register_custom_op(
        op_name="flashinfer_bmm_fp8",
        mutates_args=[],
        fake_impl=lambda q_input, weight, x_scale, weight_scale, out_dtype: (
            q_input.new_empty((q_input.shape[0], weight.shape[1]), dtype=out_dtype)
        ),
    )
    def flashinfer_bmm_fp8(
        q_input: torch.Tensor,  # [M, K] fp8 e4m3
        weight: torch.Tensor,  # [K, N] fp8 e4m3, column-major
        x_scale: torch.Tensor,  # per-tensor scalar
        weight_scale: torch.Tensor,  # per-tensor scalar
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        m, n = q_input.shape[0], weight.shape[1]
        if get_platform().is_sm120:
            k = q_input.shape[1]
            # Both FlashInfer cublasLt entries hardcode ld=K and assume tight
            # row-major [M, K] input, tight column-major [K, N] weight, and
            # scalar CUDA fp32 scales.
            if (
                not q_input.is_cuda
                or not weight.is_cuda
                or not q_input.is_contiguous()
                or (k > 1 and weight.stride(0) != 1)
                or (n > 1 and weight.stride(1) != k)
            ):
                raise ValueError(
                    "flashinfer_bmm_fp8 requires contiguous CUDA [M, K] input and "
                    f"tight column-major [K, N] weight, got strides "
                    f"{tuple(q_input.stride())} and {tuple(weight.stride())}."
                )
            if (
                x_scale.numel() != 1
                or weight_scale.numel() != 1
                or not x_scale.is_cuda
                or not weight_scale.is_cuda
                or x_scale.dtype != torch.float32
                or weight_scale.dtype != torch.float32
            ):
                raise ValueError(
                    "flashinfer_bmm_fp8 requires single-element CUDA float32 scales."
                )
            if m == 0:
                return q_input.new_empty((0, n), dtype=out_dtype)
            direct = _get_flashinfer_bmm_fp8_direct()
            if direct is not None and not direct[0]("fp8_gemm"):
                _, run_desc, get_ws, ws_bytes = direct
                out = q_input.new_empty((1, m, n), dtype=out_dtype)
                ws = get_ws("bmm_fp8_workspace", ws_bytes, q_input.device)
                run_desc(
                    q_input.unsqueeze(0),
                    weight.unsqueeze(0),
                    out,
                    x_scale,
                    weight_scale,
                    ws,
                    None,
                    None,
                )
                return out.view(m, n)
        return _raw_flashinfer_bmm_fp8(
            q_input.unsqueeze(0),
            weight.unsqueeze(0),
            x_scale.reshape(1),
            weight_scale.reshape(1),
            out_dtype,
            backend="cublas",
        ).view(m, n)


def _process_scaled_mm_output(output, input_2d_shape, output_shape):
    if type(output) is tuple and len(output) == 2:
        output = output[0]
    return torch.narrow(output, 0, 0, input_2d_shape[0]).view(*output_shape)


def _apply_fallback_scaled_mm(
    qinput,
    weight,
    x_scale,
    weight_scale,
    input_2d_shape,
    output_shape,
    bias,
    input_dtype,
):
    global TORCH_DEVICE_IDENTITY
    if TORCH_DEVICE_IDENTITY is None:
        TORCH_DEVICE_IDENTITY = torch.ones(1, dtype=torch.float32, device=weight.device)

    output = torch._scaled_mm(
        qinput,
        weight,
        scale_a=TORCH_DEVICE_IDENTITY,
        scale_b=TORCH_DEVICE_IDENTITY,
        out_dtype=torch.float32,
    )

    output = _process_scaled_mm_output(output, input_2d_shape, output_shape)
    # A single scale has no row dimension to trim, regardless of its shape.
    if x_scale.numel() > 1:
        x_scale = torch.narrow(x_scale, 0, 0, input_2d_shape[0])

    output = output * x_scale * weight_scale.t()
    if bias is not None:
        output = output + bias
    return output.to(dtype=input_dtype)


def _triton_scaled_mm_deterministic(
    qinput: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fixed K-reduction and N-tiling FP8 GEMM for batch-invariant outputs."""
    qinput_2d = qinput.view(-1, qinput.shape[-1])
    if not qinput_2d.is_contiguous():
        qinput_2d = qinput_2d.contiguous()
    # Keep K reduction and N tiling fixed so prefill, decode, and cache hits
    # agree across arbitrary batch sizes and orderings. Only the row tile varies.
    m = qinput_2d.shape[0]
    block_m = 16 if m <= 16 else 32 if m < 128 else 128
    return triton_scaled_mm(
        qinput_2d,
        weight,
        x_scale,
        weight_scale,
        output_dtype,
        bias,
        block_size_m=block_m,
        block_size_n=64,
        block_size_k=128,
        use_heuristic=False,
        num_warps=4,
        num_stages=3,
    )


def apply_fp8_linear_deterministic(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Static FP8 linear with one reduction schedule across batch sizes."""
    output_shape = [*input.shape[:-1], weight.shape[1]]
    input_2d = input.reshape(-1, input.shape[-1]).contiguous()
    qinput, x_scale = static_quant_fp8(input_2d, input_scale, repeat_scale=False)
    output = _triton_scaled_mm_deterministic(
        qinput=qinput,
        weight=weight,
        x_scale=x_scale,
        weight_scale=weight_scale,
        output_dtype=input.dtype,
        bias=bias,
    )
    return output.view(*output_shape)


# Measured on SM120: a tuned bmm_fp8 + add beat the bias epilogue by up to 1.6x
# at small M and by 7% at 4096 rows; from 8192 rows on, the epilogue always won.
_FP8_BIAS_EPILOGUE_MIN_ROWS = 8192


def apply_fp8_linear_bmm_flashinfer(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    pre_quant_output_dtype: torch.dtype | None = None,
    use_torch_scaled_mm: bool = False,
) -> torch.Tensor:
    """Per-tensor static FP8 linear, using FlashInfer BMM by default.

    An E4M3 input is already quantized with ``input_scale`` by its producer.  Match
    :func:`apply_fp8_linear`'s generic prequantized-input contract: do not quantize
    its byte codes a second time.  Since FP8 does not carry the producer's
    activation dtype, a prequantized caller must pass it explicitly.
    """
    output_shape = [*input.shape[:-1], weight.shape[1]]
    input_2d = input.view(-1, input.shape[-1])
    if input_2d.dtype == torch.float8_e4m3fn:
        if pre_quant_output_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                "prequantized FP8 FlashInfer BMM requires an explicit "
                "BF16 or FP16 output dtype"
            )
        qinput, x_scale = input_2d, input_scale
        output_dtype = pre_quant_output_dtype
    else:
        qinput, x_scale = static_quant_fp8(input_2d, input_scale, repeat_scale=False)
        output_dtype = input.dtype
    if _is_cuda and is_batch_invariant_mode_enabled():
        output = _triton_scaled_mm_deterministic(
            qinput=qinput,
            weight=weight,
            x_scale=x_scale,
            weight_scale=weight_scale,
            output_dtype=output_dtype,
            bias=bias,
        )
        return output.view(*output_shape)
    fuse_bias = bias is not None and qinput.shape[0] >= _FP8_BIAS_EPILOGUE_MIN_ROWS
    if use_torch_scaled_mm or fuse_bias:
        # Fuse bias for large batches to avoid a separate add.
        output = torch._scaled_mm(
            qinput,
            weight,
            out_dtype=output_dtype,
            scale_a=x_scale,
            scale_b=weight_scale,
            bias=bias if fuse_bias else None,
            use_fast_accum=True,  # bmm_fp8 sets cuBLASLt fast accumulation too
        )
    else:
        output = flashinfer_bmm_fp8(qinput, weight, x_scale, weight_scale, output_dtype)
    if bias is not None and not fuse_bias:
        output = output + bias
    return output.view(*output_shape)


def apply_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    input_scale_ub: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    cutlass_fp8_supported: bool = cutlass_fp8_supported(),
    use_per_token_if_dynamic: bool = False,
    pad_output: bool | None = None,
    compressed_tensor_quant: bool = False,
    pre_quant_output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    # Note: we pad the input because torch._scaled_mm is more performant
    # for matrices with batch dimension > 16.
    # This could change in the future.
    # We also don't pad when using torch.compile,
    # as it breaks with dynamic shapes.
    if pad_output is None:
        pad_output = not cutlass_fp8_supported and not get_bool_env_var(
            "SGLANG_ENABLE_TORCH_COMPILE"
        )
    output_padding = 17 if pad_output else None

    # View input as 2D matrix for fp8 methods
    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[1]]

    # A pre-quantized fp8 activation (e.g. from a fused RMSNorm+quant kernel)
    # carries no original dtype: skip re-quant, reuse its supplied per-tensor
    # or per-token input scale, and emit ``pre_quant_output_dtype`` (the model's
    # activation dtype, propagated by the producer) or bf16 if omitted.
    input_prequantized = input_2d.dtype in (
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
    )
    if input_prequantized:
        output_dtype = pre_quant_output_dtype or torch.bfloat16
    else:
        output_dtype = input.dtype

    channelwise_cutlass = (
        cutlass_fp8_supported and weight_scale.numel() == weight.shape[1]
    )
    cutlass_compatible_b = weight.shape[0] % 16 == 0 and weight.shape[1] % 16 == 0
    use_cutlass_channelwise_gemm = (
        channelwise_cutlass and cutlass_compatible_b and not use_triton_w8a8_fp8_kernel
    )
    native_scalar_a_scale = use_cutlass_channelwise_gemm and (
        get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120
    )

    if input_prequantized:
        assert input_scale is not None and input_scale.numel() in (
            1,
            input_2d.shape[0],
        )
        qinput = input_2d
        if (
            input_scale.numel() == 1
            and channelwise_cutlass
            and not native_scalar_a_scale
        ):
            # Unsupported CUTLASS epilogues require one A scale per row.
            x_scale = input_scale.repeat(input_2d.shape[0]).view(-1, 1)
        else:
            x_scale = input_scale
    elif compressed_tensor_quant:
        # Maybe apply padding to output, see comment in __init__
        num_token_padding = output_padding
        if channelwise_cutlass or (_is_xpu and weight_scale.numel() == weight.shape[1]):
            # On XPU, sgl-kernel-xpu's native quant kernels require output_q
            # to exactly match input's shape; padded output isn't supported.
            num_token_padding = None
        # For static per-tensor activation scales when using inductor compiler,
        # use pure PyTorch ops instead of the opaque sgl_kernel quant kernel.
        # Inductor fuses these with surrounding ops (RMSNorm, residual add),
        # eliminating a separate kernel launch per linear layer.
        # weight_scale shape does not matter here -- it is only used in the
        # GEMM epilogue, not in the activation quant fusion. Only activates when
        # cuda_graph_config[prefill].tc_compiler=inductor; eager PCG and
        # decode both use the faster custom kernel.

        if (
            input_scale is not None
            and input_scale.numel() == 1
            and get_exec().graph.cuda_graph_config.prefill.tc_compiler == "inductor"
        ):
            qinput = (
                (input_2d * input_scale.reciprocal())
                .clamp(min=fp8_min, max=fp8_max)
                .to(fp8_dtype)
            )
            x_scale = input_scale
        else:
            qinput, x_scale = scaled_fp8_quant(
                input_2d,
                input_scale,
                num_token_padding=num_token_padding,
                use_per_token_if_dynamic=use_per_token_if_dynamic,
            )
        if (
            input_scale is not None
            and channelwise_cutlass
            and not native_scalar_a_scale
        ):
            x_scale = input_scale.repeat(input_2d.shape[0]).view(-1, 1)
    else:
        if input_scale is not None:
            assert input_scale.numel() == 1
            qinput, x_scale = static_quant_fp8(
                input_2d,
                input_scale,
                repeat_scale=channelwise_cutlass and not native_scalar_a_scale,
            )
        else:
            # default use per-token quantization if dynamic
            if _is_cuda:
                qinput, x_scale = sglang_per_token_quant_fp8(input_2d)
            else:
                # TODO(kkhuang): temporarily enforce per-tensor activation scaling if weight is per-tensor scaling
                # final solution should be: 1. add support to per-tensor activation scaling.
                # 2. solve the torch.compile error from weight_scale.numel() == 1 and x_scale.numel() > 1 (below line#308)
                if _is_hip and weight_scale.numel() == 1:
                    qinput, x_scale = scaled_fp8_quant(
                        input_2d,
                        input_scale,
                        use_per_token_if_dynamic=use_per_token_if_dynamic,
                    )
                else:
                    qinput, x_scale = per_token_group_quant_fp8(
                        input_2d, group_size=input_2d.shape[1]
                    )
    if _is_cuda and is_batch_invariant_mode_enabled():
        output = _triton_scaled_mm_deterministic(
            qinput=qinput,
            weight=weight,
            x_scale=x_scale,
            weight_scale=weight_scale,
            output_dtype=output_dtype,
            bias=bias,
        )
        return _process_scaled_mm_output(output, input_2d.shape, output_shape)

    if (
        _sail_channelwise_fp8_linear is not None
        and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        and envs.SGLANG_SAIL_DEEPGEMM_DENSE.get()
    ):
        out = _sail_channelwise_fp8_linear(
            qinput,
            x_scale,
            weight,
            weight_scale,
            bias,
            input_2d.shape[0],
            output_shape,
            output_dtype,
            gemm=gemm_nt_f8f8bf16,
        )
        if out is not None:
            return out

    if channelwise_cutlass:
        # A tuned config exists only for shapes where tuned Triton beat the
        # CUTLASS dispatch on this GPU; otherwise this is None and the backend
        # choice below is unchanged. Only shapes that would otherwise go to
        # CUTLASS consult it (the path the offline sweep tuned against).
        # weight is [K, N] here.
        tuned_config = (
            get_w8a8_channelwise_fp8_config(
                N=weight.shape[1], K=weight.shape[0], M=qinput.shape[0]
            )
            if use_cutlass_channelwise_gemm
            else None
        )
        if not use_cutlass_channelwise_gemm:
            # Massage the input to be 2D
            qinput = qinput.view(-1, qinput.shape[-1])
            output = triton_scaled_mm(
                qinput, weight, x_scale, weight_scale, output_dtype, bias
            )
        elif tuned_config is not None:
            qinput = qinput.view(-1, qinput.shape[-1])
            output = triton_scaled_mm(
                qinput,
                weight,
                x_scale,
                weight_scale,
                output_dtype,
                bias,
                block_size_m=tuned_config["BLOCK_SIZE_M"],
                block_size_n=tuned_config["BLOCK_SIZE_N"],
                block_size_k=tuned_config["BLOCK_SIZE_K"],
                use_heuristic=False,
                num_warps=tuned_config["num_warps"],
                num_stages=tuned_config["num_stages"],
            )
        else:
            output = fp8_scaled_mm(
                qinput,
                weight,
                x_scale,
                weight_scale,
                out_dtype=output_dtype,
                bias=bias,
            )
        return output.view(*output_shape)

    # torch.scaled_mm supports per tensor weights + activations only
    # so fallback to naive if per channel or per token
    per_tensor_weights = weight_scale.numel() == 1
    # When the number of token is 1,
    # per-token scale has shape (1, 1), per-tensor scale has shape (1) or ().
    per_tensor_activations = (x_scale.numel() == 1) and x_scale.dim() < 2
    rowwise_scale_layout_supported = not _is_xpu or (
        x_scale.ndim == 2
        and x_scale.shape[1] == 1
        and x_scale.is_contiguous()
        and weight_scale.ndim == 2
        and weight_scale.shape[1] == 1
        and weight_scale.t().is_contiguous()
    )
    if (
        use_per_token_if_dynamic
        and not per_tensor_weights
        and not per_tensor_activations
        and (
            (USE_ROWWISE_TORCH_SCALED_MM and rowwise_scale_layout_supported)
            or _use_aiter_ck
        )
    ):
        # into this sector means use dynamic per-token-per-channel quant
        # per-token scale quant for input matrix, every row(one token) have one scale factor
        # per-channel scale quant for weight matrix, every col(one channel) have one scale factor
        # Must agree with the load-time predicate that decides whether the
        # weight was pre-shuffled; an unshuffled weight through the aiter path
        # (or a shuffled one through torch._scaled_mm) silently returns garbage.
        if use_aiter_bpreshuffle_gemm(weight.shape[1]):
            # gemm_a8w8_bpreshuffle(XQ, WQ, x_scale, w_scale, dtype)
            # XQ -> input tensor, shape = (m, k)
            # WQ -> weight tensor, shape = (n, k), with preshuffe get better perf
            # x_scale -> input scale tensor, shape = (m, 1)
            # w_scale -> weight scale tensor, shape = (n ,1)
            # dtype -> output dtype
            gemm = (
                smallm_fp8_gemm
                if smallm_fp8_gemm_supported(qinput, weight.T, x_scale, output_dtype)
                else gemm_a8w8_bpreshuffle
            )
            output = gemm(
                XQ=qinput,
                WQ=weight.T,
                x_scale=x_scale,
                w_scale=weight_scale,
                dtype=output_dtype,
            )
            if bias is not None:
                output += bias
            return _process_scaled_mm_output(output, input_2d.shape, output_shape)
        else:
            # For now validated on ROCm platform
            # fp8 rowwise scaling in torch._scaled_mm is introduced in
            # https://github.com/pytorch/pytorch/pull/144432 using hipBLASLt
            # and ROCm 6.3, which only exists in torch 2.7 and above.
            # For CUDA platform please validate if the
            # torch._scaled_mm support rowwise scaled GEMM
            # Fused GEMM_DQ Rowwise GEMM
            output = torch._scaled_mm(
                qinput,
                weight,
                out_dtype=output_dtype,
                scale_a=x_scale,
                scale_b=weight_scale.t(),
                bias=bias,
            )
            return _process_scaled_mm_output(output, input_2d.shape, output_shape)

    if per_tensor_weights and per_tensor_activations:
        # Fused GEMM_DQ; _scaled_mm with torch.compile requires len(weight_scale.shape) == len(x_scale.shape)
        if weight_scale.ndim == 0 and x_scale.ndim == 1:
            weight_scale = weight_scale.unsqueeze(0)
        output = torch._scaled_mm(
            qinput,
            weight,
            out_dtype=output_dtype,
            scale_a=x_scale,
            scale_b=weight_scale,
            bias=bias,
        )
        return _process_scaled_mm_output(output, input_2d.shape, output_shape)

    # Fallback for channelwise case, where we use unfused DQ
    # due to limitations with scaled_mm

    # Symmetric quantized GEMM by definition computes the following:
    #   C = (s_x * X) (s_w * W) + bias
    # This is equivalent to dequantizing the weights and activations
    # before applying a GEMM.
    #
    # In order to compute quantized operands, a quantized kernel
    # will rewrite the above like so:
    #   C = s_w * s_x * (X * W) + bias
    #
    # For the scaled_mm fallback case, we break this down, since it
    # does not support s_w being a vector.
    return _apply_fallback_scaled_mm(
        qinput,
        weight,
        x_scale,
        weight_scale,
        input_2d.shape,
        output_shape,
        bias,
        output_dtype,
    )


def apply_fp8_ptpc_linear(
    input: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    input_scale_ub: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    cutlass_fp8_supported: bool = cutlass_fp8_supported(),
    use_per_token_if_dynamic: bool = False,
    pad_output: bool | None = None,
    compressed_tensor_quant: bool = False,
) -> torch.Tensor:
    """FP8 per-token per-channel linear. Only used with the aiter (ROCm) backend."""
    # Handle pre-quantized (fp8_tensor, scale[, bf16]) tuple from fused RMSNorm+Quant.
    # The optional 3rd element is the unquantized bf16 tensor kept for DSA; ignore it.
    if isinstance(input, tuple):
        q_input, x_scale = input[0], input[1]
        q_input = q_input.view(-1, q_input.shape[-1])
        output_shape = [*q_input.shape[:-1], weight.shape[0]]
        output = aiter.gemm_a8w8_bpreshuffle(
            q_input, weight, x_scale, weight_scale, None, torch.bfloat16
        )
        if bias is not None:
            output = output + bias
        return output.view(*output_shape)

    # View input as 2D matrix for fp8 methods
    input_2d = input.view(-1, input.shape[-1])

    # weight is transposed (K, N)
    output_shape = [*input.shape[:-1], weight.shape[1]]

    q_input, x_scale = aiter.per_token_quant_hip(input_2d, quant_dtype=aiter.dtypes.fp8)

    per_tensor_weights = (weight_scale.numel() == 1) and weight_scale.dim() < 2
    per_tensor_activations = (x_scale.numel() == 1) and x_scale.dim() < 2

    if not (per_tensor_weights and per_tensor_activations):
        # weight is in (N, K)
        output_shape = [*input.shape[:-1], weight.shape[0]]

    output = aiter.gemm_a8w8_bpreshuffle(
        q_input, weight, x_scale, weight_scale, None, input.dtype
    )
    if bias is not None:
        output = output + bias
    return output.view(*output_shape)


def validate_fp8_block_shape(
    layer: LinearBase,
    input_size: int,
    output_size: int,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    block_size: list[int],
) -> None:
    """Validate block quantization shapes for tensor parallelism."""

    tp_group = layer.tp_group

    tp_size = tp_group.world_size if tp_group is not None else 1
    block_n, block_k = block_size[0], block_size[1]

    # Required by row parallel
    if (
        tp_size > 1
        and input_size // input_size_per_partition == tp_size
        and input_size_per_partition % block_k != 0
    ):
        raise ValueError(
            f"Weight input_size_per_partition = {input_size_per_partition} "
            f"is not divisible by weight quantization block_k = {block_k}."
        )

    # Required by column parallel or enabling merged weights
    is_tp_split = tp_size > 1 and output_size // sum(output_partition_sizes) == tp_size
    is_merged_gemm = len(output_partition_sizes) > 1
    if is_tp_split or is_merged_gemm:
        sizes_to_check = output_partition_sizes
        if not is_tp_split and is_merged_gemm:
            # In case of merged matrices, we allow the last
            # matrix to not be a multiple of block size
            sizes_to_check = output_partition_sizes[:-1]
        for output_partition_size in sizes_to_check:
            if output_partition_size % block_n != 0:
                raise ValueError(
                    f"Weight output_partition_size = "
                    f"{output_partition_size} is not divisible by "
                    f"weight quantization block_n = {block_n}."
                )
