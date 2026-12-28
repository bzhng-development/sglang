# SPDX-License-Identifier: Apache-2.0
"""Block-FP8 and MXFP8 linear kernels, one function per backend."""

from __future__ import annotations

import logging
from functools import lru_cache

import torch

from sglang.kernels.ops.gemm.fp8_kernel import (
    w8a8_block_fp8_matmul_deepgemm,
    w8a8_block_fp8_matmul_triton,
)
from sglang.kernels.ops.gemm.hopper_fp8_block_gemv import (
    hopper_fp8_block_gemv,
    use_hopper_fp8_block_gemv,
    use_hopper_fp8_block_gemv_side,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    dequant_group_fp8_to_bf16,
    per_token_group_quant_fp8,
    sglang_per_token_group_quant_fp8,
    sglang_per_token_group_quant_fp8_row_padded,
)
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import (
    ceil_align,
    ceil_div,
    get_device_capability,
    is_cuda,
    is_flashinfer_available,
    is_gfx942_supported,
    is_musa,
    is_sail,
)
from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)

_is_gfx942_supported = is_gfx942_supported()
_is_musa = is_musa()
_is_sail = is_sail()

if is_cuda():
    from sglang.kernels.ops.gemm.fp8_blockwise_gemm import fp8_blockwise_scaled_mm


def _fake_flashinfer_mxfp8_quantize(
    input: torch.Tensor,
    _is_sf_swizzled_layout: bool = True,
    alignment: int = 32,
    backend: str = "cute-dsl",
    batch_invariant: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = input.numel() // input.shape[-1]
    k_aligned = ((input.shape[-1] + alignment - 1) // alignment) * alignment
    q_input = input.new_empty((m, k_aligned), dtype=torch.float8_e4m3fn)
    sf_columns = k_aligned // 32
    if _is_sf_swizzled_layout:
        padded_rows = ((m + 127) // 128) * 128
        padded_sf_columns = ((sf_columns + 3) // 4) * 4
        scale_size = padded_rows * padded_sf_columns
    else:
        scale_size = m * sf_columns
    scale = input.new_empty((scale_size,), dtype=torch.uint8)
    return q_input, scale


if get_platform().is_blackwell and is_flashinfer_available():
    from flashinfer import SfLayout
    from flashinfer import mm_mxfp8 as _raw_flashinfer_mm_mxfp8
    from flashinfer import mxfp8_quantize as _raw_flashinfer_mxfp8_quantize
    from flashinfer.gemm import gemm_fp8_nt_groupwise as _raw_gemm_fp8_nt_groupwise

    from sglang.srt.layers.quantization.ops.mxfp8_dispatch_cache import (
        maybe_cache_mxfp8_dispatch,
    )

    _flashinfer_mm_mxfp8_impl = maybe_cache_mxfp8_dispatch(_raw_flashinfer_mm_mxfp8)

    @lru_cache(maxsize=1)
    def _get_flashinfer_groupwise_backend() -> str:
        # fp8_dispatch imports this module.
        from sglang.srt.layers.quantization.ops.fp8_dispatch import (
            get_fp8_gemm_runner_backend,
        )

        if get_fp8_gemm_runner_backend().is_flashinfer_cutlass():
            return "cutlass"
        if get_fp8_gemm_runner_backend().is_flashinfer_trtllm():
            return "trtllm"

        major, minor = get_device_capability()
        # SM120/121: CUTLASS only.
        # SM100/103: TRTLLM, see _trtllm_block_fp8_prefers_cutlass for CUTLASS.
        if major >= 12:
            return "cutlass"
        return "trtllm"

    # Wrap gemm_fp8_nt_groupwise as a custom op so torch.compile does not trace
    # into flashinfer's JIT compilation code (pathlib/cubin_loader ops).
    @register_custom_op(
        op_name="flashinfer_gemm_fp8_nt_groupwise",
        mutates_args=[],
        fake_impl=lambda q_input, weight, x_scale, weight_scale, out_dtype, backend: (
            q_input.new_empty((q_input.shape[0], weight.shape[0]), dtype=out_dtype)
        ),
    )
    def gemm_fp8_nt_groupwise(
        q_input: torch.Tensor,
        weight: torch.Tensor,
        x_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        out_dtype: torch.dtype,
        backend: str,
    ) -> torch.Tensor:
        if backend == "cutlass":
            # FlashInfer CUTLASS groupwise kernel requires contiguous scale tensors
            x_scale = x_scale.contiguous()
            weight_scale = weight_scale.contiguous()
            return _raw_gemm_fp8_nt_groupwise(
                q_input,
                weight,
                x_scale,
                weight_scale,
                out_dtype=out_dtype,
                backend="cutlass",
                scale_major_mode="MN",
            )
        return _raw_gemm_fp8_nt_groupwise(
            q_input,
            weight,
            x_scale,
            weight_scale,
            out_dtype=out_dtype,
            backend=backend,
        )

    # Wrap MXFP8 ops as custom ops so torch.compile does not trace into
    # flashinfer's JIT compilation path (filesystem checks/cubin loader).
    @register_custom_op(
        op_name="flashinfer_mxfp8_quantize",
        mutates_args=[],
        fake_impl=_fake_flashinfer_mxfp8_quantize,
    )
    def flashinfer_mxfp8_quantize(
        input: torch.Tensor,
        is_sf_swizzled_layout: bool = True,
        alignment: int = 32,
        backend: str = "cute-dsl",
        batch_invariant: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """FlashInfer's MXFP8 quantizer. ``batch_invariant`` runs its batch-invariant
        kernel in place of ``backend``; pass ``use_flashinfer_bi_quantizers(input.device)``."""
        return _raw_flashinfer_mxfp8_quantize(
            input,
            is_sf_swizzled_layout=is_sf_swizzled_layout,
            alignment=alignment,
            # FlashInfer's batch-invariant kernel takes the "auto" backend only.
            backend="auto" if batch_invariant else backend,
            sf_swizzle_layout=(
                SfLayout.layout_128x4
                if is_sf_swizzled_layout
                else SfLayout.layout_linear
            ),
            batch_invariant=batch_invariant,
        )

    @register_custom_op(
        op_name="flashinfer_mm_mxfp8",
        mutates_args=[],
        fake_impl=lambda q_input, weight_t, x_scale_u8, weight_scale_t, out_dtype, use_8x4_sf_layout=False, backend="auto", batch_invariant=False: (
            q_input.new_empty((q_input.shape[0], weight_t.shape[1]), dtype=out_dtype)
        ),
    )
    def flashinfer_mm_mxfp8(
        q_input: torch.Tensor,
        weight_t: torch.Tensor,
        x_scale_u8: torch.Tensor,
        weight_scale_t: torch.Tensor,
        out_dtype: torch.dtype,
        use_8x4_sf_layout: bool = False,
        backend: str = "auto",
        batch_invariant: bool = False,
    ) -> torch.Tensor:
        if batch_invariant:
            # FlashInfer's batch-invariant MXFP8 kernel replaces the backends and
            # the autotuner; the dispatch cache only memoizes cute-dsl checks.
            return _raw_flashinfer_mm_mxfp8(
                q_input,
                weight_t,
                x_scale_u8,
                weight_scale_t,
                out_dtype=out_dtype,
                use_8x4_sf_layout=use_8x4_sf_layout,
                backend=backend,
                batch_invariant=True,
            )
        return _flashinfer_mm_mxfp8_impl(
            q_input,
            weight_t,
            x_scale_u8,
            weight_scale_t,
            out_dtype=out_dtype,
            use_8x4_sf_layout=use_8x4_sf_layout,
            backend=backend,
        )


_HAS_FLASHINFER_SM90_SWAPAB = False
if get_platform().is_sm90 and is_flashinfer_available():
    # FlashInfer SM90 DeepGEMM with automatic swapAB optimization for small M
    try:
        from flashinfer.gemm import fp8_blockscale_gemm_sm90

        _HAS_FLASHINFER_SM90_SWAPAB = True
    except ImportError:
        pass


def torch_w8a8_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: list[int],
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run block-FP8 linear with Torch's scaled_mm implementation."""
    if not isinstance(block_size, (list, tuple)) or len(block_size) != 2:
        raise ValueError(
            f"XPU block-FP8 scaled_mm expects a two-dimensional weight_block_size, "
            f"but got {block_size}"
        )
    block_n, block_k = block_size
    if block_k != 128 or block_n not in (1, 128):
        raise ValueError(
            "XPU block-FP8 scaled_mm supports weight_block_size [1, 128] or "
            f"[128, 128], but got {block_size}"
        )

    scale_b_recipe = (
        torch.nn.functional.ScalingType.BlockWise1x128
        if block_n == 1
        else torch.nn.functional.ScalingType.BlockWise128x128
    )
    input_2d = input.reshape(-1, input.shape[-1])
    if input_scale is None:
        q_input, activation_scale = per_token_group_quant_fp8(input_2d, block_k)
    else:
        q_input = input_2d
        activation_scale = input_scale.reshape(-1, input_scale.shape[-1])

    if q_input.stride(-1) != 1:
        q_input = q_input.contiguous()
    if weight.stride(-1) != 1:
        weight = weight.contiguous()
    weight_t = weight.t()
    scale_b = weight_scale if block_n == 1 else weight_scale.t()
    output = torch.nn.functional.scaled_mm(
        q_input,
        weight_t,
        activation_scale,
        torch.nn.functional.ScalingType.BlockWise1x128,
        scale_b,
        scale_b_recipe,
        bias=bias,
        output_dtype=torch.bfloat16 if input_scale is not None else input.dtype,
    )
    return output.view(*input.shape[:-1], weight.shape[0])


def deepgemm_w8a8_mxfp8_linear_with_fallback(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    weight_scale_swizzled: torch.Tensor | None = None,
) -> torch.Tensor:
    from sglang.kernels.ops.gemm.fp8_kernel import w8a8_mxfp8_matmul_deepgemm
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    pre_quantized = input_scale is not None
    output_dtype = torch.bfloat16 if pre_quantized else input.dtype

    shape_supported = weight.shape[0] % 64 == 0 and weight.shape[1] % 128 == 0
    dtype_supported = output_dtype == torch.bfloat16

    if not (shape_supported and dtype_supported):
        if pre_quantized:
            raise ValueError(
                "Pre-quantized DeepGEMM input requires N % 64 == 0 and K % 128 == 0; "
                "its packed scales cannot be used by the FlashInfer fallback."
            )
        if weight_scale_swizzled is None:
            raise RuntimeError(
                f"DeepGEMM cannot serve this MXFP8 GEMM ({shape_supported=}, "
                f"{dtype_supported=}) and no FlashInfer fallback scale was prepared "
                "for this layer. Re-run with --fp8-gemm-backend=flashinfer_cutlass."
            )
        return flashinfer_mxfp8_blockscaled_linear(
            input=input,
            weight=weight,
            weight_scale=weight_scale_swizzled,
            input_scale=input_scale,
            bias=bias,
        )

    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]

    if pre_quantized:
        m, k = input_2d.shape
        if not (
            deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
            and input.ndim == 2
            and input.is_contiguous()
            and input.dtype == torch.float8_e4m3fn
            and input_scale.dtype == torch.int32
            and input_scale.device == input.device
            and input_scale.shape == (m, k // 128)
            and input_scale.stride() == (1, ceil_align(m, 4))
            and k == weight.shape[1]
        ):
            raise ValueError(
                "Expected 2D contiguous FP8 input with packed, MN-major, "
                "TMA-aligned UE8M0 scales for DeepGEMM MXFP8."
            )
        q_input, x_scale = input_2d, input_scale
    else:
        q_input, x_scale = sglang_per_token_group_quant_fp8(
            input_2d,
            32,
            column_major_scales=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            scale_tma_aligned=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
        )

    # weight_scale format is set per-backend by _process_mxfp8_linear_weight_scale
    # (int32 packed TMA-aligned on Blackwell, float32 on Hopper); NOT uint8 — Triton form is routed to the fallback above.

    output = w8a8_mxfp8_matmul_deepgemm(
        q_input, weight, x_scale, weight_scale, output_dtype=output_dtype
    )
    if bias is not None:
        output += bias
    return output.to(dtype=output_dtype).view(*output_shape)


def _trtllm_block_fp8_prefers_cutlass(m: int, n: int, k: int) -> bool:
    """Whether a block-FP8 GEMM routed to FlashInfer's TRT-LLM groupwise kernel
    should run its CUTLASS groupwise kernel instead (same FP32 scales): TRT-LLM
    has no tactic for K % 256 != 0, and above m * n = 2^20 CUTLASS was never
    slower on B200. K < 256 stays on the caller's Triton fallback."""
    return k >= 256 and (k % 256 != 0 or m * n > (1 << 20))


def flashinfer_gemm_w8a8_block_fp8_linear_with_fallback(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: list[int],
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    input_2d = input.view(-1, input.shape[-1])
    backend = _get_flashinfer_groupwise_backend()
    # A pre-quantized input is the fp8 per-token-group q and its fp32
    # (m, k // block_k) scales, row- or column-major, and gives bf16 like the
    # other backends that accept one.
    out_dtype = torch.bfloat16 if input_scale is not None else input_2d.dtype
    if (
        backend == "trtllm"
        and out_dtype == torch.bfloat16
        and weight.shape[0] % block_size[0] == 0
        and _trtllm_block_fp8_prefers_cutlass(
            input_2d.shape[0], weight.shape[0], input_2d.shape[1]
        )
    ):
        # Decided per call, so each CUDA graph batch size gets its own kernel.
        backend = "cutlass"
    # Fall back to triton for non-supported formats.
    # TODO: Check if flashinfer supports other output dtypes besides bf16.
    if backend == "trtllm" and (
        input_2d.shape[1] % 256 != 0 or out_dtype != torch.bfloat16
    ):
        return triton_w8a8_block_fp8_linear(
            input,
            weight,
            block_size,
            weight_scale,
            # Triton reads its scales row-major.
            None if input_scale is None else input_scale.contiguous(),
            bias,
        )

    output_shape = [*input.shape[:-1], weight.shape[0]]
    num_tokens = input_2d.shape[0]
    # FlashInfer runs CUTLASS M <= 32 on a small-batch kernel that takes any M;
    # the SM100 kernel above it rejects M % 4 != 0 (e.g. M = 1025).
    row_alignment = 4 if num_tokens > 32 else 1

    # TRTLLM uses the existing SGLang column-major scale layout.
    # CUTLASS with scale_major_mode="MN" expects (k//block_k, m).
    if input_scale is None:
        if backend == "cutlass":
            # Column-major scales: the transpose is the (k//block_k, m) layout.
            q_input, x_scale = sglang_per_token_group_quant_fp8_row_padded(
                input_2d, block_size[1], row_alignment=row_alignment
            )
            x_scale = x_scale.t()
        else:
            q_input, x_scale = sglang_per_token_group_quant_fp8(
                input_2d, block_size[1], column_major_scales=True
            )
    else:
        assert input.dtype == torch.float8_e4m3fn, (
            f"pre-quantized input must be float8_e4m3fn, got {input.dtype}"
        )
        expected = (num_tokens, input_2d.shape[1] // block_size[1])
        assert input_scale.shape == expected, (
            f"pre-quantized input scales must be {expected}, "
            f"got {tuple(input_scale.shape)}"
        )
        if backend == "trtllm":
            q_input = input_2d
            x_scale = input_scale.t().contiguous().t()
        else:
            # One copy, straight into the (k // block_k, m) layout CUTLASS reads.
            q_input, x_scale = input_2d, input_scale.t()
            row_pad = ceil_align(num_tokens, row_alignment) - num_tokens
            if row_pad:
                q_input = torch.nn.functional.pad(q_input, (0, 0, 0, row_pad))
                x_scale = torch.nn.functional.pad(x_scale, (0, row_pad), value=1.0)
            else:
                x_scale = x_scale.contiguous()
    if backend == "cutlass":
        block_n, block_k = block_size
        m, k = q_input.shape
        n = weight.shape[0]
        expected_x_scale_shape = (k // block_k, m)
        expected_weight_scale_shape = (k // block_k, n // block_n)
        if weight_scale.shape == (n // block_n, k // block_k):
            weight_scale = weight_scale.transpose(-1, -2).contiguous()
        assert x_scale.shape == expected_x_scale_shape, (
            "FlashInfer CUTLASS groupwise FP8 expects A scale layout "
            f"(k//block_k, m) for scale_major_mode='MN', got {tuple(x_scale.shape)}; "
            f"expected {expected_x_scale_shape}. "
            f"strides={x_scale.stride()} is_contiguous={x_scale.is_contiguous()} "
            f"m={m} n={n} k={k} block_size={block_size}"
        )
        assert weight_scale.shape == expected_weight_scale_shape, (
            "FlashInfer CUTLASS groupwise FP8 expects B scale layout "
            f"(k//block_k, n//block_n) for scale_major_mode='MN', got {tuple(weight_scale.shape)}; "
            f"expected {expected_weight_scale_shape}. "
            f"strides={weight_scale.stride()} is_contiguous={weight_scale.is_contiguous()} "
            f"m={m} n={n} k={k} block_size={block_size}"
        )
        assert x_scale.dtype == torch.float32, (
            "FlashInfer CUTLASS groupwise FP8 expects x_scale dtype float32, "
            f"got {x_scale.dtype}."
        )
        assert weight_scale.dtype == torch.float32, (
            "FlashInfer CUTLASS groupwise FP8 expects weight_scale dtype float32, "
            f"got {weight_scale.dtype}."
        )
    # TRTLLM path continues using the original quantized scale layout.
    output = gemm_fp8_nt_groupwise(
        q_input,
        weight,
        x_scale,
        weight_scale,
        out_dtype=out_dtype,
        backend=backend,
    )

    if bias is not None:
        output += bias

    return output[:num_tokens].to(dtype=out_dtype).view(*output_shape)


def flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: list[int],
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    FlashInfer DeepGEMM backend for SM90 (Hopper) with swapAB optimization.

    Uses flashinfer.gemm.fp8_blockscale_gemm_sm90 which automatically selects
    the swapAB kernel for small M dimensions (M < 32) for better performance
    during decoding/low batch size scenarios.

    For SM90 (Hopper), this uses the DeepGEMM JIT with automatic swapAB selection.
    """
    # fp8_blockscale_gemm_sm90 quantizes the activation itself and takes no static
    # per-tensor input scale, and its scale tensor is per-token (block 1x128) or
    # per-block (128x128) -- the call below passes no block size, so any other
    # layout would index the wrong scales. DeepGEMM is the runner `auto` used for
    # those checkpoints before this change, and falls back to Triton on its own;
    # without JIT DeepGEMM, go straight to Triton rather than assert inside it.
    # Unpacked and compared as ints because this runs on every call, not just at
    # runner selection: allocating `list(block_size)` here shows up on the eager
    # decode path.
    block_n, block_k = block_size
    if input_scale is not None or block_k != 128 or block_n not in (1, 128):
        if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            return deepgemm_w8a8_block_fp8_linear_with_fallback(
                input, weight, block_size, weight_scale, input_scale, bias
            )
        return triton_w8a8_block_fp8_linear(
            input, weight, block_size, weight_scale, input_scale, bias
        )

    output_dtype = input.dtype
    dtype_supported = output_dtype == torch.bfloat16

    # fp8_blockscale_gemm_sm90 requires: N % 64 == 0, K % 128 == 0
    shape_supported = weight.shape[0] % 64 == 0 and weight.shape[1] % 128 == 0

    # Keep this backend to 1 <= M < 32, mirroring vLLM's
    # FlashInferFp8DeepGEMMDynamicBlockScaledKernel. fp8_blockscale_gemm_sm90 is
    # one entry point over two kernels and only the M < 32 swapAB half is worth
    # taking:
    #   M >= 32 picks the non-swapAB kernel, which is slower than DeepGEMM (worst
    #     just above the threshold) and, on some checkpoints, less accurate.
    #   M == 0 hard-fails inside the kernel ("Check failed: (input_ptr !=
    #     nullptr)"). Empty batches are a normal steady-state input, not an edge
    #     case: DP attention hands an idle rank a zero-token forward so the
    #     collectives stay in sync (ScheduleBatch.prepare_for_idle).
    # Same shape of guard as the gfx95 CK M bound below.
    m_supported = 1 <= input.view(-1, input.shape[-1]).shape[0] < 32

    if not m_supported and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        # DeepGEMM covers both ends and falls back to triton on its own for
        # shapes it cannot serve.
        return deepgemm_w8a8_block_fp8_linear_with_fallback(
            input, weight, block_size, weight_scale, input_scale, bias
        )

    if not (shape_supported and dtype_supported and m_supported):
        if weight_scale.dtype == torch.int32:
            weight_scale = _unpack_ue8m0_scale_for_triton(
                weight_scale, weight.shape, block_size
            )
        return triton_w8a8_block_fp8_linear(
            input, weight, block_size, weight_scale, input_scale, bias
        )

    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]

    # - input: (M, K) BF16 or FP8
    # - weight: (N, K) FP8 with weight_scale
    # - weight_scale: (N, K//128) for per-token or (N//128, K//128) for per-block

    output = fp8_blockscale_gemm_sm90(
        input_2d,
        weight,
        input_scale=None,  # BF16 input, internal quantization
        weight_scale=weight_scale,
        out_dtype=output_dtype,
    )

    if bias is not None:
        output += bias
    return output.view(*output_shape)


def cutlass_w8a8_block_fp8_linear_with_fallback(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: list[int],
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    # TODO: add more robust shape check here
    shape_supported = weight.shape[0] % 128 == 0 and weight.shape[1] % 128 == 0

    if input_scale is not None:
        # Pre-quantized activation (SGLANG_OPT_MOE_QUANT_ONCE): ``input`` is
        # the fp8 per-token-group-128 q (rows possibly padded to a multiple
        # of 4), ``input_scale`` the matching column-major scales
        # (stride(0) == 1). Output keeps the (padded) row count; the caller
        # slices back to the true token count.
        assert shape_supported, (
            "pre-quantized fp8 input requires cutlass-supported weight shapes "
            f"(got {tuple(weight.shape)})"
        )
        assert input.dtype == torch.float8_e4m3fn
        input_2d = input.view(-1, input.shape[-1])
        output = fp8_blockwise_scaled_mm(
            input_2d, weight.T, input_scale, weight_scale.T, out_dtype=torch.bfloat16
        )
        if bias is not None:
            output += bias
        return output.view(*input.shape[:-1], weight.shape[0])

    if not shape_supported:
        # fallback to triton
        return triton_w8a8_block_fp8_linear(
            input, weight, block_size, weight_scale, input_scale, bias
        )

    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]

    # Quantize into row-padded buffers so the sgl-kernel wrapper's per-call
    # pad_tensor() on mat_a / scales_a short-circuits (saves 2x fill + 2x cat
    # kernels per GEMM). weight_scale.T is left as a K-major view because the
    # kernel requires scales_b.stride(0) == 1 and materializes it internally.
    q_input, x_scale = sglang_per_token_group_quant_fp8_row_padded(
        input_2d, block_size[1]
    )
    output = fp8_blockwise_scaled_mm(
        q_input, weight.T, x_scale, weight_scale.T, out_dtype=input_2d.dtype
    )
    if output.shape[0] != input_2d.shape[0]:
        # GEMM ran on the row-padded buffer; drop the padding rows.
        output = output[: input_2d.shape[0]]
    if bias is not None:
        output += bias
    return output.to(dtype=input_2d.dtype).view(*output_shape)


def _ue8m0_deepgemm_skips_block32(
    block_size: list[int],
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None,
) -> bool:
    # UE8M0 DeepGEMM casts block32 fp32 scales itself: it takes only weights the
    # load found power-of-two scaled, and no pre-quantized input, which nothing checks.
    if list(block_size) != [32, 32] or not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
        return False
    return input_scale is not None or not getattr(weight_scale, "power_of_two", False)


def _fp8_block_gemv_enabled() -> bool:
    return envs.SGLANG_ENABLE_FP8_BLOCK_GEMV.get() and get_platform().is_sm90


def _use_fp8_block_gemv(
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: list[int],
) -> bool:
    return (
        _fp8_block_gemv_enabled()
        and input_2d.is_cuda
        and input_2d.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and weight.dtype == torch.float8_e4m3fn
        and weight_scale.dtype == torch.float32
        and weight.device == input_2d.device == weight_scale.device
        and weight.is_contiguous()
        and weight_scale.is_contiguous()
        and input_2d.is_contiguous()
        and input_2d.shape[1] == weight.shape[1]
        and weight_scale.shape
        == ((weight.shape[0] + 127) // 128, weight.shape[1] // 128)
        and use_hopper_fp8_block_gemv(
            input_2d.shape[0], weight.shape[0], weight.shape[1], block_size
        )
    )


def fp8_block_gemv_with_side(
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: list[int],
    side_weight: torch.Tensor,
    act_scale_ue8m0: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not (
        input_2d.dtype == torch.bfloat16
        and _use_fp8_block_gemv(input_2d, weight, weight_scale, block_size)
        and side_weight.device == input_2d.device
        and use_hopper_fp8_block_gemv_side(side_weight, input_2d.shape[1])
    ):
        return None
    q_input, x_scale = sglang_per_token_group_quant_fp8(
        input_2d, block_size[1], scale_ue8m0=act_scale_ue8m0
    )
    return hopper_fp8_block_gemv(
        q_input, x_scale, weight, weight_scale, x_bf16=input_2d, side_w=side_weight
    )


def _deepgemm_block_fp8_supported(
    weight_shape: tuple[int, int], block_size: list[int], output_dtype: torch.dtype
) -> bool:
    if output_dtype != torch.bfloat16:
        return False
    n, k = weight_shape
    if list(block_size) == [32, 32] and (
        get_platform().is_sm90 or get_platform().is_sm100
    ):
        return n % 8 == 0 and k % 32 == 0
    return list(block_size) == [128, 128] and n % 64 == 0 and k % 128 == 0


def _deepgemm_packed_input_valid(input, weight, input_scale, weight_scale) -> bool:
    """Validate the group-128, column-major TMA layout for packed activations."""
    if input.ndim != 2 or weight.ndim != 2:
        return False
    m, k = input.shape
    packed_groups = ceil_div(k // 128, 4)
    padded_m = ceil_align(m, 4)
    return (
        input.is_cuda
        and input.is_contiguous()
        and k == weight.shape[1]
        and input.device == weight.device == input_scale.device == weight_scale.device
        and input_scale.shape == (m, packed_groups)
        and (m == 0 or input_scale.stride() == (1, padded_m))
        and input.data_ptr() % 16 == 0
        and input_scale.data_ptr() % 16 == 0
    )


def deepgemm_w8a8_block_fp8_linear_with_fallback(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: list[int],
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    act_scale_ue8m0: bool = False,
    weight_bf16: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """``output``: optional caller-owned storage of the result's shape. DeepGEMM
    writes a contiguous bf16 one directly; every other case computes and copies."""
    output_dtype = torch.bfloat16 if input_scale is not None else input.dtype
    if output is not None:
        assert output.shape == (*input.shape[:-1], weight.shape[0])
    input_2d = input.view(-1, input.shape[-1])
    # DeepGEMM's result is bf16; it can land in the caller's storage as is
    direct = (
        output is not None
        and output.dtype == output_dtype == torch.bfloat16
        and output.is_contiguous()
    )
    gemm_out = output.view(-1, weight.shape[0]) if direct else None

    def _finish(result: torch.Tensor) -> torch.Tensor:
        return result if output is None else output.copy_(result)

    if (
        input_scale is not None
        and input_scale.dtype == torch.float32
        and input_scale.device == input.device
        and input_scale.shape == (input_2d.shape[0], input_2d.shape[1] // block_size[1])
        and input_scale.is_contiguous()
        and _use_fp8_block_gemv(input_2d, weight, weight_scale, block_size)
    ):
        result = hopper_fp8_block_gemv(input_2d, input_scale, weight, weight_scale)
        if bias is not None:
            result += bias
        return _finish(result.view(*input.shape[:-1], weight.shape[0]))
    if input_scale is None and _use_fp8_block_gemv(
        input_2d, weight, weight_scale, block_size
    ):
        q_input, x_scale = sglang_per_token_group_quant_fp8(
            input_2d, block_size[1], scale_ue8m0=act_scale_ue8m0
        )
        result = hopper_fp8_block_gemv(q_input, x_scale, weight, weight_scale)
        if bias is not None:
            result += bias
        return _finish(result.view(*input.shape[:-1], weight.shape[0]))

    # DeepGEMM accepts a partial final K block when both operands carry ceil(K / 128)
    # scales; its TMA descriptors need 16-byte-aligned base pointers and fp8 row strides.
    prequant_k_tail = (
        input_scale is not None
        and list(block_size) == [128, 128]
        and weight.shape[0] % 64 == 0
        and weight.shape[1] % block_size[1] != 0
        and weight.shape[1] % 16 == 0
        and input.is_contiguous()
        and weight.is_contiguous()
        and input.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    )
    deepgemm_supported = weight.ndim == 2 and (
        prequant_k_tail
        or _deepgemm_block_fp8_supported(weight.shape, block_size, output_dtype)
    )
    if input_scale is not None:
        if input_scale.dtype == torch.int32:
            # Packed activation scales cannot go through the Triton fallback.
            if not (
                deepgemm_supported
                and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
                and list(block_size) == [128, 128]
                and _deepgemm_packed_input_valid(
                    input, weight, input_scale, weight_scale
                )
            ):
                raise ValueError(
                    "Pre-quantized DeepGEMM block-FP8 input requires supported "
                    "[128, 128] weights and TMA-aligned, column-major packed UE8M0 scales"
                )
        else:
            # Block32 pre-quantized input uses the Triton fallback.
            assert (
                list(block_size) == [32, 32]
                or not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
            )
        assert input.dtype == torch.float8_e4m3fn
    # TODO: https://github.com/sgl-project/sglang/pull/6890#issuecomment-2943395737
    if not deepgemm_supported or _ue8m0_deepgemm_skips_block32(
        block_size, weight_scale, input_scale
    ):
        # fall back to triton
        # If weight_scale is in UE8M0 packed format (int32), convert back to float32
        # UE8M0 format has shape (N, K//block_k//4) with dtype int32
        # Triton expects shape (N//block_n, K//block_k) with dtype float32
        if weight_scale.dtype == torch.int32:
            weight_scale = _unpack_ue8m0_scale_for_triton(
                weight_scale, weight.shape, block_size
            )
        return _finish(
            triton_w8a8_block_fp8_linear(
                input,
                weight,
                block_size,
                weight_scale,
                input_scale,
                bias,
                act_scale_ue8m0=act_scale_ue8m0,
                weight_bf16=weight_bf16,
            )
        )

    if input_scale is not None:
        # Pre-quantized activations retain their group size and scale format.
        # DeepGEMM aligns fp32 scale storage for TMA when needed.
        input_2d = input.view(-1, input.shape[-1])
        if input_2d.shape[0] == 0:
            result = torch.empty(
                (*input.shape[:-1], weight.shape[0]),
                dtype=output_dtype,
                device=input.device,
            )
            return _finish(result)
        result = w8a8_block_fp8_matmul_deepgemm(
            input_2d,
            weight,
            input_scale,
            weight_scale,
            block_size,
            output_dtype=output_dtype,
            output=gemm_out,
        )
        if bias is not None:
            result += bias
        if direct:
            return output
        return _finish(result.view(*input.shape[:-1], weight.shape[0]))

    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]

    if get_platform().is_sm90 and act_scale_ue8m0:
        # Keep the checkpoint's power-of-two activation quantization. SM90
        # consumes fp32 scales; DeepGEMM aligns their storage for TMA.
        q_input, x_scale = sglang_per_token_group_quant_fp8(
            input_2d, block_size[1], scale_ue8m0=True
        )
    elif not _is_musa and not _is_sail:
        q_input, x_scale = sglang_per_token_group_quant_fp8(
            input_2d,
            block_size[1],
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
        )
    elif _is_sail:
        # SAIL DeepGEMM needs a column-major LHS scale; producing that layout
        # directly lets get_col_major_tma_aligned_tensor short-circuit and avoids
        # a transpose copy on every GEMM. scale_tma_aligned stays off because SAIL
        # DeepGEMM uses aligned_m == m and does not pad the M axis.
        q_input, x_scale = sglang_per_token_group_quant_fp8(
            input_2d,
            block_size[1],
            column_major_scales=True,
        )
    else:
        q_input, x_scale = sglang_per_token_group_quant_fp8(
            input_2d,
            block_size[1],
        )

    result = w8a8_block_fp8_matmul_deepgemm(
        q_input,
        weight,
        x_scale,
        weight_scale,
        block_size,
        output_dtype=output_dtype,
        output=gemm_out,
    )
    if bias is not None:
        result += bias
    if direct:
        return output
    return _finish(result.to(dtype=output_dtype).view(*output_shape))


def _unpack_ue8m0_scale_for_triton(
    sf_packed: torch.Tensor,
    weight_shape: tuple[int, int],
    block_size: list[int],
) -> torch.Tensor:
    """
    Unpack UE8M0 packed scale tensor back to float32 format for triton kernel.

    The UE8M0 format packs scales as:
    - Shape: (N, K//block_k//4) with dtype int32
    - Each int32 contains 4 uint8 scale values

    Triton expects:
    - Shape: (N//block_n, K//block_k) with dtype float32

    Args:
        sf_packed: Packed scale tensor with shape (N, packed_k_groups) and dtype int32
        weight_shape: (N, K) shape of the weight tensor
        block_size: [block_n, block_k] quantization block size

    Returns:
        Unpacked scale tensor with shape (n_groups, k_groups) and dtype float32
    """
    assert sf_packed.dtype == torch.int32
    assert len(sf_packed.shape) == 2

    N, K = weight_shape
    block_n, block_k = block_size
    n_groups = ceil_div(N, block_n)
    k_groups = ceil_div(K, block_k)

    mn_repeat, k_div_4 = sf_packed.shape
    k_packed = k_div_4 * 4

    # Unpack int32 -> 4x uint8 -> float32
    # Each uint8 represents an exponent in UE8M0 format
    sf_u8 = sf_packed.contiguous().view(torch.uint8).view(mn_repeat, k_packed)
    sf_fp32 = (sf_u8.to(torch.int32) << 23).view(torch.float32)

    # Handle row dimension - may have 128x replication or direct mapping
    if mn_repeat == N:
        # Rows are replicated 128 times, take every 128th row
        # sf_fp32 shape: (N, k_packed) -> (n_groups, k_packed)
        # Select representative rows at indices 0, 128, 256, ...
        indices = torch.arange(0, N, block_n, device=sf_packed.device)
        sf_fp32 = sf_fp32.index_select(0, indices)
    elif mn_repeat == n_groups:
        # Already in the correct n_groups format
        pass
    else:
        raise ValueError(
            f"Unexpected scale shape: sf_packed.shape={sf_packed.shape}, "
            f"weight_shape={weight_shape}, block_size={block_size}"
        )

    # Crop k dimension to expected size (remove padding if any)
    sf_fp32 = sf_fp32[:, :k_groups].contiguous()

    return sf_fp32


def triton_w8a8_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: list[int],
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    act_scale_ue8m0: bool = False,
    weight_bf16: torch.Tensor | None = None,
) -> torch.Tensor:
    if (
        _is_gfx942_supported
        and weight_bf16 is not None
        and input_scale is None
        and input.dtype == torch.bfloat16
    ):
        # gfx942 runs the cached BF16 weight on BF16 activations at every M, as
        # the group32 activation quant only exists to feed the FP8 kernel.
        return torch.nn.functional.linear(input, weight_bf16, bias)
    if input_scale is not None:
        # Pre-quantized input: ``input`` is already fp8 and ``input_scale`` is
        # its per-group scale (row-major (M, cdiv(K, 128))). Produced on HIP by
        # fused act/rmsnorm+quant ops (e.g. fused_clamp_act_mul) that feed the
        # GEMM directly. Skip re-quantization and emit bf16.
        q_input = input.view(-1, input.shape[-1])
        x_scale = input_scale
        output_dtype = torch.bfloat16
        output_shape = [*input.shape[:-1], weight.shape[0]]
    else:
        input_2d = input.view(-1, input.shape[-1])
        output_dtype = input_2d.dtype
        output_shape = [*input.shape[:-1], weight.shape[0]]
        if act_scale_ue8m0:
            # Power-of-two scales in fp32 storage, as ue8m0 checkpoints quantize.
            q_input, x_scale = sglang_per_token_group_quant_fp8(
                input_2d, block_size[1], scale_ue8m0=True
            )
        else:
            q_input, x_scale = per_token_group_quant_fp8(
                input_2d, block_size[1], column_major_scales=False
            )

    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if (
        weight_bf16 is not None
        and input_scale is None
        and act_scale_ue8m0
        and block_size == [32, 32]
        and q_input.shape[0] >= 64
        and output_dtype == torch.bfloat16
        and not is_batch_invariant_mode_enabled()
    ):
        # Keep activation quantization: only the GEMM implementation changes.
        output = torch.nn.functional.linear(
            dequant_group_fp8_to_bf16(q_input, x_scale), weight_bf16
        )
    else:
        output = w8a8_block_fp8_matmul_triton(
            q_input,
            weight,
            x_scale,
            weight_scale,
            block_size,
            output_dtype=output_dtype,
        )
    if bias is not None:
        output += bias
    return output.to(dtype=output_dtype).view(*output_shape)


# (N, K) of the dense MXFP8 GEMMs where cuDNN's SM107 kernel beats the CuTe-DSL one at
# prefill sizes (wo_b, Engram KV); the two backends are bitwise equal.
_SM107_CUDNN_MXFP8_NK = ((5120, 8192), (25600, 6144))
_SM107_CUDNN_MXFP8_MIN_M = 8192


@lru_cache(maxsize=None)
def _log_mxfp8_device_fallback(device: torch.device) -> None:
    logger.info(
        "Deterministic MXFP8 linear on %s: FlashInfer's batch-invariant kernels are "
        "unavailable or opted out; running the pinned-tactic path",
        device,
    )


def _mxfp8_linear_batch_invariant(
    output_dtype: torch.dtype, backend: str, device_ok: bool
) -> bool:
    """Whether the dense MXFP8 GEMM runs FlashInfer's batch-invariant kernel: the
    deterministic mode on this device (``device_ok``, evaluated once per call) and
    one of FlashInfer's 128x4-scale backends; `trtllm` keeps its own path. The
    batch-invariant GEMM returns bf16 / fp16 only, so an fp32 output keeps the
    previous GEMM. Never reads a shape or M."""
    return (
        device_ok
        and backend in ("cutlass", "cute-dsl")
        and output_dtype in (torch.bfloat16, torch.float16)
    )


@lru_cache(maxsize=1)
def _cudnn_mxfp8_reuses_graphs() -> bool:
    # Without override-shape support cuDNN builds a new graph for every distinct M.
    from flashinfer.gemm import gemm_base

    return getattr(gemm_base, "_is_cudnn_override_shape_available", lambda: False)()


def flashinfer_mxfp8_blockscaled_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    backend: str = "cutlass",
    pin_tactic: bool = False,
) -> torch.Tensor:
    """MXFP8 dense linear via FlashInfer mm_mxfp8. `weight_scale` must be the layout
    the backend expects, prepared at load time.

    Under the deterministic mode the activation quantizer and the GEMM run
    FlashInfer's batch-invariant kernels (`use_flashinfer_bi_quantizers`): a row's
    bits do not depend on M or on tuning. pin_tactic covers the calls outside it
    (the `trtllm` backend, fp32 output, the opt-out): it skips autotuning, since
    tactics tuned per M bucket change the fp32 reduction order, breaking row-wise
    batch invariance.
    """
    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]

    k = input_2d.shape[1]
    k_w = weight.shape[1]
    if k != k_w:
        raise ValueError(f"Input K={k} does not match weight K={k_w}.")
    if k % 32 != 0:
        raise ValueError(f"K={k} must be divisible by 32 for MXFP8.")
    if weight.dtype != torch.float8_e4m3fn:
        raise TypeError("MXFP8 weight must be FP8 E4M3.")

    if output_dtype is None:
        if input_2d.dtype in (torch.float16, torch.bfloat16, torch.float32):
            output_dtype = input_2d.dtype
        else:
            output_dtype = torch.bfloat16

    from sglang.srt.layers.quantization.ops import batch_invariant as bi

    mode_on = bi.batch_invariant_or_deterministic()
    device_ok = mode_on and bi.flashinfer_bi_quant_device_ok(input_2d.device)
    if mode_on and not device_ok:
        _log_mxfp8_device_fallback(input_2d.device)
    if input_scale is None:
        q_input, x_scale_u8 = flashinfer_mxfp8_quantize(
            input_2d,
            is_sf_swizzled_layout=True,
            alignment=32,
            batch_invariant=device_ok,
        )
    else:
        q_input = input_2d
        x_scale_u8 = input_scale

    batch_invariant = _mxfp8_linear_batch_invariant(output_dtype, backend, device_ok)

    if (
        backend == "cute-dsl"
        and not batch_invariant
        and input_2d.shape[0] >= _SM107_CUDNN_MXFP8_MIN_M
        and (weight.shape[0], k) in _SM107_CUDNN_MXFP8_NK
        and get_platform().device_sm == 107
        and _cudnn_mxfp8_reuses_graphs()
    ):
        backend = "cudnn"

    if backend == "trtllm":
        weight_scale_t = weight_scale.view(-1)
    else:
        weight_scale_t = weight_scale.t() if weight_scale.ndim == 2 else weight_scale

    if batch_invariant:
        # FlashInfer's batch-invariant GEMM replaces the backends and the tuner.
        backend = "auto"

    if pin_tactic and not batch_invariant:
        from flashinfer.autotuner import autotune

        with autotune(False, skip_ops={"mxfp8_gemm"}):
            output = flashinfer_mm_mxfp8(
                q_input,
                weight.t(),
                x_scale_u8,
                weight_scale_t,
                out_dtype=output_dtype,
                use_8x4_sf_layout=False,
                backend=backend,
            )
    else:
        output = flashinfer_mm_mxfp8(
            q_input,
            weight.t(),
            x_scale_u8,
            weight_scale_t,
            out_dtype=output_dtype,
            use_8x4_sf_layout=False,
            backend=backend,
            batch_invariant=batch_invariant,
        )

    if bias is not None:
        output += bias
    return output.to(dtype=output_dtype).view(*output_shape)


def _b12x_or_cutlass_mxfp8_linear(
    input, weight, *args, pin_tactic: bool = True, **kwargs
):
    # SM12x: b12x has small-M tiles and beats CUTLASS at every M, but needs
    # K % 128 == 0.
    backend = "b12x" if weight.shape[1] % 128 == 0 else "cutlass"
    return flashinfer_mxfp8_blockscaled_linear(
        input, weight, *args, backend=backend, pin_tactic=pin_tactic, **kwargs
    )
