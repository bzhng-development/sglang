# SPDX-License-Identifier: Apache-2.0
"""FP8 and MXFP8 GEMM backend selection for ``--fp8-gemm-backend``."""

from __future__ import annotations

import re
from collections.abc import Callable
from enum import Enum
from functools import lru_cache, partial
from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.gemm.hopper_fp8_block_gemv import use_hopper_fp8_block_gemv
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.gpu.quantization.fp8_aiter import (
    MXFP8_DENSE_PTPC_DECODE_MAX_M,
    _use_aiter_bpreshuffle_gfx95,
    _use_aiter_ck,
    _use_aiter_mxfp8_gfx1250,
    aiter_mxfp8_gfx1250_block_fp8_linear,
    aiter_w8a8_block_fp8_linear,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.quantization.ops.fp8_block import (
    _HAS_FLASHINFER_SM90_SWAPAB,
    _b12x_or_cutlass_mxfp8_linear,
    _fp8_block_gemv_enabled,
    cutlass_w8a8_block_fp8_linear_with_fallback,
    deepgemm_w8a8_block_fp8_linear_with_fallback,
    deepgemm_w8a8_mxfp8_linear_with_fallback,
    flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback,
    flashinfer_gemm_w8a8_block_fp8_linear_with_fallback,
    flashinfer_mxfp8_blockscaled_linear,
    torch_w8a8_block_fp8_linear,
    triton_w8a8_block_fp8_linear,
)
from sglang.srt.runtime_context import get_context, get_exec, get_platform
from sglang.srt.utils import (
    get_bool_env_var,
    get_cuda_version,
    get_device_capability,
    get_device_name,
    get_device_sm,
    is_cuda,
    is_flashinfer_available,
    is_gfx95_supported,
    is_hip,
    is_npu,
    is_xpu,
)
from sglang.srt.utils.log_utils import print_warning_once

if get_platform().is_blackwell and is_flashinfer_available():
    from flashinfer import mm_mxfp8 as _raw_flashinfer_mm_mxfp8

if TYPE_CHECKING:
    from sglang.srt.layers.linear import LinearBase

_is_hip = is_hip()
_is_cuda = is_cuda()
_is_xpu = is_xpu()
_is_gfx95_supported = is_gfx95_supported()
_is_npu = is_npu()

use_triton_w8a8_fp8_kernel = get_bool_env_var("USE_TRITON_W8A8_FP8_KERNEL")


class Fp8GemmRunnerBackend(Enum):
    """Enum for FP8 GEMM runner backend selection."""

    AUTO = "auto"
    FLASHINFER_TRTLLM = "flashinfer_trtllm"
    FLASHINFER_CUTLASS = "flashinfer_cutlass"
    FLASHINFER_CUTEDSL = "flashinfer_cutedsl"
    FLASHINFER_DEEPGEMM = "flashinfer_deepgemm"
    CUTLASS = "cutlass"
    DEEP_GEMM = "deep_gemm"
    TRITON = "triton"
    AITER = "aiter"
    HALOPS = "halops"
    XPU_SCALED_MM = "xpu_scaled_mm"

    def is_auto(self) -> bool:
        return self == Fp8GemmRunnerBackend.AUTO

    def is_flashinfer_trtllm(self) -> bool:
        return self == Fp8GemmRunnerBackend.FLASHINFER_TRTLLM

    def is_flashinfer_cutlass(self) -> bool:
        return self == Fp8GemmRunnerBackend.FLASHINFER_CUTLASS

    def is_flashinfer_cutedsl(self) -> bool:
        return self == Fp8GemmRunnerBackend.FLASHINFER_CUTEDSL

    def is_flashinfer_deepgemm(self) -> bool:
        return self == Fp8GemmRunnerBackend.FLASHINFER_DEEPGEMM

    def is_cutlass(self) -> bool:
        return self == Fp8GemmRunnerBackend.CUTLASS

    def is_deep_gemm(self) -> bool:
        return self == Fp8GemmRunnerBackend.DEEP_GEMM

    def is_triton(self) -> bool:
        return self == Fp8GemmRunnerBackend.TRITON

    def is_aiter(self) -> bool:
        return self == Fp8GemmRunnerBackend.AITER

    def is_halops(self) -> bool:
        return self == Fp8GemmRunnerBackend.HALOPS

    def is_xpu_scaled_mm(self) -> bool:
        return self == Fp8GemmRunnerBackend.XPU_SCALED_MM


class Mxfp8DenseGemmBackend(Enum):
    """Enum for MXFP8 dense linear backend selection, resolved separately from
    `Fp8GemmRunnerBackend`."""

    FLASHINFER_CUTLASS = "flashinfer_cutlass"
    FLASHINFER_CUTEDSL = "flashinfer_cutedsl"
    FLASHINFER_TRTLLM = "flashinfer_trtllm"
    DEEP_GEMM = "deep_gemm"
    HALOPS = "halops"
    GFX95_DOT_SCALED = "gfx95_dot_scaled"
    # gfx950 native MXFP8: lane-ordered fp8 weight + ue8m0 scale bytes; untiled shapes keep bf16
    GFX95_MXFP8_NATIVE = "gfx95_mxfp8_native"
    # gfx950 aiter MXFP8 GEMM: plain fp8 weight + compact 32x32 ue8m0 block scale bytes
    GFX95_MXFP8_AITER = "gfx95_mxfp8_aiter"
    # Intel XPU: torch scaled_mm BlockWise1x32 on plain fp8 weight + [N, K // 32] ue8m0 bytes
    XPU_SCALED_MM = "xpu_scaled_mm"
    UNSUPPORTED = "unsupported"

    def is_flashinfer_cutlass(self) -> bool:
        return self == Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS

    def is_flashinfer_cutedsl(self) -> bool:
        return self == Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL

    def is_flashinfer_trtllm(self) -> bool:
        return self == Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM

    def is_flashinfer(self) -> bool:
        return self.value.startswith("flashinfer_")

    def is_deep_gemm(self) -> bool:
        return self == Mxfp8DenseGemmBackend.DEEP_GEMM

    def is_halops(self) -> bool:
        return self == Mxfp8DenseGemmBackend.HALOPS

    def is_gfx95_dot_scaled(self) -> bool:
        return self == Mxfp8DenseGemmBackend.GFX95_DOT_SCALED

    def is_gfx95_mxfp8_native(self) -> bool:
        return self == Mxfp8DenseGemmBackend.GFX95_MXFP8_NATIVE

    def is_gfx95_mxfp8_aiter(self) -> bool:
        return self == Mxfp8DenseGemmBackend.GFX95_MXFP8_AITER

    def is_gfx95(self) -> bool:
        return self in (
            Mxfp8DenseGemmBackend.GFX95_DOT_SCALED,
            Mxfp8DenseGemmBackend.GFX95_MXFP8_NATIVE,
            Mxfp8DenseGemmBackend.GFX95_MXFP8_AITER,
        )

    def is_xpu_scaled_mm(self) -> bool:
        return self == Mxfp8DenseGemmBackend.XPU_SCALED_MM

    def is_unsupported(self) -> bool:
        return self == Mxfp8DenseGemmBackend.UNSUPPORTED


FP8_GEMM_RUNNER_BACKEND: Fp8GemmRunnerBackend | None = None


def initialize_fp8_gemm_config() -> None:
    """Initialize FP8 GEMM configuration."""
    global FP8_GEMM_RUNNER_BACKEND

    backend = get_exec().kernel.fp8_gemm_runner_backend
    if backend == "auto" and get_platform().is_sm120:
        backend = "cutlass"
    elif backend == "auto" and get_platform().is_sm110:
        # DeepGEMM's block-FP8 kernel does not support SM110.
        backend = "triton"
    elif backend == "auto" and get_platform().is_xpu:
        backend = "xpu_scaled_mm"

    backend = Fp8GemmRunnerBackend(backend)

    FP8_GEMM_RUNNER_BACKEND = backend


def get_fp8_gemm_runner_backend() -> Fp8GemmRunnerBackend:
    """Get the current FP8 GEMM runner backend."""
    global FP8_GEMM_RUNNER_BACKEND
    if FP8_GEMM_RUNNER_BACKEND is None:
        FP8_GEMM_RUNNER_BACKEND = Fp8GemmRunnerBackend.AUTO
    return FP8_GEMM_RUNNER_BACKEND


@lru_cache(maxsize=1)
def cutlass_fp8_supported():
    if not _is_cuda:
        return False
    major, minor = get_device_capability()
    cuda_version = get_cuda_version()
    if major >= 9:
        return cuda_version >= (12, 0)
    elif major == 8 and minor == 9:
        return cuda_version >= (12, 4)
    return False


@lru_cache(maxsize=1)
def flashinfer_per_tensor_fp8_supported() -> bool:
    return is_flashinfer_available() and (
        get_platform().is_sm90 or get_platform().is_sm100 or get_platform().is_sm120
    )


def can_auto_enable_marlin_fp8() -> bool:
    try:
        major, minor = get_device_capability()
        sm = major * 10 + minor
        return 80 <= sm < 89
    except Exception:
        return False


# H20 is Hopper silicon cut down to 78 SMs; the next smallest Hopper SKU is the
# 114-SM H100 PCIe and SXM H100/H200 are 132. Per byte of weights streamed that
# leaves H20 with roughly a third of their compute, which is the whole reason a
# narrow-M block-FP8 GEMM is compute-bound there and bandwidth-bound elsewhere.
# Matched on the product name rather than the SM count: a MIG slice reports far
# fewer SMs than its parent, and a sliced H100 is memory-bound like the whole
# card, so an SM-count test would hand it a default that only helps H20.
# "H20" is a substring of "H200", so the family needs an SKU boundary instead of
# `"H20" in name` (as layers/attention/qsa/sparse_attn.py does): "NVIDIA H20" and
# "NVIDIA H20-3e" match, "NVIDIA H200" does not.
_H20_NAME = re.compile(r"NVIDIA H20($|[-\s])")


def _h20_swapab_opt_out() -> bool:
    """Whether an opt-in feature pins block-FP8 GEMM to one kernel for every M."""
    if _fp8_block_gemv_enabled():
        return True
    from sglang.srt.layers.quantization.ops.mx_input import (
        batch_invariant_or_deterministic,
    )

    return batch_invariant_or_deterministic()


def _is_h20() -> bool:
    """Whether this is an H20-family Hopper part: few SMs, compute-starved."""
    if not get_platform().is_sm90:
        return False
    try:
        name = get_device_name(torch.cuda.current_device())
    except Exception:
        return False
    return bool(_H20_NAME.match(name))


def dispatch_w8a8_block_fp8_linear(
    weight_block_size: list[int] | None = None,
    act_scale_ue8m0: bool = False,
) -> Callable:
    """
    Dispatch to the appropriate FP8 block linear implementation.

    This function selects the backend based on:
    1. The --fp8-gemm-backend server argument (preferred)
    2. Auto-detection based on hardware capabilities
    """
    backend = get_fp8_gemm_runner_backend()
    # Native block32 DeepGEMM is the default on SM90. SM100 DeepGEMM casts the
    # weight scales to UE8M0, so it takes only UE8M0 checkpoints, on request.
    if (
        weight_block_size == [32, 32]
        and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        and (
            (get_platform().is_sm90 and (backend.is_auto() or backend.is_deep_gemm()))
            or (get_platform().is_sm100 and backend.is_deep_gemm() and act_scale_ue8m0)
        )
    ):
        return partial(
            deepgemm_w8a8_block_fp8_linear_with_fallback,
            act_scale_ue8m0=act_scale_ue8m0,
        )

    # Other non-128 layouts still require Triton or the separate MXFP8 route.
    if weight_block_size is not None and weight_block_size[1] != 128 and not _is_npu:
        if backend.is_deep_gemm():
            print_warning_once(
                f"--fp8-gemm-backend=deep_gemm cannot serve {weight_block_size} "
                "block FP8 weights on this setup; using Triton. DeepGEMM takes "
                "[32, 32] blocks on SM90, and on SM100 with UE8M0 scales."
            )
        return partial(triton_w8a8_block_fp8_linear, act_scale_ue8m0=act_scale_ue8m0)

    # Handle explicit backend selection via --fp8-gemm-backend
    if not backend.is_auto():
        # Per-tensor layers also ask for a block GEMM at construction but never run it.
        if weight_block_size is not None:
            check_deterministic_block_fp8_backend()
        linear = _dispatch_explicit_backend(backend)
    else:
        # Auto mode: Select based purely on hardware/backend availability
        linear = _dispatch_auto_backend(act_scale_ue8m0=act_scale_ue8m0)
    # Preserve the unwrapped callable when no activation policy needs binding.
    # Triton's group-128 UE8M0 path uses the CUDA JIT quantizer.
    if act_scale_ue8m0 and (
        linear is deepgemm_w8a8_block_fp8_linear_with_fallback
        or (_is_cuda and linear is triton_w8a8_block_fp8_linear)
    ):
        return partial(linear, act_scale_ue8m0=True)
    return linear


def _dispatch_explicit_backend(backend: Fp8GemmRunnerBackend) -> Callable:
    """Dispatch based on explicitly selected backend."""
    if backend.is_flashinfer_trtllm():
        if not (get_platform().is_sm100 and is_flashinfer_available()):
            raise RuntimeError(
                "FlashInfer FP8 GEMM requested via --fp8-gemm-backend=flashinfer_trtllm, "
                "but FlashInfer is not available or not supported on this hardware. "
                "FlashInfer TRTLLM FP8 GEMM requires SM100/SM103 GPUs and FlashInfer."
            )
        return flashinfer_gemm_w8a8_block_fp8_linear_with_fallback

    elif backend.is_flashinfer_cutlass():
        if not (get_platform().is_blackwell and is_flashinfer_available()):
            raise RuntimeError(
                "FlashInfer FP8 GEMM requested via --fp8-gemm-backend=flashinfer_cutlass, "
                "but FlashInfer is not available or not supported on this hardware. "
                "FlashInfer CUTLASS FP8 GEMM requires Blackwell GPUs and FlashInfer."
            )
        return flashinfer_gemm_w8a8_block_fp8_linear_with_fallback

    elif backend.is_flashinfer_deepgemm():
        # _HAS_FLASHINFER_SM90_SWAPAB also guards the import: without the symbol
        # this callable would raise NameError on the first small-M forward.
        if not (
            get_platform().is_sm90
            and is_flashinfer_available()
            and _HAS_FLASHINFER_SM90_SWAPAB
        ):
            raise RuntimeError(
                "FlashInfer DeepGEMM with swapAB requested via --fp8-gemm-backend=flashinfer_deepgemm, "
                "but it's not available. This backend requires Hopper (SM90) GPUs, FlashInfer, "
                "and flashinfer.gemm.fp8_blockscale_gemm_sm90."
            )
        return flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback

    elif backend.is_cutlass():
        if not get_platform().is_sm120:
            raise RuntimeError(
                "--fp8-gemm-backend=cutlass is deprecated on this hardware. "
                "Please switch to DeepGEMM or FlashInfer TRTLLM on SM90/SM100."
            )
        return cutlass_w8a8_block_fp8_linear_with_fallback

    elif backend.is_aiter():
        if not _use_aiter_ck:
            raise RuntimeError(
                "AITER backend requested via --fp8-gemm-backend=aiter, "
                "but AITER is not available. AITER requires AMD GPUs with "
                "SGLANG_USE_AITER=1 environment variable set."
            )
        return aiter_w8a8_block_fp8_linear

    elif backend.is_deep_gemm():
        if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            raise RuntimeError(
                "DeepGEMM backend requested via --fp8-gemm-backend=deep_gemm, "
                "but DeepGEMM is not available. This usually means the deep_gemm package "
                "is not installed or has been disabled via SGLANG_ENABLE_JIT_DEEPGEMM=0."
            )
        return deepgemm_w8a8_block_fp8_linear_with_fallback

    elif backend.is_triton():
        return triton_w8a8_block_fp8_linear

    elif backend.is_halops():
        # HALOps has no block-128 FP8 GEMM: its dense kernel takes group-32 MXFP8
        # operands only. Reaching here means a block-fp8 checkpoint was combined
        # with --fp8-gemm-backend=halops, which would otherwise silently run this
        # layer on a kernel the flag did not ask for.
        raise RuntimeError(
            "--fp8-gemm-backend=halops requires MXFP8 (group-32) weights, but this "
            "layer came from a block-fp8 checkpoint, which HALOps cannot serve. "
            "Run a BF16 checkpoint with --quantization mxfp8 (the online MXFP8 "
            "quantization), or use --fp8-gemm-backend=deep_gemm / flashinfer_cutlass "
            "for the block-fp8 checkpoint."
        )

    elif backend.is_xpu_scaled_mm():
        if not _is_xpu:
            raise RuntimeError(
                "FP8 GEMM requested via --fp8-gemm-backend=xpu_scaled_mm, "
                "but that backend requires an Intel XPU."
            )
        return torch_w8a8_block_fp8_linear

    else:
        raise ValueError(f"Unknown FP8 GEMM backend: {backend}")


def check_deterministic_block_fp8_backend() -> None:
    """Refuse a block-FP8 GEMM backend that is not batch-invariant in deterministic
    mode; called by every layer that runs block-FP8 weights."""
    if get_fp8_gemm_runner_backend().is_aiter() and _deterministic_inference_enabled():
        # Measured on MI350X: Qwen3.8-27B-FP8 matched its logprobs in only 289 of
        # 1,275 responses with the AITER block-FP8 GEMM.
        raise ValueError(
            "--fp8-gemm-backend aiter is not batch-invariant for block-FP8 "
            "linears, so it cannot be used with --enable-deterministic-inference. "
            "Use --fp8-gemm-backend auto or triton."
        )


def _deterministic_inference_enabled() -> bool:
    # Standalone layers (diffusion) are built without a published exec config.
    return (
        get_context().is_config_namespace_published("exec")
        and get_exec().deterministic.enable_deterministic_inference
    )


def _dispatch_auto_backend(act_scale_ue8m0: bool = False) -> Callable:
    """Auto-select the best backend based on hardware capabilities."""
    # Priority order for auto selection:
    # 1. DeepGEMM (if enabled and available); on H20 the FlashInfer hybrid, which
    #    routes 1 <= M < 32 to the swapAB kernel
    # 2. FlashInfer TRTLLM (if Blackwell GPU and FlashInfer available)
    # 3. CUTLASS (if SM120 GPU and CUDA 12.8+)
    # 4. AITER (if AMD GPU with AITER enabled)
    # 5. NPU (Ascend)
    # 6. XPU (Intel GPU, PyTorch torch._scaled_mm)
    # 7. Triton (fallback)

    if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        # On H20 the FlashInfer entry point is a strict superset of plain
        # DeepGEMM: 1 <= M < 32 takes the swapAB kernel and every other M is
        # handed to DeepGEMM. Decode sits in that band, and on H20 it is
        # compute-bound, so narrow-M is where the queue lives (17.51 -> 10.53 ms
        # TPOT at M=1). H100/H200 make the same call bandwidth-bound, measure
        # within noise, and keep the DeepGEMM default.
        # ue8m0 activation scales stay on DeepGEMM: that path binds
        # act_scale_ue8m0 through this exact callable below, and the FlashInfer
        # entry point quantizes the activation itself with fp32 scales.
        # --fp8-gemm-backend=deep_gemm still selects plain DeepGEMM everywhere.
        # ...but not when something below depends on one fixed kernel for every M:
        #   act_scale_ue8m0 is bound through deepgemm_w8a8_block_fp8_linear_with_fallback
        #     (this callable has no such parameter and quantizes the activation
        #     itself with fp32 scales), so returning the hybrid would drop it.
        #   SGLANG_ENABLE_FP8_BLOCK_GEMV routes M=1 to hopper_fp8_block_gemv inside
        #     deepgemm_w8a8_block_fp8_linear_with_fallback; taking the hybrid here
        #     would silently skip that opt-in.
        #   batch-invariant / deterministic inference promises that a request's
        #     output does not depend on what else is in the batch, which a kernel
        #     that switches at M=32 would break.
        if (
            _HAS_FLASHINFER_SM90_SWAPAB
            and _is_h20()
            and not act_scale_ue8m0
            and not _h20_swapab_opt_out()
        ):
            return flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback
        return deepgemm_w8a8_block_fp8_linear_with_fallback
    elif get_platform().is_blackwell and is_flashinfer_available():
        return flashinfer_gemm_w8a8_block_fp8_linear_with_fallback
    elif get_platform().is_sm120:
        return cutlass_w8a8_block_fp8_linear_with_fallback
    elif _use_aiter_ck and _deterministic_inference_enabled():
        # AITER switches kernels and split-K settings with the number of tokens and
        # can differ run to run; the Triton GEMM uses one tile configuration per
        # weight shape and no split-K. Other layouts (32x32 UE8M0 on the MXFP8
        # routes) keep their own dispatch.
        return triton_w8a8_block_fp8_linear
    elif _use_aiter_ck:
        return aiter_w8a8_block_fp8_linear
    elif _use_aiter_mxfp8_gfx1250:
        return aiter_mxfp8_gfx1250_block_fp8_linear
    elif is_npu_arch35() and (
        # UE8M0 checkpoints are served in the MXFP8 layout losslessly; plain
        # block-FP8 ones (fp32 scales) only join them when load-time
        # requantization is explicitly enabled (lossy, see
        # process_npu_arch35_mxfp8_linear_weights), else Triton emulates.
        act_scale_ue8m0 or envs.SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8.get()
    ):
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            npu_w8a8_mxfp8_linear,
        )

        return npu_w8a8_mxfp8_linear
    elif _is_xpu:
        return torch_w8a8_block_fp8_linear
    else:
        return triton_w8a8_block_fp8_linear


def resolve_mxfp8_dense_gemm_backend() -> Mxfp8DenseGemmBackend:
    """Pick the MXFP8 dense linear backend, honoring `--fp8-gemm-backend` only when it
    names a backend that owns an MXFP8 dense kernel."""
    backend = get_fp8_gemm_runner_backend()

    if backend.is_flashinfer_trtllm():
        if not (get_platform().is_sm100 and is_flashinfer_available()):
            raise RuntimeError(
                "MXFP8 dense GEMM requested via --fp8-gemm-backend=flashinfer_trtllm, "
                "but that kernel requires SM100/SM103 GPUs and FlashInfer."
            )
        return Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM

    if backend.is_flashinfer_cutedsl():
        if not (
            get_platform().is_blackwell
            and is_flashinfer_available()
            and _raw_flashinfer_mm_mxfp8.is_backend_supported(
                "cute-dsl", get_device_sm()
            )
        ):
            raise RuntimeError(
                "MXFP8 dense GEMM requested via --fp8-gemm-backend=flashinfer_cutedsl, "
                "but that kernel requires an SM100/SM103 GPU and FlashInfer."
            )
        return Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL

    if backend.is_flashinfer_cutlass():
        if not (get_platform().is_blackwell and is_flashinfer_available()):
            raise RuntimeError(
                "MXFP8 dense GEMM requested via --fp8-gemm-backend=flashinfer_cutlass, "
                "but that kernel requires Blackwell GPUs and FlashInfer."
            )
        return Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS

    if backend.is_deep_gemm():
        if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            raise RuntimeError(
                "MXFP8 dense GEMM requested via --fp8-gemm-backend=deep_gemm, but "
                "DeepGEMM is not available (package missing or "
                "SGLANG_ENABLE_JIT_DEEPGEMM=0)."
            )
        return Mxfp8DenseGemmBackend.DEEP_GEMM

    if backend.is_halops():
        if not get_platform().is_sm100:
            raise RuntimeError(
                "MXFP8 dense GEMM requested via --fp8-gemm-backend=halops, but "
                "the HALOps kernels are built for SM100 only."
            )
        from sglang.srt.hardware_backend.gpu.quantization.halops import load_halops_gemm

        # Raises with an install hint when the `halops` wheel is missing.
        load_halops_gemm()
        return Mxfp8DenseGemmBackend.HALOPS

    if backend.is_xpu_scaled_mm():
        if not _is_xpu:
            raise RuntimeError(
                "MXFP8 dense GEMM requested via --fp8-gemm-backend=xpu_scaled_mm, "
                "but that kernel requires an Intel XPU."
            )
        return Mxfp8DenseGemmBackend.XPU_SCALED_MM

    if _is_hip and _is_gfx95_supported:
        return Mxfp8DenseGemmBackend.GFX95_DOT_SCALED

    if _is_xpu:
        return Mxfp8DenseGemmBackend.XPU_SCALED_MM

    if get_platform().is_blackwell and is_flashinfer_available():
        if _raw_flashinfer_mm_mxfp8.is_backend_supported("cute-dsl", get_device_sm()):
            return Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
        return Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS

    if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        return Mxfp8DenseGemmBackend.DEEP_GEMM

    return Mxfp8DenseGemmBackend.UNSUPPORTED


def _unsupported_mxfp8_linear(*args, **kwargs) -> torch.Tensor:
    raise RuntimeError(
        "No MXFP8 dense GEMM kernel is available on this device. MXFP8 dense linear "
        "requires Blackwell (SM100/SM103/SM110/SM120) with FlashInfer, Hopper (SM90) "
        "with DeepGEMM, ROCm gfx95, or Intel XPU."
    )


def resolve_block_fp8_mxfp8_backend() -> Mxfp8DenseGemmBackend:
    """The MXFP8 backend (FlashInfer on CUDA, gfx950 on ROCm) a 32-wide-K ue8m0
    block-fp8 weight can run on."""
    backend = get_fp8_gemm_runner_backend()
    # the Triton block kernel's ue8m0 activation quant is CUDA-only, so gfx950 takes an MXFP8 route
    if _is_hip and _is_gfx95_supported:
        if backend.is_triton():
            return Mxfp8DenseGemmBackend.GFX95_DOT_SCALED
        if backend.is_aiter():
            return Mxfp8DenseGemmBackend.GFX95_MXFP8_AITER
        return Mxfp8DenseGemmBackend.GFX95_MXFP8_NATIVE
    # Explicit CUTLASS / CuTe-DSL only: they leave the weight untouched and store
    # the swizzled scale separately, so the block layout stays readable by Triton.
    if not (backend.is_flashinfer_cutedsl() or backend.is_flashinfer_cutlass()):
        return Mxfp8DenseGemmBackend.UNSUPPORTED
    if not (_is_cuda and get_platform().is_blackwell and is_flashinfer_available()):
        return Mxfp8DenseGemmBackend.UNSUPPORTED
    resolved = resolve_mxfp8_dense_gemm_backend()
    return resolved if resolved.is_flashinfer() else Mxfp8DenseGemmBackend.UNSUPPORTED


def can_serve_block_fp8_as_mxfp8(
    weight_block_size: list[int] | None, scale_fmt: str | None
) -> bool:
    """Whether a block-fp8 linear can run on the MXFP8 dense GEMMs instead of Triton:
    a 32-wide-K ue8m0 block weight is an MXFP8 operand (block_fp8_scale_to_mxfp8_e8m0)."""
    if weight_block_size is None or len(weight_block_size) != 2:
        return False
    if weight_block_size[1] != 32 or scale_fmt != "ue8m0":
        return False
    return not resolve_block_fp8_mxfp8_backend().is_unsupported()


def dispatch_block_fp8_mxfp8_linear(backend: Mxfp8DenseGemmBackend) -> Callable:
    """The MXFP8 linear for a block-fp8 weight served as MXFP8."""
    if (
        backend.is_flashinfer_cutlass()
        and _raw_flashinfer_mm_mxfp8.is_backend_supported("b12x", get_device_sm())
    ):
        return _b12x_or_cutlass_mxfp8_linear
    if backend.is_flashinfer_cutlass():
        return partial(
            flashinfer_mxfp8_blockscaled_linear, backend="cutlass", pin_tactic=True
        )
    if backend.is_flashinfer_cutedsl():
        return partial(
            flashinfer_mxfp8_blockscaled_linear, backend="cute-dsl", pin_tactic=True
        )
    if backend.is_gfx95_dot_scaled():
        from sglang.kernels.ops.gemm.mxfp8_amd_gfx95 import (
            dot_scaled_mxfp8_blockscaled_linear,
        )

        return dot_scaled_mxfp8_blockscaled_linear
    if backend.is_gfx95_mxfp8_native():
        from sglang.kernels.ops.gemm.mxfp8_native_amd_gfx95 import (
            mxfp8_native_blockscaled_linear,
        )

        return mxfp8_native_blockscaled_linear
    if backend.is_gfx95_mxfp8_aiter():
        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import (
            aiter_mxfp8_blockscaled_linear,
        )

        return aiter_mxfp8_blockscaled_linear
    return _unsupported_mxfp8_linear


def dispatch_w8a8_mxfp8_linear() -> Callable:
    backend = resolve_mxfp8_dense_gemm_backend()
    if backend.is_deep_gemm():
        return deepgemm_w8a8_mxfp8_linear_with_fallback
    elif backend.is_flashinfer_trtllm():
        return partial(flashinfer_mxfp8_blockscaled_linear, backend="trtllm")
    elif backend.is_flashinfer_cutlass():
        if (
            not get_fp8_gemm_runner_backend().is_flashinfer_cutlass()
            and "_raw_flashinfer_mm_mxfp8" in globals()
            and _raw_flashinfer_mm_mxfp8.is_backend_supported("b12x", get_device_sm())
        ):
            return partial(_b12x_or_cutlass_mxfp8_linear, pin_tactic=False)
        return partial(flashinfer_mxfp8_blockscaled_linear, backend="cutlass")
    elif backend.is_flashinfer_cutedsl():
        return partial(flashinfer_mxfp8_blockscaled_linear, backend="cute-dsl")
    elif backend.is_halops():
        from sglang.srt.hardware_backend.gpu.quantization.halops_linear import (
            halops_w8a8_mxfp8_linear_with_fallback,
        )

        return halops_w8a8_mxfp8_linear_with_fallback
    elif backend.is_xpu_scaled_mm():
        from sglang.srt.hardware_backend.xpu.quantization.fp8_scaled_mm import (
            xpu_mxfp8_scaled_mm_linear,
        )

        return xpu_mxfp8_scaled_mm_linear
    elif backend.is_unsupported():
        return _unsupported_mxfp8_linear

    from sglang.kernels.ops.gemm.mxfp8_amd_gfx95 import (
        dot_scaled_mxfp8_blockscaled_linear,
    )

    return dot_scaled_mxfp8_blockscaled_linear


def can_use_fused_kda_output_quant(
    linear: LinearBase,
    m: int,
    k: int,
    input_dtype: torch.dtype,
) -> bool:
    if not envs.SGLANG_ENABLE_FUSED_KDA_OUTPUT_QUANT.get() or not 1 <= m <= 8:
        return False
    # Import lazily: fp8/linear.py imports this module while defining Fp8LinearMethod.
    from sglang.srt.layers.quantization.fp8.config import Fp8Config
    from sglang.srt.layers.quantization.fp8.linear import Fp8LinearMethod

    quant_method = linear.quant_method
    if not isinstance(quant_method, Fp8LinearMethod):
        return False
    if not (
        input_dtype == torch.bfloat16
        and quant_method.block_quant
        and not quant_method.use_marlin
        and not quant_method.use_mxfp8
        and not quant_method.block_fp8_as_mxfp8
        and not (
            isinstance(quant_method.quant_config, Fp8Config)
            and quant_method.quant_config.scale_fmt == "ue8m0"
        )
        and quant_method.w8a8_block_fp8_linear
        is deepgemm_w8a8_block_fp8_linear_with_fallback
        and tuple(quant_method.weight_block_size) == (128, 128)
        and linear.bias is None
    ):
        return False

    weight = linear.weight
    weight_scale = linear.weight_scale_inv
    if weight.ndim != 2:
        return False
    n = weight.shape[0]
    if not (
        weight.dtype == torch.float8_e4m3fn
        and weight.is_cuda
        and weight.device == weight_scale.device
        and weight.shape[1] == k
        and weight.is_contiguous()
        and weight_scale.dtype == torch.float32
        and weight_scale.shape == ((n + 127) // 128, k // 128)
        and weight_scale.is_contiguous()
    ):
        return False
    return _fp8_block_gemv_enabled() and use_hopper_fp8_block_gemv(
        m, n, k, quant_method.weight_block_size
    )


def fp8_input_quant_format(weight: torch.Tensor, num_tokens: int) -> str:
    """What a fused producer may quantize the input of an MXFP8-converted linear (one
    with the rowwise copy) to: "fp8_per_token" as ``aiter.per_token_quant_hip`` for the
    rowwise GEMM, "fp8" as ``aiter_per1x128_quant`` for the bpreshuffle block GEMM, or
    "" when aiter_w8a8_block_fp8_linear must quantize it itself."""
    if getattr(weight, "_ptpc_weight", None) is None:
        return ""
    if num_tokens <= MXFP8_DENSE_PTPC_DECODE_MAX_M:
        return "fp8_per_token"
    return "fp8" if _use_aiter_bpreshuffle_gfx95 else ""
