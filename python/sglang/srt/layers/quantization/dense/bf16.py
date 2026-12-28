"""BF16 GEMM backends of the unquantized layers: selection, dispatch and warmup.

``initialize_bf16_gemm_config`` rebinds the module globals below, so other modules must
read them as ``bf16.<name>`` instead of importing them by value.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.sm120_pdl_gemv import sm120_pdl_gemv, use_sm120_pdl_gemv
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_exec, get_platform, get_spec
from sglang.srt.utils import is_cuda, is_gfx95_supported, is_hip
from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)

_is_cuda = is_cuda()
_is_gfx95 = is_hip() and is_gfx95_supported()
# AITER picks the GEMM kernel, tile and split-K by the number of tokens, so
# initialize_bf16_gemm_config sets this on gfx95 in deterministic mode and
# unquantized layers then skip AITER.
_skip_aiter_unquant = False

# Route supported decode shapes that are absent from the tuned table.
_A16W16_TRITON_MAX_K = 2048
_A16W16_TRITON_MAX_M = 64
_A16W16_TRITON_NARROW_K = 512
_A16W16_TRITON_NARROW_K_MAX_M = 512

# Unquantized GEMM shapes a model opts into on gfx950 before its weights load
# (the ROCm Muse Spark model registers its attention O projection and its DFlash
# draft's MLP; see register_gfx950_unquantized_gemm_shapes):
# * weight shapes (N, K) whose 17..64-row GEMMs run from a tile-contiguous copy
#   made in process_weights_after_loading;
# * weight shapes (N, K) whose tuned 17..128-row GEMMs read the stored weight
#   through the same split-K kernel (row-major, no copy);
# * weight shapes (N, K) that also keep a per-channel FP8 copy for the FP8 small-M
#   GEMM a model calls itself with pre-quantized activations (SGLANG_ROCM_MUSE_DENSE_FP8);
# * exact (M, N, K) GEMMs routed to the aiter Triton a16w16 kernel (wide K, where
#   the tuned table's pick for the padded M is slower).
_gfx950_tiled_weight_shapes: set[tuple[int, int]] = set()
_gfx950_rowmajor_weight_shapes: set[tuple[int, int]] = set()
_gfx950_fp8w_weight_shapes: set[tuple[int, int]] = set()
_gfx950_triton_a16w16_shapes: set[tuple[int, int, int]] = set()


def register_gfx950_unquantized_gemm_shapes(
    *, tiled_weights=(), rowmajor_weights=(), fp8_weights=(), triton_a16w16=()
) -> None:
    """Opt (N, K) weight shapes into the tiled or row-major small-M GEMM and exact
    (M, N, K) shapes into the aiter Triton a16w16 GEMM for every unquantized linear
    layer loaded afterwards in this process. No effect off gfx950."""
    _gfx950_tiled_weight_shapes.update(tuple(s) for s in tiled_weights)
    _gfx950_rowmajor_weight_shapes.update(tuple(s) for s in rowmajor_weights)
    _gfx950_fp8w_weight_shapes.update(tuple(s) for s in fp8_weights)
    _gfx950_triton_a16w16_shapes.update(tuple(s) for s in triton_a16w16)


def _prefer_triton_a16w16(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Return whether the Triton BF16 path supports this decode shape."""
    if x.dim() != 2 or weight.dim() != 2:
        return False
    k = weight.shape[1]
    max_m = (
        _A16W16_TRITON_NARROW_K_MAX_M
        if k <= _A16W16_TRITON_NARROW_K
        else _A16W16_TRITON_MAX_M
    )
    return (
        x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.shape[1] == k
        and (
            (0 < k <= _A16W16_TRITON_MAX_K and 0 < x.shape[0] <= max_m)
            or (x.shape[0], weight.shape[0], k) in _gfx950_triton_a16w16_shapes
        )
        and weight.shape[0] > 0
        and x.is_contiguous()
        and weight.is_contiguous()
    )


class Bf16GemmBackend(Enum):
    AUTO = "auto"
    CUTEDSL = "cutedsl"
    GEMV = "gemv"
    TORCH = "torch"

    def is_auto(self) -> bool:
        return self == Bf16GemmBackend.AUTO

    def is_cutedsl(self) -> bool:
        return self == Bf16GemmBackend.CUTEDSL

    def is_gemv(self) -> bool:
        return self == Bf16GemmBackend.GEMV


_BF16_GEMM_BACKEND: Bf16GemmBackend | None = None
_cutedsl_bf16_gemm = None
_use_cutedsl_bf16_gemm = None
_hopper_bf16_gemv = None
_use_hopper_bf16_gemv = None
_hopper_bf16_tiny_gemv = None
_use_hopper_bf16_tiny_gemv = None
_sm12x_bf16_gemv = None
_use_sm12x_bf16_gemv = None
_b12x_bf16_gemv = None
# One request's rows while a Qwen model is served on SM120 (0 otherwise): the
# SM120 single-request kernels (PDL GEMV, NVFP4 MoE) take up to this many rows.
_sm120_qwen_request_rows = 0
_splitk_tactic = None
_run_splitk_dense = None
_direct_default_tactic = None
_prefer_direct = None
_run_direct_dense = None
_warp_splitk_tactic = None
_run_warp_splitk_dense = None
_enable_bf16_splitk_gemm = False
_mm_bf16 = None
_flashinfer_autotuner = None
# CuTe DSL tactics lose to the hand tables and TGV/cuBLAS at M = 24/32.
_BF16_LOW_M_AUTOTUNE_MAX_M = 16
# FlashInfer's cute-dsl mm_bf16 raises, rather than falling back, unless K % CTA_K == 0.
_CUTE_DSL_BF16_CTA_K = 128

# GB300 TP16 tactics measured under CUDA graph replay with PDL and cold weights.
# Unlisted shapes, including M=64, retain the existing TGV/cuBLAS path.
_BF16_SPLITK_TUNED_TACTICS = {
    (1, 256, 8192): (64, 8, 4, 11),
    (2, 256, 8192): (64, 8, 4, 11),
    (4, 256, 8192): (64, 8, 4, 11),
    (8, 256, 8192): (64, 8, 4, 11),
    (16, 256, 8192): (64, 8, 4, 10),
    (24, 256, 8192): (64, 8, 4, 11),
    (32, 256, 8192): (64, 8, 4, 12),
    (1, 512, 8192): (64, 8, 4, 11),
    (2, 512, 8192): (64, 8, 4, 12),
    (4, 512, 8192): (64, 8, 4, 10),
    (8, 512, 8192): (64, 8, 4, 12),
    (12, 512, 8192): (64, 8, 4, 12),
    (16, 512, 8192): (64, 8, 4, 12),
    (24, 512, 8192): (64, 8, 4, 12),
    (32, 512, 8192): (64, 16, 4, 9),
    (24, 2304, 8192): (64, 32, 2, 9),
    (32, 2304, 8192): (64, 32, 2, 9),
    (1, 2560, 8192): (64, 8, 2, 10),
    (2, 2560, 8192): (64, 8, 2, 10),
    (4, 2560, 8192): (64, 8, 2, 10),
    (8, 2560, 8192): (64, 8, 2, 10),
    (16, 2560, 8192): (64, 16, 2, 11),
    (24, 2560, 8192): (64, 32, 2, 9),
    (32, 2560, 8192): (64, 32, 2, 9),
    # MuseSpark TP8 unpooler slice; only swept M are listed.
    (4, 1024, 4096): (64, 8, 4, 12),
    (8, 1024, 4096): (64, 8, 4, 12),
    (12, 1024, 4096): (64, 16, 4, 8),
    (16, 1024, 4096): (64, 16, 4, 8),
    # MuseSpark TP4 qkvg and pooler/unpooler slices on GB300, same method;
    # only swept M are listed; other M were not tuned and stay on TGV/cuBLAS.
    (24, 4608, 8192): (64, 32, 2, 9),
    (32, 4608, 8192): (64, 32, 2, 9),
    (1, 1024, 8192): (64, 16, 4, 10),
    (2, 1024, 8192): (64, 16, 4, 10),
    (4, 1024, 8192): (64, 16, 4, 10),
    (8, 1024, 8192): (64, 16, 4, 10),
    (12, 1024, 8192): (64, 16, 4, 10),
    (16, 1024, 8192): (64, 16, 4, 10),
    (24, 1024, 8192): (64, 16, 4, 10),
    (32, 1024, 8192): (64, 16, 4, 10),
    # Qwen4-Exp TP4 decode shapes, measured on B300 (sm103) under CUDA graph replay;
    # unlisted (m, n, k) keep the CuTe DSL/cuBLAS path.
    (1, 320, 2560): (64, 8, 4, 11),
    (1, 512, 2560): (64, 8, 4, 11),
    (1, 640, 2560): (64, 8, 4, 10),
    (1, 2560, 1536): (64, 8, 2, 6),
    (1, 2560, 2560): (64, 8, 2, 6),
    (1, 3584, 2560): (64, 8, 2, 6),
    (1, 4096, 2560): (64, 8, 2, 6),
    (1, 4120, 2560): (64, 8, 2, 6),
    (2, 320, 2560): (64, 8, 4, 10),
    (2, 512, 2560): (64, 8, 4, 11),
    (2, 640, 2560): (64, 8, 4, 11),
    (2, 2560, 1536): (64, 8, 2, 6),
    (2, 2560, 2560): (64, 8, 2, 6),
    (2, 3584, 2560): (64, 8, 2, 6),
    (2, 4096, 2560): (64, 8, 2, 6),
    (2, 4120, 2560): (64, 8, 2, 6),
    (3, 320, 2560): (64, 8, 4, 10),
    (3, 512, 2560): (64, 8, 4, 10),
    (3, 640, 2560): (64, 8, 4, 10),
    (3, 2560, 1536): (64, 8, 2, 6),
    (3, 2560, 2560): (64, 8, 2, 6),
    (3, 3584, 2560): (64, 8, 2, 6),
    (3, 4096, 2560): (64, 8, 2, 6),
    (3, 4120, 2560): (64, 8, 2, 6),
    (4, 320, 2560): (64, 8, 4, 12),
    (4, 512, 2560): (64, 8, 4, 10),
    (4, 640, 2560): (64, 8, 4, 11),
    (4, 2560, 1536): (64, 8, 2, 6),
    (4, 2560, 2560): (64, 8, 2, 6),
    (4, 3584, 2560): (64, 8, 2, 6),
    (4, 4096, 2560): (64, 8, 2, 6),
    (4, 4120, 2560): (64, 8, 2, 6),
    (8, 320, 2560): (64, 8, 4, 11),
    (8, 512, 2560): (64, 8, 4, 10),
    (8, 640, 2560): (64, 8, 4, 11),
    (8, 2560, 1536): (64, 8, 2, 10),
    (8, 2560, 2560): (64, 8, 2, 6),
    (8, 3584, 2560): (64, 8, 2, 6),
    (8, 4096, 2560): (64, 8, 2, 6),
    (8, 4120, 2560): (64, 8, 2, 6),
    # GB300: DFLASH draft candidate head (202048-vocab org shard), TP8.
    (7, 25256, 8192): (64, 8, 1, 12),
}

# FlashInfer warp split-K (output_tile, token_tile, k_tile, stages, b_loader_warps),
# MuseSpark TP4/TP8 on GB300 of the per-M best.
# Takes precedence over _BF16_SPLITK_TUNED_TACTICS.
_BF16_WARP_SPLITK_TUNED_TACTICS = {
    # TP4 qkvg, o_proj and unpooler slice.
    (1, 4608, 8192): (32, 8, 256, 10, 2),
    (2, 4608, 8192): (32, 8, 256, 10, 2),
    (4, 4608, 8192): (32, 8, 256, 10, 2),
    (8, 4608, 8192): (32, 8, 256, 10, 2),
    (12, 4608, 8192): (32, 16, 256, 9, 2),
    (16, 4608, 8192): (32, 16, 256, 9, 2),
    (1, 8192, 2048): (16, 8, 256, 4, 2),
    (2, 8192, 2048): (16, 8, 256, 4, 2),
    (4, 8192, 2048): (16, 8, 256, 4, 2),
    (8, 8192, 2048): (16, 8, 256, 4, 2),
    (12, 8192, 2048): (32, 16, 256, 4, 2),
    (16, 8192, 2048): (32, 16, 256, 4, 2),
    (1, 2048, 4096): (16, 8, 256, 15, 2),
    (2, 2048, 4096): (16, 8, 256, 15, 2),
    (4, 2048, 4096): (16, 8, 256, 15, 2),
    (8, 2048, 4096): (16, 8, 256, 15, 2),
    (12, 2048, 4096): (16, 16, 256, 12, 2),
    (16, 2048, 4096): (16, 16, 256, 12, 2),
    (24, 2048, 4096): (32, 16, 256, 9, 2),
    (32, 2048, 4096): (32, 16, 256, 9, 2),
    # TP8 qkvg, o_proj and unpooler slice.
    (1, 2304, 8192): (16, 8, 256, 16, 2),
    (2, 2304, 8192): (16, 8, 256, 16, 2),
    (4, 2304, 8192): (16, 8, 256, 16, 2),
    (8, 2304, 8192): (16, 8, 256, 16, 2),
    (12, 2304, 8192): (16, 16, 256, 13, 2),
    (16, 2304, 8192): (16, 16, 256, 13, 2),
    (1, 8192, 1024): (32, 8, 128, 8, 2),
    (2, 8192, 1024): (32, 8, 128, 8, 2),
    (4, 8192, 1024): (32, 8, 128, 8, 2),
    (8, 8192, 1024): (32, 8, 128, 8, 2),
    (12, 8192, 1024): (32, 16, 256, 4, 2),
    (16, 8192, 1024): (32, 16, 256, 4, 2),
    (1, 1024, 4096): (16, 8, 256, 16, 2),
    (2, 1024, 4096): (16, 8, 256, 16, 2),
    (24, 1024, 4096): (16, 16, 256, 10, 2),
    (32, 1024, 4096): (16, 16, 256, 10, 2),
    # GB300, measured on the DFLASH draft of Muse Spark
    (8, 2048, 8192): (16, 8, 256, 16, 2),
    (16, 2048, 8192): (16, 16, 256, 13, 2),
    (24, 2048, 8192): (16, 32, 256, 9, 2),
    (32, 2048, 8192): (32, 16, 256, 8, 2),
    # hidden 8192 / intermediate 28672 / 64q8kv heads (also Llama-3-70B-class) at TP4:
    # gate_up, down, qkv; the qkv rows replace the split-K tactics above.
    # Then the TP4 candidate head (202048-vocab org shard).
    (8, 14336, 8192): (16, 8, 128, 12, 2),
    (16, 14336, 8192): (32, 16, 256, 9, 2),
    (8, 8192, 7168): (32, 8, 128, 10, 1),
    (16, 8192, 7168): (32, 16, 256, 4, 2),
    (8, 2560, 8192): (32, 8, 256, 11, 1),
    (16, 2560, 8192): (32, 16, 256, 9, 1),
    (7, 50512, 8192): (16, 8, 256, 9, 2),
    (14, 50512, 8192): (16, 16, 256, 4, 2),
    # Same model shapes at TP8: gate_up, down, qkv.
    (8, 7168, 8192): (16, 8, 256, 6, 2),
    (16, 7168, 8192): (16, 16, 256, 4, 2),
    (8, 8192, 3584): (32, 8, 256, 5, 2),
    (16, 8192, 3584): (32, 16, 128, 8, 1),
    (8, 1280, 8192): (16, 8, 256, 11, 2),
    (16, 1280, 8192): (16, 16, 256, 13, 2),
    (24, 1280, 8192): (32, 8, 256, 9, 2),
    (32, 1280, 8192): (32, 16, 256, 9, 2),
}

# GLM-5 TP4 decode on SM107 (Vera Rubin NVL72), added to the active table on SM107 only;
# FlashInfer's default tactics, each faster than TGV/cuBLAS/fused_a per call with PDL.
_BF16_SM107_WARP_SPLITK_TUNED_TACTICS = {
    # o_proj.
    (1, 6144, 4096): (32, 8, 256, 11, 2),
    (4, 6144, 4096): (32, 8, 256, 11, 2),
    (5, 6144, 4096): (32, 8, 256, 11, 2),
    (20, 6144, 4096): (32, 32, 256, 6, 2),
    # fused_qkv_a.
    (1, 2624, 6144): (16, 8, 256, 16, 2),
    (4, 2624, 6144): (16, 8, 256, 16, 2),
    (5, 2624, 6144): (16, 8, 256, 16, 2),
    (20, 2624, 6144): (16, 32, 256, 9, 2),
    # Indexer wk and weights_proj.
    (5, 160, 6144): (16, 8, 256, 16, 2),
    # Shared expert gate_up and down.
    (1, 1024, 6144): (16, 8, 256, 16, 2),
    (4, 1024, 6144): (16, 8, 256, 16, 2),
    (5, 1024, 6144): (16, 8, 256, 16, 2),
    (20, 1024, 6144): (16, 16, 256, 13, 2),
    (1, 6144, 512): (32, 8, 128, 4, 1),
    (4, 6144, 512): (32, 8, 128, 4, 1),
    (5, 6144, 512): (32, 8, 128, 4, 1),
}
# fused_qkv_a keys that leave the fused_a JIT (M <= 16) for warp split-K on SM107.
_BF16_SM107_FUSED_A_SPLITK_KEYS = frozenset(
    {(1, 2624, 6144), (4, 2624, 6144), (5, 2624, 6144)}
)
_use_sm107_splitk_tactics = False
# The warp split-K table in use; rebound by initialize_bf16_gemm_config.
_active_warp_splitk_tactics = _BF16_WARP_SPLITK_TUNED_TACTICS
_BF16_SM107_REGISTERED_CLUSTER_TACTICS: dict[
    tuple[int, int, int], tuple[int, int, int, int]
] = {}
_BF16_SM107_REGISTERED_WARP_TACTICS: dict[
    tuple[int, int, int], tuple[int, int, int, int, int]
] = {}


def register_sm107_bf16_splitk_tactics(
    *,
    cluster: Mapping[tuple[int, int, int], tuple[int, int, int, int]],
    warp: Mapping[tuple[int, int, int], tuple[int, int, int, int, int]],
) -> None:
    _BF16_SM107_REGISTERED_CLUSTER_TACTICS.update(cluster)
    _BF16_SM107_REGISTERED_WARP_TACTICS.update(warp)
    if _use_sm107_splitk_tactics:
        _active_warp_splitk_tactics.update(warp)


def use_bf16_splitk_gemm(m: int, n: int, k: int) -> bool:
    key = (m, n, k)
    return (
        key in _BF16_SPLITK_TUNED_TACTICS
        or key in _active_warp_splitk_tactics
        or (_use_sm107_splitk_tactics and key in _BF16_SM107_REGISTERED_CLUSTER_TACTICS)
    )


def prefer_bf16_splitk_over_fused_a(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        _use_sm107_splitk_tactics
        and (x.shape[0], *weight.shape) in _BF16_SM107_FUSED_A_SPLITK_KEYS
    )


def precompile_splitk_tactics(
    keys: Iterable[tuple[int, int, int]] | None = None,
) -> bool:
    """JIT-compile every tuned tactic (or only ``keys``) through the real dispatch,
    so CUDA graph capture never hits a cold kernel."""
    if not _enable_bf16_splitk_gemm:
        return False
    if keys is None:
        keys = {
            **_BF16_SPLITK_TUNED_TACTICS,
            **_active_warp_splitk_tactics,
            **(
                _BF16_SM107_REGISTERED_CLUSTER_TACTICS
                if _use_sm107_splitk_tactics
                else {}
            ),
        }
    device = torch.cuda.current_device()
    for m, n, k in keys:
        x = torch.zeros(m, k, dtype=torch.bfloat16, device=device)
        weight = torch.zeros(n, k, dtype=torch.bfloat16, device=device)
        out = torch.empty(m, n, dtype=torch.bfloat16, device=device)
        _bf16_splitk_gemm_out(x, weight, None, out)
    torch.cuda.synchronize()
    return True


def precompile_sm107_splitk_tactics() -> bool:
    return _use_sm107_splitk_tactics and precompile_splitk_tactics(
        keys=_BF16_SM107_WARP_SPLITK_TUNED_TACTICS
    )


def initialize_bf16_gemm_config(model_architectures: Sequence[str] = ()) -> None:
    global _BF16_GEMM_BACKEND
    global _cutedsl_bf16_gemm, _use_cutedsl_bf16_gemm
    global _splitk_tactic
    global _run_splitk_dense
    global _direct_default_tactic
    global _prefer_direct
    global _run_direct_dense
    global _warp_splitk_tactic, _run_warp_splitk_dense
    global _enable_bf16_splitk_gemm, _use_sm107_splitk_tactics
    global _active_warp_splitk_tactics
    global _mm_bf16, _flashinfer_autotuner
    global _skip_aiter_unquant
    global _sm12x_bf16_gemv, _use_sm12x_bf16_gemv, _b12x_bf16_gemv
    global _sm120_qwen_request_rows

    _skip_aiter_unquant = (
        _is_gfx95 and get_exec().deterministic.enable_deterministic_inference
    )

    backend_str = get_exec().kernel.bf16_gemm_backend
    if backend_str == "auto" and get_platform().is_sm100:
        backend_str = (
            "torch"
            if get_exec().deterministic.enable_deterministic_inference
            else "cutedsl"
        )

    backend = Bf16GemmBackend(backend_str)

    if backend.is_gemv():
        if torch.cuda.get_device_capability()[0] not in (9, 12):
            raise ValueError("--bf16-gemm-backend gemv requires SM90 (Hopper) or SM12x")

        global _hopper_bf16_gemv, _use_hopper_bf16_gemv
        global _hopper_bf16_tiny_gemv, _use_hopper_bf16_tiny_gemv
        from sglang.kernels.ops.gemm.hopper_bf16_gemv import (
            hopper_bf16_gemv,
            use_hopper_bf16_gemv,
        )

        _hopper_bf16_gemv = hopper_bf16_gemv
        _use_hopper_bf16_gemv = use_hopper_bf16_gemv

        if get_platform().is_sm90:
            from sglang.kernels.ops.gemm.hopper_bf16_tiny_gemv import (
                hopper_bf16_tiny_gemv,
                use_hopper_bf16_tiny_gemv,
            )

            _hopper_bf16_tiny_gemv = hopper_bf16_tiny_gemv
            _use_hopper_bf16_tiny_gemv = use_hopper_bf16_tiny_gemv
    elif backend.is_cutedsl():
        if get_exec().deterministic.enable_deterministic_inference:
            raise ValueError(
                "--bf16-gemm-backend cutedsl is batch-size dependent and cannot "
                "be combined with --enable-deterministic-inference"
            )
        if not get_platform().is_sm100:
            raise ValueError(
                f"--bf16-gemm-backend {backend.value} requires SM100/SM103 (Blackwell)"
            )

        from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import (
            cutedsl_bf16_gemm,
            use_cutedsl_bf16_gemm,
        )

        _cutedsl_bf16_gemm = cutedsl_bf16_gemm
        _use_cutedsl_bf16_gemm = use_cutedsl_bf16_gemm

    _enable_bf16_splitk_gemm = False
    _use_sm107_splitk_tactics = False
    _active_warp_splitk_tactics = _BF16_WARP_SPLITK_TUNED_TACTICS
    _mm_bf16 = None
    if backend.is_cutedsl():
        from flashinfer.gemm.kernels.dense_bf16_gemm_direct import (
            default_tactic,
            prefer_direct_bf16_gemm_sm100,
            run_direct_dense,
        )
        from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import (
            SplitKTactic,
            run_splitk_dense,
        )
        from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (
            WarpSplitKTactic,
            run_warp_splitk_dense,
        )

        _splitk_tactic = SplitKTactic
        _run_splitk_dense = run_splitk_dense
        _direct_default_tactic = default_tactic
        _prefer_direct = prefer_direct_bf16_gemm_sm100
        _run_direct_dense = run_direct_dense
        _warp_splitk_tactic = WarpSplitKTactic
        _run_warp_splitk_dense = run_warp_splitk_dense
        _enable_bf16_splitk_gemm = True
        if get_platform().device_sm == 107:
            _active_warp_splitk_tactics = {
                **_BF16_WARP_SPLITK_TUNED_TACTICS,
                **_BF16_SM107_WARP_SPLITK_TUNED_TACTICS,
                **_BF16_SM107_REGISTERED_WARP_TACTICS,
            }
            _use_sm107_splitk_tactics = True
        elif not get_exec().kernel.disable_flashinfer_autotune:
            from flashinfer.autotuner import AutoTuner
            from flashinfer.gemm import mm_bf16

            _mm_bf16 = mm_bf16
            _flashinfer_autotuner = AutoTuner.get()

    _sm12x_bf16_gemv = _use_sm12x_bf16_gemv = _b12x_bf16_gemv = None
    if (
        backend.is_auto()
        and get_platform().is_sm120
        and not get_exec().deterministic.enable_deterministic_inference
    ):
        from sglang.kernels.ops.gemm.sm12x_bf16_gemv import (
            b12x_bf16_gemv,
            sm12x_bf16_gemv,
            use_sm12x_bf16_gemv,
        )

        _sm12x_bf16_gemv = sm12x_bf16_gemv
        _use_sm12x_bf16_gemv = use_sm12x_bf16_gemv
        _b12x_bf16_gemv = b12x_bf16_gemv

    # Qwen models on SM120: one request's rows are one decode token, or its
    # speculative verify tokens.
    _sm120_qwen_request_rows = 0
    if (
        backend.is_auto()
        and get_platform().is_sm120
        and not get_exec().deterministic.enable_deterministic_inference
        and any(arch.startswith("Qwen") for arch in model_architectures)
    ):
        _sm120_qwen_request_rows = get_spec().speculative_num_draft_tokens or 1

    _BF16_GEMM_BACKEND = backend


def _bf16_gemm_dispatch_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _use_bf16_tiny_gemv(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> bool:
    return (
        _use_hopper_bf16_tiny_gemv is not None
        and bias is None
        and x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and _use_hopper_bf16_tiny_gemv(
            x.numel() // x.shape[-1], weight.shape[0], weight.shape[1]
        )
    )


def _bf16_splitk_gemm_out(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
) -> torch.Tensor:
    m, n, k = x_2d.shape[0], weight.shape[0], weight.shape[1]
    key = (m, n, k)
    if _use_sm107_splitk_tactics:
        sm107_cluster = _BF16_SM107_REGISTERED_CLUSTER_TACTICS.get(key)
        if sm107_cluster is not None:
            _run_splitk_dense(
                x_2d,
                weight.T,
                bias,
                out,
                True,
                _splitk_tactic(*sm107_cluster),
            )
            return out
    warp_tactic = _active_warp_splitk_tactics.get(key)
    if warp_tactic is not None:
        _run_warp_splitk_dense(
            x_2d, weight.T, out, True, _warp_splitk_tactic(*warp_tactic), bias
        )
    elif bias is None and _prefer_direct(m, n, k):
        tactic = _direct_default_tactic(m, n, k)
        _run_direct_dense(x_2d, weight.T, out, True, tactic)
    else:
        tactic = _splitk_tactic(*_BF16_SPLITK_TUNED_TACTICS[key])
        _run_splitk_dense(
            x_2d,
            weight.T,
            bias,
            out,
            True,
            tactic,
        )
    return out


def _bf16_splitk_gemm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    x_2d = x.view(-1, x.shape[-1])
    out = torch.empty((x_2d.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    _bf16_splitk_gemm_out(x_2d, weight, bias, out)
    return out.view(*x.shape[:-1], weight.shape[0])


def _bf16_low_m_autotune(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Use autotuned low-M kernels for CUDA graphs, avoiding eager dispatch overhead.

    Under FlashInfer autotune, every other eligible call profiles M <= 16 bias-free.
    """
    if _mm_bf16 is None:
        return None
    m = x.numel() // x.shape[-1]
    taken = (
        bias is None
        and 0 < m <= _BF16_LOW_M_AUTOTUNE_MAX_M
        and (
            torch.compiler.is_compiling()
            or get_is_capture_mode()
            or is_in_prefill_graph_scope()
            or (x.is_cuda and torch.cuda.is_current_stream_capturing())
        )
    )
    if not (taken or (m > 0 and _flashinfer_autotuner.is_tuning_mode)):
        return None
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and weight.shape[1] % _CUTE_DSL_BF16_CTA_K == 0
        and not weight.requires_grad
    ):
        return None
    output = _mm_bf16(
        x.view(-1, x.shape[-1])[:_BF16_LOW_M_AUTOTUNE_MAX_M],
        weight.T,
        None,
        pdl=True,
        out=out if taken else None,
        backend="cute-dsl",
    )
    return output.view(*x.shape[:-1], weight.shape[0]) if taken else None


def _bf16_gemm_dispatch_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    addend: torch.Tensor | None = None,
) -> torch.Tensor:
    output = _bf16_low_m_autotune(x, weight, bias)
    if output is not None:
        return output if addend is None else output.add_(addend)
    m = x.numel() // x.shape[-1]
    if _sm120_pdl_gemv_eligible(x, weight, bias, rows=m):
        output = sm120_pdl_gemv(x, weight)
    elif _enable_bf16_splitk_gemm and use_bf16_splitk_gemm(
        m, weight.shape[0], weight.shape[1]
    ):
        output = _bf16_splitk_gemm(x, weight, bias)
    elif _use_bf16_tiny_gemv(x, weight, bias):
        output = _hopper_bf16_tiny_gemv(x.view(-1, x.shape[-1]), weight).view(
            *x.shape[:-1], -1
        )
    elif (
        _use_hopper_bf16_gemv is not None
        and bias is None
        and _use_hopper_bf16_gemv(m, weight.shape[0], weight.shape[1])
        # The GEMV reads x and weight with 16-byte vector loads;
        # other layouts take the cuBLAS routes below.
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    ):
        output = _hopper_bf16_gemv(x.view(-1, x.shape[-1]), weight).view(
            *x.shape[:-1], -1
        )
    elif (
        _use_cutedsl_bf16_gemm is not None
        and _use_cutedsl_bf16_gemm(m, weight.shape[0], weight.shape[1])
        and x.is_contiguous()
        and weight.is_contiguous()
    ):
        output = _cutedsl_bf16_gemm(x.view(-1, x.shape[-1]), weight, bias).view(
            *x.shape[:-1], -1
        )
    elif addend is not None:
        # cuBLAS folds the addend in through the GEMM beta input;
        # a bias would need a third operand, so callers must exclude it.
        assert bias is None
        return torch.addmm(addend, x, weight.t(), out=addend)
    else:
        return F.linear(x, weight, bias)

    if addend is not None:
        output.add_(addend)
    return output


@register_custom_op(fake_impl=_bf16_gemm_dispatch_fake)
def bf16_gemm_dispatch(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    return _bf16_gemm_dispatch_impl(x, weight, bias)


def warmup_bf16_gemms(model: torch.nn.Module, max_m: int) -> None:
    from sglang.srt.layers.linear import LinearBase

    # Imported here because dense.linear imports this module.
    from sglang.srt.layers.quantization.dense.linear import UnquantizedLinearMethod

    weights = {}
    for module in model.modules():
        if not isinstance(module, LinearBase) or not isinstance(
            module.quant_method, UnquantizedLinearMethod
        ):
            continue
        w = module.weight
        if w.dim() == 2 and w.dtype == torch.bfloat16:
            weights.setdefault((tuple(w.shape), w.stride()), w)
    ms = set()
    p = 1
    while p <= max_m:
        # cuBLASLt picks kernels per M, including by M alignment.
        ms.update((p, p + 1, p * 3 // 2, p * 3 // 2 + 7))
        p *= 2
    ms = sorted(m for m in ms if m <= max_m)
    tic = time.perf_counter()
    with torch.inference_mode():
        for w in weights.values():
            n, k = w.shape
            x = torch.zeros((max_m, k), dtype=torch.bfloat16, device=w.device)
            for m in ms:
                _bf16_gemm_dispatch_impl(x[:m], w, None)
                _bf16_gemm_dispatch_impl(
                    x[:m],
                    w,
                    None,
                    addend=torch.zeros((m, n), dtype=w.dtype, device=w.device),
                )
            del x
        torch.cuda.synchronize()
    torch.cuda.empty_cache()
    logger.info(
        f"bf16 GEMM warmup: {len(weights)} weight shapes x {len(ms)} M values "
        f"(max {max_m}) in {time.perf_counter() - tic:.1f}s"
    )


def _can_accumulate_into_addend(
    *,
    weight: torch.Tensor,
    x: torch.Tensor,
    addend: torch.Tensor,
    bias: torch.Tensor | None,
) -> bool:
    if not _is_cuda or torch.compiler.is_compiling():
        return False
    # Batch-invariant mode overrides aten::mm and aten::addmm,
    # but not aten::addmm.out, so deterministic inference keeps a separate add.
    if is_batch_invariant_mode_enabled():
        return False
    # x.is_cuda also keeps the CPU AMX route in apply().
    if bias is not None or x.ndim != 2 or not x.is_cuda:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    return (
        addend.dtype == torch.bfloat16
        and addend.is_contiguous()
        and addend.shape == (x.shape[0], weight.shape[0])
        and not (x.requires_grad or addend.requires_grad or weight.requires_grad)
    )


def _sm12x_bf16_gemv_eligible(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> bool:
    return (
        _sm12x_bf16_gemv is not None
        and not torch.compiler.is_compiling()
        and not is_batch_invariant_mode_enabled()
        and not (x.requires_grad or weight.requires_grad)
        and (bias is None or not bias.requires_grad)
        and _use_sm12x_bf16_gemv(x, weight, bias)
    )


def sm120_qwen_request_rows() -> int:
    """One request's rows while a Qwen model is served on SM120, else 0."""
    return _sm120_qwen_request_rows


def _sm120_pdl_gemv_eligible(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    layer: torch.nn.Module | None = None,
    *,
    rows: int | None = None,
) -> bool:
    if _sm120_qwen_request_rows == 0:
        return False
    if rows is None:
        rows = x.numel() // x.shape[-1]
    # MoE routers stay on the GEMM: the GEMV's rounding can change expert choice.
    return (
        rows <= _sm120_qwen_request_rows
        and not getattr(layer, "is_moe_router", False)
        and not torch.compiler.is_compiling()
        and not is_batch_invariant_mode_enabled()
        and not (x.requires_grad or weight.requires_grad)
        and use_sm120_pdl_gemv(x, weight, bias)
    )


def _sm12x_bf16_gemv_writes(
    out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, dtype: torch.dtype
) -> bool:
    # The GEMV stores row m at out + m * out.stride(0); rows must not overlap.
    return (
        out.dtype == dtype
        and out.device == x.device
        and out.stride(-1) == 1
        and (out.shape[0] <= 1 or out.stride(0) >= weight.shape[0])
    )


def sm12x_fp32_lm_head_applies(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None
) -> bool:
    return _sm12x_bf16_gemv_eligible(x, weight) and (
        out is None or _sm12x_bf16_gemv_writes(out, x, weight, torch.float32)
    )


def sm12x_fp32_lm_head(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None
) -> torch.Tensor:
    """FP32 logits of a BF16 LM head for sm12x_fp32_lm_head_applies operands."""
    if x.numel() != x.shape[-1]:
        return _sm12x_bf16_gemv(x, weight, out_dtype=torch.float32, out=out)
    # One row: b12x's SIMT GEMV errs 4.1e-7 vs 7.4e-7 for cuBLAS and 1.2e-5 for
    # the Triton GEMV (2304 -> 201024, FP64 reference), at the same 608 us on RTX
    # PRO 6000; at 2-16 rows the Triton GEMV's error equals cuBLAS's.
    if out is None:
        out = x.new_empty((1, weight.shape[0]), dtype=torch.float32)
    _b12x_bf16_gemv(x=x.reshape(1, -1), weight=weight, out=out)
    return out.view(*x.shape[:-1], weight.shape[0])


def sm12x_bf16_lm_head_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return _sm12x_bf16_gemv_eligible(x, weight)


def sm12x_bf16_lm_head(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _sm12x_bf16_gemv(x, weight)


def bf16_gemm_needs_autotune() -> bool:
    return _mm_bf16 is not None


def get_bf16_gemm_backend() -> Bf16GemmBackend:
    global _BF16_GEMM_BACKEND
    if _BF16_GEMM_BACKEND is None:
        _BF16_GEMM_BACKEND = Bf16GemmBackend.AUTO
    return _BF16_GEMM_BACKEND
