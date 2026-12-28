# SPDX-License-Identifier: Apache-2.0
"""AITER block-FP8 linears on AMD GPUs, with their weight and scale layouts."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import contextmanager
from functools import lru_cache

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.ops.fp8_block import triton_w8a8_block_fp8_linear
from sglang.srt.utils import is_gfx942_supported, is_gfx1250_supported
from sglang.srt.utils.aiter import (
    use_aiter,
    use_aiter_bpreshuffle_gfx95,
    use_aiter_gfx95,
)

logger = logging.getLogger(__name__)

_is_gfx1250_supported = is_gfx1250_supported()


# gfx1250 (RDNA4) cannot compile the AITER CK quant/GEMM kernels, and even when
# CK builds it lacks the MFMA/WMMA instructions those kernels rely on. Force the
# pure-triton block-fp8 path on gfx1250.
_use_aiter_ck = use_aiter() and not _is_gfx1250_supported
_use_aiter_gfx95 = use_aiter_gfx95()
_use_aiter_gfx942 = _use_aiter_ck and is_gfx942_supported()
# Conservative, not a tuned crossover: ptpc beat block-fp8 up to M=512 on
# MiniMax-M3 TP4 gfx950 shapes, but lost past M=64 on narrow ones (K=768).
MXFP8_DENSE_PTPC_DECODE_MAX_M = 128
# ROCm 7.0 hipcc miscompiles gemm_a8w8_blockscale_bpreshuffle on gfx95 (#23319).
_use_aiter_bpreshuffle_gfx95 = use_aiter_bpreshuffle_gfx95()
# gfx95 + ROCm < 7.2: bpreshuffle CK is disabled (above), and the non-bpreshuffle
# fallback ck_gemm_a8w8_blockscale returns NaN above a per-shape M for some shapes
# (measured NaN onset: (2560,4096)@M>=4096, (4096,1024)@M>=8192 at TP8; at TP4 the
# attn proj (4608,4096)@M>=2048 and o_proj (4096,2048)@M>=4096), corrupting prefill.
# Map each affected (n, k) to the largest M for which CK is confirmed correct
# (conservative = last verified-safe M). Keep the faster CK path at/below that M and
# fall back to the numerically-correct Triton FP8 GEMM above it. Fixed in ROCm 7.2.
_AITER_GFX95_CK_W8A8_MAX_SAFE_M = {
    (2560, 4096): 2048,
    (4096, 1024): 4096,
    (4096, 2048): 2048,  # TP4 o_proj (TP8 shape was (4096, 1024))
    (4608, 4096): 512,  # TP4 attn qkv/gate proj: CK NaN at M>=2048 on ROCm 7.0
}


if _use_aiter_ck:
    import aiter
    from aiter import gemm_a8w8_blockscale as ck_gemm_a8w8_blockscale
    from aiter import (
        gemm_a8w8_blockscale_bpreshuffle,
        get_hip_quant,
    )
    from aiter.ops.triton.gemm_a8w8_blockscale import (
        gemm_a8w8_blockscale as triton_gemm_a8w8_blockscale,
    )

    aiter_per1x128_quant = get_hip_quant(aiter.QuantType.per_1x128)
    from aiter.ops.quant import per_group_quant_hip

_use_aiter_mxfp8_gfx1250 = False
if use_aiter() and _is_gfx1250_supported:
    try:
        from aiter import dtypes as aiter_dtypes
        from aiter.ops.gemm_op_a8w8 import (
            gemm_a8w8_blockscale_bpreshuffle as aiter_mxfp8_gemm_bpreshuffle,
        )
        from aiter.ops.quant import per_group_quant_hip as aiter_per_group_quant
        from aiter.ops.shuffle import shuffle_weight as aiter_shuffle_weight

        _use_aiter_mxfp8_gfx1250 = True
    except ImportError:
        pass


# Force CK bpreshuffle (not Triton) for the dense w8a8-block GEMMs (MLA q/kv/o
# projections), to match ATOM (CK preshuffle; Triton FP8 blockscale is slower).
# Default OFF; DeepseekV4 enables it via set_force_ck_w8a8(True).
_FORCE_CK_W8A8: bool = False


def set_force_ck_w8a8(enabled: bool = True) -> None:
    global _FORCE_CK_W8A8
    _FORCE_CK_W8A8 = enabled


# DeepSeek-V4 dense 128x128 block-fp8 linears on aiter's e8m0 mxscale bpreshuffle
# GEMM (SGLANG_DSV4_DENSE_MXSCALE). DeepseekV4 enables it via
# set_dense_mxscale(True) before its weights load, like set_force_ck_w8a8.
_DENSE_MXSCALE: bool = False

# (N, K) where the e8m0 GEMM (with aiter's dsv4 mxscale tuned rows) beats the
# fp32-scale bpreshuffle GEMM (incl. aiter #6004/#6029 tuned rows) on gfx950,
# cold-weight, over the decode M range. See dsv4_perf_opt reports/dense_gemm.md.
# (512, 7168) (DSpark draft wkv) is untuned on the e8m0 side and loses at M>=96.
DSV4_DENSE_MXSCALE_DEFAULT_SHAPES = frozenset(
    {
        (2048, 7168),  # wqkv_a
        (1536, 7168),  # wq_a (unfused: DSpark draft)
        (8192, 1536),  # wq_b TP8, indexer wq_b
        (16384, 1536),  # wq_b TP4
        (65536, 1536),  # wq_b attn-TP1 (DP attention)
        (7168, 2048),  # wo_b TP8
        (7168, 4096),  # wo_b TP4
        (7168, 16384),  # wo_b attn-TP1 (DP attention)
        (6144, 7168),  # shared expert w13, TP1
        (7168, 3072),  # shared expert w2, TP1
        (768, 7168),  # shared expert w13, TP8
        (7168, 384),  # shared expert w2, TP8
        (7168, 21504),  # DSpark main_proj
    }
)


@lru_cache(maxsize=1)
def aiter_has_dense_mxscale() -> bool:
    """Whether the installed aiter dispatches e8m0 block scales in
    gemm_a8w8_blockscale_bpreshuffle. Older aiter takes the e8m0 bytes as fp32
    scales and silently returns wrong results."""
    try:
        from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config  # noqa: F401
    except Exception:
        return False
    return True


def set_dense_mxscale(enabled: bool = True) -> None:
    global _DENSE_MXSCALE
    if enabled and not aiter_has_dense_mxscale():
        logger.warning(
            "SGLANG_DSV4_DENSE_MXSCALE is set but the installed aiter has no e8m0 "
            "mxscale bpreshuffle GEMM; keeping the fp32-scale GEMM."
        )
        enabled = False
    _DENSE_MXSCALE = enabled


@lru_cache(maxsize=1)
def _dense_mxscale_shapes() -> frozenset | None:
    """The (N, K) whitelist, or None for every shape."""
    spec = envs.SGLANG_DSV4_DENSE_MXSCALE_SHAPES.get().strip()
    if not spec:
        return DSV4_DENSE_MXSCALE_DEFAULT_SHAPES
    if spec.lower() == "all":
        return None
    shapes = set()
    for item in spec.split(","):
        n, k = item.strip().split(":")
        shapes.add((int(n), int(k)))
    return frozenset(shapes)


def dense_mxscale_wanted(n: int, k: int) -> bool:
    if not (_DENSE_MXSCALE and _use_aiter_bpreshuffle_gfx95):
        return False
    shapes = _dense_mxscale_shapes()
    return shapes is None or (n, k) in shapes


def is_e8m0_scale(scale: torch.Tensor | None) -> bool:
    return scale is not None and scale.dtype == torch.float8_e8m0fnu


def dense_mxscale_ready(*linears) -> bool:
    """Whether every given linear consumes e8m0 (mxscale) activations, i.e. a
    shared producer of their fp8 operand should emit ue8m0 scales."""
    if not _DENSE_MXSCALE:
        return False
    for linear in linears:
        if linear is None:
            continue
        weight = getattr(linear, "weight", None)
        if getattr(weight, "_mxscale_w_scale", None) is None:
            return False
    return True


def quant_fp8_e8m0_128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token 1x128 fp8 quant with ue8m0 scales, the scale bytes column-major
    ([K/128, M] storage viewed as [M, K/128]) as the mxscale GEMM reads them."""
    return per_group_quant_hip(
        x,
        quant_dtype=aiter.dtypes.fp8,
        group_size=128,
        transpose_scale=True,
        scale_type=torch.float8_e8m0fnu,
    )


def materialize_bpreshuffle_fp8_scale(scale: torch.Tensor) -> torch.Tensor:
    """Materialize the physical scale layout consumed by gfx95 bpreshuffle GEMM."""
    return scale.t().contiguous().t() if scale.dim() == 2 else scale


def view_aiter_fused_rms_transposed_fp8_scale(scale: torch.Tensor) -> torch.Tensor:
    """Zero-copy view of a ``transpose_scale=True`` fp8 group scale.

    Producer-neutral counterpart of ``materialize_bpreshuffle_fp8_scale``. When an
    AITER quant/fused-RMS kernel is asked for ``transpose_scale=True`` it writes the
    per-token group scale directly in physical ``[num_groups, tokens]`` byte order
    behind a row-major-looking ``[tokens, num_groups]`` tensor. Swapping the strides
    restores logical ``[M, G]`` indexing over those same bytes -- i.e. the
    column-major layout the gfx95 bpreshuffle GEMM consumes -- with no copy. Callers
    that instead take the row-major (``transpose_scale=False``) path relayout via
    ``materialize_bpreshuffle_fp8_scale``; this is the bit-identical no-copy path.

    Only valid for M(tokens) >= 2. At M == 1 the ``[1, G]`` and ``[G, 1]`` byte
    orders coincide, so producers keep ``transpose_scale=False`` and materialize;
    the stride swap here would be a no-op on shape but is never taken at M == 1.
    Non-2-D scales (e.g. per-tensor) pass through unchanged.
    """
    if scale.dim() != 2:
        return scale
    return torch.as_strided(scale, scale.shape, (1, scale.shape[0]))


def unshuffle_aiter_fp8_weight(weight: torch.Tensor) -> torch.Tensor:
    """Undo AITER ``shuffle_weight(..., layout=(16, 16))`` for FP8 weights."""
    if weight.element_size() != 1:
        raise ValueError("AITER FP8 unshuffle requires a one-byte element type")

    shape = weight.shape
    n, k = shape[-2:]
    if n % 16 != 0 or k % 32 != 0:
        raise ValueError(
            "AITER (16, 16) FP8 layout requires N % 16 == 0 and K % 32 == 0, "
            f"got shape {tuple(shape)}"
        )

    return (
        weight.reshape(-1, n // 16, k // 32, 2, 16, 16)
        .permute(0, 1, 4, 2, 3, 5)
        .contiguous()
        .reshape(shape)
    )


def materialize_bpreshuffle_fp8_scale_tuple(
    value: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Materialize the scale slot in FP8 ``(q_input, x_scale, ...)`` tuples."""
    return (
        value[0],
        materialize_bpreshuffle_fp8_scale(value[1]),
        *value[2:],
    )


def view_aiter_fused_rms_transposed_fp8_scale_tuple(
    value: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Zero-copy scale reinterpret for FP8 ``(q_input, x_scale, ...)`` tuples."""
    return (value[0], view_aiter_fused_rms_transposed_fp8_scale(value[1]), *value[2:])


def emit_transposed_bpreshuffle_scale(m: int, *, on_bpreshuffle_gfx95: bool) -> bool:
    """Whether a producer should emit its fp8 scale already transposed.

    Producer sites choose between two equivalent gfx95 bpreshuffle scale layouts:
    ``transpose_scale=True`` + zero-copy ``view_aiter_fused_rms_transposed_fp8_scale`` (this
    predicate True), or row-major ``transpose_scale=False`` +
    ``materialize_bpreshuffle_fp8_scale`` (this predicate False). The transposed
    zero-copy path is only taken on gfx95 bpreshuffle and only for M(tokens) >= 2:
    at M == 1 the ``[1, G]`` and ``[G, 1]`` byte orders coincide, so the transposed
    emit buys nothing and the materialize path is used. Centralizes the gate shared
    by the gfx95 bpreshuffle producer sites.
    """
    return on_bpreshuffle_gfx95 and m >= 2


def use_aiter_triton_gemm_w8a8_tuned_gfx950(n: int, k: int) -> bool:
    if _FORCE_CK_W8A8:
        return False
    return (n, k) in [
        (1024, 8192),
        (16384, 1536),
        (2112, 7168),
        (3072, 1536),
        (32768, 8192),
        (4096, 7168),
        (4608, 7168),
        (512, 7168),
        (7168, 2048),
        (7168, 2304),
        (7168, 256),
        (8192, 1024),
        (8192, 32768),
    ]


def use_aiter_bpreshuffle_gemm(output_size: int) -> bool:
    # aiter's CK gemm_a8w8_bpreshuffle instances are GemmSpecialization::Default
    # (pre-shuffled weights are never N-padded) with NPerBlock=64, so any N that
    # is not a multiple of 64 raises "This GEMM is not supported!". Measured on
    # gfx950 for M=16384/N=32/K=4096, torch._scaled_mm rowwise runs that shape in
    # 14us against 90us for the cktile instance that does accept it.
    return _use_aiter_ck and output_size % 64 == 0


# Scoped replacement of the gfx950 bpreshuffle block-fp8 GEMM below, armed for one
# DeepSeek-V4 attention block by layers/attention/dsv4/hip_attn_block.py; returns None
# for every GEMM it does not take. Module state: set only by bpreshuffle_gemm_override's
# try/finally on the forward thread, so it is None for any call outside that block.
_bpreshuffle_gemm_override: Callable[..., torch.Tensor | None] | None = None
# (weight, rows) -> True for a GEMM the armed override takes; a load-bound
# _attn_proj_gemm on that weight steps aside so the override sees it.
_bpreshuffle_gemm_claims: Callable[[torch.Tensor, int], bool] | None = None


@contextmanager
def bpreshuffle_gemm_override(
    fn: Callable[..., torch.Tensor | None],
    claims: Callable[[torch.Tensor, int], bool],
):
    global _bpreshuffle_gemm_override, _bpreshuffle_gemm_claims
    prev = (_bpreshuffle_gemm_override, _bpreshuffle_gemm_claims)
    _bpreshuffle_gemm_override, _bpreshuffle_gemm_claims = fn, claims
    try:
        yield
    finally:
        _bpreshuffle_gemm_override, _bpreshuffle_gemm_claims = prev


def aiter_w8a8_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: list[int],
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    bpreshuffled: bool = False,
) -> torch.Tensor:
    # assert input_scale is None
    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]
    output_dtype = torch.bfloat16 if input_scale is not None else input.dtype
    # DP-attention idle ranks run zero-token forwards (eager has no padded graph
    # bucket); CK blockscale GEMM fails M == 0 with invalid configuration argument.
    if input_2d.shape[0] == 0:
        return input.new_empty(output_shape, dtype=output_dtype)

    # dense linears converted from MXFP8 carry a rowwise-fp8 copy; its ptpc GEMM
    # beats the block-fp8 GEMMs at decode-sized M
    ptpc_weight = getattr(weight, "_ptpc_weight", None)
    if ptpc_weight is not None:
        # fp8_linear imports this module.
        from sglang.srt.layers.quantization.ops.fp8_linear import (
            apply_fp8_ptpc_linear,
        )

    if input_scale is None:
        if (
            ptpc_weight is not None
            and input_2d.shape[0] <= MXFP8_DENSE_PTPC_DECODE_MAX_M
        ):
            out = apply_fp8_ptpc_linear(
                input=input_2d,
                weight=ptpc_weight,
                weight_scale=weight._ptpc_scale,
                bias=bias,
            )
            return out.to(input.dtype).view(*output_shape)
    elif ptpc_weight is not None and input_scale.shape == (input_2d.shape[0], 1):
        # quantized per token by a fused producer, see fp8_input_quant_format
        out = apply_fp8_ptpc_linear(
            input=(input_2d, input_scale),
            weight=ptpc_weight,
            weight_scale=weight._ptpc_scale,
            bias=bias,
        )
        return out.view(*output_shape)

    # DeepSeek-V4 e8m0 mxscale route (SGLANG_DSV4_DENSE_MXSCALE): same
    # (16, 16)-preshuffled weight, e8m0 copy of its scale. A producer that
    # already emitted an fp32-scale operand keeps the fp32 GEMM below.
    mx_w_scale = getattr(weight, "_mxscale_w_scale", None)
    if is_e8m0_scale(input_scale) or (mx_w_scale is not None and input_scale is None):
        if mx_w_scale is None:
            raise RuntimeError(
                "e8m0-scaled fp8 activation reached a linear without an e8m0 "
                f"weight scale (weight {tuple(weight.shape)})"
            )
        out_dtype = torch.bfloat16 if input_scale is not None else input_2d.dtype
        if input_2d.shape[0] == 0:
            return input_2d.new_empty(output_shape, dtype=out_dtype)
        if input_scale is None:
            q_input, x_scale = quant_fp8_e8m0_128(input_2d)
        else:
            q_input, x_scale = input_2d, input_scale
        output = gemm_a8w8_blockscale_bpreshuffle(
            q_input, weight, x_scale, mx_w_scale, dtype=torch.bfloat16
        )
        if bias is not None:
            output += bias
        return output.to(dtype=out_dtype).view(*output_shape)

    # A per-shape gfx950 GEMM bound to this weight at load (DeepSeek-V4 attention
    # projections, deepseek_v4_attn_proj_gfx950); None outside its tuned rows keeps the chain below.
    proj_gemm = getattr(weight, "_attn_proj_gemm", None)
    if (
        proj_gemm is not None
        and _use_aiter_bpreshuffle_gfx95
        and input_scale is None
        and bias is None
        and not (
            _bpreshuffle_gemm_claims is not None
            and _bpreshuffle_gemm_claims(weight, input_2d.shape[0])
        )
    ):
        out = proj_gemm(input_2d, weight, weight_scale)
        if out is not None:
            return out.view(*output_shape)

    n, k = weight.shape
    # gfx942: Fp8LinearMethod passes bpreshuffled for a weight it preshuffled at load.
    use_bp_gemm = _use_aiter_bpreshuffle_gfx95 or bpreshuffled

    # decode-sized M on gfx950: the 1x128 activation quant fused into the GEMM
    if _use_aiter_bpreshuffle_gfx95 and input_scale is None and bias is None:
        from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx950 as smallm

        out = smallm.try_smallm_fp8_bs_linear(input_2d, weight, weight_scale)
        if out is not None:
            return out.view(*output_shape)

    if _use_aiter_bpreshuffle_gfx95:
        use_triton = use_aiter_triton_gemm_w8a8_tuned_gfx950(n, k)
    elif _use_aiter_gfx95:
        # gfx95 on ROCm < 7.2: keep the (faster) CK path at/below the per-shape
        # CK-safe M bound; above it, ck_gemm_a8w8_blockscale returns NaN, so use
        # Triton. Unlisted shapes keep their original decision. Fixed in ROCm 7.2.
        _ck_safe_m = _AITER_GFX95_CK_W8A8_MAX_SAFE_M.get((n, k))
        use_triton = use_aiter_triton_gemm_w8a8_tuned_gfx950(n, k) or (
            _ck_safe_m is not None and input_2d.shape[0] > _ck_safe_m
        )
    elif _use_aiter_gfx942:
        use_triton = not envs.SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK.get()
    else:
        use_triton = True

    # decode-sized M on gfx942: the same fusion as the gfx950 block above,
    # with the bits of the quant + CK bpreshuffle GEMM below,
    # so it stands in only where that pair would run
    if (
        _use_aiter_gfx942
        and bpreshuffled
        and not use_triton
        and input_scale is None
        and bias is None
    ):
        from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx942 as smallm

        out = smallm.try_smallm_fp8_bs_linear(input_2d, weight, weight_scale)
        if out is not None:
            return out.view(*output_shape)

    # if input_scale not None, input is quanted
    if input_scale is not None:
        q_input = input_2d
        x_scale = input_scale
        if use_bp_gemm and not use_triton:
            x_scale = materialize_bpreshuffle_fp8_scale(x_scale)
        # On ROCm >= 7.2, scale is in bpreshuffle's transposed layout.
        # Triton needs a row-major view, so adjust strides only. No copy.
        elif use_triton and _use_aiter_bpreshuffle_gfx95:
            x_scale = view_aiter_fused_rms_transposed_fp8_scale(x_scale)
    else:
        materialize_bpreshuffle_scale = use_bp_gemm and not use_triton
        # No-copy bpreshuffle scale: emit it already transposed and stride-reinterpret
        # to the column-major bpreshuffle layout, instead of a .t().contiguous().t()
        # copy. Bit-identical for M>=2; M==1 keeps materialize (there the [1,G] and
        # [G,1] byte orders coincide, so materialize is a no-op view anyway).
        emit_bpreshuffle_scale = (
            materialize_bpreshuffle_scale and input_2d.shape[0] >= 2
        )
        q_input, x_scale = aiter_per1x128_quant(
            input_2d,
            quant_dtype=aiter.dtypes.fp8,
            transpose_scale=emit_bpreshuffle_scale,
        )
        if emit_bpreshuffle_scale:
            x_scale = view_aiter_fused_rms_transposed_fp8_scale(x_scale)
        elif materialize_bpreshuffle_scale:
            x_scale = materialize_bpreshuffle_fp8_scale(x_scale)

    if use_triton:
        gemm_a8w8_blockscale_op = triton_gemm_a8w8_blockscale
    elif use_bp_gemm:
        gemm_a8w8_blockscale_op = gemm_a8w8_blockscale_bpreshuffle
    else:
        gemm_a8w8_blockscale_op = ck_gemm_a8w8_blockscale

    output = None
    if (
        _bpreshuffle_gemm_override is not None
        and _use_aiter_bpreshuffle_gfx95
        and not use_triton
    ):
        output = _bpreshuffle_gemm_override(
            q_input, weight, x_scale, weight_scale, output_dtype
        )
    if output is None:
        output = gemm_a8w8_blockscale_op(
            q_input,
            weight,
            x_scale,
            weight_scale,
            dtype=output_dtype,
        )

    if bias is not None:
        output += bias

    return output.to(dtype=output_dtype).view(*output_shape)


def gfx1250_mxfp8_prepare_weight(
    weight: torch.Tensor, weight_scale: torch.Tensor, block_size: list[int]
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if list(block_size) != [128, 128] or weight.dtype != torch.float8_e4m3fn:
        return None
    n, k = weight.shape
    if n % 16 or k % 128 or weight_scale.dtype != torch.float32:
        return None
    mantissa, exponent = torch.frexp(weight_scale)
    if not bool((mantissa == 0.5).all()):
        return None
    scale = (exponent - 1 + 127).clamp(0, 254).to(torch.uint8)
    return aiter_shuffle_weight(weight, (16, 16)), scale.view(aiter_dtypes.fp8_e8m0)


def aiter_mxfp8_gfx1250_block_fp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: list[int],
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    if weight_scale.dtype != aiter_dtypes.fp8_e8m0:
        return triton_w8a8_block_fp8_linear(
            input, weight, block_size, weight_scale, input_scale, bias, **kwargs
        )
    output_shape = [*input.shape[:-1], weight.shape[0]]
    input_2d = input.view(-1, input.shape[-1])
    m, k = input_2d.shape
    if input_scale is not None:
        groups = input_2d.float().view(m, k // 128, 128)
        input_2d = (groups * input_scale.float().reshape(m, -1, 1)).view(m, k)
        input_2d = input_2d.to(torch.bfloat16)
    if m == 0:
        return input_2d.new_empty(output_shape)
    q_input, x_scale = aiter_per_group_quant(
        input_2d,
        quant_dtype=aiter_dtypes.fp8,
        group_size=128,
        transpose_scale=True,
        scale_type=aiter_dtypes.fp8_e8m0,
    )
    output = aiter_mxfp8_gemm_bpreshuffle(
        q_input, weight, x_scale, weight_scale, dtype=input_2d.dtype
    )
    if bias is not None:
        output += bias
    return output.view(*output_shape)
