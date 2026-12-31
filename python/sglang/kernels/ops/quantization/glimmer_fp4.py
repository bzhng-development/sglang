"""Glimmer NVFP4 with rowwise, calibrated or unit global factors and clamped block scales."""

import torch
import triton
import triton.language as tl


@triton.jit
def _unpack_pair(packed):
    # Decode both nibbles exactly before multiplying the two scales in FP32.
    pair = tl.inline_asm_elementwise(
        """{ .reg .b8 a,b,c,d; mov.b32 {a,b,c,d}, $1; cvt.rn.f16x2.e2m1x2 $0, a; }""",
        constraints="=r,r",
        args=[packed.to(tl.uint32)],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    lo = (pair & 65535).to(tl.uint16).to(tl.float16, bitcast=True)
    hi = (pair >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return tl.join(lo, hi).to(tl.float32)


@triton.jit
def _amax(X, Peak, K: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.arange(0, WIDTH)
    x = tl.load(X + row * K + idx, idx < K, 0.0).to(tl.float32)
    tl.store(Peak + row, tl.max(tl.abs(x), axis=0))


@triton.jit
def _quant(
    X, Factor, Q, Scales, Inv, K: tl.constexpr, MODE: tl.constexpr, WIDTH: tl.constexpr
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    if MODE == "unit":
        enc = tl.full((), 1.0, tl.float32)
        dec = enc
    else:
        peak = tl.load(Factor + (row if MODE == "online" else 0))
        one = tl.full((), 1.0, tl.float32)
        if MODE == "static":
            dec = peak
            enc = tl.div_rn(one, dec)
        else:
            enc = tl.div_rn(tl.full((), 2688.0, tl.float32), tl.maximum(peak, 1.0e-12))
            dec = tl.div_rn(one, enc)
    if MODE == "online":
        if tile == 0:
            tl.store(Inv + row, dec)
    elif MODE == "weight":
        if (row == 0) & (tile == 0):
            tl.store(Inv, dec)
    col = tile * WIDTH + tl.arange(0, WIDTH)
    x = tl.load(X + row * K + col, col < K, 0.0).to(tl.float32)
    groups = tl.reshape(x, (WIDTH // 16, 16))
    peaks = tl.max(tl.abs(groups), axis=1)
    sf = tl.maximum(tl.minimum(peaks * (enc * (1.0 / 6.0)), 448.0), 0.001953125).to(
        tl.float8e4nv
    )
    inv = tl.div_rn(tl.full((WIDTH // 16,), 1.0, tl.float32), sf.to(tl.float32) * dec)
    vals = tl.reshape(groups * inv[:, None], (WIDTH // 2, 2))
    lo, hi = tl.split(vals)
    codes = tl.inline_asm_elementwise(
        """{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $1, $2; mov.b32 $0, {b,b,b,b}; }""",
        constraints="=r,f,f",
        args=[hi, lo],
        dtype=tl.uint8,
        is_pure=True,
        pack=1,
    )
    pos = tile * (WIDTH // 2) + tl.arange(0, WIDTH // 2)
    block = tile * (WIDTH // 16) + tl.arange(0, WIDTH // 16)
    tl.store(Q + row * (K // 2) + pos, codes, pos < K // 2)
    tl.store(Scales + row * (K // 16) + block, sf, block < K // 16)


def glimmer_fp4_quant(
    x: torch.Tensor, *, mode: str, factor: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [M,K]. Factor is an optional shared amax or the calibrated decode scale.

    The output holds low-nibble-first E2M1 bytes, linear E4M3 blocks and
    FP32 decode factors. A rowwise reduction never includes another token.
    """
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not x.is_cuda
        or torch.cuda.get_device_capability(x.device) not in ((10, 0), (10, 3))
    ):
        raise ValueError("Glimmer FP4 requires a contiguous 2D BF16 input on SM100/103")
    m, k = x.shape
    if not k or k % 16 or k > 32768 or x.numel() >= 2**31:
        raise ValueError(
            "Expected 0 < K <= 32768 divisible by 16 and fewer than 2^31 elements"
        )
    if mode not in ("online", "static", "weight", "unit"):
        raise ValueError(f"Unknown Glimmer FP4 mode {mode}")
    if (mode == "static" and factor is None) or (mode == "unit" and factor is not None):
        raise ValueError("Static requires a decode scale and unit KV requires no scale")
    rows = m if mode == "online" else 1
    if factor is not None and (
        factor.device != x.device
        or factor.dtype != torch.float32
        or factor.numel() != rows
        or not factor.is_contiguous()
    ):
        raise ValueError(f"Expected {rows} contiguous FP32 factors on the input device")
    codes = x.new_empty((m, k // 2), dtype=torch.uint8)
    scales = x.new_empty((m, k // 16), dtype=torch.float8_e4m3fn)
    if mode == "static":
        inv = factor.view(1)
    elif mode == "unit":
        inv = x.new_ones((1,), dtype=torch.float32)
    elif m:
        inv = x.new_empty((rows,), dtype=torch.float32)
    else:
        inv = x.new_zeros((rows,), dtype=torch.float32)
    if not m:
        return codes, scales, inv
    if factor is None and mode == "online":
        factor = torch.empty_like(inv)
        _amax[(m,)](x, factor, k, triton.next_power_of_2(k), num_warps=8)
    elif factor is None and mode == "weight":
        factor = x.abs().amax().float()
    width = min(triton.next_power_of_2(k), 2048)
    _quant[(m, triton.cdiv(k, width))](
        x,
        factor,
        codes,
        scales,
        inv,
        k,
        mode,
        width,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return codes, scales, inv


@triton.jit
def _decode(
    Q,
    Scales,
    Factor,
    Out,
    StrideQ: tl.constexpr,
    StrideS: tl.constexpr,
    K: tl.constexpr,
    ROWWISE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    offset = tl.program_id(1) * WIDTH
    c = offset // 2 + tl.arange(0, WIDTH // 2)
    s = offset // 16 + tl.arange(0, WIDTH // 16)
    q = tl.load(Q + row * StrideQ + c, c < K // 2, 0)
    sf = tl.load(Scales + row * StrideS + s, s < K // 16, 0.0).to(tl.float32)
    values = tl.reshape(_unpack_pair(q), (WIDTH // 16, 16)) * sf[:, None]
    if Factor is not None:
        values = values * tl.load(Factor + (row if ROWWISE else 0))
    k = offset + tl.arange(0, WIDTH)
    tl.store(Out + row * K + k, tl.reshape(values, (WIDTH,)), k < K)


def glimmer_fp4_unpack(
    codes: torch.Tensor, scales: torch.Tensor, factor: torch.Tensor | None = None
) -> torch.Tensor:
    """Decode rows, accepting padded strides for co-located KV codes and scales."""
    if (
        not codes.is_cuda
        or torch.cuda.get_device_capability(codes.device) not in ((10, 0), (10, 3))
        or codes.ndim != 2
        or codes.dtype != torch.uint8
        or codes.stride(1) != 1
    ):
        raise ValueError("Expected 2D E2M1 bytes with unit inner stride on SM100/103")
    m, h = codes.shape
    k = h * 2
    if (
        not k
        or k % 16
        or k > 32768
        or scales.device != codes.device
        or scales.dtype != torch.float8_e4m3fn
        or scales.shape != (m, k // 16)
        or scales.stride(1) != 1
    ):
        raise ValueError("Expected one contiguous E4M3 block scale per 16 values")
    if max(codes.stride(0), scales.stride(0), k) * m >= 2**31:
        raise ValueError("Glimmer unpack requires 32-bit offsets")
    if factor is not None and (
        factor.device != codes.device
        or factor.dtype != torch.float32
        or factor.numel() not in (1, m)
        or not factor.is_contiguous()
    ):
        raise ValueError("Expected a single or rowwise FP32 factor on the input device")
    result = codes.new_empty((m, k), dtype=torch.bfloat16)
    if m:
        width = min(triton.next_power_of_2(k), 2048)
        _decode[(m, triton.cdiv(k, width))](
            codes,
            scales,
            factor,
            result,
            codes.stride(0),
            scales.stride(0),
            k,
            factor is not None and factor.numel() != 1,
            width,
            num_warps=1 if width <= 128 else 4,
            enable_fp_fusion=False,
        )
    return result
