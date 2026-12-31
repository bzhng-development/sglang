"""Non-split-K Glimmer projection GEMMs with an FP32 epilogue for rowwise NVFP4."""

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
def _scaled_mm(
    A,
    AS,
    AI,
    W,
    WS,
    WI,
    Bias,
    Out,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    KIND: tl.constexpr,
    ROWWISE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    m = (pid // tl.cdiv(N, BN)) * BM + tl.arange(0, BM)
    n = (pid % tl.cdiv(N, BN)) * BN + tl.arange(0, BN)
    # Weights on the left allow fewer than 128 tokens per MMA.
    acc = tl.zeros((BN, BM), tl.float32)
    STEP: tl.constexpr = 32 if KIND == "mx" else 16
    PACK: tl.constexpr = 1 if KIND == "mx" else 2
    if KIND != "mx":
        wi = tl.load(WI)
    for k0 in range(0, K, BK):
        k = k0 // PACK + tl.arange(0, BK // PACK)
        s = k0 // STEP + tl.arange(0, BK // STEP)
        w = tl.load(
            W + n[:, None] * (K // PACK) + k[None, :], n[:, None] < N, other=0.0
        )
        ws = tl.load(
            WS + n[:, None] * (K // STEP) + s[None, :], n[:, None] < N, other=0.0
        )
        if KIND == "w4a16":
            full = tl.reshape(_unpack_pair(w), (BN, BK // 16, 16))
            dequant = tl.reshape(
                (full * ws.to(tl.float32)[:, :, None]) * wi, (BN, BK)
            ).to(tl.bfloat16)
            ak = k0 + tl.arange(0, BK)
            a = tl.load(A + m[:, None] * K + ak[None, :], m[:, None] < M, other=0.0)
            acc = tl.dot(dequant, tl.trans(a), acc)
        else:
            a = tl.load(
                A + m[:, None] * (K // PACK) + k[None, :], m[:, None] < M, other=0.0
            )
            a_scale = tl.load(
                AS + m[:, None] * (K // STEP) + s[None, :], m[:, None] < M, other=0.0
            )
            if KIND == "mx":
                acc = tl.dot_scaled(w, ws, "e4m3", tl.trans(a), a_scale, "e4m3", acc)
            else:
                acc = tl.dot_scaled(w, ws, "e2m1", tl.trans(a), a_scale, "e2m1", acc)
    if KIND == "nv":
        if ROWWISE:
            inv = tl.load(AI + m, m < M, other=0.0)
            acc = acc * (inv * wi)[None, :]
        else:
            acc = acc * (tl.load(AI) * wi)
    if Bias is not None:
        acc += tl.load(Bias + n, n < N, other=0.0).to(tl.float32)[:, None]
    tl.store(
        Out + m[None, :] * N + n[:, None], acc, (m[None, :] < M) & (n[:, None] < N)
    )


def glimmer_scaled_mm(
    x: torch.Tensor,
    w: torch.Tensor,
    ws: torch.Tensor,
    *,
    kind: str,
    wi: torch.Tensor | None = None,
    xs: torch.Tensor | None = None,
    xi: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a row-major, block-scaled [N,K] projection with a single final BF16 cast."""
    if (
        not x.is_cuda
        or torch.cuda.get_device_capability(x.device) not in ((10, 0), (10, 3))
        or x.ndim != 2
        or w.ndim != 2
        or kind not in ("nv", "mx", "w4a16")
    ):
        raise ValueError("Expected a Glimmer matrix pair on SM100/103")
    m = x.shape[0]
    n = w.shape[0]
    k = w.shape[1] * (1 if kind == "mx" else 2)
    if not k or k % 128 or not n or max(m * n, n * k, m * k) >= 2**31:
        raise ValueError(
            "Glimmer projections require positive N, K divisible by 128 and 32-bit offsets"
        )
    fp8 = torch.float8_e4m3fn
    u8 = torch.uint8
    bf = torch.bfloat16
    fp32 = torch.float32
    block = 32 if kind == "mx" else 16
    sd = u8 if kind == "mx" else fp8
    wd = fp8 if kind == "mx" else u8

    def check(t, dtype, shape):
        if (
            t is None
            or t.device != x.device
            or t.dtype != dtype
            or t.shape != shape
            or not t.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous {dtype} {shape} on {x.device}")

    check(x, bf if kind == "w4a16" else wd, (m, k // 2 if kind == "nv" else k))
    check(w, wd, (n, w.shape[1]))
    check(ws, sd, (n, k // block))
    if kind != "w4a16":
        check(xs, sd, (m, k // block))
    elif xs is not None:
        raise ValueError("W4A16 needs BF16 activations")
    if kind != "mx":
        check(wi, fp32, (1,))
    elif wi is not None:
        raise ValueError("MXFP8 has no secondary scale")
    if kind == "nv":
        check(xi, fp32, (m,) if xi is not None and xi.numel() != 1 else (1,))
    elif xi is not None:
        raise ValueError("Expected activation factors only with NVFP4")
    if bias is not None:
        check(bias, bf, (n,))
    out = x.new_empty((m, n), dtype=bf)
    if m:
        bm = min(128, max(16, triton.next_power_of_2(m)))
        bn = 128
        bk = 64 if kind == "w4a16" else 128
        _scaled_mm[(triton.cdiv(n, bn) * triton.cdiv(m, bm),)](
            x,
            xs,
            xi,
            w,
            ws,
            wi,
            bias,
            out,
            m,
            n,
            k,
            kind,
            kind == "nv" and xi.numel() != 1,
            bm,
            bn,
            bk,
            num_warps=4,
            num_stages=3,
            enable_fp_fusion=False,
        )
    return out
