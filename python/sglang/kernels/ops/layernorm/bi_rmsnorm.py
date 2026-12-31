"""RMSNorm with the FP32 block reduction used by batch-invariant mean_dim."""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _bi_rmsnorm(
    X, W, Y, n, eps, ADD_ONE: gl.constexpr, D: gl.constexpr, BLOCK: gl.constexpr
):
    row = gl.program_id(0)
    # Match the FP32 load width of mean_dim even though X here is BF16.
    # Eight elements per lane changes the reduction tree and rounded outputs.
    layout: gl.constexpr = gl.BlockedLayout([4], [32], [4], [0])
    idx = gl.arange(0, BLOCK, layout=layout)
    acc = 0.0
    for start in range(0, n, BLOCK):
        col = start + idx
        x = gl.load(X + row * n + col, mask=col < n, other=0.0).to(gl.float32)
        acc += gl.sum(x * x)
    inv = gl.rsqrt(acc / n + eps)
    for start in gl.static_range(0, D, BLOCK):
        col = start + idx
        x = gl.load(X + row * n + col, mask=col < D, other=0.0).to(gl.float32)
        w = gl.load(W + col, mask=col < D, other=0.0).to(gl.float32)
        if ADD_ONE:
            w += 1.0
        gl.store(Y + row * n + col, x * inv * w, mask=col < D)


def bi_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, add_one: bool
) -> torch.Tensor:
    """Normalize contiguous BF16 rows of width 6656 on SM10x, optionally adding one to W in FP32."""
    assert x.is_cuda and torch.cuda.get_device_capability(x.device)[0] == 10
    assert x.shape[-1] == 6656 and x.numel() < 2**31
    assert x.dtype == weight.dtype == torch.bfloat16
    assert weight.shape == (6656,) and weight.device == x.device
    assert x.is_contiguous() and weight.is_contiguous()
    out = torch.empty_like(x)
    rows = x.numel() // x.shape[-1]
    if rows:
        _bi_rmsnorm[(rows,)](
            x,
            weight,
            out,
            x.shape[-1],
            eps,
            add_one,
            x.shape[-1],
            1024,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
