"""RMSNorm with the FP32 block reduction used by batch-invariant mean_dim."""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _bi_rmsnorm(X, W, Y, Residual, n, eps, ADD_ONE: gl.constexpr, D: gl.constexpr):
    row = gl.program_id(0)
    # The four warps share the same 1024-column tree as FP32 mean_dim.
    # Reduce the seven segments together, then add their totals in order.
    # A single reduction over the entire row rounds differently.
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [1, 4], [1, 0])
    segment = gl.arange(0, 8, layout=gl.SliceLayout(1, layout))
    lane = gl.arange(0, 1024, layout=gl.SliceLayout(0, layout))
    col = segment[:, None] * 1024 + lane[None, :]
    idx = row * D + col
    x = gl.load(X + idx, mask=col < D, other=0.0).to(gl.float32)
    w = gl.load(W + col, mask=col < D, other=0.0).to(gl.float32)
    partial = gl.sum(x * x, axis=1)
    acc = 0.0
    for i in gl.static_range(7):
        acc += gl.sum(gl.where(segment == i, partial, 0.0))
    inv = gl.rsqrt(acc / n + eps)
    if ADD_ONE:
        w += 1.0
    # Match the BF16 cast before the decoder adds its residual.
    y = (x * inv * w).to(gl.bfloat16)
    if Residual is not None:
        y += gl.load(Residual + idx, mask=col < D, other=0.0)
    gl.store(Y + idx, y, mask=col < D)


def bi_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    add_one: bool,
    post_add: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize BF16 Glimmer rows, then optionally add a BF16 residual."""
    assert x.is_cuda and torch.cuda.get_device_capability(x.device)[0] == 10
    assert x.shape[-1] == 6656 and x.numel() < 2**31
    assert x.dtype == weight.dtype == torch.bfloat16
    assert weight.shape == (6656,) and weight.device == x.device
    assert x.is_contiguous() and weight.is_contiguous()
    if post_add is not None:
        assert post_add.shape == x.shape and post_add.device == x.device
        assert post_add.dtype == x.dtype and post_add.is_contiguous()
    out = torch.empty_like(x)
    rows = x.numel() // x.shape[-1]
    if rows:
        _bi_rmsnorm[(rows,)](
            x,
            weight,
            out,
            post_add,
            x.shape[-1],
            eps,
            add_one,
            x.shape[-1],
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
