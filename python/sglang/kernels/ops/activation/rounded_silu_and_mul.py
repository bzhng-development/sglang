"""SiLU with the same intermediate BF16 rounding as eager PyTorch."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _rounded_silu_and_mul(X, Out, n, D: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    offset = idx + (idx // D) * D
    gate = tl.load(X + offset, mask, other=0.0).to(tl.float32)
    up = tl.load(X + offset + D, mask, other=0.0)
    # F.silu(gate) writes a BF16 tensor before the product with up.
    act = tl.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(tl.bfloat16)
    tl.store(Out + idx, act * up, mask)


def rounded_silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """Compute silu(gate) * up for a contiguous BF16 [tokens, 2 * width] input."""
    tokens, width = x.shape
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert width > 0 and width % 2 == 0 and x.numel() < 2**31
    d = width // 2
    out = x.new_empty((tokens, d))
    if tokens:
        block = 2048
        _rounded_silu_and_mul[(triton.cdiv(out.numel(), block),)](
            x, out, out.numel(), d, block, num_warps=4, enable_fp_fusion=False
        )
    return out
