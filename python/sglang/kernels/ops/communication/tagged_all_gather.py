# SPDX-License-Identifier: Apache-2.0
"""Single-host TP2 BF16 exchange with an epoch in each 64-bit message."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _exchange_pair(
    X,
    Gate,
    Out,
    Send,
    Inbox,
    Epoch,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    RANK: tl.constexpr,
):
    # One thread exchanges two adjacent BF16 values. Both ranks own a distinct
    # mailbox and run the same grid. No other thread writes this epoch slot.
    start = tl.program_id(0) * BLOCK
    ix = start + tl.arange(0, BLOCK)
    epoch = tl.load(Epoch + ix).to(tl.uint32) + 1
    idx = 2 * start + tl.arange(0, 2 * BLOCK)
    if WIDTH == 9984:
        pos = idx + (idx // WIDTH) * WIDTH
        gate = tl.load(X + pos).to(tl.float32)
        up = tl.load(X + pos + WIDTH)
        # Match the rounded result of F.silu before the BF16 multiplication.
        y = tl.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(tl.bfloat16) * up
    elif WIDTH == 2048:
        x = tl.load(X + idx).to(tl.float32)
        gate = tl.load(Gate + idx).to(tl.float32)
        y = (x * tl.sigmoid(gate)).to(tl.bfloat16)
    else:
        tl.static_assert(WIDTH == 3328)
        y = tl.load(X + idx)

    lo, hi = tl.split(tl.reshape(y.to(tl.uint16, bitcast=True), (BLOCK, 2)))
    words = lo.to(tl.uint32) | (hi.to(tl.uint32) << 16)
    # The epoch and payload are one aligned system-scope access, with no
    # dependent reads from a second address. Requires native peer atomics.
    sent = tl.inline_asm_elementwise(
        """
        {
            .reg .u64 %send;
            mov.b64 %send, {$2,$3};
            st.relaxed.sys.global.u64 [$1], %send;
            mov.u32 $0, $3;
        }
        """,
        "=r,l,r,r",
        args=[Send + ix, words, epoch],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )
    offset = ix + (ix // (WIDTH // 2)) * (WIDTH // 2)
    tl.store(Out + offset + RANK * (WIDTH // 2), words)
    tl.store(Epoch + ix, sent)
    peer = tl.inline_asm_elementwise(
        """
        {
            .reg .u64 %recv;
            .reg .u32 %seen, %data;
            .reg .pred %p;
            retry_word:
            ld.relaxed.sys.global.u64 %recv, [$1];
            mov.b64 {%data,%seen}, %recv;
            setp.ne.u32 %p, %seen, $2;
            @%p bra retry_word;
            mov.u32 $0, %data;
        }
        """,
        "=r,l,r",
        args=[Inbox + ix, sent],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )
    tl.store(Out + offset + (1 - RANK) * (WIDTH // 2), peer)


def exchange_block(rows: int, width: int) -> int:
    """Return zero for shapes outside the short, full-tile TP2 path."""
    if not 1 <= rows <= 16 or width not in (2048, 3328, 9984):
        return 0
    words = rows * (width // 2)
    block = 128
    while words > block * 96 and words % (2 * block) == 0:
        block *= 2
    # Keep one wave on the measured 148-SM B300. A partial tile cannot
    # spin for a message that the other rank never sent.
    return block if words <= block * 120 and block <= 1024 else 0


def exchange_pair(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    out: torch.Tensor,
    peer: torch.Tensor,
    inbox: torch.Tensor,
    epochs: torch.Tensor,
    rank: int,
) -> torch.Tensor:
    rows, hidden = out.shape
    width = hidden // 2
    block = exchange_block(rows, width)
    assert block and rows * width // 2 <= epochs.numel()
    _exchange_pair[(rows * width // (2 * block),)](
        x,
        gate,
        out.view(torch.int32),
        peer,
        inbox,
        epochs,
        width,
        block,
        rank,
        num_warps=block // 32,
        enable_fp_fusion=gate is not None,
    )
    return out
