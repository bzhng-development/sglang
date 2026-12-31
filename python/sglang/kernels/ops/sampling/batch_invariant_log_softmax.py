"""Temperature and log-softmax with the same FP32 sum order as the trainer."""

import torch
import triton
import triton.language as tl


@triton.jit
def _tile_max(logits, maxima, row_stride, width: tl.constexpr, tiles: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    cols = tile * 1024 + tl.arange(0, 1024)
    x = tl.load(
        logits + row.to(tl.int64) * row_stride + cols, cols < width, -float("inf")
    )
    tl.store(maxima + row * tiles + tile, tl.max(x, 0))


@triton.jit
def _shift_and_sum(
    logits,
    temperatures,
    maxima,
    out,
    sums,
    row_stride,
    width: tl.constexpr,
    tiles: tl.constexpr,
    padded_tiles: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    temp = tl.load(temperatures + row)
    idx = tl.arange(0, padded_tiles)
    row_max = tl.max(tl.load(maxima + row * tiles + idx, idx < tiles, -float("inf")), 0)
    cols = tile * 1024 + tl.arange(0, 1024)
    x = tl.load(logits + row.to(tl.int64) * row_stride + cols, cols < width, 0.0)
    # A positive temperature preserves the maximum. Round both divisions as in
    # Tensor.div before the subtraction, including for non-power-of-two scales.
    shifted = tl.div_rn(x, temp) - tl.div_rn(row_max, temp)
    tl.store(out + row * width + cols, shifted, cols < width)
    partial = tl.sum(tl.where(cols < width, tl.exp(shifted), 0.0), 0)
    tl.store(sums + row * tiles + tile, partial)


@triton.jit
def _ordered_log(sums, log_norm, tiles: tl.constexpr):
    row = tl.program_id(0)
    total = tl.full((), 0.0, tl.float32)
    # Reassociating these partial sums changes the returned log probabilities.
    for i in tl.static_range(tiles):
        total += tl.load(sums + row * tiles + i)
    tl.store(log_norm + row, tl.log(total))


@triton.jit
def _subtract_log(out, log_norm, width: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    cols = tile * 1024 + tl.arange(0, 1024)
    ptr = out + row * width + cols
    x = tl.load(ptr, cols < width, 0.0)
    tl.store(ptr, x - tl.load(log_norm + row), cols < width)


def batch_invariant_log_softmax(
    logits: torch.Tensor, temperatures: torch.Tensor
) -> torch.Tensor:
    """Scale contiguous FP32 rows with one positive temperature per row."""
    rows, width = logits.shape
    tiles = triton.cdiv(width, 1024)
    grid = (tiles, rows)
    maxima = logits.new_empty(rows, tiles)
    sums = torch.empty_like(maxima)
    log_norm = logits.new_empty(rows)
    out = logits.new_empty(rows, width)
    _tile_max[grid](logits, maxima, logits.stride(0), width, tiles)
    _shift_and_sum[grid](
        logits,
        temperatures,
        maxima,
        out,
        sums,
        logits.stride(0),
        width,
        tiles,
        triton.next_power_of_2(tiles),
    )
    _ordered_log[(rows,)](sums, log_norm, tiles, num_warps=1)
    _subtract_log[grid](out, log_norm, width)
    return out
