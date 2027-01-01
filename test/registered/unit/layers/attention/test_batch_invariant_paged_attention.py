"""FlashInfer paged attention gives batch-invariant bits for every KV cache format."""

import math
import sys

import pytest
import torch

from sglang.kernels.ops.quantization.fp4_compressed_kv import (
    dequantize_compressed_kv_fp4,
    store_compressed_kv_fp4,
)
from sglang.srt.layers.attention.batch_invariant_paged_attention import (
    BatchInvariantPagedAttention,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-c-test", runner_config="1-gpu-b200")

Q_HEADS, KV_HEADS, DIM, PAGE, SLOT_PAGES = 32, 2, 128, 128, 64
# Glimmer folds its query scale into the softmax scale.
SOFTMAX_SCALE = 3.87 / math.sqrt(DIM)


def _cache(kv_data_type):
    """Return the stored cache and the BF16 values it represents."""
    torch.manual_seed(0)
    tokens = SLOT_PAGES * PAGE
    x = [
        torch.randn(tokens, KV_HEADS, DIM, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    ]
    if kv_data_type != torch.uint8:
        stored = tuple(t.to(kv_data_type) for t in x)
        return stored, tuple(t.to(torch.bfloat16) for t in stored)
    codes = [
        torch.empty(tokens, KV_HEADS, DIM // 2, device="cuda", dtype=torch.uint8)
        for _ in x
    ]
    scales = [c.new_empty(tokens, KV_HEADS, DIM // 16) for c in codes]
    for args in zip(x, codes, scales):
        store_compressed_kv_fp4(args[0], torch.arange(tokens, device="cuda"), *args[1:])
    values = (dequantize_compressed_kv_fp4(c, s) for c, s in zip(codes, scales))
    return (*codes, *scales), tuple(values)


def _reference(q, values, pages, length):
    """Plain attention of one query over the BF16 values of the cache."""
    slots = (pages[:, None] * PAGE + torch.arange(PAGE, device="cuda")).view(-1)[
        :length
    ]
    keys, values = (
        x[slots].float().repeat_interleave(Q_HEADS // KV_HEADS, 1).transpose(0, 1)
        for x in values
    )
    scores = torch.einsum("hd,hkd->hk", q.float(), keys) * SOFTMAX_SCALE
    return torch.einsum("hk,hkd->hd", scores.softmax(-1), values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    "kv_data_type", [torch.bfloat16, torch.float8_e4m3fn, torch.uint8]
)
def test_prefill_decode_and_graph_replay_agree(kv_data_type):
    attention = BatchInvariantPagedAttention(
        num_q_heads=Q_HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=DIM,
        softmax_scale=SOFTMAX_SCALE,
        page_size=PAGE,
        max_num_pages=32,
        device=torch.device("cuda"),
        kv_data_type=kv_data_type,
    )
    kv, values = _cache(kv_data_type)
    # The last page of every request is partial, and the pages are not contiguous.
    lengths = torch.tensor([3000, 130, 1])
    page_table = torch.randperm(SLOT_PAGES, device="cuda")[:48].view(3, 16)
    page_table = torch.nn.functional.pad(page_table, (0, 16)).int()
    q = torch.randn(3, Q_HEADS, DIM, device="cuda", dtype=torch.bfloat16)

    attention.plan_decode(page_table[:, :24], lengths, cuda_graph=False)
    batched = attention.forward(q, kv).clone()
    for i, length in enumerate(lengths.tolist()):
        reference = _reference(q[i], values, page_table[i], length)
        error = (batched[i].float() - reference).norm() / reference.norm()
        assert error < 1e-2
        attention.plan_decode(
            page_table[i : i + 1], lengths[i : i + 1], cuda_graph=False
        )
        assert torch.equal(attention.forward(q[i : i + 1], kv), batched[i : i + 1])

    # A prefill chunk ending at each length produces the decode row.
    chunks = [40, 130, 1]
    rows = torch.randn(sum(chunks), Q_HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    last = torch.tensor(chunks).cumsum(0) - 1
    rows[last.cuda()] = q
    attention.plan_prefill(page_table, chunks, lengths)
    assert torch.equal(attention.forward(rows, kv)[last.cuda()], batched)

    # The captured graph follows a later plan with other lengths and pages.
    attention.init_cuda_graph_state(max_bs=3)
    attention.plan_decode(page_table, torch.ones(3, dtype=torch.int64), cuda_graph=True)
    attention.forward(q, kv)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = attention.forward(q, kv)
    attention.plan_decode(page_table, lengths, cuda_graph=True)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, batched)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
