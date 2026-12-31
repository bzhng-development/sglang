"""Full-attention layers read a packed FP4 KV cache with batch-invariant bits."""

import math
import sys

import pytest
import torch

from sglang.kernels.ops.quantization.fp4_compressed_kv import (
    dequantize_compressed_kv_fp4,
    store_compressed_kv_fp4,
)
from sglang.srt.layers.attention.fp4_paged_attention import FP4PagedAttention
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-c-test", runner_config="1-gpu-b200")

Q_HEADS, KV_HEADS, DIM, PAGE, SLOT_PAGES = 32, 2, 128, 128, 64


def _cache():
    torch.manual_seed(0)
    tokens = SLOT_PAGES * PAGE
    packed = []
    for _ in range(2):
        x = torch.randn(tokens, KV_HEADS, DIM, device="cuda", dtype=torch.bfloat16)
        codes = torch.empty(
            tokens, KV_HEADS, DIM // 2, device="cuda", dtype=torch.uint8
        )
        scales = codes.new_empty(tokens, KV_HEADS, DIM // 16)
        store_compressed_kv_fp4(x, torch.arange(tokens, device="cuda"), codes, scales)
        packed.append((codes, scales))
    (k, k_scales), (v, v_scales) = packed
    return k, v, k_scales, v_scales


def _reference(q, packed_kv, pages, length):
    """Plain attention of one query over the dequantized cache."""
    slots = (pages[:, None] * PAGE + torch.arange(PAGE, device="cuda")).view(-1)[
        :length
    ]
    k, v, k_scales, v_scales = packed_kv
    keys = dequantize_compressed_kv_fp4(k[slots], k_scales[slots], torch.float32)
    values = dequantize_compressed_kv_fp4(v[slots], v_scales[slots], torch.float32)
    group = Q_HEADS // KV_HEADS
    keys = keys.repeat_interleave(group, 1).transpose(0, 1)
    values = values.repeat_interleave(group, 1).transpose(0, 1)
    scores = torch.einsum("hd,hkd->hk", q.float(), keys) / math.sqrt(DIM)
    return torch.einsum("hk,hkd->hd", scores.softmax(-1), values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_prefill_decode_and_graph_replay_agree():
    attention = FP4PagedAttention(
        num_q_heads=Q_HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=DIM,
        page_size=PAGE,
        max_num_pages=32,
        device=torch.device("cuda"),
    )
    kv = _cache()
    # The last page of every request is partial, and the pages are not contiguous.
    lengths = torch.tensor([3000, 130, 1])
    page_table = torch.randperm(SLOT_PAGES, device="cuda")[:48].view(3, 16)
    page_table = torch.nn.functional.pad(page_table, (0, 16)).int()
    q = torch.randn(3, Q_HEADS, DIM, device="cuda", dtype=torch.bfloat16)

    attention.plan_decode(page_table[:, :24], lengths, cuda_graph=False)
    batched = attention.forward(q, kv).clone()
    for i, length in enumerate(lengths.tolist()):
        reference = _reference(q[i], kv, page_table[i], length)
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
