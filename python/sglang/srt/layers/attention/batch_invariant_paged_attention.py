"""Paged attention with FlashInfer's batch-invariant kernel."""

from __future__ import annotations

from typing import Optional

import torch

# The size FlashInfer recommends. A smaller one costs split-KV parallelism, never bits.
_WORKSPACE_BYTES = 128 * 1024 * 1024


def paged_kv_csr(
    page_table: torch.Tensor, seq_lens: torch.Tensor, page_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return host page offsets, device page ids and host last-page lengths.

    ``page_table`` is [batch, max_pages] on the device and ``seq_lens`` is on the host.
    """
    if (
        type(page_size) is not int
        or page_size <= 0
        or page_table.ndim != 2
        or page_table.dtype not in (torch.int32, torch.int64)
        or seq_lens.device.type != "cpu"
        or seq_lens.dtype not in (torch.int32, torch.int64)
        or seq_lens.shape != (page_table.shape[0],)
    ):
        raise ValueError("Expected one integer host length per page-table row")
    # Check before flattening. An extra page would read the next request's row.
    # CUDA graph padding uses a one-token sentinel, just like ordinary decode.
    capacity = page_table.shape[1] * page_size
    lengths = seq_lens.tolist()
    if any(n <= 0 or n > capacity for n in lengths):
        raise ValueError(f"KV lengths must be between 1 and {capacity} tokens")
    if sum(lengths) > torch.iinfo(torch.int32).max:
        raise ValueError("KV length exceeds the int32 index range")
    seq_lens = seq_lens.to(torch.int64)
    pages = (seq_lens + page_size - 1) // page_size
    indptr = torch.nn.functional.pad(pages.cumsum(0), (1, 0))
    rows = torch.repeat_interleave(torch.arange(len(pages), device="cpu"), pages)
    slots = (
        rows * page_table.shape[1]
        + torch.arange(len(rows), device="cpu")
        - indptr[rows]
    )
    indices = page_table.reshape(-1)[slots.to(page_table.device)]
    last_page_len = seq_lens - (pages - 1) * page_size
    return indptr.int(), indices.int(), last_page_len.int()


class BatchInvariantPagedAttention:
    """Attends a BF16, FP8 or packed FP4 (uint8) cache in place, with BF16 queries and outputs."""

    def __init__(
        self,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        softmax_scale: float,
        page_size: int,
        max_num_pages: int,
        device: torch.device,
        kv_data_type: torch.dtype,
    ):
        from flashinfer import (
            BatchDecodeWithPagedKVCacheWrapper,
            BatchPrefillWithPagedKVCacheWrapper,
        )

        self.softmax_scale = softmax_scale
        self.page_size = page_size
        self.max_num_pages = max_num_pages
        self.device = device
        self.kv_data_type = kv_data_type
        self._geometry = (num_q_heads, num_kv_heads, head_dim, page_size)
        self._plan_options = dict(
            sm_scale=softmax_scale,
            q_data_type=torch.bfloat16,
            kv_data_type=kv_data_type,
            o_data_type=torch.bfloat16,
        )
        self._decode_cls = BatchDecodeWithPagedKVCacheWrapper
        self._workspace = torch.zeros(
            _WORKSPACE_BYTES, dtype=torch.uint8, device=device
        )
        self._prefill = BatchPrefillWithPagedKVCacheWrapper(
            self._workspace, "NHD", batch_invariant=True
        )
        self._decode = self._decode_cls(self._workspace, "NHD", batch_invariant=True)
        self._graph_decode = {}
        self._graph_page_ids: Optional[torch.Tensor] = None
        self._planned = None

    def init_cuda_graph_state(self, max_bs: int) -> None:
        self._planned = None
        self._graph_decode = {}
        self._graph_page_ids = torch.zeros(
            max_bs * self.max_num_pages, dtype=torch.int32, device=self.device
        )

    def plan_prefill(
        self, page_table: torch.Tensor, q_lens: list[int], seq_lens: torch.Tensor
    ) -> None:
        self._planned = None
        kv = paged_kv_csr(page_table, seq_lens, self.page_size)
        if len(q_lens) != len(seq_lens) or any(
            type(q) is not int or q < 0 or q > k
            for q, k in zip(q_lens, seq_lens.tolist())
        ):
            raise ValueError("Expected one query suffix per KV sequence")
        q_indptr = torch.tensor([0, *q_lens], device="cpu", dtype=torch.int32)
        self._prefill.plan(
            q_indptr.cumsum(0, dtype=torch.int32),
            *kv,
            *self._geometry,
            causal=True,
            **self._plan_options,
        )
        self._planned = self._prefill

    def plan_decode(
        self, page_table: torch.Tensor, seq_lens: torch.Tensor, *, cuda_graph: bool
    ) -> None:
        """Plan one query token per request. A captured graph reads its last plan."""
        self._planned = None
        kv = paged_kv_csr(page_table, seq_lens, self.page_size)
        if cuda_graph and (
            self._graph_page_ids is None
            or len(seq_lens) * self.max_num_pages > self._graph_page_ids.numel()
            or kv[1].numel() > self._graph_page_ids.numel()
        ):
            raise ValueError("Decode batch exceeds the CUDA graph allocation")
        wrapper = self._graph_wrapper(len(seq_lens)) if cuda_graph else self._decode
        wrapper.plan(
            *kv,
            *self._geometry,
            **self._plan_options,
        )
        self._planned = wrapper

    def _graph_wrapper(self, bs: int):
        if bs not in self._graph_decode:
            self._graph_decode[bs] = self._decode_cls(
                self._workspace,
                "NHD",
                use_cuda_graph=True,
                paged_kv_indptr_buffer=torch.zeros(
                    bs + 1, dtype=torch.int32, device=self.device
                ),
                paged_kv_indices_buffer=self._graph_page_ids,
                paged_kv_last_page_len_buffer=torch.zeros(
                    bs, dtype=torch.int32, device=self.device
                ),
                batch_invariant=True,
            )
        return self._graph_decode[bs]

    def forward(
        self,
        q: torch.Tensor,
        kv: tuple[torch.Tensor, ...],
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``q`` is [tokens, heads, head_dim]. An FP4 ``kv`` also has the K and V block scales."""
        if self._planned is None:
            raise RuntimeError("Plan the current KV batch before running attention")
        if self.kv_data_type == torch.uint8:
            kv = [x.view(torch.uint8) for x in kv]
        k, v, *scales = (x.unflatten(0, (-1, self.page_size)) for x in kv)
        return self._planned.run(
            q, (k, v), kv_cache_sf=tuple(scales) if scales else None, out=out
        )
