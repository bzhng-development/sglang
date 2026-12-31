"""Paged attention over an FP4 block-16 KV cache with FlashInfer's batch-invariant kernel."""

from __future__ import annotations

import math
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
    seq_lens = seq_lens.to(torch.int64)
    pages = (seq_lens + page_size - 1) // page_size
    indptr = torch.nn.functional.pad(pages.cumsum(0), (1, 0))
    rows = torch.repeat_interleave(torch.arange(len(pages)), pages)
    slots = rows * page_table.shape[1] + torch.arange(len(rows)) - indptr[rows]
    indices = page_table.reshape(-1)[slots.to(page_table.device)]
    last_page_len = seq_lens - (pages - 1) * page_size
    return indptr.int(), indices.int(), last_page_len.int()


class FP4PagedAttention:
    """Attends packed K and V in place, with BF16 queries and outputs."""

    def __init__(
        self,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        max_num_pages: int,
        device: torch.device,
    ):
        from flashinfer import (
            BatchDecodeWithPagedKVCacheWrapper,
            BatchPrefillWithPagedKVCacheWrapper,
        )

        self.scaling = 1.0 / math.sqrt(head_dim)
        self.page_size = page_size
        self.max_num_pages = max_num_pages
        self.device = device
        self._geometry = (num_q_heads, num_kv_heads, head_dim, page_size)
        self._plan_options = dict(
            sm_scale=self.scaling,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.uint8,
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
        self._graph_decode = {}
        self._graph_page_ids = torch.zeros(
            max_bs * self.max_num_pages, dtype=torch.int32, device=self.device
        )

    def plan_prefill(
        self, page_table: torch.Tensor, q_lens: list[int], seq_lens: torch.Tensor
    ) -> None:
        q_indptr = torch.tensor([0, *q_lens], dtype=torch.int32).cumsum(0).int()
        self._prefill.plan(
            q_indptr,
            *paged_kv_csr(page_table, seq_lens, self.page_size),
            *self._geometry,
            causal=True,
            **self._plan_options,
        )
        self._planned = self._prefill

    def plan_decode(
        self, page_table: torch.Tensor, seq_lens: torch.Tensor, *, cuda_graph: bool
    ) -> None:
        """Plan one query token per request. A captured graph reads its last plan."""
        wrapper = self._graph_wrapper(len(seq_lens)) if cuda_graph else self._decode
        wrapper.plan(
            *paged_kv_csr(page_table, seq_lens, self.page_size),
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
        packed_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``q`` is [tokens, heads, head_dim]. ``packed_kv`` is K, V, K scales, V scales."""
        k, v, k_scales, v_scales = (
            x.view(torch.uint8).unflatten(0, (-1, self.page_size)) for x in packed_kv
        )
        return self._planned.run(q, (k, v), kv_cache_sf=(k_scales, v_scales), out=out)
