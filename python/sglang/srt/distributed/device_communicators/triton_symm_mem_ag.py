# SPDX-License-Identifier: Apache-2.0
"""Symmetric-memory ``multimem.st`` all-gather along the hidden (last) dim.

Each rank stores its ``[T, H/TP]`` shard into a multicast buffer in one NVLink
pass instead of an NCCL ring; ``create_state`` rendezvous once so launches are
CUDA-graph capturable.
"""

import logging
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl

from sglang.kernels.ops.communication.tagged_all_gather import (
    exchange_block,
    exchange_pair,
)
from sglang.srt.runtime_context import (
    get_parallel,
    get_platform,
    get_schedule,
    get_spec,
)
from sglang.srt.utils import is_cuda, is_gfx95_supported

logger = logging.getLogger(__name__)

# Each thread moves _NUMEL_PER_THREAD bf16 via one 128-bit multimem op; the
# grid-strided block count is tunable in [_MIN_BLOCKS, _MAX_BLOCKS].
_BLOCK_THREADS = 1024
_NUMEL_PER_THREAD = 8
_MIN_BLOCKS = 4
_MAX_BLOCKS = 32
_PAIR_BLOCKS = 8


# ------------------------------------------------------------------------------
# Low-level PTX helpers
# ------------------------------------------------------------------------------


@triton.jit
def _multimem_st_128(multicast_ptrs, x, y, z, w, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $6, 1;
            @!%p0 bra end;
            multimem.st.relaxed.sys.global.v4.f32 [$1], {$2, $3, $4, $5};
            end:
        }
        """,
        "=r,l,r,r,r,r,r",
        args=[multicast_ptrs, x, y, z, w, mask.to(tl.int32)],
        dtype=(tl.uint32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def _local_ld_128(in_ptr, mask):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred %p0;
            setp.eq.s32 %p0, $5, 1;
            @!%p0 bra end;
            ld.relaxed.sys.global.v4.b32 {$0, $1, $2, $3}, [$4];
            end:
        }
        """,
        "=r,=r,=r,=r,l,r",
        args=[in_ptr, mask.to(tl.int32)],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_tid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %tid.x;
        mov.u32 $1, %tid.y;
        mov.u32 $2, %tid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_ntid():
    return tl.inline_asm_elementwise(
        """
        mov.u32 $0, %ntid.x;
        mov.u32 $1, %ntid.y;
        mov.u32 $2, %ntid.z;
        """,
        "=r,=r,=r",
        [],
        dtype=(tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _get_flat_tid():
    tid_x, tid_y, tid_z = _get_tid()
    ntid_x, ntid_y, _ = _get_ntid()
    return tid_z * ntid_y * ntid_x + tid_y * ntid_x + tid_x


@triton.jit
def _sync_threads():
    tl.inline_asm_elementwise(
        "bar.sync 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _send_signal(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            send_signal:
                atom.global.relaxed.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                setp.eq.u32 %p0, %tmp32_0, 0;
                @!%p0 bra send_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _send_signal_release(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            send_signal:
                atom.global.release.sys.cas.b32 %tmp32_0, [$1], 0, 1;
                setp.eq.u32 %p0, %tmp32_0, 0;
                @!%p0 bra send_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_signal(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            wait_signal:
                atom.global.sys.relaxed.cas.b32 %tmp32_0, [$1], 1, 0;
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_signal_acquire(addrs):
    tl.inline_asm_elementwise(
        """
        {
            .reg .u32   %tmp32_<1>;
            .reg .pred  %p<1>;

            wait_signal:
                atom.global.sys.acquire.cas.b32 %tmp32_0, [$1], 1, 0;
                setp.eq.u32 %p0, %tmp32_0, 1;
                @!%p0 bra wait_signal;
        }
        """,
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _blockwise_barrier(
    signal_pad_ptrs,
    rank: tl.constexpr,
    world_size: tl.constexpr,
    sem: tl.constexpr,
):
    block_id = (
        tl.program_id(2) * tl.num_programs(1) * tl.num_programs(0)
        + tl.program_id(1) * tl.num_programs(0)
        + tl.program_id(0)
    )
    flat_tid = _get_flat_tid()

    remote_ranks = tl.arange(0, world_size)
    signal_pad_ptrs = signal_pad_ptrs.to(tl.pointer_type(tl.uint64))
    remote_signal_pad_addrs = tl.load(signal_pad_ptrs + remote_ranks).to(
        tl.pointer_type(tl.uint32)
    )
    send_addrs = remote_signal_pad_addrs + block_id * world_size + rank

    local_signal_pad_addr = tl.load(signal_pad_ptrs + rank).to(
        tl.pointer_type(tl.uint32)
    )
    wait_addrs = local_signal_pad_addr + block_id * world_size + remote_ranks

    if flat_tid < world_size:
        if sem == "relaxed":
            _send_signal(send_addrs)
            _wait_signal(wait_addrs)
        else:
            _send_signal_release(send_addrs)
            _wait_signal_acquire(wait_addrs)


@triton.jit
def _pair_epoch_barrier(pads, rank: tl.constexpr, offset: tl.constexpr):
    # The two flags on each rank count completed writes from rank 0 and rank 1.
    # This launch is strictly between collectives on another buffer. A peer
    # cannot write its next release here before both finish this rendezvous.
    block = tl.program_id(0)
    ptrs = pads.to(tl.pointer_type(tl.uint64))
    own = tl.load(ptrs + rank).to(tl.pointer_type(tl.uint32)) + offset + block * 2
    other = tl.load(ptrs + 1 - rank).to(tl.pointer_type(tl.uint32)) + offset + block * 2
    if _get_flat_tid() == 0:
        tl.inline_asm_elementwise(
            """
            {
                .reg .u32 %epoch, %seen;
                .reg .pred %p;
                ld.global.u32 %epoch, [$1];
                add.u32 %epoch, %epoch, 1;
                st.global.u32 [$1], %epoch;
                st.release.sys.global.u32 [$2], %epoch;
                retry_epoch:
                ld.acquire.sys.global.u32 %seen, [$3];
                setp.eq.u32 %p, %seen, %epoch;
                @!%p bra retry_epoch;
                mov.u32 $0, %epoch;
            }
            """,
            "=r,l,l,l",
            args=[own + rank, other + rank, own + 1 - rank],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _sigmoid_mul_gather_pair(
    values,
    gate,
    multicast,
    pads,
    tokens,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    RANK: tl.constexpr,
    PAIR_OFFSET: tl.constexpr,
):
    # A row from each rank is interleaved into the gathered output. Keep
    # sigmoid and multiplication in FP32, as in fused_sigmoid_mul.
    start = tl.program_id(0) * BLOCK
    while start < tokens * WIDTH:
        idx = start + tl.arange(0, BLOCK)
        mask = idx < tokens * WIDTH
        x = tl.load(values + idx, mask, other=0.0).to(tl.float32)
        g = tl.load(gate + idx, mask, other=0.0).to(tl.float32)
        y = (x * tl.sigmoid(g)).to(tl.bfloat16)
        # Pack eight adjacent BF16 values per v4.b32 multicast store.
        lo, hi = tl.split(tl.reshape(y.to(tl.uint16, bitcast=True), (BLOCK // 2, 2)))
        words = lo.to(tl.uint32) | (hi.to(tl.uint32) << 16)
        ac, bd = tl.split(tl.reshape(words, (BLOCK // 8, 2, 2)))
        a, c = tl.split(ac)
        b, d = tl.split(bd)
        lane = start + tl.arange(0, BLOCK // 8) * 8
        target = lane + (lane // WIDTH + RANK) * WIDTH
        ptr = multicast.to(tl.int64).to(tl.pointer_type(tl.bfloat16)) + target
        _multimem_st_128(ptr, a, b, c, d, lane < tokens * WIDTH)
        start += tl.num_programs(0) * BLOCK
    _sync_threads()
    _pair_epoch_barrier(pads, RANK, PAIR_OFFSET)


@triton.jit
def _all_gather_kernel_inner(
    input_ptr,
    multicast_ptr,
    signal_pad_ptr,
    total_tokens,
    hidden_offset,
    LOCAL_HIDDEN: tl.constexpr,
    TOTAL_HIDDEN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUMEL_PER_THREAD: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    SKIP_ENTRY_SYNC: tl.constexpr,
    PAIR_OFFSET: tl.constexpr,
) -> None:
    if SKIP_ENTRY_SYNC == 0:
        _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="relaxed")
        _sync_threads()

    chunks_per_row: tl.constexpr = LOCAL_HIDDEN // NUMEL_PER_THREAD
    total_hidden_chunks: tl.constexpr = TOTAL_HIDDEN // NUMEL_PER_THREAD
    hidden_offset_chunks = hidden_offset // NUMEL_PER_THREAD
    total_chunks = total_tokens * chunks_per_row

    pid = tl.program_id(axis=0)
    tid = _get_flat_tid()
    block_start = pid * BLOCK_SIZE

    while block_start < total_chunks:
        chunk = block_start + tid
        mask = chunk < total_chunks
        row = chunk // chunks_per_row
        col_chunk = chunk % chunks_per_row

        in_ptr = input_ptr.to(tl.pointer_type(tl.uint64)) + chunk * 2
        out_chunk = row * total_hidden_chunks + hidden_offset_chunks + col_chunk
        out_ptr = (
            multicast_ptr.to(tl.int64).to(tl.pointer_type(tl.uint64)) + out_chunk * 2
        )
        x, y, z, w = _local_ld_128(in_ptr, mask)
        _multimem_st_128(out_ptr, x, y, z, w, mask)
        block_start += tl.num_programs(axis=0) * BLOCK_SIZE

    _sync_threads()
    if PAIR_OFFSET:
        _pair_epoch_barrier(signal_pad_ptr, RANK, PAIR_OFFSET)
    else:
        _blockwise_barrier(signal_pad_ptr, RANK, WORLD_SIZE, sem="acq_rel")


# ------------------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------------------


def _supports_tagged_pair(device: torch.device) -> bool:
    # Do not infer native atomic support from the ability to map a peer.
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor, props.multi_processor_count) != (
        10,
        3,
        148,
    ) or torch.cuda.device_count() != 2:
        return False
    try:
        from cuda.bindings import runtime
    except ImportError:
        return False
    for src, dst in ((0, 1), (1, 0)):
        status, value = runtime.cudaDeviceGetP2PAttribute(
            runtime.cudaDeviceP2PAttr.cudaDevP2PAttrNativeAtomicSupported, src, dst
        )
        if status != runtime.cudaError_t.cudaSuccess or value != 1:
            return False
    return True


@dataclass
class _TaggedPair:
    # Keep the symmetric allocation and its rendezvous alive for graph replay.
    handle: Any
    inbox: torch.Tensor
    peer: torch.Tensor
    epochs: torch.Tensor

    @classmethod
    def create(cls, state, cpu_group):
        # All ranks must select the same protocol, even with asymmetric
        # visibility or missing CUDA bindings. This runs outside capture.
        with torch.inference_mode(False):
            enabled = torch.tensor(
                [int(_supports_tagged_pair(state.device))],
                dtype=torch.int,
                device="cpu",
            )
            dist.all_reduce(enabled, op=dist.ReduceOp.MIN, group=cpu_group)
            if not enabled.item():
                return None
            words = min(16, state.max_token_num) * (state.hidden_dim // 4)
            inbox = symm_mem.empty((words,), dtype=torch.int64, device=state.device)
            handle = symm_mem.rendezvous(inbox, group=state.group)
            peer = handle.get_buffer(1 - handle.rank, [words], torch.int64)
            epochs = torch.zeros_like(inbox, dtype=torch.int32)
            inbox.zero_()
            # A late zero fill must not overwrite a peer's first message.
            torch.cuda.current_stream(state.device).synchronize()
            dist.barrier(group=cpu_group)
        return cls(handle, inbox, peer, epochs)

    def gather(self, x, out, gate=None):
        return exchange_pair(
            x, gate, out, self.peer, self.inbox, self.epochs, self.handle.rank
        )


@dataclass
class MultimemAllGatherState:
    group: dist.ProcessGroup
    rank_in_group: int
    world_size: int
    device: torch.device
    max_token_num: int
    hidden_dim: int
    comm_buff: torch.Tensor
    # Rendezvous handle; stable for the buffer's lifetime, resolved once.
    symm_mem_hdl: Any
    tagged: _TaggedPair | None = None


def create_state(
    group: dist.ProcessGroup,
    rank_in_group: int,
    max_tokens: int,
    hidden_size: int,
    device: torch.device | None = None,
) -> MultimemAllGatherState:
    """Allocate and rendezvous the symmetric-memory buffer. Collective: call
    once outside CUDA-graph capture with identical args on every rank."""
    assert type(group) is dist.ProcessGroup, f"Expected ProcessGroup, got {type(group)}"
    assert hidden_size % _NUMEL_PER_THREAD == 0, (
        f"hidden_size={hidden_size} must be a multiple of {_NUMEL_PER_THREAD} "
        f"bf16 for 16-byte multimem.st row alignment"
    )
    device = device or torch.device(f"cuda:{torch.cuda.current_device()}")

    # Epoch counters must survive intervening calls to the generic barrier.
    slots = _MAX_BLOCKS + (_PAIR_BLOCKS if group.size() == 2 else 0)
    pad_bytes = slots * group.size() * 4
    symm_mem.set_signal_pad_size(max(symm_mem.get_signal_pad_size(), pad_bytes))
    with torch.inference_mode(False), torch.no_grad():
        comm_buff = symm_mem.empty(
            (max_tokens, hidden_size), dtype=torch.bfloat16, device=device
        )
    hdl = symm_mem.rendezvous(comm_buff, group=group)
    assert hdl.rank == rank_in_group, (
        f"symm_mem handle rank {hdl.rank} != rank_in_group {rank_in_group}; the "
        f"hidden-shard offset would be wrong"
    )
    return MultimemAllGatherState(
        group=group,
        rank_in_group=rank_in_group,
        world_size=group.size(),
        device=device,
        max_token_num=max_tokens,
        hidden_dim=hidden_size,
        comm_buff=comm_buff,
        symm_mem_hdl=hdl,
    )


def _launch_config(local_numel: int):
    assert local_numel % _NUMEL_PER_THREAD == 0
    blocks = min(_MAX_BLOCKS, max(_MIN_BLOCKS, local_numel >> 17))
    return blocks, _BLOCK_THREADS, _BLOCK_THREADS // 32, _NUMEL_PER_THREAD


def all_gather_inner(
    state: MultimemAllGatherState,
    hidden_states: torch.Tensor,
    tp_hidden_dim: int,
    skip_entry_sync: bool = False,
    safe: bool = True,
    use_pair_epoch: bool = False,
) -> torch.Tensor:
    """Gather ``[T, H/TP]`` shards into ``[T, H]`` along the hidden dim.

    ``tp_hidden_dim`` is the gathered width ``H``. Returns a clone when ``safe``,
    else a view into the symmetric buffer (valid until the next collective)."""
    world_size = state.world_size
    assert hidden_states.dtype == torch.bfloat16, "Only bfloat16 is supported"
    assert hidden_states.is_contiguous(), "hidden_states must be contiguous"
    assert hidden_states.data_ptr() % 16 == 0, (
        f"hidden_states.data_ptr()={hex(hidden_states.data_ptr())} must be "
        f"16-byte aligned for 128-bit multimem.st"
    )
    assert tp_hidden_dim % world_size == 0, (
        f"tp_hidden_dim={tp_hidden_dim} must be divisible by world_size={world_size}"
    )
    local_hidden = tp_hidden_dim // world_size
    assert local_hidden % _NUMEL_PER_THREAD == 0, (
        f"per-rank hidden shard ({local_hidden}) must be a multiple of "
        f"{_NUMEL_PER_THREAD} bf16"
    )
    assert tp_hidden_dim <= state.hidden_dim, (
        f"comm buffer too narrow: tp_hidden_dim={tp_hidden_dim} > "
        f"state.hidden_dim={state.hidden_dim}"
    )
    total_tokens, in_hidden = hidden_states.shape
    assert in_hidden == local_hidden, (
        f"input hidden ({in_hidden}) != this rank's shard ({local_hidden})"
    )
    assert total_tokens <= state.max_token_num, (
        f"total_tokens={total_tokens} exceeds max_token_num={state.max_token_num}"
    )

    hidden_offset = local_hidden * state.rank_in_group
    symm_mem_hdl = state.symm_mem_hdl
    local_numel = total_tokens * local_hidden
    pair_offset = 0
    if use_pair_epoch and skip_entry_sync and world_size == 2 and total_tokens <= 32:
        pair_offset = _MAX_BLOCKS * world_size
        num_blocks, block_size = (
            (1, 128) if local_numel <= 3328 else (_PAIR_BLOCKS, 512)
        )
        num_warps, numel_per_thread = block_size // 32, _NUMEL_PER_THREAD
    else:
        num_blocks, block_size, num_warps, numel_per_thread = _launch_config(
            local_numel
        )
    grid = (num_blocks, 1, 1)
    _all_gather_kernel_inner[grid](
        input_ptr=hidden_states,
        multicast_ptr=symm_mem_hdl.multicast_ptr,
        signal_pad_ptr=symm_mem_hdl.signal_pad_ptrs_dev,
        total_tokens=total_tokens,
        hidden_offset=hidden_offset,
        LOCAL_HIDDEN=local_hidden,
        TOTAL_HIDDEN=state.hidden_dim,
        BLOCK_SIZE=block_size,
        NUMEL_PER_THREAD=numel_per_thread,
        RANK=symm_mem_hdl.rank,
        WORLD_SIZE=symm_mem_hdl.world_size,
        SKIP_ENTRY_SYNC=1 if skip_entry_sync else 0,
        PAIR_OFFSET=pair_offset,
        num_warps=num_warps,
    )
    output = state.comm_buff[:total_tokens, :tp_hidden_dim]
    return output.clone() if safe else output


# ------------------------------------------------------------------------------
# Guarded wrapper
# ------------------------------------------------------------------------------


def recommended_max_tokens(include_prefill: bool, floor: int = 0) -> int:
    """Largest batch (tokens) to keep on the fast path; bigger falls back to
    NCCL. Covers the spec-decode batch plus, if ``include_prefill``, a prefill
    chunk. Returns ``floor`` if server args are unavailable."""
    try:

        def g(value) -> int:
            return value if isinstance(value, int) and value > 0 else 0

        schedule, spec = get_schedule(), get_spec()
        tokens = g(schedule.max_running_requests) * max(
            g(spec.speculative_num_draft_tokens), g(spec.speculative_eagle_topk), 1
        )
        if include_prefill:
            tokens = max(
                tokens, g(schedule.chunked_prefill_size), g(schedule.max_prefill_tokens)
            )
        return max(tokens, floor)
    except Exception:
        return floor


class MultimemAllGatherer:
    """Guarded multimem all-gather (last dim) with NCCL fallback; the single
    entry point for every caller. Owns one symmetric buffer built lazily on the
    first eager call, and uses the kernel only when the input fits its
    dtype/shape/alignment contract. Guards use TP-replicated quantities so all
    ranks pick the same path. ``skip_entry_sync=True`` drops the entry barrier;
    only safe when a cross-rank sync sits between consecutive calls.
    With that guarantee, ``use_pair_epoch`` lets two ranks exchange a single
    release and acquire per block for short BF16 gathers."""

    _UNINIT = object()

    def __init__(
        self,
        max_tokens: int,
        *,
        enabled: bool = True,
        skip_entry_sync: bool = False,
        use_pair_epoch: bool = False,
    ):
        self._max_tokens = int(max_tokens)
        self._skip_entry_sync = skip_entry_sync
        self._use_pair_epoch = use_pair_epoch
        # None => always NCCL; _UNINIT => build on first eager call.
        if not get_platform().is_cuda:
            # Multimem symmetric-memory all-gather is an NVLink/CUDA feature;
            # other platforms (e.g. NPU) always take the standard gather path.
            self._state = None
        elif is_gfx95_supported():
            # gfx950 has no multicast; the build's symm-mem rendezvous hung MI355X start.
            self._state = None
        else:
            self._state = self._UNINIT if enabled else None
        if self._state is self._UNINIT:
            # Lazy import avoids a module-load dependency on the distributed facade.
            from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
                is_one_nvlink_clique,
            )
            from sglang.srt.distributed.parallel_state import (
                get_tp_group,
                in_the_same_node_as,
            )

            tp_group = get_tp_group()
            # Only probe node topology when the deployment can actually span
            # nodes. Check world_size first so a TP=1 gatherer short-circuits
            # before reading the parallel config (which may be unpublished on
            # offline paths). On a single node every TP rank is co-located, so skip the
            # in_the_same_node_as() all-reduce, which can segfault under some
            # EP/mooncake setups, and keep multimem enabled.
            if (
                tp_group.world_size > 1
                and get_parallel().nnodes > 1
                and not all(in_the_same_node_as(tp_group.cpu_group, source_rank=0))
            ):
                if is_cuda() and is_one_nvlink_clique(
                    tp_group.cpu_group,
                    torch.device("cuda", torch.cuda.current_device()),
                ):
                    return
                logger.warning(
                    "multimem all-gather disabled because the TP group spans "
                    "nodes outside one NVLink clique."
                )
                self._state = None

    def __call__(
        self, x: torch.Tensor, *, require_entry_sync: bool = False
    ) -> torch.Tensor:
        """Wait for readers of the previous result on consecutive gathers."""
        result = self.try_gather(x, require_entry_sync=require_entry_sync)
        if result is not None:
            return result
        # Lazy import avoids a module-load dependency on the distributed facade.
        from sglang.srt.distributed import tensor_model_parallel_all_gather

        return tensor_model_parallel_all_gather(x, dim=-1)

    def try_gather(
        self, x: torch.Tensor, *, require_entry_sync: bool
    ) -> torch.Tensor | None:
        """Return a borrowed symmetric view or leave fallback to the caller."""
        state = self._state
        if state is self._UNINIT:
            state = self._build(x)
            if state is not self._UNINIT:
                self._state = state
        if (
            state is not None
            and state is not self._UNINIT
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and x.is_contiguous()
            and 0 < x.shape[0] <= state.max_token_num
            and x.data_ptr() % 16 == 0
            and x.shape[-1] % _NUMEL_PER_THREAD == 0
            and x.shape[-1] * state.world_size <= state.hidden_dim
        ):
            if (
                not require_entry_sync
                and state.tagged is not None
                and state.hidden_dim == 6656
                and x.shape[-1] == 3328
                and exchange_block(x.shape[0], 3328)
            ):
                return state.tagged.gather(x, state.comm_buff[: x.shape[0]])
            return all_gather_inner(
                state,
                x,
                tp_hidden_dim=x.shape[-1] * state.world_size,
                skip_entry_sync=self._skip_entry_sync and not require_entry_sync,
                safe=False,
                use_pair_epoch=self._use_pair_epoch,
            )
        return None

    def try_gather_silu(self, gate_up: torch.Tensor) -> torch.Tensor | None:
        """Exchange rounded MLP activations when every CTA has a full tile."""
        state = self._state
        if (
            state is None
            or state is self._UNINIT
            or state.tagged is None
            or state.hidden_dim != 19968
            or gate_up.dim() != 2
            or gate_up.shape[1] != state.hidden_dim
            or gate_up.shape[0] > state.max_token_num
            or gate_up.dtype != torch.bfloat16
            or not gate_up.is_contiguous()
            or not exchange_block(gate_up.shape[0], 9984)
        ):
            return None
        return state.tagged.gather(gate_up, state.comm_buff[: gate_up.shape[0]])

    def try_gather_norm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        residual: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        next_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Gather two output shards, apply post-norm, then add and normalize.

        The caller must alternate this buffer with a separate collective so
        both ranks have consumed the row before its next multicast write.
        """
        state = self._state
        if (
            not self._use_pair_epoch
            or not self._skip_entry_sync
            or state is None
            or state is self._UNINIT
            or state.world_size != 2
            or state.hidden_dim != 6656
            or x.dim() != 2
            or x.shape[1] != 3328
            or not 1 <= x.shape[0] <= min(_PAIR_BLOCKS, state.max_token_num)
            or residual.shape != (x.shape[0], 6656)
            or weight.shape != (6656,)
            or next_weight.shape != weight.shape
            or any(
                v.dtype != torch.bfloat16
                or not v.is_contiguous()
                or v.device != x.device
                for v in (x, weight, residual, next_weight)
            )
            or x.data_ptr() % 16
            or not x.is_cuda
            or (state.tagged is not None and exchange_block(x.shape[0], 3328))
        ):
            return None
        from sglang.kernels.ops.layernorm.bi_rmsnorm import _gather_pair_rmsnorm

        mem = state.symm_mem_hdl
        y, normalized = torch.empty_like(residual), torch.empty_like(residual)
        _gather_pair_rmsnorm[(x.shape[0],)](
            x,
            state.comm_buff,
            mem.multicast_ptr,
            mem.signal_pad_ptrs_dev,
            weight,
            y,
            residual,
            next_weight,
            normalized,
            6656,
            eps,
            next_eps,
            mem.rank,
            _MAX_BLOCKS * 2,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return y, normalized

    def try_gather_gated(
        self, x: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor | None:
        """Fuse attention gating into a paired gather on a prebuilt buffer.

        Caller must alternate this gather with an independent collective
        before the next write, as for other borrowed pair-epoch views.
        """
        state = self._state
        if (
            not self._use_pair_epoch
            or not self._skip_entry_sync
            or state is self._UNINIT
            or state is None
            or state.world_size != 2
            or state.hidden_dim != 4096
            or x.dim() != 2
            or x.shape[-1] != 2048
            or not 0 < x.shape[0] <= min(32, state.max_token_num)
            or x.dtype != torch.bfloat16
            or gate.dtype != x.dtype
            or gate.shape != x.shape
            or x.device != gate.device
            or not x.is_cuda
            or not x.is_contiguous()
            or not gate.is_contiguous()
        ):
            return None
        tokens, width = x.shape
        if state.tagged is not None and exchange_block(tokens, width):
            return state.tagged.gather(x, state.comm_buff[:tokens], gate)
        blocks = 1 if tokens <= 4 else _PAIR_BLOCKS
        block = 2048 if tokens == 1 or 4 < tokens < 16 else 4096
        mem = state.symm_mem_hdl
        _sigmoid_mul_gather_pair[(blocks,)](
            x,
            gate,
            mem.multicast_ptr,
            mem.signal_pad_ptrs_dev,
            tokens,
            width,
            block,
            mem.rank,
            _MAX_BLOCKS * 2,
            num_warps=block // 256,
        )
        return state.comm_buff[:tokens]

    @property
    def prebuild_pending(self) -> bool:
        return self._state is self._UNINIT

    def prebuild(self, *, hidden_size: int, dtype: torch.dtype) -> bool:
        """Build the bf16 state outside graph capture; True when built.
        Other dtypes disable it, as ``_build`` does."""
        if self._state is not self._UNINIT:
            return False
        if dtype != torch.bfloat16:
            self._state = None
            return False
        self._state = self._create_state(hidden_size=hidden_size)
        return self._state is not None

    def _build(self, x: torch.Tensor):
        if x.dim() != 2 or x.dtype != torch.bfloat16:
            return None
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            # Can't allocate under capture; retry later.
            return self._UNINIT
        return self._create_state(hidden_size=x.shape[-1])

    def _create_state(self, *, hidden_size: int):
        if hidden_size % _NUMEL_PER_THREAD != 0:
            return None
        try:
            from sglang.srt.distributed.parallel_state import get_tp_group

            tp_group = get_tp_group()
            if tp_group.world_size <= 1:
                return None
            state = create_state(
                group=tp_group.device_group,
                rank_in_group=tp_group.rank_in_group,
                max_tokens=self._max_tokens,
                hidden_size=hidden_size * tp_group.world_size,
            )
            if state.symm_mem_hdl.multicast_ptr == 0:
                # No multicast for this world size / arch; multimem.st would
                # write nowhere. Fall back to NCCL.
                logger.warning(
                    "multimem all-gather disabled (no multicast for world_size=%d)",
                    tp_group.world_size,
                )
                return None
            # As for the multicast epoch barrier, an intervening collective on
            # another buffer prevents a peer overwriting an unread message.
            if (
                self._use_pair_epoch
                and self._skip_entry_sync
                and state.world_size == 2
                and hidden_size in (2048, 3328, 9984)
            ):
                state.tagged = _TaggedPair.create(state, tp_group.cpu_group)
            return state
        except Exception as e:
            logger.warning("multimem all-gather disabled (%s)", e)
            return None
