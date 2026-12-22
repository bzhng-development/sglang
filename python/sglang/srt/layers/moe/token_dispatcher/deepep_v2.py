from __future__ import annotations

import logging
import os
from typing import NamedTuple, Optional

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import get_is_extend_in_batch
from sglang.srt.layers.moe.token_dispatcher.base import (
    BaseDispatcher,
    CombineInput,
    CombineInputFormat,
    DispatchOutput,
    DispatchOutputFormat,
    RoutewiseLayout,
)
from sglang.srt.layers.moe.topk import TopKOutput
from sglang.srt.layers.moe.utils import (
    DeepEPv2Fp8ScaleFormat,
    get_deepep_v2_fp8_scale_format,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_resources,
)

logger = logging.getLogger(__name__)

_SCALE_BLOCK_SIZE = 128
# Must match DeepGEMM's contiguous expert alignment.
_EXPERT_ALIGNMENT = 128
_deepep_v2_import_error: Optional[BaseException] = None
_fp8_quant_import_error: Optional[BaseException] = None
sglang_per_token_group_quant_fp8 = None


try:
    import deep_ep
    from packaging.version import Version

    if Version(deep_ep.__version__) < Version("2.6.0"):
        raise ImportError(
            f"Found deep_ep {deep_ep.__version__}, need upstream DeepEP >= 2.6.0"
        )
    from deep_ep import EPBuffer

    use_deepep_v2 = True
except Exception as exc:  # deep_ep's import-time host checks; see deepep.py
    use_deepep_v2 = False
    _deepep_v2_import_error = exc

if use_deepep_v2:
    try:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )
    except (ImportError, OSError) as exc:
        _fp8_quant_import_error = exc


class DeepEPv2DispatchOutput(NamedTuple):
    hidden_states: torch.Tensor
    hidden_states_scale: Optional[torch.Tensor]
    topk_weights: torch.Tensor
    psum_num_recv_tokens_per_expert: torch.Tensor
    expert_alignment: int = _EXPERT_ALIGNMENT
    activation_scale_block_size: int = _SCALE_BLOCK_SIZE

    @property
    def format(self) -> DispatchOutputFormat:
        return DispatchOutputFormat.DEEPEP_V2


class DeepEPv2CombineInput(NamedTuple):
    hidden_states: torch.Tensor
    topk_weights: Optional[torch.Tensor]
    routewise_layout: Optional[RoutewiseLayout] = None

    @property
    def format(self) -> CombineInputFormat:
        return CombineInputFormat.DEEPEP_V2


assert isinstance(DeepEPv2DispatchOutput, DispatchOutput)
assert isinstance(DeepEPv2CombineInput, CombineInput)


def _raise_deepep_v2_import_error() -> None:
    detail = (
        f" Original import error: {_deepep_v2_import_error}"
        if _deepep_v2_import_error is not None
        else ""
    )
    raise ImportError(
        "DeepEP v2 (EPBuffer) is not available. Install upstream DeepEP >= 2.6.0 from "
        "https://github.com/deepseek-ai/DeepEP." + detail
    )


def _ensure_deepep_v2_available() -> None:
    if not use_deepep_v2:
        _raise_deepep_v2_import_error()


def _ensure_fp8_quant_available() -> None:
    _ensure_deepep_v2_available()
    if sglang_per_token_group_quant_fp8 is None:
        detail = (
            f" Original import error: {_fp8_quant_import_error}"
            if _fp8_quant_import_error is not None
            else ""
        )
        raise ImportError(
            "DeepEP v2 FP8 dispatch requires the SGLang FP8 quantization kernel."
            + detail
        )


def _get_allow_hybrid_mode() -> bool:
    return get_exec().moe.deepep_v2_mode == "hybrid"


def _validate_direct_mode_nvlink_domain(group: dist.ProcessGroup) -> None:
    world_size = dist.get_world_size(group)
    if world_size <= 1:
        return
    try:
        tp_group = get_parallel().tp_group
    except RuntimeError:
        return
    if tp_group is None or tp_group.device_group is not group:
        return
    cpu_group = tp_group.cpu_group
    if cpu_group is None:
        return
    # Lazy import: custom_all_reduce_utils pulls CUDA/NVML helpers.
    from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
        in_one_nvlink_domain,
    )

    device = torch.device(
        "cuda", torch.cuda.current_device() if torch.cuda.is_available() else 0
    )
    if not in_one_nvlink_domain(cpu_group, device):
        raise ValueError(
            "--deepep-v2-mode direct requires all ranks to share one NVLink "
            f"domain (world_size={world_size}, rank={tp_group.rank_in_group}); "
            "pass --deepep-v2-mode hybrid."
        )


def _quantize_for_deepep_v2_dispatch(
    hidden_states: torch.Tensor,
    scale_format: DeepEPv2Fp8ScaleFormat,
    activation_scale_block_size: int = _SCALE_BLOCK_SIZE,
):
    _ensure_fp8_quant_available()
    return sglang_per_token_group_quant_fp8(
        hidden_states,
        activation_scale_block_size,
        column_major_scales=scale_format.tma_aligned,
        scale_tma_aligned=scale_format.tma_aligned,
        scale_ue8m0=scale_format.ue8m0,
    )


class DeepEPv2Buffer:
    """Facade for the process-wide EPBuffer stored in runtime resources."""

    _STATE_KEY = "deepep_v2_ep_state"

    @classmethod
    def _state(cls):
        from types import SimpleNamespace

        buffers = get_resources().buffers
        state = buffers.get(cls._STATE_KEY)
        if state is None:
            state = SimpleNamespace(buffer=None, key=None)
            buffers[cls._STATE_KEY] = state
        return state

    @classmethod
    def get_buffer(
        cls,
        group: dist.ProcessGroup,
        hidden_size: int,
        router_topk: int,
        num_max_dispatch_tokens_per_rank: int,
        use_fp8_dispatch: bool,
        allow_hybrid_mode: Optional[bool] = None,
    ) -> EPBuffer:
        _ensure_deepep_v2_available()

        if allow_hybrid_mode is None:
            allow_hybrid_mode = _get_allow_hybrid_mode()
        state = cls._state()
        # A key change rebuilds EPBuffer collectively on every rank.
        key = (
            group,
            hidden_size,
            router_topk,
            num_max_dispatch_tokens_per_rank,
            use_fp8_dispatch,
            allow_hybrid_mode,
            dist.get_world_size(group),
        )
        if state.buffer is not None and state.key == key:
            return state.buffer

        if not allow_hybrid_mode:
            _validate_direct_mode_nvlink_domain(group)

        # Native explicit teardown is unavailable unless explicitly_destroy=True.
        cls.destroy()

        # Communicator reuse requires a device-bound process group.
        os.environ.setdefault("EP_REUSE_NCCL_COMM", "0")
        buffer = EPBuffer(
            group,
            num_max_tokens_per_rank=num_max_dispatch_tokens_per_rank,
            hidden=hidden_size,
            num_topk=router_topk,
            use_fp8_dispatch=use_fp8_dispatch,
            allow_hybrid_mode=allow_hybrid_mode,
            sl_idx=0,
            prefer_overlap_with_compute=False,
        )
        # Publish only after collective construction succeeds.
        state.buffer = buffer
        state.key = key
        logger.info(
            "Initialized DeepEP v2 EPBuffer: world_size=%s hidden_size=%s "
            "num_topk=%s max_dispatch_tokens_per_rank=%s use_fp8_dispatch=%s "
            "allow_hybrid_mode=%s num_bytes=%s",
            dist.get_world_size(group),
            hidden_size,
            router_topk,
            num_max_dispatch_tokens_per_rank,
            use_fp8_dispatch,
            allow_hybrid_mode,
            buffer.num_bytes,
        )
        return buffer

    @classmethod
    def destroy(cls) -> None:
        state = cls._state()
        state.buffer = None
        state.key = None


class _DeepEPv2Impl:
    def __init__(
        self,
        group: dist.ProcessGroup,
        router_topk: int,
        num_experts: int,
        hidden_size: int,
        scale_format: DeepEPv2Fp8ScaleFormat,
        num_max_dispatch_tokens_per_rank: int,
        use_fp8_dispatch: bool,
        activation_scale_block_size: int = _SCALE_BLOCK_SIZE,
    ):
        self.group = group
        self.router_topk = router_topk
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.scale_format = scale_format
        self.activation_scale_block_size = activation_scale_block_size
        self.num_max_dispatch_tokens_per_rank = num_max_dispatch_tokens_per_rank
        self.use_fp8_dispatch = use_fp8_dispatch
        self._handle = None
        self._pad_empty_combine = False

    def _destroy_handle(self) -> None:
        self._handle = None

    def _get_buffer(self) -> EPBuffer:
        return DeepEPv2Buffer.get_buffer(
            self.group,
            self.hidden_size,
            self.router_topk,
            self.num_max_dispatch_tokens_per_rank,
            self.use_fp8_dispatch,
        )

    def prebuild_buffer(self) -> None:
        """Build the EPBuffer now instead of lazily on the first dispatch.

        Avoids the ~2GB alloc + cross-rank NCCL barrier stalling the first request
        when decode CUDA-graph capture did not already build it. Needs only
        host-known config already on this impl; key-cached so dispatch reuses it.
        """
        self._get_buffer()

    def _validate_common(
        self, hidden_states: torch.Tensor, topk_ids: torch.Tensor
    ) -> None:
        if hidden_states.shape[0] > self.num_max_dispatch_tokens_per_rank:
            raise ValueError(
                f"DeepEP v2 dispatch input exceeds the per-rank buffer capacity "
                f"{self.num_max_dispatch_tokens_per_rank}, got {hidden_states.shape[0]}. "
                "Increase SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK or "
                "lower the active prefill/decode batch limit."
            )
        if hidden_states.shape[1] != self.hidden_size:
            raise ValueError(
                f"DeepEP v2 hidden size mismatch: expected {self.hidden_size}, "
                f"got {hidden_states.shape[1]}"
            )
        if self.hidden_size % self.activation_scale_block_size != 0:
            raise ValueError(
                "DeepEP v2 requires hidden_size multiple of "
                f"{self.activation_scale_block_size}, got {self.hidden_size}"
            )
        if topk_ids.shape[1] != self.router_topk:
            raise ValueError(
                f"DeepEP v2 topk mismatch: expected {self.router_topk}, "
                f"got {topk_ids.shape[1]}"
            )

    def dispatch(
        self, hidden_states: torch.Tensor, topk_output: TopKOutput
    ) -> DeepEPv2DispatchOutput:
        if self._handle is not None:
            raise RuntimeError(
                "DeepEP v2 dispatch called while the previous dispatch handle is "
                "still unconsumed (missing combine)"
            )
        _ensure_deepep_v2_available()
        topk_weights = topk_output.topk_weights
        # EPHandle retains the original routes until combine. The router can reuse its storage.
        topk_ids = topk_output.topk_ids.to(
            torch.int64, copy=True, memory_format=torch.contiguous_format
        )
        self._validate_common(hidden_states, topk_ids)
        do_cpu_sync = get_is_extend_in_batch()

        # CPU-synced dispatch needs a dummy token to notify from an idle rank.
        self._pad_empty_combine = do_cpu_sync and hidden_states.shape[0] == 0
        if self._pad_empty_combine:
            hidden_states = hidden_states.new_zeros((1, hidden_states.shape[-1]))
            # Dummy routes need distinct expert ids; zero weights null the result.
            topk_ids = torch.arange(
                topk_ids.shape[-1], dtype=topk_ids.dtype, device=topk_ids.device
            ).unsqueeze(0)
            topk_weights = topk_weights.new_zeros((1, topk_weights.shape[-1]))

        dispatch_x = hidden_states
        if self.use_fp8_dispatch:
            dispatch_x = _quantize_for_deepep_v2_dispatch(
                hidden_states, self.scale_format, self.activation_scale_block_size
            )

        event = self._get_buffer().dispatch(
            dispatch_x,
            topk_idx=topk_ids,
            topk_weights=topk_weights,
            num_experts=self.num_experts,
            # This collective argument must not depend on a rank-local batch.
            num_max_tokens_per_rank=self.num_max_dispatch_tokens_per_rank,
            expert_alignment=_EXPERT_ALIGNMENT,
            num_sms=envs.SGLANG_DEEPEP_V2_NUM_SMS.get(),
            use_tma_aligned_col_major_sf=self.use_fp8_dispatch
            and self.scale_format.tma_aligned,
            do_cpu_sync=do_cpu_sync,
            do_expand=True,
            async_with_compute_stream=True,
            defer_epilogue=True,
        )
        recv_x, _, recv_topk_weights, handle = event.current_stream_wait()
        values, scales = recv_x if isinstance(recv_x, tuple) else (recv_x, None)
        if recv_topk_weights.shape != (values.shape[0],):
            raise ValueError(
                "DeepEP expanded rows and router weights must have equal capacity"
            )

        # Publish ownership only after the returned metadata is validated.
        self._handle = handle
        return DeepEPv2DispatchOutput(
            values,
            scales,
            recv_topk_weights,
            handle.psum_num_recv_tokens_per_expert,
            activation_scale_block_size=self.activation_scale_block_size,
        )

    def combine(self, combine_input: DeepEPv2CombineInput) -> torch.Tensor:
        if self._handle is None:
            raise RuntimeError(
                "DeepEP v2 combine called without a valid dispatch handle"
            )
        # Release the single-use handle even when combine fails.
        try:
            if combine_input.routewise_layout is not None:
                raise ValueError(
                    "DeepEP v2 combine requires model route finalization first"
                )
            buffer = self._get_buffer()
            event = buffer.combine(
                combine_input.hidden_states,
                handle=self._handle,
                topk_weights=combine_input.topk_weights,
                async_with_compute_stream=True,
                defer_epilogue=True,
            )
            combined_x, _ = event.current_stream_wait()
            if self._pad_empty_combine:
                combined_x = combined_x[:0]
            return combined_x
        finally:
            self._pad_empty_combine = False
            self._destroy_handle()


class DeepEPv2Dispatcher(BaseDispatcher):
    def __init__(
        self,
        group: dist.ProcessGroup,
        router_topk: int,
        num_experts: int,
        num_local_experts: int,
        hidden_size: int,
        params_dtype: torch.dtype,
        use_fp8_dispatch: bool,
        activation_scale_block_size: int = _SCALE_BLOCK_SIZE,
    ):
        super().__init__()
        if params_dtype != torch.bfloat16:
            raise NotImplementedError(
                "DeepEP v2 dispatch adapter currently expects BF16 model activations, "
                f"got {params_dtype}"
            )
        scale_format = get_deepep_v2_fp8_scale_format()
        self.num_max_dispatch_tokens_per_rank = (
            envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
        )
        self.use_fp8_dispatch = use_fp8_dispatch
        self._impl = _DeepEPv2Impl(
            group=group,
            router_topk=router_topk,
            num_experts=num_experts,
            hidden_size=hidden_size,
            scale_format=scale_format,
            num_max_dispatch_tokens_per_rank=self.num_max_dispatch_tokens_per_rank,
            use_fp8_dispatch=use_fp8_dispatch,
            activation_scale_block_size=activation_scale_block_size,
        )

    def dispatch(
        self, hidden_states: torch.Tensor, topk_output: TopKOutput
    ) -> DispatchOutput:
        return self._impl.dispatch(hidden_states, topk_output)

    def combine(self, combine_input: CombineInput) -> torch.Tensor:
        if combine_input.format != CombineInputFormat.DEEPEP_V2:
            raise TypeError(
                f"Expected DeepEP v2 combine input, got {combine_input.format}"
            )
        return self._impl.combine(combine_input)

    @property
    def prebuild_pending(self) -> bool:
        return DeepEPv2Buffer._state().buffer is None

    def prebuild(self) -> None:
        """Build the EPBuffer eagerly at deployment time (no forward needed)."""
        self._impl.prebuild_buffer()
