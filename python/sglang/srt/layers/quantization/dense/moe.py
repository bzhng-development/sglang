"""Unquantized fused MoE method."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch.nn.parameter import Parameter

from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.quantization.moe_methods import NPUUnquantMoEMethod
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.amx_utils import (
    CPUQuantMethod,
    _amx_process_weight_after_loading,
)
from sglang.srt.layers.moe import (
    MoeRunner,
    MoeRunnerBackend,
    MoeRunnerConfig,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.moe.host_backed_experts import allocate_host_backed_weight
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.utils import (
    is_moe_runner_backend_explicit,
    route_dropped_experts_to_local,
    xpu_moe_ld_padding_elems,
)
from sglang.srt.layers.quantization.base import FusedMoEMethodBase
from sglang.srt.layers.quantization.dense import bf16
from sglang.srt.layers.utils import copy_or_rebind_param
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import get_exec, get_lora
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_cuda,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    is_mlu,
    is_npu,
    is_sail,
    is_xpu,
    use_intel_amx_backend,
)
from sglang.srt.utils.aiter import use_aiter

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        DispatchOutput,
        StandardDispatchOutput,
    )

logger = logging.getLogger(__name__)

_is_cpu_amx_available = cpu_has_amx_support()
_is_cuda = is_cuda()
_is_hip = is_hip()
_is_cpu = is_cpu()
_is_npu = is_npu()
_is_mlu = is_mlu()
_use_aiter = use_aiter()

if _use_aiter:
    from aiter.ops.shuffle import shuffle_weight


def aiter_unquantized_moe_preshuffle_enabled(runner_backend=None) -> bool:
    if not _use_aiter or bf16._skip_aiter_unquant:
        return False
    if runner_backend is None:
        runner_backend = get_moe_runner_backend()
    return runner_backend.is_auto() or runner_backend.is_aiter()


def _use_xpu_moe_ld_padding() -> bool:
    """Whether MoE expert weights should get a padded row stride for XPU.

    is_xpu() only tells us an XPU exists on this machine, not that the weights
    being created land on it -- this can be true while serving on CPU/CUDA.
    create_weights takes no device argument and allocates under the model
    loader's ambient device context, so check that context too: padding a
    non-XPU weight would make it non-contiguous for no benefit, and other
    backends' MoE kernels expect contiguous expert tensors.

    The Triton path stores B transposed and does not read a row stride, so it
    is excluded even on XPU (--moe-runner-backend triton).
    """
    return (
        is_xpu()
        and not get_moe_runner_backend().is_triton()
        and torch.get_default_device().type == "xpu"
    )


def _empty_xpu_moe_expert_weight(
    num_experts: int,
    n_dim: int,
    k_dim: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Allocate an [E, N, K] XPU expert weight, over-allocating K when padding
    its row stride would avoid L3 set aliasing.

    Some K dims (3072, 7168 in bf16) put every weight row in the same handful
    of L3 sets, which throttles the grouped GEMM's B loads. Over-allocating K
    and returning a narrowed view keeps the logical [E, N, K] shape (so the
    weight loader is unchanged) while giving the rows a non-aliasing stride.
    The Xe20 grouped GEMM reads B's row stride from the tensor, so the padding
    is transparent to it.

    Callers must have checked _use_xpu_moe_ld_padding() first. K dims that are
    already well distributed get no padding and allocate normally.
    """
    pad = xpu_moe_ld_padding_elems(k_dim, dtype.itemsize)
    if pad == 0:
        return torch.empty(num_experts, n_dim, k_dim, dtype=dtype)
    # The view is non-contiguous; only the K slice is ever read or written.
    return torch.empty(num_experts, n_dim, k_dim + pad, dtype=dtype)[:, :, :k_dim]


# The two fused expert weights that the flashinfer TRT-LLM BF16 path rewrites
# into block layout, and the tile geometry it rewrites them with.
_FUSED_EXPERT_WEIGHT_NAMES = ("w13_weight", "w2_weight")
_TRTLLM_BF16_EPILOGUE_TILE_M = 128
_TRTLLM_BF16_BLOCK_K = 128


def _fused_expert_weight_name(weight_name: str) -> str | None:
    """Map a checkpoint-side weight name to the fused expert parameter it loads."""
    for param_name in _FUSED_EXPERT_WEIGHT_NAMES:
        if weight_name.endswith(f".experts.{param_name}"):
            return param_name
    return None


class UnquantizedFusedMoEMethod(FusedMoEMethodBase, BaseFusedOp):
    """MoE method without quantization."""

    def __init__(
        self,
        use_flashinfer_trtllm_moe: bool = False,
        use_deep_gemm: bool = False,
    ):
        super().__init__()
        # The configured MoE runner of the layer this method is built for.
        self._configured_runner_backend = get_moe_runner_backend()
        self.use_flashinfer_cutlass = (
            self._configured_runner_backend.is_flashinfer_cutlass()
        )
        self.with_bias = False
        self.use_flashinfer_trtllm_moe = use_flashinfer_trtllm_moe
        self.use_deep_gemm = use_deep_gemm
        if (
            _use_aiter
            and bf16._skip_aiter_unquant
            and get_moe_runner_backend().is_aiter()
        ):
            raise ValueError(
                "--moe-runner-backend aiter is batch-size dependent and cannot be "
                "combined with --enable-deterministic-inference on gfx95"
            )
        self._cache_permute_indices = dict({})
        self.runner: MoeRunner | None = None
        self._aiter_runner: MoeRunner | None = None
        # Set by process_weights_after_loading when w13 rows are permuted to
        # interleave gate/up for the fused swiglu up-GEMM epilogue.
        self.w13_swiglu_interleaved = False
        self.use_flashinfer_batch_invariant = False
        self._w13_bi_interleaved = False
        self._w13_bi_pending_post_load = False
        self._w13_bi_lock = threading.Lock()

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        self.with_bias = with_bias

        config = layer.moe_runner_config
        bias_dtype = torch.float32
        if _is_mlu and not self._configured_runner_backend.is_triton():
            # Defer the import until TopK and the MoE package are initialized.
            from sglang.srt.layers.moe.moe_runner.mlu import MLURunnerCore

            reason = MLURunnerCore.unsupported_reason(config)
            if reason is None:
                # TMO group_gemm requires the bias and output to have the same dtype.
                config.runner_backend = MoeRunnerBackend.MLU
                bias_dtype = params_dtype
            elif self._configured_runner_backend.is_mlu():
                raise NotImplementedError(reason)

        # XPU only: the sgl-kernel-xpu grouped GEMM honours the weights' row
        # stride, so it can be padded to dodge L3 set aliasing on unlucky K
        # dims. Every other device allocates plainly, exactly as before.
        pad_ld_for_xpu = _use_xpu_moe_ld_padding()

        # Fused gate_up_proj (column parallel)
        w13_up_dim = (
            2 * intermediate_size_per_partition
            if layer.moe_runner_config.is_gated
            else intermediate_size_per_partition
        )
        w13_weight_n, w13_weight_k = (w13_up_dim, hidden_size)
        if getattr(layer, "_has_host_backed_weights", False):
            w13_weight_data = allocate_host_backed_weight(
                layer,
                "w13_weight",
                (num_experts, w13_weight_n, w13_weight_k),
                dtype=params_dtype,
            )
        elif pad_ld_for_xpu:
            w13_weight_data = _empty_xpu_moe_expert_weight(
                num_experts, w13_weight_n, w13_weight_k, params_dtype
            )
        else:
            w13_weight_data = torch.empty(
                num_experts, w13_weight_n, w13_weight_k, dtype=params_dtype
            )
        w13_weight = torch.nn.Parameter(w13_weight_data, requires_grad=False)
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        if self.with_bias:
            w13_weight_bias = torch.nn.Parameter(
                torch.empty(num_experts, w13_up_dim, dtype=bias_dtype),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_bias", w13_weight_bias)
            set_weight_attrs(w13_weight_bias, extra_weight_attrs)

        # down_proj (row parallel)
        w2_weight_n, w2_weight_k = (
            hidden_size,
            intermediate_size_per_partition,
        )
        if getattr(layer, "_has_host_backed_weights", False):
            w2_weight_data = allocate_host_backed_weight(
                layer,
                "w2_weight",
                (num_experts, w2_weight_n, w2_weight_k),
                dtype=params_dtype,
            )
        elif pad_ld_for_xpu:
            w2_weight_data = _empty_xpu_moe_expert_weight(
                num_experts, w2_weight_n, w2_weight_k, params_dtype
            )
        else:
            w2_weight_data = torch.empty(
                num_experts, w2_weight_n, w2_weight_k, dtype=params_dtype
            )
        w2_weight = torch.nn.Parameter(w2_weight_data, requires_grad=False)
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        if self.with_bias:
            w2_weight_bias = torch.nn.Parameter(
                torch.empty(num_experts, hidden_size, dtype=bias_dtype),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_bias", w2_weight_bias)
            set_weight_attrs(w2_weight_bias, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if (
            aiter_unquantized_moe_preshuffle_enabled()
            and self._aiter_ck_moe_supported(layer)
            and not layer._skip_aiter_moe_shuffle
        ):
            copy_or_rebind_param(
                layer, "w13_weight", shuffle_weight(layer.w13_weight.data, (16, 16))
            )
            # copy_or_rebind_param copies the shuffled data into the existing
            # Parameter, which drops the is_shuffled marker set by shuffle_weight.
            # aiter.fused_moe uses it to select the preshuffled MoE kernels.
            layer.w13_weight.is_shuffled = True
            torch.cuda.empty_cache()
            copy_or_rebind_param(
                layer, "w2_weight", shuffle_weight(layer.w2_weight.data, (16, 16))
            )
            layer.w2_weight.is_shuffled = True
            torch.cuda.empty_cache()

        # Pack weight for get better performance on CPU
        if _is_cpu and _is_cpu_amx_available:
            _amx_process_weight_after_loading(layer, ["w13_weight", "w2_weight"])
            if hasattr(layer, "w13_weight_bias"):
                layer.w13_weight_bias = Parameter(
                    layer.w13_weight_bias.float(), requires_grad=False
                )
            if hasattr(layer, "w2_weight_bias"):
                layer.w2_weight_bias = Parameter(
                    layer.w2_weight_bias.float(), requires_grad=False
                )

        if (
            self.use_deep_gemm
            and layer.w13_weight.dtype == torch.bfloat16
            and (get_moe_a2a_backend().is_deepep() or get_moe_a2a_backend().is_pplx())
            and not _is_npu
            and not _is_hip
            and hasattr(layer, "dispatcher")
        ):
            layer.dispatcher.set_quant_config({"dispatcher_output_dtype": "bf16"})

        if get_moe_a2a_backend().is_mori() and hasattr(layer, "dispatcher"):
            # Resolve MORI dtype overrides and build the EPv2 op before KV cache sizing.
            layer.dispatcher.set_quant_config({"weight_dtype": layer.w13_weight.dtype})

        if self.use_flashinfer_cutlass:
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
                materialize_swiglu_params_for_cutlass,
            )

            layer._cutlass_swiglu_params = materialize_swiglu_params_for_cutlass(
                layer.moe_runner_config,
                int(layer.num_local_experts),
                layer.w13_weight.device,
            )

        self._maybe_apply_flashinfer_trtllm_bf16_block_layout(layer)
        if self.use_flashinfer_trtllm_moe:
            config = layer.moe_runner_config
            swiglu_limit = config.swiglu_limit
            if (
                swiglu_limit is not None
                and config.activation == "silu"
                and config.is_gated
                and not hasattr(layer, "_flashinfer_trtllm_gemm1_clamp_limit")
            ):
                clamp_limit = layer.w13_weight.new_full(
                    (layer.num_local_experts,), swiglu_limit, dtype=torch.float32
                )
                # Keep the configured limit when resetting weights for validation.
                clamp_limit._skip_weight_check = True
                # Memory saver restores buffers in place for CUDA graph replay.
                layer.register_buffer(
                    "_flashinfer_trtllm_gemm1_clamp_limit",
                    clamp_limit,
                    persistent=False,
                )

        if _is_npu:
            # The kernels set the dispatcher output dtype themselves -- they are
            # the ones that know what their gmms expect. NPUUnquantMoEMethod
            # already sets bf16 here, and hardcoding it a second time would
            # clobber a subclass that attached a quantized kernel instead.
            layer.w13_kernel.process_weights_after_loading(layer, "w13")
            layer.w2_kernel.process_weights_after_loading(layer, "w2")

        if self.use_flashinfer_batch_invariant and layer.moe_runner_config.is_gated:
            with self._w13_bi_lock:
                if not self._w13_bi_interleaved:
                    from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                        interleave_w13_gate_up_inplace,
                    )

                    interleave_w13_gate_up_inplace(layer.w13_weight.data)
                    self._w13_bi_interleaved = True
                self._w13_bi_pending_post_load = False

        self._maybe_interleave_w13_for_fused_swiglu(layer)
        from sglang.srt.layers.moe.gluon_backend import prepare_gluon_moe_weights

        prepare_gluon_moe_weights(layer)
        return

    def _maybe_interleave_w13_for_fused_swiglu(self, layer: torch.nn.Module) -> None:
        """Permute W13 rows so the triton up-GEMM epilogue can apply the SwiGLU.

        Interleaving puts both operands of ``silu(gate) * up`` in adjacent
        columns of one output tile, so the epilogue can apply the activation
        in-register and store half width -- removing ``intermediate_cache1``
        and the activation launch per MoE layer. Value-neutral: each output
        column is an independent dot product.

        The gate stays conservative because only the fused epilogue understands
        the permuted layout -- every consumer reading W13 or the pre-activation
        buffer in halves layout is excluded here rather than trapped later
        (notably LoRA, whose gate_up delta targets the buffer this eliminates).
        """
        if not envs.SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED.get():
            return

        moe_runner_config = layer.moe_runner_config
        runner_backend = self.get_moe_runner_backend(layer)
        if not (
            _is_cuda
            and runner_backend is not None
            and runner_backend.is_triton()
            and get_moe_a2a_backend().is_none()
            and not self.with_bias
            and layer.w13_weight.dtype == torch.bfloat16
            and moe_runner_config.activation == "silu"
            and moe_runner_config.is_gated
            and moe_runner_config.gemm1_alpha is None
            and moe_runner_config.gemm1_clamp_limit is None
            and moe_runner_config.swiglu_limit is None
            and not moe_runner_config.apply_router_weight_on_input
            # The LoRA MoE hooks read and write the full-width pre-activation
            # buffer in halves layout; both assumptions break here.
            and not get_lora().enable_lora
            and not get_lora().lora_paths
            # EPLB rearranges experts by copying checkpoint-layout weights in.
            and not get_exec().moe.enable_eplb
        ):
            return

        w13 = layer.w13_weight.data
        inter = w13.shape[1] // 2
        idx = torch.empty(w13.shape[1], dtype=torch.long, device=w13.device)
        idx[0::2] = torch.arange(0, inter, device=w13.device)
        idx[1::2] = torch.arange(inter, 2 * inter, device=w13.device)
        # Per-expert, to cap the gather temporary at one expert's slice.
        for e in range(w13.shape[0]):
            w13[e] = w13[e][idx]
        self.w13_swiglu_interleaved = True
        logger.info_once(
            "Interleaved w13 gate/up: the SwiGLU is applied by the MoE up-GEMM epilogue."
        )

    def _maybe_apply_flashinfer_trtllm_bf16_block_layout(
        self, layer: torch.nn.Module
    ) -> None:
        """Pack canonical BF16 expert weights; already-blocked weights stay intact."""
        if not self.use_flashinfer_trtllm_moe:
            return

        # Colocated offloading can release the cached GPU indices' backing memory.
        self._cache_permute_indices.clear()
        for name, param in (
            ("w13_weight", layer.w13_weight),
            ("w2_weight", layer.w2_weight),
        ):
            if tuple(param.data.shape) == self._canonical_expert_weight_shape(
                layer, name
            ):
                self._apply_trtllm_bf16_block_layout(layer, param, name)

    def _trtllm_bf16_row_permutation(
        self, layer: torch.nn.Module, param_name: str, expert_tile: torch.Tensor
    ) -> torch.Tensor:
        """flashinfer's row permutation for one expert tile, viewed as uint8."""
        from flashinfer.fused_moe.core import (
            _maybe_get_cached_w3_w1_permute_indices,
            get_w2_permute_indices_with_cache,
        )

        if param_name == "w13_weight":
            # w1 and w3 have been swapped, so we don't need do that here
            return _maybe_get_cached_w3_w1_permute_indices(
                self._cache_permute_indices,
                expert_tile,
                _TRTLLM_BF16_EPILOGUE_TILE_M,
                is_gated_act_gemm=layer.moe_runner_config.is_gated,
            )
        return get_w2_permute_indices_with_cache(
            self._cache_permute_indices,
            expert_tile,
            _TRTLLM_BF16_EPILOGUE_TILE_M,
        )

    def _apply_trtllm_bf16_block_layout(
        self, layer: torch.nn.Module, param: torch.nn.Parameter, param_name: str
    ) -> None:
        """Canonical -> block layout, in place, for one fused expert weight."""
        from flashinfer.fused_moe.core import convert_to_block_layout

        canonical_expert_shape = param.data[0].shape
        blocked_expert_shape = None
        for i in range(layer.num_local_experts):
            permute_indices = self._trtllm_bf16_row_permutation(
                layer, param_name, param.data[i].view(torch.uint8)
            )
            tile = (
                param.data[i]
                .clone()
                .view(torch.uint8)[permute_indices.to(param.data.device)]
                .contiguous()
            )
            tile = convert_to_block_layout(tile, _TRTLLM_BF16_BLOCK_K)
            blocked_expert_shape = tile.view(torch.bfloat16).shape
            param.data[i] = (
                tile.view(torch.bfloat16).contiguous().reshape(canonical_expert_shape)
            )

        param.data = param.data.reshape(layer.num_local_experts, *blocked_expert_shape)

    def _restore_trtllm_bf16_canonical_layout(
        self, layer: torch.nn.Module, param: torch.nn.Parameter, param_name: str
    ) -> None:
        """Undo the block/row permutations in place, preserving untouched experts."""
        canonical_shape = self._canonical_expert_weight_shape(layer, param_name)
        blocked_expert_shape = tuple(param.data[0].shape)
        param.data = param.data.reshape(canonical_shape)

        inverse_indices = None
        for i in range(layer.num_local_experts):
            blocked = param.data[i].reshape(blocked_expert_shape).view(torch.uint8)
            rows = blocked.shape[1]
            tile = blocked.permute(1, 0, 2).contiguous().reshape(rows, -1)
            if inverse_indices is None:
                # Keyed on tile shape, identical for every expert: invert once.
                permute_indices = self._trtllm_bf16_row_permutation(
                    layer, param_name, tile
                ).to(tile.device)
                # argsort only inverts a bijection. It is one today; fail loudly
                # rather than silently scrambling rows if that ever changes.
                if not torch.equal(
                    permute_indices.sort().values,
                    torch.arange(permute_indices.numel(), device=tile.device),
                ):
                    raise RuntimeError(
                        f"flashinfer TRT-LLM row permutation for {param_name} is "
                        "not a bijection, so the block layout cannot be undone "
                        "for a weight update."
                    )
                inverse_indices = torch.argsort(permute_indices)
            param.data[i] = (
                tile[inverse_indices]
                .contiguous()
                .view(torch.bfloat16)
                .reshape(canonical_shape[1:])
            )

    def _canonical_expert_weight_shape(
        self, layer: torch.nn.Module, param_name: str
    ) -> tuple | None:
        """The shape ``create_weights`` allocated for a fused expert weight."""
        if param_name == "w13_weight":
            w13_rows = (
                2 * layer.intermediate_size_per_partition
                if layer.moe_runner_config.is_gated
                else layer.intermediate_size_per_partition
            )
            return (layer.num_local_experts, w13_rows, layer.hidden_size)
        if param_name == "w2_weight":
            return (
                layer.num_local_experts,
                layer.hidden_size,
                layer.intermediate_size_per_partition,
            )
        return None

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        """Restore canonical destinations for loader-free P2P/RDMA refits."""
        if self.use_flashinfer_batch_invariant and layer.moe_runner_config.is_gated:
            with self._w13_bi_lock:
                if self._w13_bi_interleaved:
                    from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                        restore_w13_gate_up_inplace,
                    )

                    restore_w13_gate_up_inplace(layer.w13_weight.data)
                    self._w13_bi_interleaved = False
                self._w13_bi_pending_post_load = True

        if not self.use_flashinfer_trtllm_moe:
            return

        self._cache_permute_indices.clear()
        for name, param in (
            ("w13_weight", layer.w13_weight),
            ("w2_weight", layer.w2_weight),
        ):
            if tuple(param.data.shape) != self._canonical_expert_weight_shape(
                layer, name
            ):
                self._restore_trtllm_bf16_canonical_layout(layer, param, name)

    def maybe_restore_flashinfer_bi_w13_for_load(
        self,
        layer: torch.nn.Module,
        param: torch.nn.Parameter,
    ) -> None:
        """Restore ``[gate; up]`` row order before a weight load writes ``w13_weight``."""
        if (
            not self.use_flashinfer_batch_invariant
            or not layer.moe_runner_config.is_gated
            or param is not layer.w13_weight
        ):
            return
        with self._w13_bi_lock:
            if self._w13_bi_interleaved:
                from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                    restore_w13_gate_up_inplace,
                )

                restore_w13_gate_up_inplace(layer.w13_weight.data)
                self._w13_bi_interleaved = False
            self._w13_bi_pending_post_load = True

    def maybe_restore_flashinfer_trtllm_bf16_weight_shape_for_load(
        self,
        layer: torch.nn.Module,
        param: torch.nn.Parameter,
        weight_name: str,
    ) -> None:
        """Restore checkpoint layout for both routed and non-routed TRT-LLM backends."""
        if not self.use_flashinfer_trtllm_moe:
            return

        param_name = _fused_expert_weight_name(weight_name)
        if param_name is None:
            return

        expected_shape = self._canonical_expert_weight_shape(layer, param_name)
        if tuple(param.data.shape) == expected_shape:
            return

        expected_numel = expected_shape[0] * expected_shape[1] * expected_shape[2]
        if param.data.numel() != expected_numel:
            raise RuntimeError(
                f"Cannot restore flashinfer TRT-LLM BF16 MoE weight shape for {weight_name}: "
                f"current shape={tuple(param.data.shape)}, expected shape={expected_shape}."
            )

        self._cache_permute_indices.clear()
        self._restore_trtllm_bf16_canonical_layout(layer, param, param_name)

    def _aiter_ck_moe_unsupported_reason(self, layer) -> str | None:
        # aiter's only gfx1250 MoE kernel takes MXFP4 weights with gate/up interleaved.
        if is_gfx1250_supported():
            return "aiter has no bf16 fused-MoE kernel on gfx1250"

        # aiter CK fused-MoE requires intermediate_size_per_partition to be 128-aligned
        # (GemmSpec=Default; otherwise CK raises "not support this GEMM problem").
        if layer.intermediate_size_per_partition % 128 != 0:
            return (
                "intermediate_size_per_partition="
                f"{layer.intermediate_size_per_partition} is not 128-aligned"
            )

        if not is_gfx95_supported():
            return None

        cfg = layer.moe_runner_config
        wants_swiglu_oai = (
            cfg.gemm1_alpha is not None or cfg.gemm1_clamp_limit is not None
        )
        if wants_swiglu_oai:
            return (
                f"activation={cfg.activation} with gemm1_alpha={cfg.gemm1_alpha} / "
                f"gemm1_clamp_limit={cfg.gemm1_clamp_limit} (SwiGLU-OAI) is not "
                "implemented by the aiter CK bf16 fused-MoE kernels"
            )
        return None

    def _aiter_ck_moe_supported(self, layer) -> bool:
        return self._aiter_ck_moe_unsupported_reason(layer) is None

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        use_sail_deepgemm_for_a2a = False
        use_sail_deepgemm_for_auto = False
        if is_sail() and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            from sglang.srt.hardware_backend.sail.moe.deepgemm_moe import (
                select_unquantized_deepgemm_routes,
            )

            use_sail_deepgemm_for_a2a, use_sail_deepgemm_for_auto = (
                select_unquantized_deepgemm_routes(
                    moe_runner_config,
                    with_bias=self.with_bias,
                    explicit_deepgemm=self.use_deep_gemm,
                    runner_backend=get_moe_runner_backend(),
                    a2a_backend=get_moe_a2a_backend(),
                    warn=logger.warning_once,
                )
            )
        if _is_mlu:
            # TopK folds routed scaling into the weights for both MLU runners.
            self.fuse_routed_scaling_factor_in_topk = True
            moe_runner_config.routed_scaling_factor = None

        if use_sail_deepgemm_for_a2a:
            backend = MoeRunnerBackend.DEEP_GEMM
        elif self.use_flashinfer_trtllm_moe:
            backend = (
                MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED
                if get_moe_runner_backend().is_flashinfer_trtllm_routed()
                else MoeRunnerBackend.FLASHINFER_TRTLLM
            )
        elif self.use_flashinfer_cutlass:
            import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass  # noqa: F401

            backend = MoeRunnerBackend.FLASHINFER_CUTLASS
        elif get_moe_runner_backend().is_flashinfer_batch_invariant():
            from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                DIRECT_WEIGHT_UPDATE_ERROR,
                flashinfer_bi_bf16_layer_unsupported_reason,
            )

            reason = flashinfer_bi_bf16_layer_unsupported_reason(
                moe_runner_config=moe_runner_config,
                with_bias=self.with_bias,
                device=layer.w13_weight.device,
            )
            if reason is None:
                self.use_flashinfer_batch_invariant = True
                if moe_runner_config.is_gated:
                    layer._direct_weight_update_error = DIRECT_WEIGHT_UPDATE_ERROR
                backend = MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT
            elif is_moe_runner_backend_explicit(
                MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT
            ):
                raise ValueError(
                    "--moe-runner-backend flashinfer_batch_invariant cannot serve "
                    f"this MoE layer: {reason}"
                )
            else:
                logger.warning_once(
                    f"FlashInfer batch-invariant MoE does not support this layer "
                    f"({reason}); falling back to the triton MoE runner."
                )
                backend = MoeRunnerBackend.TRITON
        elif self.use_deep_gemm:
            backend = MoeRunnerBackend.DEEP_GEMM
        elif _is_npu:
            layer.w13_kernel = NPUUnquantMoEMethod()
            layer.w2_kernel = NPUUnquantMoEMethod()
            moe_runner_config.layer = layer
            backend = MoeRunnerBackend.ASCEND
        elif use_sail_deepgemm_for_auto and get_moe_runner_backend().is_auto():
            backend = MoeRunnerBackend.DEEP_GEMM
        elif moe_runner_config.runner_backend is MoeRunnerBackend.MLU:
            backend = MoeRunnerBackend.MLU
        else:
            backend = MoeRunnerBackend.TRITON
        self.runner = MoeRunner(backend, moe_runner_config)

        # aiter CK fused-MoE only supports some shapes / activations; else use triton.
        self._aiter_runner: MoeRunner | None = None
        if (
            _use_aiter
            and not bf16._skip_aiter_unquant
            and (
                get_moe_runner_backend().is_auto()
                or get_moe_runner_backend().is_aiter()
            )
            and get_moe_a2a_backend().supports_aiter()
        ):
            reason = self._aiter_ck_moe_unsupported_reason(layer)
            if reason is None:
                self._aiter_runner = MoeRunner(
                    MoeRunnerBackend.AITER, moe_runner_config
                )
            elif get_moe_runner_backend().is_aiter():
                raise ValueError(
                    f"moe_runner_backend=aiter is not supported: {reason}; "
                    "use --moe-runner-backend triton."
                )
            else:
                logger.warning_once(
                    f"aiter CK fused-MoE does not support this layer: {reason}; "
                    "using triton MoE runner."
                )

    def get_moe_runner_backend(self, layer):
        runner = self._aiter_runner if self._aiter_runner is not None else self.runner
        return runner.runner_backend if runner is not None else None

    @property
    def load_up_proj_weight_first(self) -> bool:
        # FlashInfer CUTLASS kernel assumes [Up, Gate] Proj as W13
        return self.use_flashinfer_cutlass

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        return self.forward(
            layer=layer,
            dispatch_output=dispatch_output,
        )

    # forward_native is aliased to forward_cpu at the end of the class body
    # (pre-existing behavior); under torch.compile the dedicated
    # fused_moe_forward_native is installed instead via this hook.
    def _torch_compile_forward(self, num_tokens: int) -> Callable | None:
        # torch.compile on this layer only pays off at bs=1; keep the
        # optimized dispatch otherwise. flashinfer_batch_invariant stores w13
        # in 8-row interleaved layout and must keep its batch-invariant runner
        # at bs=1 too.
        if num_tokens == 1 and not self.use_flashinfer_batch_invariant:
            # Keep Triton for layers the native path cannot represent, such as
            # ungated SiLU or input weighting. It also ignores biases and EP routes.
            if _is_mlu and (
                self.runner.runner_backend.is_triton()
                or self.moe_runner_config.moe_ep_size > 1
                or self.with_bias
            ):
                return None

            from sglang.srt.layers.moe.fused_moe_native import (
                fused_moe_forward_native,
            )

            return fused_moe_forward_native
        return None

    def forward_cuda(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        x = dispatch_output.hidden_states

        backend = self.runner.runner_backend
        if backend.is_deep_gemm():
            w13_weight = layer.w13_weight
            w2_weight = layer.w2_weight
            from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo

            # Only use_fp8=False when SGLANG_DEEPEP_BF16_DISPATCH is true,
            # otherwise use_fp8=True for FP8 dispatch path
            use_fp8 = not envs.SGLANG_DEEPEP_BF16_DISPATCH.get()
            quant_info = DeepGemmMoeQuantInfo(
                w13_weight=w13_weight,
                w2_weight=w2_weight,
                use_fp8=use_fp8,
            )
            return self.runner.run(dispatch_output, quant_info)
        elif self.use_flashinfer_cutlass:
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
                FlashInferCutlassMoeQuantInfo,
            )

            swiglu_alpha, swiglu_beta, swiglu_limit = layer._cutlass_swiglu_params
            quant_info = FlashInferCutlassMoeQuantInfo(
                quant_type="bf16",
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                output_dtype=x.dtype,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                swiglu_limit=swiglu_limit,
                apply_routed_scaling_factor=not layer.should_fuse_routed_scaling_factor_in_topk,
            )
            return self.runner.run(dispatch_output, quant_info)
        elif self.use_flashinfer_trtllm_moe:
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                FlashInferTrtllmBf16MoeQuantInfo,
            )

            quant_info = FlashInferTrtllmBf16MoeQuantInfo(
                gemm1_weights=layer.w13_weight,
                gemm2_weights=layer.w2_weight,
                global_num_experts=layer.num_experts,
                local_expert_offset=layer.moe_ep_rank * layer.num_local_experts,
                gemm1_clamp_limit=getattr(
                    layer, "_flashinfer_trtllm_gemm1_clamp_limit", None
                ),
            )
            return self.runner.run(dispatch_output, quant_info)
        elif self.use_flashinfer_batch_invariant:
            if self._w13_bi_pending_post_load:
                raise RuntimeError(
                    "flashinfer_batch_invariant gated W13 weights are in canonical "
                    "[gate; up] order after a weight write; call end_weight_update() "
                    "or process_weights_after_loading() before running forward."
                )
            from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                FlashInferBatchInvariantMoeQuantInfo,
            )

            quant_info = FlashInferBatchInvariantMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
            )
            return self.runner.run(dispatch_output, quant_info)
        else:
            if self._aiter_runner is not None:
                from sglang.srt.layers.moe.moe_runner.aiter import (
                    AiterMoeQuantInfo,
                    aiter_swiglu_oai_limit,
                )

                quant_info = AiterMoeQuantInfo(
                    w13_weight=layer.w13_weight,
                    w2_weight=layer.w2_weight,
                    expert_mask=layer.dispatcher.expert_mask_gpu,
                    swiglu_limit=aiter_swiglu_oai_limit(self.moe_runner_config) or 0.0,
                )
                return self._aiter_runner.run(dispatch_output, quant_info)

            quant_info = TritonMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                b13=getattr(layer, "w13_weight_bias", None),
                b2=getattr(layer, "w2_weight_bias", None),
                fuse_swiglu_interleaved=self.w13_swiglu_interleaved,
            )
            return self.runner.run(dispatch_output, quant_info)

    def forward_cpu(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        moe_runner_config = self.moe_runner_config

        if use_intel_amx_backend(layer):
            from sglang.srt.layers.moe.topk import apply_topk_weights_cpu

            topk_weights, topk_ids, _ = topk_output
            x, topk_weights = apply_topk_weights_cpu(
                moe_runner_config.apply_router_weight_on_input, topk_weights, x
            )
            output = torch.ops.sgl_kernel.fused_experts_cpu(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                False,  # inplace # See [Note] inplace should be False in fused_experts.
                CPUQuantMethod.UNQUANT,
                None,  # w1_scale
                None,  # w2_scale
                None,  # w1_zp
                None,  # w2_zp
                None,  # block_size
                getattr(layer, "w13_weight_bias", None),
                getattr(layer, "w2_weight_bias", None),
                layer.moe_runner_config.gemm1_alpha,
                (
                    layer.moe_runner_config.gemm1_clamp_limit
                    if layer.moe_runner_config.gemm1_clamp_limit is not None
                    else moe_runner_config.swiglu_limit
                ),
                True,  # is_vnni
                moe_runner_config.activation,  # activation
            )
            return StandardCombineInput(hidden_states=output)
        else:
            from sglang.srt.layers.moe.fused_moe_native import moe_forward_native

            output = moe_forward_native(
                layer,
                x,
                topk_output,
                moe_runner_config,
            )
            return StandardCombineInput(hidden_states=output)

    def get_triton_quant_info(self, layer: torch.nn.Module) -> TritonMoeQuantInfo:
        return TritonMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            b13=getattr(layer, "w13_weight_bias", None),
            b2=getattr(layer, "w2_weight_bias", None),
            fuse_swiglu_interleaved=self.w13_swiglu_interleaved,
        )

    def forward_xpu(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        moe_runner_config = self.moe_runner_config
        assert moe_runner_config.activation in [
            "silu",
            "gelu",
            "gelu_tanh",  # Gemma 4 MoE (gelu_pytorch_tanh), e.g. DiffusionGemma.
            "relu2",  # Nemotron-H (NemotronHForCausalLM) uses squared-ReLU.
        ], f"activation = {moe_runner_config.activation} is not supported."

        backend = self.runner.runner_backend
        if not self._configured_runner_backend.is_triton():
            # sgl-kernel-xpu path
            from sgl_kernel import fused_experts

            # sgl-kernel-xpu's "gelu" is the tanh approximation (fused epilogue and
            # gelu_tanh_and_mul alike) and the kernel has no separate "gelu_tanh" name.
            kernel_activation = (
                "gelu"
                if moe_runner_config.activation == "gelu_tanh"
                else moe_runner_config.activation
            )

            topk_weights, topk_ids, _ = topk_output
            if moe_runner_config.apply_router_weight_on_input:
                x = x * topk_weights.to(x.dtype)
                topk_weights = torch.ones_like(topk_weights)
            # after the reset to 1, so dropped slots still end at weight 0
            topk_weights, topk_ids = route_dropped_experts_to_local(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                moe_runner_config=moe_runner_config,
            )
            output = fused_experts(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                b1=getattr(layer, "w13_weight_bias", None),
                b2=getattr(layer, "w2_weight_bias", None),
                activation=kernel_activation,
                routed_scaling_factor=moe_runner_config.routed_scaling_factor,
                gemm1_alpha=moe_runner_config.gemm1_alpha,
                gemm1_limit=moe_runner_config.gemm1_clamp_limit,
                swiglu_limit=moe_runner_config.swiglu_limit,
            )
            return StandardCombineInput(hidden_states=output)
        else:
            assert backend.is_triton()
            assert moe_runner_config.activation == "silu", (
                f"activation = {moe_runner_config.activation} is not supported \
            for Triton PATH, please drop --moe-runner-backend triton to use \
            the sgl-kernel-xpu path, which supports more activations."
            )

            quant_info = self.get_triton_quant_info(layer)
            return self.runner.run(dispatch_output, quant_info)

    def forward_npu(
        self,
        layer: torch.nn.Module,
        dispatch_output: DispatchOutput,
    ) -> CombineInput:

        return self.runner.run(dispatch_output, layer)

    def forward_tpu(self, *args, **kwargs) -> CombineInput:
        raise NotImplementedError("The TPU backend currently does not support MoE.")

    def forward_musa(self, *args, **kwargs) -> CombineInput:
        return self.forward_cuda(*args, **kwargs)

    def forward_mlu(
        self,
        layer: torch.nn.Module,
        dispatch_output: DispatchOutput,
    ) -> CombineInput:
        if self.runner.runner_backend.is_triton():
            return self.runner.run(
                dispatch_output=dispatch_output,
                quant_info=self.get_triton_quant_info(layer),
            )

        # MLU adapters import TopK, which also reaches this module during startup.
        from sglang.srt.layers.moe.moe_runner.mlu import MLUMoeQuantInfo, run_mlu_moe

        quant_info = MLUMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            w13_weight_bias=getattr(layer, "w13_weight_bias", None),
            w2_weight_bias=getattr(layer, "w2_weight_bias", None),
        )
        return run_mlu_moe(
            runner=self.runner, dispatch_output=dispatch_output, quant_info=quant_info
        )

    forward_native = forward_cpu
