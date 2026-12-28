# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/modelopt.py
"""ModelOpt NVFP4 mixture-of-experts layers."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from torch.nn.parameter import Parameter

from sglang.srt.environ import envs
from sglang.srt.layers.moe import (
    MoeRunner,
    MoeRunnerBackend,
    MoeRunnerConfig,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.moe.utils import (
    FlashinferA2ADispatchType,
    RoutingMethodType,
    get_flashinfer_a2a_dispatch_type,
    is_moe_runner_backend_explicit,
    should_use_flashinfer_cutlass_moe_fp4_allgather,
)
from sglang.srt.layers.offloader import NoopOffloader, get_offloader
from sglang.srt.layers.parameter import ModelWeightParameter, PerTensorScaleParameter
from sglang.srt.layers.quantization.base import FusedMoEMethodBase
from sglang.srt.layers.quantization.marlin.fp4 import (
    check_gated_w13_scale_collapse_for_marlin,
    prepare_moe_nvfp4_layer_for_marlin,
)
from sglang.srt.layers.quantization.modelopt.config import (
    _SUPPORTED_ACT_STRS,
    _make_per_tensor_scale_parameter,
)
from sglang.srt.layers.quantization.ops.fp4_dispatch import _worker_device_capability
from sglang.srt.layers.quantization.ops.packing import swizzle_blockscale
from sglang.srt.layers.utils import alias_or_bind_derived_param, copy_or_rebind_param
from sglang.srt.runtime_context import get_parallel, get_platform
from sglang.srt.utils.common import round_up
from sglang.srt.utils.device import get_cuda_version, is_cuda

if TYPE_CHECKING:
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.layers.quantization.modelopt.fp4 import ModelOptFp4Config

try:
    from flashinfer import reorder_rows_for_gated_act_gemm, shuffle_matrix_sf_a
except ImportError:
    reorder_rows_for_gated_act_gemm = None
    shuffle_matrix_sf_a = None

logger = logging.getLogger(__name__)


# TODO make it true by default when the DeepEP PR is merged
MOE_NVFP4_DISPATCH = envs.SGLANG_MOE_NVFP4_DISPATCH.get()


def _use_nvfp4_dispatch() -> bool:
    if not get_moe_a2a_backend().is_flashinfer():
        return MOE_NVFP4_DISPATCH
    return get_flashinfer_a2a_dispatch_type() == FlashinferA2ADispatchType.NVFP4


def deinterleave_w13(weight: torch.Tensor, *, up_first: bool = False) -> torch.Tensor:
    """De-interleave a checkpoint ``[g0,u0,g1,u1,...]`` fused gate/up tensor.

    Default returns the block layout ``[gate...; up...]`` (gate half first), which
    the CUTLASS NVFP4 prep expects. With ``up_first=True`` it returns
    ``[up...; gate...]``, the layout the FlashInfer TRT-LLM FP4 prep + kernel
    expect (the kernel applies the up/gate GEMM1 scales to the first/second halves
    on that assumption). Operates on the row dim (-2), so it covers both the packed
    weight and its block scale.
    """
    assert weight.shape[-2] % 2 == 0
    grouped = weight.reshape(
        *weight.shape[:-2], weight.shape[-2] // 2, 2, weight.shape[-1]
    )
    if up_first:
        # Flip each [gate, up] pair to [up, gate] before the block transpose.
        grouped = grouped.flip(-2)
    return grouped.transpose(-3, -2).reshape_as(weight).contiguous()


def _input_scale_to_local_experts(
    input_scale: torch.Tensor,
    num_local_experts: int,
    num_experts: int,
    moe_ep_rank: int,
) -> torch.Tensor:
    """Normalize a checkpoint input scale to this rank's local experts.

    Checkpoints may store the activation scale as a scalar, a per-local-expert
    vector, or a global per-expert vector; return a (num_local_experts,) vector.
    """
    input_scale = input_scale.detach().to(torch.float32)
    if input_scale.dim() == 0:
        return input_scale.expand(num_local_experts).contiguous()
    if input_scale.shape == (num_local_experts,):
        return input_scale.contiguous()
    if input_scale.shape == (num_experts,):
        start = moe_ep_rank * num_local_experts
        return input_scale[start : start + num_local_experts].contiguous()
    raise ValueError(
        f"input scale must be scalar, ({num_local_experts},), or "
        f"({num_experts},); got {tuple(input_scale.shape)}"
    )


def _compute_gemm1_alphas(
    w13_weight_scale_2: torch.Tensor,
    w13_input_scale: torch.Tensor,
    is_gated: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GEMM1 weight x input alphas for the gate (w1) and up (w3) halves of w13.

    w13 fuses the gate and up projections, which may carry separate NVFP4 weight
    scales stored as [num_experts, 2] (col 0 = gate, col 1 = up). A 1-D (or
    [num_experts, 1]) scale, and any non-gated layer, shares one scale across
    both halves; the col-1 read is guarded so those cases stay in bounds.

    Returns (g1_alphas, g1_alphas_up), equal for a shared scale. Single-alpha
    backends use g1_alphas; the TRT-LLM path also uses g1_alphas_up.
    """
    if is_gated and w13_weight_scale_2.dim() == 2 and w13_weight_scale_2.shape[1] >= 2:
        gate_scale = w13_weight_scale_2[:, 0]
        up_scale = w13_weight_scale_2[:, 1]
    else:
        gate_scale = w13_weight_scale_2.reshape(w13_weight_scale_2.shape[0])
        up_scale = gate_scale
    g1_alphas = (w13_input_scale * gate_scale).to(torch.float32)
    g1_alphas_up = (w13_input_scale * up_scale).to(torch.float32)
    return g1_alphas, g1_alphas_up


_w13_scale_fold_warned = False


def _share_w13_scale(
    layer: torch.nn.Module,
    gate_scale: torch.Tensor,
    up_scale: torch.Tensor,
    *,
    up_first: bool,
) -> torch.Tensor:
    """Fold w13's halves onto one per-expert scale, the larger of
    ``gate_scale`` and ``up_scale``, and return it.

    The smaller half's E4M3 block scales absorb the ratio, which is below 1,
    so none overflows; each takes one more E4M3 rounding, keeps fewer bits
    below E4M3's normal range, and rounds to zero below its smallest subnormal.
    An expert whose two scales are equal, zero included, keeps its block
    scales. ``up_first``: w3's block-scale rows come first.
    """
    global _w13_scale_fold_warned
    shared = torch.maximum(gate_scale, up_scale)
    untied = gate_scale != up_scale
    layer._w13_scales_folded = bool(untied.any())
    if not layer._w13_scales_folded:
        return shared
    experts = untied.nonzero().squeeze(1)
    # Index of the smaller half in each untied expert's block-scale rows.
    small = ((up_scale[experts] < gate_scale[experts]) ^ up_first).long()
    ratios = torch.minimum(gate_scale, up_scale)[experts] / shared[experts]
    if not _w13_scale_fold_warned:
        _w13_scale_fold_warned = True
        smallest = (torch.minimum(gate_scale, up_scale) / shared)[untied].min()
        logger.warning(
            "w1 and w3 scales differ in %d of this rank's %d experts (the smaller "
            "down to %.3g of the larger); they are folded onto one GEMM1 scale, "
            "so the smaller half's E4M3 block scales absorb the ratio.",
            int(untied.sum()),
            untied.numel(),
            smallest.item(),
        )
    # Only the smaller halves change, so only they are copied.
    block_scales = layer.w13_weight_scale.data.unflatten(1, (2, -1))
    folded = block_scales[experts, small].float() * ratios[:, None, None]
    block_scales[experts, small] = folded.to(block_scales.dtype)
    return shared


def _worker_is_blackwell(capability: tuple[int, int]) -> bool:
    # get_platform().is_blackwell asks the same of device 0.
    return capability[0] in (10, 11, 12) and get_cuda_version() >= (12, 8)


def _keeps_w4a16_activations(backend: MoeRunnerBackend) -> bool:
    """Whether ``backend`` keeps W4A16 NVFP4 MoE layers' 16-bit activations."""
    if backend.is_marlin() or backend.is_lora_marlin():
        return True
    if backend == MoeRunnerBackend.LORA_CUTEDSL:
        # Its W4A16 provider takes these layers (lora/moe/families.py).
        return True
    if not envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get():
        return False
    # The CuTe DSL masked GEMM behind DeepEP has no W4A16 path.
    return backend.is_flashinfer_megamoe() or (
        backend.is_flashinfer_cutedsl() and not get_moe_a2a_backend().is_deepep()
    )


def _check_implicit_cutlass_gated_rows(intermediate_size_per_partition: int) -> None:
    # swizzle_blockscale pads the 2 x I gate/up rows to a multiple of 128, and
    # CUTLASS weight prep cannot pad a gated layer's halves separately.
    if intermediate_size_per_partition % 64 != 0:
        raise ValueError(
            "NVFP4 MoE layers run on flashinfer_cutlass here without "
            "flashinfer_cutlass being passed for this model (--moe-runner-backend, "
            "or --speculative-moe-runner-backend for a draft model), and it needs "
            "each rank's gate/up rows to be a multiple of 128, so an intermediate "
            "size per rank that is a multiple of 64, not "
            f"{intermediate_size_per_partition}. Padding gated layers for "
            "FlashInfer CUTLASS is a pending fix; until it lands, choose a tensor "
            "parallel size, or an expert parallel size equal to it, that gives a "
            "per-rank intermediate size that is a multiple of 64."
        )


class ModelOptNvFp4FusedMoEMethod(FusedMoEMethodBase):
    """
       MoE Method for FP4 Quantization with Blockscales and PerTensorScales
    Args:
        quant_config: NVFP4 Quant Config
    """

    def __init__(self, quant_config: ModelOptFp4Config):
        self.quant_config = quant_config
        moe_runner_backend = get_moe_runner_backend()
        capability = _worker_device_capability() if is_cuda() else None
        if capability is not None and (
            moe_runner_backend.is_auto() or moe_runner_backend.is_lora()
        ):
            use_marlin_fallback = (8, 0) <= capability < (10, 0)
        else:
            use_marlin_fallback = moe_runner_backend.is_marlin()
        is_blackwell = (
            get_platform().is_blackwell
            if capability is None
            else _worker_is_blackwell(capability)
        )
        if not is_blackwell and not use_marlin_fallback:
            raise ValueError(
                "Current platform does not support NVFP4"
                " quantization with the selected MoE backend. Please use "
                "Blackwell and above, or use moe_runner_backend=marlin on SM80+."
            )
        # Weight prep and the runner both follow this one resolution of auto.
        self._moe_runner_backend = self._resolve_moe_runner_backend(moe_runner_backend)
        # A CUTLASS backend the user did not pick for this model, target or
        # draft (auto, the modelopt_fp4 default on SM110/SM120, a model
        # default), must not take layers it cannot run yet.
        self._implicit_cutlass = (
            self._moe_runner_backend.is_flashinfer_cutlass()
            and not is_moe_runner_backend_explicit(backend=self._moe_runner_backend)
        )
        self.enable_flashinfer_trtllm_moe = (
            self._moe_runner_backend.is_flashinfer_trtllm()
            or self._moe_runner_backend.is_flashinfer_trtllm_routed()
        )
        # MegaMoE consumes canonical W13 directly, regardless of the nominal
        # runner.
        self.use_flashinfer_trtllm_weight_layout = (
            self.enable_flashinfer_trtllm_moe and not get_moe_a2a_backend().is_megamoe()
        )
        self._cache_permute_indices = {}

    def _resolve_moe_runner_backend(
        self, moe_runner_backend: MoeRunnerBackend
    ) -> MoeRunnerBackend:
        """The explicit backend, or what ``auto`` means on this worker's GPU for
        W4A4 and W4A16 layers alike: Marlin on SM80 to SM99, TRT-LLM on
        SM100-family GPUs and FlashInfer CUTLASS on SM11x and SM12x.
        Layers that an unrequested CUTLASS cannot run yet stop at load."""
        backend = moe_runner_backend
        if backend.is_auto():
            capability = _worker_device_capability() if is_cuda() else (0, 0)
            backend = MoeRunnerBackend.FLASHINFER_TRTLLM
            if (8, 0) <= capability < (10, 0):
                backend = MoeRunnerBackend.MARLIN
            elif capability[0] in (11, 12):
                parallel = get_parallel()
                ep, tp = parallel.moe_ep_size, parallel.tp_size
                # moe_hook.py asserts the same for an explicit flashinfer_cutlass.
                if ep not in (1, tp):
                    raise ValueError(
                        f"Under auto, NVFP4 MoE layers on SM{capability[0]}"
                        f"{capability[1]} run on flashinfer_cutlass, which needs an "
                        f"expert parallel size of 1 or {tp} (the tensor parallel "
                        f"size), not {ep}. Pass --moe-runner-backend marlin, and "
                        "--speculative-moe-runner-backend marlin too if it was passed."
                    )
                backend = MoeRunnerBackend.FLASHINFER_CUTLASS
            logger.info_once(f"ModelOpt NVFP4 MoE: auto uses {backend.value}")
        if self.quant_config.is_w4a16 and not _keeps_w4a16_activations(backend):
            logger.warning_once(
                f"The {backend.value} MoE runner quantizes the activations of "
                "W4A16_NVFP4 MoE layers to FP4. marlin keeps them 16-bit, as do "
                "flashinfer_cutedsl (no DeepEP) and MegaMoE on SM100-family GPUs "
                "with SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16=1."
            )
        return backend

    @property
    def enable_flashinfer_cutlass_moe(self) -> bool:
        """Whether this layer runs FlashInfer CUTLASS (its resolved backend)."""
        return self._moe_runner_backend.is_flashinfer_cutlass()

    @property
    def enable_flashinfer_cutedsl_moe(self) -> bool:
        """Whether this layer runs FlashInfer CuteDSL (its resolved backend)."""
        return self._moe_runner_backend.is_flashinfer_cutedsl()

    # ----- CuteDSL v1 vs v2 path helpers -----
    #
    # "v1": cutedsl + deepep low-latency.
    #   - MoeRunner fused func calls flashinfer_cutedsl_moe_masked
    #     (grouped_gemm_nt_masked).
    #   - Expects W13 in default [Gate, Up] order, NOT interleaved.
    #   - Uses swizzled blockscales directly (w13_blockscale_swizzled).
    #
    # "v2" (standard): cutedsl + none/flashinfer a2a.
    #   - MoeRunner fused func calls CuteDslMoEWrapper kernels.
    #   - Expects W13 in [Up, Gate] order, interleaved in 16-row chunks for
    #     Blackwell swap-AB, or 64-row chunks for the legacy layout.
    #   - Uses MMA-layout blockscales (w13_blockscale_mma).

    @property
    def _is_cutedsl_v1_deepep(self) -> bool:
        """CuteDSL v1 + DeepEP low-latency path (masked grouped GEMM)."""
        return self.enable_flashinfer_cutedsl_moe and get_moe_a2a_backend().is_deepep()

    @property
    def _is_cutedsl_v2_standard(self) -> bool:
        """CuteDSL v2 standard path (a2a=none or flashinfer, uses CuteDslMoEWrapper)."""
        return self.enable_flashinfer_cutedsl_moe and not self._is_cutedsl_v1_deepep

    def prepare_weight_loader(self, layer, weight_loader):
        if self.quant_config.is_checkpoint_nvfp4_serialized:
            return weight_loader
        from sglang.srt.layers.quantization.modelopt.online import (
            make_nvfp4_online_weight_loader,
        )

        return make_nvfp4_online_weight_loader(
            layer=layer,
            original_weight_loader=weight_loader,
        )

    def _uses_serialized_fp8_source(self) -> bool:
        # Load-time conversion overrides this for serialized FP8 source weights.
        return False

    def _trtllm_hidden_alignment(self, layer) -> int:
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            trtllm_nvfp4_hidden_alignment,
        )

        return trtllm_nvfp4_hidden_alignment(
            use_per_token_activation=self.quant_config.use_per_token_activation,
            is_gated=layer.moe_runner_config.is_gated,
        )

    def _align_fp4_moe_weights_for_flashinfer_trtllm(self, layer) -> None:
        """Align TRT-LLM weights, allowing model-specific storage layouts."""
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            align_fp4_moe_weights_for_flashinfer_trtllm,
        )

        align_fp4_moe_weights_for_flashinfer_trtllm(
            layer, hidden_alignment=self._trtllm_hidden_alignment(layer)
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if self.enable_flashinfer_trtllm_moe:
            alignment = (
                64
                if layer.moe_runner_config.is_gated
                and self.use_flashinfer_trtllm_weight_layout
                else 128
            )
            intermediate_size_per_partition = round_up(
                intermediate_size_per_partition, alignment
            )
            layer.moe_runner_config.intermediate_size_per_partition = (
                intermediate_size_per_partition
            )
        if (
            self.quant_config.use_per_token_activation
            and self.enable_flashinfer_cutlass_moe
        ):
            # Weight prep sets the activation scales to ones for per-token
            # scaling, which flashinfer_cutlass would apply as static scales.
            raise ValueError(
                "flashinfer_cutlass does not support per-token NVFP4 activation "
                "scales; unset SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION."
            )
        if self._implicit_cutlass and layer.moe_runner_config.is_gated:
            _check_implicit_cutlass_gated_rows(intermediate_size_per_partition)
        # TODO(ch-wan): check if this is needed
        layer.intermediate_size_per_partition = intermediate_size_per_partition
        layer.params_dtype = params_dtype
        layer.quant_config = self.quant_config

        weight_dtype = torch.uint8
        weight_scale_dtype = torch.float8_e4m3fn
        weight_loader = self.prepare_weight_loader(
            layer, extra_weight_attrs.get("weight_loader")
        )
        moe_runner_backend = self._moe_runner_backend
        if moe_runner_backend.is_flashinfer_megamoe():
            from sglang.srt.layers.moe.flashinfer_megamoe import (
                make_nvfp4_megamoe_weight_loader,
            )

            weight_loader = make_nvfp4_megamoe_weight_loader(layer, weight_loader)
        # GEMM 1
        num_shards = 2 if layer.moe_runner_config.is_gated else 1

        w13_weight = ModelWeightParameter(
            data=torch.empty(
                layer.num_local_experts,
                num_shards * intermediate_size_per_partition,
                # 2 fp4 items are packed in the input dimension
                hidden_size // 2,
                dtype=weight_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight", w13_weight)

        # GEMM 2
        w2_weight = ModelWeightParameter(
            data=torch.empty(
                layer.num_local_experts,
                hidden_size,
                # 2 fp4 items are packed in the input dimension
                intermediate_size_per_partition // 2,
                dtype=weight_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight", w2_weight)

        w13_weight_scale = ModelWeightParameter(
            data=torch.empty(
                layer.num_local_experts,
                num_shards * intermediate_size_per_partition,
                hidden_size // self.quant_config.group_size,
                dtype=weight_scale_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)

        # Weight prep binds the swizzled scales for every backend that reads
        # them; only an offloader, which registers them by name, needs them now.
        skip_swizzled_blockscales = (
            isinstance(get_offloader(), NoopOffloader)
            or self.enable_flashinfer_trtllm_moe
            or moe_runner_backend.is_flashinfer_megamoe()
            or moe_runner_backend.is_flashinfer_cutedsl()
            or moe_runner_backend.is_marlin()
            or moe_runner_backend.is_lora()
        )
        if skip_swizzled_blockscales:
            layer.w13_blockscale_swizzled = None
        else:
            layer.w13_blockscale_swizzled = Parameter(
                swizzle_blockscale(layer.w13_weight_scale), requires_grad=False
            )

        w2_weight_scale = ModelWeightParameter(
            data=torch.empty(
                layer.num_local_experts,
                hidden_size,
                intermediate_size_per_partition // self.quant_config.group_size,
                dtype=weight_scale_dtype,
            ),
            input_dim=1,
            output_dim=2,
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        if skip_swizzled_blockscales:
            layer.w2_blockscale_swizzled = None
        else:
            layer.w2_blockscale_swizzled = Parameter(
                swizzle_blockscale(layer.w2_weight_scale), requires_grad=False
            )

        w13_weight_scale_shape = (
            (layer.num_local_experts, 2)
            if layer.moe_runner_config.is_gated
            else (layer.num_local_experts,)
        )
        w13_weight_scale_2 = PerTensorScaleParameter(
            data=torch.empty(w13_weight_scale_shape, dtype=torch.float32),
            weight_loader=weight_loader,
        )
        layer.register_parameter("w13_weight_scale_2", w13_weight_scale_2)

        w2_weight_scale_2 = PerTensorScaleParameter(
            data=torch.empty(layer.num_local_experts, dtype=torch.float32),
            weight_loader=weight_loader,
        )
        layer.register_parameter("w2_weight_scale_2", w2_weight_scale_2)

        if self._uses_serialized_fp8_source():
            # FP8 checkpoints usually store expert scales as weight_scale_inv.
            # Online NVFP4 consumes them in the loader and writes the generated
            # NVFP4 scales into w*_weight_scale / w*_weight_scale_2 instead.
            w13_source_weight_scale_inv = PerTensorScaleParameter(
                data=torch.empty(0, dtype=torch.float32),
                weight_loader=weight_loader,
            )
            layer.register_parameter(
                "w13_weight_scale_inv", w13_source_weight_scale_inv
            )
            w2_source_weight_scale_inv = PerTensorScaleParameter(
                data=torch.empty(0, dtype=torch.float32),
                weight_loader=weight_loader,
            )
            layer.register_parameter("w2_weight_scale_inv", w2_source_weight_scale_inv)

        is_nvfp4_online = self.quant_config.get_name() == "nvfp4"
        # nvfp4 installs per-token activation scales after loading;
        # per-tensor paths default to 1.0 here.
        input_scale_fill = 1.0 if not is_nvfp4_online else None
        w13_input_scale = _make_per_tensor_scale_parameter(
            (layer.num_experts, num_shards),
            weight_loader=weight_loader,
            fill_value=input_scale_fill,
        )
        w13_input_scale._sglang_require_global_experts = True
        layer.register_parameter("w13_input_scale", w13_input_scale)

        w2_input_scale = _make_per_tensor_scale_parameter(
            (layer.num_experts,),
            weight_loader=weight_loader,
            fill_value=input_scale_fill,
        )
        w2_input_scale._sglang_require_global_experts = True
        layer.register_parameter("w2_input_scale", w2_input_scale)
        # Set when weight prep rescaled w13's E4M3 block scales in place.
        layer._w13_scales_folded = False

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        # The fold's E4M3 rounding has no inverse, so its blocks stay folded.
        if getattr(layer, "_w13_scales_folded", False):
            logger.warning_once(
                "w1 and w3 global scales differ, so weight prep rescaled w13's "
                "block scales in place and cannot restore them before a weight "
                "update: experts the update does not rewrite are folded twice. "
                "Update every expert tensor."
            )

    def _build_mega_moe_weights(self, layer: torch.nn.Module) -> None:
        assert not self.use_flashinfer_trtllm_weight_layout, (
            "MegaMoE NVFP4 weights must use canonical W13 layout"
        )
        # Activations are quantized per token at dispatch, so w13_input_scale
        # is not used.
        import deep_gemm
        from deep_gemm.utils.math import transform_ue4m3_sf_into_required_layout

        from sglang.srt.layers.moe.mega_moe import check_mega_moe_shapes

        assert layer.moe_runner_config.is_gated, "MegaMoE NVFP4 needs a gated MLP"
        n1 = layer.w13_weight.shape[1]
        n2 = layer.w2_weight.shape[1]
        check_mega_moe_shapes(
            hidden=layer.w13_weight.shape[2] * 2,
            intermediate=n1 // 2,
            mma_type="nvfp4xnvfp4",
        )
        w13_sf = transform_ue4m3_sf_into_required_layout(
            layer.w13_weight_scale.data.view(torch.float8_e4m3fn), n1
        )
        w2_sf = transform_ue4m3_sf_into_required_layout(
            layer.w2_weight_scale.data.view(torch.float8_e4m3fn), n2
        )
        l1_pair, l2_pair = deep_gemm.transform_weights_for_mega_moe(
            (layer.w13_weight.data.view(torch.int8), w13_sf),
            (layer.w2_weight.data.view(torch.int8), w2_sf),
            mma_type="nvfp4xnvfp4",
        )

        num_local = layer.num_local_experts
        ones = torch.ones(num_local, dtype=torch.float32, device=l1_pair[0].device)
        g1_gate, g1_up = _compute_gemm1_alphas(layer.w13_weight_scale_2, ones, True)
        l1_alphas = torch.stack([g1_gate, g1_up], dim=1).contiguous()
        w2_input_scale = _input_scale_to_local_experts(
            layer.w2_input_scale, num_local, layer.num_experts, layer.moe_ep_rank
        )
        l2_act_scales = (1.0 / w2_input_scale).contiguous()
        l2_alphas = (
            w2_input_scale * layer.w2_weight_scale_2.to(torch.float32)
        ).contiguous()

        layer.mega_l1_weights = l1_pair
        layer.mega_l2_weights = l2_pair
        # Parameters, so EPLB moves each expert's values with its weights.
        for name, value in (
            ("mega_l1_alphas", l1_alphas),
            ("mega_l2_alphas", l2_alphas),
            ("mega_l2_act_scales", l2_act_scales),
        ):
            layer.register_parameter(
                name, torch.nn.Parameter(value, requires_grad=False)
            )
        # Free the checkpoint layout.
        layer.w13_weight.data = l1_pair[0]
        layer.w13_weight_scale.data = l1_pair[1]
        layer.w2_weight.data = l2_pair[0]
        layer.w2_weight_scale.data = l2_pair[1]
        layer._mega_moe_nvfp4 = True
        layer._mega_moe_weights_built = True

    def _w3_rows_first(self, w13_interleaved: bool) -> bool:
        """Whether w3's block-scale rows come first in w13 at weight prep: the
        de-interleave's order, or where the loader put the w1 and w3 shards.

        Read only where a fold runs: Muse Spark builds its FP4 experts without
        create_moe_runner, so the method may have no runner config here.
        """
        if w13_interleaved:
            return self.use_flashinfer_trtllm_weight_layout
        return self.load_up_proj_weight_first

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Transform packed FP4 MoE weights and scales for the selected backend."""
        w13_interleaved = getattr(layer, "inference_moe_w13_interleaved", False)
        if w13_interleaved and not getattr(layer, "_w13_deinterleaved", False):
            up_first = self.use_flashinfer_trtllm_weight_layout
            layer.w13_weight.data = deinterleave_w13(
                layer.w13_weight.data, up_first=up_first
            )
            layer.w13_weight_scale.data = deinterleave_w13(
                layer.w13_weight_scale.data, up_first=up_first
            )
            layer._w13_deinterleaved = True

        if get_moe_a2a_backend().is_megamoe():
            self._build_mega_moe_weights(layer)
            return

        # GEMM1 scale processing is deferred until the input scale is known;
        # see _compute_gemm1_alphas, which splits w13's gate/up weight scales.
        moe_runner_backend = self._moe_runner_backend
        if moe_runner_backend.is_lora_marlin():
            moe_runner_backend = MoeRunnerBackend.MARLIN
        elif moe_runner_backend.is_lora():
            if moe_runner_backend == MoeRunnerBackend.LORA_CUTEDSL:
                from sglang.srt.lora.moe.quant_info import bind_swizzled_blockscales

                bind_swizzled_blockscales(layer)
            return
        use_nvfp4_dispatch = _use_nvfp4_dispatch()
        if moe_runner_backend.is_marlin():
            # Marlin supports only a single shared w1/w3 weight scale, so collapse
            # the gate/up columns to the gate scale here (a shard Marlin pads
            # refuses columns that are not exactly equal instead). FlashInfer
            # CUTLASS and CuTe DSL fold the halves onto one scale below
            # (_share_w13_scale); TRT-LLM keeps both (see _compute_gemm1_alphas)
            # and folds them only under a GEMM1 clamp.
            if layer.moe_runner_config.is_gated:
                if layer.w13_weight_scale_2.dim() == 1:
                    # Some checkpoints store a shared scale for w1/w3.
                    w13_weight_scale_2 = layer.w13_weight_scale_2
                else:
                    if layer.w13_weight_scale_2.shape[1] >= 2:
                        check_gated_w13_scale_collapse_for_marlin(
                            intermediate_size=layer.w13_weight.shape[1] // 2,
                            w1_global_scale=layer.w13_weight_scale_2[:, 0],
                            w3_global_scale=layer.w13_weight_scale_2[:, 1],
                        )
                        if not torch.allclose(
                            layer.w13_weight_scale_2[:, 0],
                            layer.w13_weight_scale_2[:, 1],
                        ):
                            logger.warning_once(
                                "w1_weight_scale_2 must match w3_weight_scale_2. "
                                "Accuracy may be affected."
                            )

                    w13_weight_scale_2 = layer.w13_weight_scale_2[:, 0]
            else:
                w13_weight_scale_2 = layer.w13_weight_scale_2[:]
            copy_or_rebind_param(
                layer,
                "w13_weight_scale_2",
                w13_weight_scale_2.contiguous(),
            )
            prepare_moe_nvfp4_layer_for_marlin(layer)
            return

        w13_weight_scale_2 = layer.w13_weight_scale_2
        if (
            layer.moe_runner_config.is_gated
            and (
                self.enable_flashinfer_cutlass_moe or self.enable_flashinfer_cutedsl_moe
            )
            and w13_weight_scale_2.dim() == 2
            and w13_weight_scale_2.shape[1] >= 2
        ):
            # These runners take one GEMM1 scale (g1_alphas) for w1 and w3.
            # Fold before the CuTe DSL interleave, while the halves are contiguous.
            # The checkpoint's two columns stay as loaded; the alphas carry the
            # folded scale. A 1-D or single-column scale is already shared
            # (_compute_gemm1_alphas).
            w13_weight_scale_2 = _share_w13_scale(
                layer,
                w13_weight_scale_2[:, 0],
                w13_weight_scale_2[:, 1],
                up_first=self._w3_rows_first(w13_interleaved),
            )

        # Calculate input scales based on strategy
        if self.enable_flashinfer_cutlass_moe or self.enable_flashinfer_trtllm_moe:
            w13_input_scale = layer.w13_input_scale.max().to(torch.float32)
            w2_input_scale = layer.w2_input_scale.max().to(torch.float32)
        elif moe_runner_backend.is_flashinfer_megamoe():
            # MegaMOE folds a scalar w13 input scale into input_norm_const but keeps
            # per-expert w2 scales, so g2_alphas / w2_input_scale_quant stay
            # per-expert to feed the mega kernel's fc2_alpha / fc1_norm_const (keeps
            # FC1-output renorm and FC2 dequant on the same per-expert scale).
            w13_input_scale = layer.w13_input_scale.max().to(torch.float32)
            w2_input_scale = _input_scale_to_local_experts(
                layer.w2_input_scale,
                layer.num_local_experts,
                layer.num_experts,
                layer.moe_ep_rank,
            )
        elif self.enable_flashinfer_cutedsl_moe:
            # CuteDSL standard path uses a single scalar input scale (all experts).
            w13_input_scale = (
                layer.w13_input_scale.max()
                .to(torch.float32)
                .repeat(layer.w13_input_scale.shape[0])
            )
            w2_input_scale = layer.w2_input_scale

            def _slice_scale(w):
                assert w.shape == (layer.num_experts,)
                assert layer.moe_ep_size * layer.num_local_experts == layer.num_experts
                return w[
                    layer.moe_ep_rank * layer.num_local_experts : (
                        layer.moe_ep_rank + 1
                    )
                    * layer.num_local_experts
                ]

            w13_input_scale = _slice_scale(w13_input_scale)
            w2_input_scale = _slice_scale(w2_input_scale)

            if use_nvfp4_dispatch:
                assert torch.all(w13_input_scale == w13_input_scale[0])
                w13_input_scale = w13_input_scale[0]
        else:
            w13_input_scale = layer.w13_input_scale.max(dim=-1).values.to(torch.float32)
            w2_input_scale = layer.w2_input_scale

        use_w4a16 = _keeps_w4a16_activations(moe_runner_backend)
        if self.quant_config.use_per_token_activation or use_w4a16:
            # FlashInfer computes activation scales dynamically per token, so
            # the static checkpoint activation scale is intentionally neutral.
            # CuTe DSL W4A16 keeps activations in BF16, so its GEMM alphas must
            # likewise contain only the NVFP4 weight decode scales.
            w13_input_scale = torch.ones_like(w13_input_scale, dtype=torch.float32)
            w2_input_scale = torch.ones_like(w2_input_scale, dtype=torch.float32)

        # Create shared parameters. g1_alphas / g1_alphas_up are the gate (w1)
        # and up (w3) GEMM1 scales (equal for shared-scale checkpoints and
        # after the CUTLASS / CuTe DSL fold above).
        g1_alphas, g1_alphas_up = _compute_gemm1_alphas(
            w13_weight_scale_2,
            w13_input_scale,
            layer.moe_runner_config.is_gated,
        )
        copy_or_rebind_param(layer, "g1_alphas", g1_alphas)
        copy_or_rebind_param(layer, "g1_alphas_up", g1_alphas_up)
        copy_or_rebind_param(
            layer,
            "g2_alphas",
            (w2_input_scale * layer.w2_weight_scale_2).to(torch.float32),
        )
        copy_or_rebind_param(
            layer,
            "w13_input_scale_quant",
            (1 / w13_input_scale).to(torch.float32),
        )
        copy_or_rebind_param(
            layer,
            "w2_input_scale_quant",
            (1 / w2_input_scale).to(torch.float32),
        )

        if layer.moe_runner_config.is_gated and self.enable_flashinfer_trtllm_moe:
            runner_config = layer.moe_runner_config
            is_situ = runner_config.activation == "situ"
            gemm1_clamp_limit = (
                None
                if is_situ
                else (runner_config.gemm1_clamp_limit or runner_config.swiglu_limit)
            )
            if gemm1_clamp_limit is not None:
                # The kernel clamps both raw halves with one limit, so move both onto
                # the larger alpha. Both alphas carry w13_input_scale, so their
                # ratio is the w1 and w3 weight scales' ratio.
                shared_alphas = _share_w13_scale(
                    layer,
                    layer.g1_alphas,
                    layer.g1_alphas_up,
                    up_first=self._w3_rows_first(w13_interleaved),
                )
                copy_or_rebind_param(layer, "g1_alphas", shared_alphas)
                copy_or_rebind_param(layer, "g1_alphas_up", shared_alphas)
                copy_or_rebind_param(
                    layer,
                    "gemm1_clamp_limit",
                    (gemm1_clamp_limit / layer.g1_alphas).to(torch.float32),
                )

            if runner_config.gemm1_alpha is not None:
                copy_or_rebind_param(
                    layer,
                    "gemm1_alpha",
                    torch.full_like(
                        layer.g1_alphas,
                        runner_config.gemm1_alpha,
                        dtype=torch.float32,
                    ),
                )
                # SwiGLU adds beta to the raw up half before dequantization.
                gemm1_beta = (
                    torch.full_like(
                        layer.g1_alphas,
                        runner_config.gemm1_clamp_limit,
                        dtype=torch.float32,
                    )
                    if is_situ
                    else (1.0 / layer.g1_alphas_up).to(torch.float32)
                )
                copy_or_rebind_param(layer, "gemm1_beta", gemm1_beta)

        if self.enable_flashinfer_cutlass_moe:
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
                materialize_swiglu_params_for_cutlass,
            )

            layer._cutlass_swiglu_params = materialize_swiglu_params_for_cutlass(
                layer.moe_runner_config,
                int(layer.num_local_experts),
                layer.w13_weight.device,
            )

        # The TRT-LLM runner pads a misaligned hidden dim and so needs BF16
        # activations; FP4 dispatch would quantize them at the unpadded size.
        trtllm_pads_hidden = (
            self.enable_flashinfer_trtllm_moe
            and layer.hidden_size % self._trtllm_hidden_alignment(layer) != 0
        )
        # TODO: for flashinfer always do MOE_NVFP4_DISPATCH
        # flashinfer_cutlass scales a router-on-input layer's input (Llama 4) by
        # the router weight before quantizing it, so that layer dispatches BF16.
        cutlass_scales_input = (
            self._moe_runner_backend.is_flashinfer_cutlass()
            and layer.moe_runner_config.apply_router_weight_on_input
        )
        use_dispatch_fp4 = (
            not self.quant_config.use_per_token_activation
            and not use_w4a16
            and not trtllm_pads_hidden
            and not cutlass_scales_input
            and (
                use_nvfp4_dispatch or should_use_flashinfer_cutlass_moe_fp4_allgather()
            )
        )

        layer.dispatcher.set_quant_config(
            {
                "input_global_scale": (
                    layer.w13_input_scale_quant if use_dispatch_fp4 else None
                )
            }
        )
        block_size = 16
        # Validate weight scales
        assert_dim = 2 if layer.moe_runner_config.is_gated else 1
        for name, weight_scale in [
            ("w13", layer.w13_weight_scale),
            ("w2", layer.w2_weight_scale),
        ]:
            # For NVFP4 TRTLLM we require one scale per 16 inputs (last dim == expected_blocks[name]).
            if self._moe_runner_backend.is_flashinfer_trtllm():
                expected_blocks = {
                    "w13": layer.w13_weight.shape[2] * 2 // block_size,
                    "w2": layer.w2_weight.shape[2] * 2 // block_size,
                }
                assert weight_scale.shape[-1] == expected_blocks[name], (
                    f"Expected {name}_weight_scale.dim(2) == {expected_blocks[name]}, got {weight_scale.shape[-1]}"
                )
            else:
                if weight_scale.shape[assert_dim] % 4 != 0:
                    logger.warning(
                        "NVFP4 %s_weight_scale K' not multiple of 4: shape=%s, group_size=%s",
                        name,
                        tuple(weight_scale.shape),
                        getattr(self.quant_config, "group_size", None),
                    )
            assert weight_scale.dtype == torch.float8_e4m3fn, (
                f"{name} Weight Blockscale must be represented as FP8-E4M3"
            )

        if moe_runner_backend.is_flashinfer_megamoe():
            from sglang.srt.layers.moe.flashinfer_megamoe import (
                prepare_nvfp4_moe_weights_for_flashinfer_megamoe,
            )

            prepare_nvfp4_moe_weights_for_flashinfer_megamoe(layer)
            return

        # Weight processing based on strategy
        if (
            self.enable_flashinfer_trtllm_moe
            and reorder_rows_for_gated_act_gemm is not None
            and shuffle_matrix_sf_a is not None
        ):
            # FlashInfer TRTLLM processing - handles both w13 and w2
            self._align_fp4_moe_weights_for_flashinfer_trtllm(layer)
            # TRTLLM doesn't read *_blockscale_swizzled; alias to free the
            # placeholders from create_weights.
            layer.w13_blockscale_swizzled = layer.w13_weight_scale
            layer.w2_blockscale_swizzled = layer.w2_weight_scale

        else:
            # CUTLASS processing - handle w13 and w2 separately

            if self._is_cutedsl_v2_standard and layer.moe_runner_config.is_gated:
                # Prepare paired [up, gate] weights/scales before swizzling,
                # using the same layout as CuteDslMoEWrapper. The v1 (deepep)
                # masked GEMM keeps plain contiguous halves.
                from flashinfer.fused_moe import interleave_cute_dsl_moe_weights

                from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
                    use_cutedsl_moe_swap_ab,
                )

                w13_weight, w13_weight_scale = interleave_cute_dsl_moe_weights(
                    layer.w13_weight.view(torch.uint8),
                    layer.w13_weight_scale,
                    swap_ab=use_cutedsl_moe_swap_ab(layer.w13_weight.device),
                )
                copy_or_rebind_param(layer, "w13_weight", w13_weight.contiguous())
                copy_or_rebind_param(
                    layer, "w13_weight_scale", w13_weight_scale.contiguous()
                )

            # Process w13 weights
            w13_blockscale_swizzled = swizzle_blockscale(layer.w13_weight_scale)
            alias_or_bind_derived_param(
                layer,
                "w13_weight_scale",
                "w13_blockscale_swizzled",
                w13_blockscale_swizzled,
            )

            w13_weight = layer.w13_weight
            intermediate_size_pad = w13_blockscale_swizzled.size(1) - w13_weight.size(1)
            if intermediate_size_pad:
                # padding gated activations will require to split w1 and w3
                # and pad them individually
                assert not layer.moe_runner_config.is_gated, (
                    "The intermediate size required padding, "
                    "but padding is also implemented for gated activations"
                )

                copy_or_rebind_param(
                    layer,
                    "w13_weight",
                    torch.nn.functional.pad(
                        w13_weight, (0, 0, 0, intermediate_size_pad)
                    ),
                )
                copy_or_rebind_param(
                    layer,
                    "w2_weight",
                    torch.nn.functional.pad(
                        layer.w2_weight, (0, intermediate_size_pad // 2, 0, 0)
                    ),
                )
                copy_or_rebind_param(
                    layer,
                    "w2_weight_scale",
                    torch.nn.functional.pad(
                        layer.w2_weight_scale, (0, intermediate_size_pad // 16)
                    ),
                )
                # The padded copies are larger than the blocks they replace, so
                # the caching allocator cannot reuse those blocks for the next
                # layer's padded copies. Without a release the reserved pool grows
                # by the whole MoE weight footprint while weights are processed.
                torch.cuda.empty_cache()

            # Process w2 weights
            w2_blockscale_swizzled = swizzle_blockscale(layer.w2_weight_scale)
            alias_or_bind_derived_param(
                layer,
                "w2_weight_scale",
                "w2_blockscale_swizzled",
                w2_blockscale_swizzled,
            )

            if self._is_cutedsl_v2_standard:
                # CuteDSL v2 only: convert blockscales to MMA layout for
                # CuteDslMoEWrapper.  The v1 (deepep) path uses the
                # swizzled blockscales directly via flashinfer_cutedsl_moe_masked.
                from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

                from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
                    _FP4_SF_VEC_SIZE,
                    refresh_cutedsl_standard_scales_for_weight_update,
                )

                sf_vec_size = _FP4_SF_VEC_SIZE
                num_local_experts = layer.w13_weight.shape[0]
                w13_m = layer.w13_weight.shape[1]
                w13_k = layer.w13_weight.shape[2] * 2
                w2_m = layer.w2_weight.shape[1]
                w2_k = layer.w2_weight.shape[2] * 2
                copy_or_rebind_param(
                    layer,
                    "w13_blockscale_mma",
                    convert_sf_to_mma_layout(
                        layer.w13_blockscale_swizzled.contiguous()
                        .view(torch.uint8)
                        .reshape(-1),
                        m=w13_m,
                        k=w13_k,
                        num_groups=num_local_experts,
                        sf_vec_size=sf_vec_size,
                    ),
                )
                copy_or_rebind_param(
                    layer,
                    "w2_blockscale_mma",
                    convert_sf_to_mma_layout(
                        layer.w2_blockscale_swizzled.contiguous()
                        .view(torch.uint8)
                        .reshape(-1),
                        m=w2_m,
                        k=w2_k,
                        num_groups=num_local_experts,
                        sf_vec_size=sf_vec_size,
                    ),
                )
                if layer._cutedsl_wrapper is not None:
                    refresh_cutedsl_standard_scales_for_weight_update(layer)

    @property
    def load_up_proj_weight_first(self) -> bool:
        # Only weights and block scales follow the kernel's physical row order;
        # per-tensor global scales always remain [Gate, Up]. MegaMoE and
        # CuteDSL v1 (deepep) consume canonical [Gate, Up] weights as well.
        return self.moe_runner_config.is_gated and (
            self.use_flashinfer_trtllm_weight_layout
            or self.enable_flashinfer_cutlass_moe
            or self._is_cutedsl_v2_standard
        )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        # Resolved in __init__, so paged-expert rebuilds keep the weight layout.
        moe_runner_backend = self._moe_runner_backend

        if get_moe_a2a_backend().is_megamoe():
            # FusedMoE.forward is never reached under megamoe.
            self.runner = None
            return

        if moe_runner_backend.is_lora():
            self.runner = None
            return

        if moe_runner_backend.is_flashinfer_cutedsl():
            import sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl  # noqa: F401 – triggers @register_fused_func

            layer._cutedsl_wrapper = None

        if moe_runner_backend.is_flashinfer_cutlass():
            import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass  # noqa: F401

        if moe_runner_backend.is_cutlass():
            raise NotImplementedError(
                "moe_runner_backend=cutlass is not supported for NVFP4 MoE. "
                "Use --moe-runner-backend flashinfer_cutlass instead."
            )

        self.runner = MoeRunner(moe_runner_backend, moe_runner_config)

    def get_moe_runner_backend(self, layer):
        return self._moe_runner_backend

    def get_marlin_quant_info(self, layer: torch.nn.Module):
        """Marlin payload for the fp4-marlin (W4A16) fallback; the weights were
        repacked by prepare_moe_nvfp4_layer_for_marlin. Also consumed by
        FusedMoEWithLoRA's marlin branch."""
        from sglang.srt.layers.moe.moe_runner.marlin import MarlinMoeQuantInfo

        expert_map = None
        global_num_experts = -1
        if hasattr(layer, "dispatcher") and hasattr(
            layer.dispatcher, "local_expert_mapping"
        ):
            expert_map = layer.dispatcher.local_expert_mapping
            if expert_map is not None:
                global_num_experts = self.moe_runner_config.num_experts

        return MarlinMoeQuantInfo(
            w13_qweight=layer.w13_weight,
            w2_qweight=layer.w2_weight,
            w13_scales=layer.w13_weight_scale,
            w2_scales=layer.w2_weight_scale,
            w13_g_idx_sort_indices=None,
            w2_g_idx_sort_indices=None,
            weight_bits=4,
            w13_global_scale=layer.w13_weight_scale_2,
            w2_global_scale=layer.w2_weight_scale_2,
            expert_map=expert_map,
            global_num_experts=global_num_experts,
        )

    def apply(
        self,
        layer: FusedMoE,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if layer._mega_moe_nvfp4:
            raise RuntimeError(
                "NVFP4 MegaMoE experts cannot fall back to the fused MoE path; "
                "the model block must route every forward through "
                "run_mega_routed_experts (check the MegaMoE token budget)."
            )
        # Note: dispatch_output may be a DeepEPLLDispatchOutput (no topk_output
        # attribute -- topk_ids/topk_weights live directly on the dispatch
        # tuple). Defer per-attribute access to the branches that actually
        # consume them.
        activation = self.moe_runner_config.activation
        # Resolved at build time; speculative decoding swaps the global.
        moe_runner_backend = self._moe_runner_backend

        assert activation in _SUPPORTED_ACT_STRS or (
            activation == "situ"
            and (
                moe_runner_backend.is_flashinfer_trtllm()
                or moe_runner_backend.is_flashinfer_megamoe()
                or self._is_cutedsl_v2_standard
            )
        ), f"{activation=} is unsupported by {moe_runner_backend}"

        if moe_runner_backend.is_flashinfer_megamoe():
            from sglang.srt.layers.moe.flashinfer_megamoe import (
                FlashInferMegaMoeQuantInfo,
                ensure_nvfp4_moe_layer_for_flashinfer_megamoe,
            )

            mega = ensure_nvfp4_moe_layer_for_flashinfer_megamoe(layer)
            use_w4a16 = _keeps_w4a16_activations(moe_runner_backend)
            quant_info = FlashInferMegaMoeQuantInfo(
                mega=mega,
                mega_forward=layer._flashinfer_megamoe_forward,
                fc1_alpha=layer.g1_alphas,
                fc2_alpha=layer.g2_alphas,
                fc1_norm_const=None if use_w4a16 else layer.w2_input_scale_quant,
                apply_routed_scaling_factor=(
                    not layer.should_fuse_routed_scaling_factor_in_topk
                ),
            )
            return self.runner.run(dispatch_output, quant_info)

        if moe_runner_backend.is_marlin():
            quant_info = self.get_marlin_quant_info(layer)
            return self.runner.run(dispatch_output, quant_info)

        # FlashInfer TRTLLM FP4 path (routed shares the weight prep and the runner)
        if (
            moe_runner_backend.is_flashinfer_trtllm()
            or moe_runner_backend.is_flashinfer_trtllm_routed()
        ):
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                FlashInferTrtllmFp4MoeQuantInfo,
            )

            # Determine routing method type based on layer configuration
            routing_method_type = getattr(
                layer, "routing_method_type", RoutingMethodType.Default
            )

            gemm1_clamp = getattr(layer, "gemm1_clamp_limit", None)
            gemm1_alpha = getattr(layer, "gemm1_alpha", None)
            gemm1_beta = getattr(layer, "gemm1_beta", None)
            quant_info = FlashInferTrtllmFp4MoeQuantInfo(
                w13_weight=layer.w13_weight.data,
                w2_weight=layer.w2_weight.data,
                w13_weight_scale=layer.w13_weight_scale.data,
                w2_weight_scale=layer.w2_weight_scale.data,
                g1_scale_c=layer.g1_scale_c.data,
                g1_alphas=layer.g1_alphas.data,
                g2_alphas=layer.g2_alphas.data,
                w13_input_scale_quant=layer.w13_input_scale_quant,
                global_num_experts=layer.num_experts,
                local_expert_offset=layer.moe_ep_rank * layer.num_local_experts,
                local_num_experts=layer.num_local_experts,
                intermediate_size_per_partition=layer.intermediate_size_per_partition,
                routing_method_type=routing_method_type,
                use_per_token_activation=self.quant_config.use_per_token_activation,
                padded_hidden_size=layer.trtllm_padded_hidden_size,
                gemm1_alpha=gemm1_alpha.data if gemm1_alpha is not None else None,
                gemm1_beta=gemm1_beta.data if gemm1_beta is not None else None,
                gemm1_clamp_limit=gemm1_clamp.data if gemm1_clamp is not None else None,
            )

            return self.runner.run(dispatch_output, quant_info)

        if moe_runner_backend.is_flashinfer_cutedsl():
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
                CuteDslFp4MoeQuantInfo,
                ensure_cutedsl_wrapper,
            )

            if self._is_cutedsl_v1_deepep:
                if envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get():
                    raise ValueError(
                        "SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16 does not support "
                        "the CuTe DSL v1 DeepEP masked MoE path."
                    )
                # v1 path: DeepEP low-latency + flashinfer_cutedsl_moe_masked.
                # Weights are [Gate, Up] (non-interleaved) with swizzled blockscales.
                quant_info = CuteDslFp4MoeQuantInfo(
                    w13_weight=layer.w13_weight,
                    w2_weight=layer.w2_weight,
                    w13_weight_sf=layer.w13_blockscale_swizzled,
                    w2_weight_sf=layer.w2_blockscale_swizzled,
                    w1_alpha=layer.g1_alphas,
                    w2_alpha=layer.g2_alphas,
                    a1_scale=layer.w13_input_scale_quant,
                    a2_scale=layer.w2_input_scale_quant,
                    use_nvfp4_dispatch=MOE_NVFP4_DISPATCH,
                    down_gemm_overlap_args=getattr(
                        self.runner, "down_gemm_overlap_args", None
                    ),
                )
                return self.runner.run(dispatch_output, quant_info)

            # v2 standard path (a2a=none/flashinfer): uses CuteDslMoEWrapper
            # with [Up, Gate] interleaved weights and MMA blockscales.
            ensure_cutedsl_wrapper(layer)
            w1_alpha, fc2_input_scale, w2_alpha = layer._cutedsl_scales
            quant_mode = layer._cutedsl_wrapper.quant_mode
            quant_info = CuteDslFp4MoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                w13_weight_sf=getattr(
                    layer, "w13_blockscale_mma", layer.w13_blockscale_swizzled
                ),
                w2_weight_sf=getattr(
                    layer, "w2_blockscale_mma", layer.w2_blockscale_swizzled
                ),
                w1_alpha=w1_alpha,
                w2_alpha=w2_alpha,
                a1_scale=layer._cutedsl_input_scale,
                a2_scale=fc2_input_scale,
                wrapper=layer._cutedsl_wrapper,
                use_per_token_activation=(
                    self.quant_config.use_per_token_activation and quant_mode == "w4a4"
                ),
                quant_mode=quant_mode,
            )
            return self.runner.run(dispatch_output, quant_info)

        if moe_runner_backend.is_flashinfer_cutlass():
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
                FlashInferCutlassMoeQuantInfo,
            )

            swiglu_alpha, swiglu_beta, swiglu_limit = layer._cutlass_swiglu_params
            slot = getattr(layer, "_nvfp4_layout_slot", None)
            pair_weight = slot[0].pair[slot[1]] if slot and slot[0].is_pair else None
            quant_info = FlashInferCutlassMoeQuantInfo(
                pair_w2_weight=pair_weight,
                quant_type="fp4",
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                output_dtype=torch.bfloat16,
                quant_scales=[
                    layer.w13_input_scale_quant,
                    layer.w13_blockscale_swizzled,
                    layer.g1_alphas,
                    layer.w2_input_scale_quant,
                    layer.w2_blockscale_swizzled,
                    layer.g2_alphas,
                ],
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                swiglu_limit=swiglu_limit,
                apply_routed_scaling_factor=False,
            )
            return self.runner.run(dispatch_output, quant_info)

        raise NotImplementedError(
            f"Unsupported moe_runner_backend for NVFP4 MoE: {moe_runner_backend}. "
            "Use --moe-runner-backend flashinfer_cutlass instead."
        )
