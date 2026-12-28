# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/layers/quantization/fp8.py
"""Fused MoE method for FP8 and MXFP8 experts."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import torch
from torch.nn import Module

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.xpu.quantization.fp8_scaled_mm import (
    can_use_xpu_fp8_moe,
)
from sglang.srt.layers.amx_utils import CPUQuantMethod
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo
from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
    FlashInferTrtllmFp8MoeQuantInfo,
)
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.utils import (
    RoutingMethodType,
    get_moe_a2a_backend,
    get_moe_runner_backend,
    route_dropped_experts_to_local,
)
from sglang.srt.layers.quantization.base import FusedMoEMethodBase
from sglang.srt.layers.quantization.fp8.block_convert import (
    _mxfp8_to_block_fp8_required,
)
from sglang.srt.layers.quantization.fp8.moe_weights import (
    Fp8MoEWeightsMixin,
    _block_fp8_experts_on_triton,
    _require_fp4_dtype,
)
from sglang.srt.layers.quantization.ops.fp8_dispatch import cutlass_fp8_supported
from sglang.srt.runtime_context import get_exec, get_parallel, get_platform
from sglang.srt.utils import (
    get_bool_env_var,
    is_cpu,
    is_cuda,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    is_npu,
    is_sail,
    is_xpu,
    print_info_once,
    use_intel_amx_backend,
)
from sglang.srt.utils.aiter import use_aiter

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.aiter import AiterMoeQuantInfo
    from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput
    from sglang.srt.layers.quantization.fp8.config import Fp8Config

_is_hip = is_hip()
_is_cuda = is_cuda()
_is_npu = is_npu()
_is_sail = is_sail()
_is_cpu = is_cpu()
_is_xpu = is_xpu()
_is_gfx95_supported = is_gfx95_supported()
_use_hip_int4 = get_bool_env_var("SGLANG_INT4_WEIGHT") and _is_hip
_use_aiter = use_aiter()
_is_shuffle_moe_mxfp4 = is_gfx95_supported()
_is_gfx1250_supported = is_gfx1250_supported()

logger = logging.getLogger(__name__)


def _tp_refined_moe_block_sizes(
    *,
    weight_block_size: list[int],
    intermediate_size_per_partition: int,
    moe_tp_size: int,
    hidden_size: int,
    runner_backend: MoeRunnerBackend,
    activation: str,
) -> tuple[list[int], list[int]] | None:
    """Finer w13 and w2 scale blocks for block-FP8 MoE whose TP shard splits blocks.

    TP splits w13 along N and w2 along K, so only those dimensions are refined.
    Each checkpoint scale covers whole blocks of the finer grid, so repeating it
    onto that grid is lossless and every rank loads exactly its shard. None when
    the shard is block-aligned or the runner only takes the checkpoint's block.
    """
    block_n, block_k = weight_block_size
    shard = intermediate_size_per_partition
    if shard % block_n == 0 and (moe_tp_size == 1 or shard % block_k == 0):
        return None
    intermediate_size = shard * moe_tp_size
    if any(
        size % block
        for size in (intermediate_size, hidden_size)
        for block in (block_n, block_k)
    ):
        return None
    w13_block_n = math.gcd(block_n, shard)
    w2_block_k = math.gcd(block_k, shard)
    if runner_backend.is_triton():
        # Block sizes are runtime arguments; FP8 MMA needs K >= 32.
        if w2_block_k < 32:
            return None
    else:
        from sglang.srt.layers import deep_gemm_wrapper

        if not (
            runner_backend.is_deep_gemm() and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        ):
            return None
        # The fused SiTU quant kernels take 128-wide groups only.
        if activation == "situ":
            return None
        # Per-row UE8M0 scales take a K granularity of 32 or 128 only.
        if w2_block_k != block_k:
            if w2_block_k % 32:
                return None
            w2_block_k = 32
    return [w13_block_n, block_k], [block_n, w2_block_k]


class Fp8MoEMethod(Fp8MoEWeightsMixin, FusedMoEMethodBase):
    """MoE method for FP8.
    Supports loading FP8 checkpoints with static weight scale and
    dynamic/static activation scale.

    Also supports loading quantized FP16/BF16 model checkpoints with dynamic
    activation scaling. The weight scaling factor will be initialized after
    the model weights are loaded.

    Args:
        quant_config: The quantization config.
    """

    def __init__(self, quant_config: Fp8Config):
        self.quant_config = quant_config
        self.use_mxfp8 = getattr(self.quant_config, "use_mxfp8", False)
        self.block_quant = (
            self.use_mxfp8 or self.quant_config.weight_block_size is not None
        )
        self.convert_mxfp8_to_block = self.will_convert_mxfp8_to_block(
            self.quant_config
        )
        self.weight_block_size = self.quant_config.weight_block_size
        # w2's scale block when create_weights refines it apart from
        # weight_block_size (then w13's) for a TP shard that splits checkpoint
        # blocks; see _tp_refined_moe_block_sizes. None means weight_block_size.
        self.w2_weight_block_size: list[int] | None = None
        self.is_fp4_expert = self.quant_config.is_fp4_experts
        self.dequant_fp4_to_fp8 = self.quant_config.dequant_fp4_to_fp8
        self.with_bias = False
        # The MxFP4 wrapper methods borrow this instance for weight loading;
        # they never call create_moe_runner, so moe_runner_config is unset.
        self._owns_moe_runner = False
        self._moe_runner_backend = None
        # The configured MoE runner of the layer this method is built for.
        self._configured_runner_backend = get_moe_runner_backend()
        # lora_marlin: the LoRA MoE runner serves the experts W8A16 from Marlin tiles.
        self.use_marlin = (
            self._configured_runner_backend.is_lora_marlin()
            and self.block_quant
            and not self.is_fp4_expert
        )
        if self._configured_runner_backend.is_cutlass():
            assert cutlass_fp8_supported(), (
                "cutlass_fp8 MoE requires CUDA 12.0+ with SM90 or CUDA 12.4+ with SM89"
            )
            assert self.block_quant, "cutlass_fp8 MoE requires block quantization"
            assert (
                get_platform().is_sm100
                or get_platform().is_sm90
                or get_platform().is_sm120
            ), "cutlass_fp8 MoE requires SM90, SM100, or SM120 GPUs"

    @staticmethod
    def will_convert_mxfp8_to_block(quant_config: Fp8Config) -> bool:
        if not getattr(quant_config, "use_mxfp8", False):
            return False
        per_config = quant_config.convert_mxfp8_to_block_fp8
        return bool(_mxfp8_to_block_fp8_required if per_config is None else per_config)

    @staticmethod
    def is_deepgemm_moe_runner_backend_enabled(
        moe_runner_backend=None, moe_a2a_backend=None
    ) -> bool:
        """Check if MoE will actually use DeepGEMM runner for FP8."""
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend

        if moe_runner_backend is None:
            moe_runner_backend = get_moe_runner_backend()
        if moe_runner_backend.is_deep_gemm():
            return True
        if moe_runner_backend.is_auto():
            if moe_a2a_backend is None:
                moe_a2a_backend = get_moe_a2a_backend()
            if not (
                moe_a2a_backend.is_deepep()
                or moe_a2a_backend.is_mooncake()
                or moe_a2a_backend.is_nixl()
            ) and not (_is_sail and envs.SGLANG_SAIL_DEEPGEMM_MOE.get()):
                return False
            from sglang.srt.layers import deep_gemm_wrapper

            return deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        return False

    def _supports_blockwise_fp8_tail(self, layer: Module) -> bool:
        """Whether this layer can retain partial blocks in native Triton MoE."""
        if not (_is_cuda and not _is_hip):
            return False
        if not getattr(layer, "allow_fp8_blockwise_tail", False):
            return False
        if (
            self.use_mxfp8
            or self.is_fp4_expert
            or not self.quant_config.is_checkpoint_fp8_serialized
        ):
            return False
        block_shape = self.quant_config.weight_block_size
        if block_shape is None or block_shape[0] != block_shape[1]:
            return False

        parallel = get_parallel()
        runtime = get_exec()
        if not (
            layer.moe_ep_size == 1
            and parallel.moe_dp_size == 1
            and layer.moe_tp_size == parallel.tp_size
            and layer.moe_tp_rank == parallel.tp_rank
            and get_moe_a2a_backend().is_none()
            and not runtime.moe.enable_eplb
            and runtime.moe.ep_num_redundant_experts == 0
            and runtime.moe.init_expert_location == "trivial"
            and runtime.offload.cpu_offload_gb == 0
            and runtime.offload.offload_group_size <= 0
        ):
            return False

        moe_runner_backend = get_moe_runner_backend()
        return moe_runner_backend.is_triton() or (
            moe_runner_backend.is_auto()
            and not self.is_deepgemm_moe_runner_backend_enabled()
        )

    def _tp_weight_block_sizes(
        self,
        *,
        layer: Module,
        hidden_size: int,
        intermediate_size_per_partition: int,
    ) -> tuple[list[int] | None, list[int] | None]:
        unrefined = self.weight_block_size, None
        if not (
            self.block_quant
            and not self.use_mxfp8
            and not self.is_fp4_expert
            and self.quant_config.is_checkpoint_fp8_serialized
            and not layer.use_presharded_weights
            # A blockwise tail loads the checkpoint grid as is.
            and not self._supports_blockwise_fp8_tail(layer)
            # apply() sends these to kernels that take the checkpoint block.
            and not _is_cpu
            and not (
                _is_xpu
                and not get_moe_runner_backend().is_triton()
                and can_use_xpu_fp8_moe(
                    layer.moe_runner_config,
                    self.weight_block_size,
                )
            )
        ):
            return unrefined
        refined = _tp_refined_moe_block_sizes(
            weight_block_size=self.weight_block_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            moe_tp_size=layer.moe_tp_size,
            hidden_size=hidden_size,
            runner_backend=self._resolve_moe_runner_backend(),
            activation=layer.moe_runner_config.activation,
        )
        if refined is None:
            return unrefined
        print_info_once(
            f"Block-FP8 MoE scales refined from {self.weight_block_size} to "
            f"{refined[0]} (w13) and {refined[1]} (w2) blocks for a TP shard "
            f"of {intermediate_size_per_partition}."
        )
        return refined

    def _get_hpc_ops_quant_info(self, layer: torch.nn.Module):
        from sglang.srt.layers.moe.moe_runner.hpc_ops import HpcOpsMoeQuantInfo

        # The HPC-Ops fused kernels take no per-expert GEMM bias; refuse
        # instead of silently dropping it.
        if (
            getattr(layer, "w13_weight_bias", None) is not None
            or getattr(layer, "w2_weight_bias", None) is not None
        ):
            raise ValueError(
                "The hpc_ops MoE runner backend does not support MoE GEMM "
                "biases (w13_weight_bias / w2_weight_bias); use another "
                "--moe-runner-backend for this model."
            )

        if getattr(layer, "hpc_ops_sm120_mx", False):
            return HpcOpsMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                block_quant=True,
                global_num_experts=int(layer.num_experts),
                w13_weight_scale_inv=layer.w13_weight_scale_inv,
                w2_weight_scale_inv=layer.w2_weight_scale_inv,
                sm120_mx=True,
            )

        if self.block_quant:
            return HpcOpsMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                block_quant=True,
                global_num_experts=int(layer.num_experts),
                w13_weight_scale_inv=layer.hpc_ops_w13_weight_scale,
                w2_weight_scale_inv=layer.hpc_ops_w2_weight_scale,
                block_shape=self.quant_config.weight_block_size,
            )
        else:
            return HpcOpsMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                block_quant=False,
                global_num_experts=int(layer.num_experts),
                gate_up_alphas=layer.hpc_ops_gate_up_alphas,
                down_alphas=layer.hpc_ops_down_alphas,
                w13_input_scale=layer.w13_input_scale,
                w2_input_scale=layer.w2_input_scale,
            )

    def _resolve_moe_runner_backend(self) -> MoeRunnerBackend:
        moe_runner_backend = get_moe_runner_backend()

        if moe_runner_backend.is_auto() or (
            _is_xpu and moe_runner_backend.is_intel_xpu()
        ):
            if self.is_deepgemm_moe_runner_backend_enabled():
                moe_runner_backend = MoeRunnerBackend.DEEP_GEMM
            elif (
                _is_gfx1250_supported
                and _use_aiter
                and not (self.is_fp4_expert or self.use_mxfp8 or _use_hip_int4)
            ):
                # aiter's only gfx1250 MoE kernel takes MXFP4 weights.
                logger.warning_once(
                    "aiter has no FP8 MoE kernel on gfx1250; using the triton runner."
                )
                moe_runner_backend = MoeRunnerBackend.TRITON
            elif (
                _is_hip
                and (_use_aiter or _use_hip_int4)
                and get_moe_a2a_backend().supports_aiter()
                and not _block_fp8_experts_on_triton(
                    block_quant=self.block_quant,
                    is_fp4_expert=self.is_fp4_expert,
                    use_mxfp8=self.use_mxfp8,
                )
            ):
                moe_runner_backend = MoeRunnerBackend.AITER
            else:
                moe_runner_backend = MoeRunnerBackend.TRITON

        if (
            moe_runner_backend.is_flashinfer_cutlass()
            or moe_runner_backend.is_flashinfer_cutedsl()
            or (moe_runner_backend.is_marlin() and not self.is_fp4_expert)
        ):
            # These runners have no fp8 MoE path but can be pinned globally for FP4
            # experts, so run this layer's fp8 experts on triton.
            moe_runner_backend = MoeRunnerBackend.TRITON
        return moe_runner_backend

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self._owns_moe_runner = False
        self.moe_runner_config = moe_runner_config

        # MXFP4 experts on NPU run through the ASCEND runner, which
        # quantizes activations internally.
        if _is_npu and self.is_fp4_expert:
            from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
                NPUW4A8MXFP4MoEMethod,
            )
            from sglang.srt.hardware_backend.npu.quantization.moe_utils import (
                create_ascend_moe_runner,
            )

            self.runner = create_ascend_moe_runner(
                layer,
                moe_runner_config,
                w13_kernel=NPUW4A8MXFP4MoEMethod(weight_prefix="w13"),
                w2_kernel=NPUW4A8MXFP4MoEMethod(weight_prefix="w2"),
            )
            return

        configured_backend = get_moe_runner_backend()
        moe_runner_backend = self._resolve_moe_runner_backend()

        if (
            configured_backend.is_flashinfer_cutlass()
            or configured_backend.is_flashinfer_cutedsl()
            or (configured_backend.is_marlin() and not self.is_fp4_expert)
        ):
            logger.info(
                "Fp8MoEMethod has no %s path; using triton for its fp8 experts.",
                configured_backend.name,
            )

        if (
            moe_runner_backend.is_deep_gemm()
            or moe_runner_backend.is_triton()
            or moe_runner_backend.is_aiter()
            or moe_runner_backend.is_flashinfer_trtllm()
            or moe_runner_backend.is_flashinfer_trtllm_routed()
            or moe_runner_backend.is_hpc_ops()
            or moe_runner_backend.is_flashinfer_megamoe()
            or moe_runner_backend.is_flashinfer_prims_ts()
        ):
            if moe_runner_backend.is_flashinfer_prims_ts():
                if not self.use_mxfp8:
                    raise ValueError(
                        "--moe-runner-backend flashinfer_prims_ts supports only MXFP8 "
                        "experts (--quantization mxfp8 or an MXFP8 checkpoint)."
                    )
                from sglang.srt.layers.moe.moe_runner.flashinfer_prims_ts_plans import (
                    validate_prims_ts_capabilities,
                )

                validate_prims_ts_capabilities(is_mxfp4=False)
            self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
            self._owns_moe_runner = True
        else:
            # Direct kernels declare the layout they consume.
            self._moe_runner_backend = moe_runner_backend

    def get_moe_runner_backend(self, layer):
        if self.runner is not None:
            return self.runner.runner_backend
        return self._moe_runner_backend

    def get_moe_routing_method_type(self, layer, requested_method):
        backend = self.get_moe_runner_backend(layer)
        if (
            requested_method is None
            and backend is not None
            and (
                backend.is_flashinfer_trtllm() or backend.is_flashinfer_trtllm_routed()
            )
        ):
            return RoutingMethodType.DeepSeekV3
        return requested_method

    def get_triton_quant_info(self, layer: torch.nn.Module) -> TritonMoeQuantInfo:
        use_rocm_mxfp8 = self.use_mxfp8 and _is_hip and _is_gfx95_supported
        return TritonMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            b13=getattr(layer, "w13_weight_bias", None),
            b2=getattr(layer, "w2_weight_bias", None),
            use_mxfp8=use_rocm_mxfp8,
            use_fp8_w8a8=not use_rocm_mxfp8,
            w13_scale=(
                layer.w13_weight_scale_inv
                if self.block_quant
                else layer.w13_weight_scale
            ),
            w2_scale=(
                layer.w2_weight_scale_inv if self.block_quant else layer.w2_weight_scale
            ),
            a13_scale=layer.w13_input_scale,
            a2_scale=layer.w2_input_scale,
            block_shape=self.weight_block_size,
            w2_block_shape=self.w2_weight_block_size,
        )

    def get_deep_gemm_quant_info(self, layer: torch.nn.Module) -> DeepGemmMoeQuantInfo:
        w13_weight = layer.w13_weight
        w2_weight = layer.w2_weight

        if self.block_quant:
            block_shape = self.quant_config.weight_block_size
            w13_scale = layer.w13_weight_scale_inv
            w2_scale = layer.w2_weight_scale_inv
        else:
            # Convert per-tensor quant to per-block quant by repeating scales for forward_deepgemm
            scale_block_size = 128
            block_shape = [scale_block_size, scale_block_size]
            w13_scale_n = (w13_weight.shape[1] - 1) // scale_block_size + 1
            w13_scale_k = (w13_weight.shape[2] - 1) // scale_block_size + 1
            w13_scale = (
                layer.w13_weight_scale.unsqueeze(1)
                .repeat_interleave(w13_scale_n, dim=1)
                .unsqueeze(2)
                .repeat_interleave(w13_scale_k, dim=2)
            )
            w2_scale_n = (w2_weight.shape[1] - 1) // scale_block_size + 1
            w2_scale_k = (w2_weight.shape[2] - 1) // scale_block_size + 1
            w2_scale = (
                layer.w2_weight_scale.unsqueeze(1)
                .repeat_interleave(w2_scale_n, dim=1)
                .unsqueeze(2)
                .repeat_interleave(w2_scale_k, dim=2)
            )
        return DeepGemmMoeQuantInfo(
            w13_weight=w13_weight,
            w2_weight=w2_weight,
            use_fp8=True,
            w13_scale=w13_scale,
            w2_scale=w2_scale,
            block_shape=block_shape,
            w2_block_shape=self.w2_weight_block_size,
            is_fp4_experts=self.is_fp4_expert,
            use_mxfp8=self.use_mxfp8,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: DispatchOutput,
    ) -> CombineInput:

        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        moe_runner_config = self.moe_runner_config

        if _is_npu and self.is_fp4_expert:
            from sglang.srt.hardware_backend.npu.quantization.moe_utils import (
                build_ascend_quant_info,
            )

            quant_info = build_ascend_quant_info(layer)
            return self.runner.run(dispatch_output, quant_info)

        if use_intel_amx_backend(layer):
            from sglang.srt.layers.moe.topk import apply_topk_weights_cpu

            topk_weights, topk_ids, _ = dispatch_output.topk_output
            x, topk_weights = apply_topk_weights_cpu(
                moe_runner_config.apply_router_weight_on_input, topk_weights, x
            )

            output = torch.ops.sgl_kernel.fused_experts_cpu(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                False,  # inplace See [Note] inplace should be False in fused_experts.
                CPUQuantMethod.FP8_W8A16,
                layer.w13_weight_scale_inv,  # w1_scale
                layer.w2_weight_scale_inv,  # w2_scale
                None,  # w1_zp
                None,  # w2_zp
                self.quant_config.weight_block_size,  # block_size
                None,  # w1 bias
                None,  # w3 bias
                moe_runner_config.gemm1_alpha,  # alpha
                (
                    moe_runner_config.gemm1_clamp_limit
                    if moe_runner_config.gemm1_clamp_limit is not None
                    else moe_runner_config.swiglu_limit
                ),  # limit
                True,  # is_vnni
                moe_runner_config.activation,  # activation
            )
            return StandardCombineInput(hidden_states=output)

        if (
            _is_hip
            and getattr(self, "runner", None) is not None
            and self.runner.runner_backend.is_aiter()
        ):
            quant_info = self.maybe_get_hip_aiter_quant_info(
                layer,
                moe_runner_config.no_combine,
            )
            if quant_info is not None:
                return self.runner.run(dispatch_output, quant_info)

        if (
            _is_xpu
            and not self._configured_runner_backend.is_triton()
            and (
                self.is_fp4_expert
                or can_use_xpu_fp8_moe(
                    moe_runner_config,
                    self.weight_block_size,
                    use_mxfp8=self.use_mxfp8,
                )
            )
        ):
            # sgl-kernel-xpu path
            from sgl_kernel import fused_experts

            if x.shape[0] == 0:
                return StandardCombineInput(hidden_states=torch.empty_like(x))

            topk_weights, topk_ids, _ = dispatch_output.topk_output
            topk_weights, topk_ids = route_dropped_experts_to_local(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                moe_runner_config=moe_runner_config,
            )
            assert layer.w13_weight.dtype == layer.w2_weight.dtype
            use_fp8_w8a8 = layer.w13_weight.dtype == torch.float8_e4m3fn
            use_mxfp4_w4a16 = layer.w13_weight.dtype == torch.int8
            assert self.is_fp4_expert == use_mxfp4_w4a16
            output = fused_experts(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                b1=getattr(layer, "w13_weight_bias", None),
                b2=getattr(layer, "w2_weight_bias", None),
                use_mxfp4_w4a16=use_mxfp4_w4a16,
                use_fp8_w8a8=use_fp8_w8a8,
                w1_scale=(
                    layer.w13_weight_scale_inv
                    if self.block_quant
                    else layer.w13_weight_scale
                ),
                w2_scale=(
                    layer.w2_weight_scale_inv
                    if self.block_quant
                    else layer.w2_weight_scale
                ),
                block_shape=(
                    self.weight_block_size
                    if self.block_quant and use_fp8_w8a8 and not self.use_mxfp8
                    else None
                ),
                # XPU "gelu" uses the tanh approximation.
                activation=(
                    "gelu"
                    if moe_runner_config.activation == "gelu_tanh"
                    else moe_runner_config.activation
                ),
                routed_scaling_factor=moe_runner_config.routed_scaling_factor,
                gemm1_alpha=moe_runner_config.gemm1_alpha,
                gemm1_limit=moe_runner_config.gemm1_clamp_limit,
                swiglu_limit=moe_runner_config.swiglu_limit,
            )
            return StandardCombineInput(hidden_states=output)

        if self._configured_runner_backend.is_cutlass():
            from sglang.srt.layers.moe.cutlass_moe import cutlass_fused_experts_fp8

            with use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            ):
                symm_output = torch.empty_like(x)

            topk_weights, topk_ids, _ = dispatch_output.topk_output
            use_mxfp8 = getattr(self.quant_config, "use_mxfp8", False)
            output = cutlass_fused_experts_fp8(
                x,
                layer.w13_weight.transpose(1, 2),
                layer.w2_weight.transpose(1, 2),
                layer.w13_weight_scale_inv.transpose(1, 2),
                layer.w2_weight_scale_inv.transpose(1, 2),
                topk_weights,
                topk_ids,
                self.ab_strides1,
                self.c_strides1,
                self.ab_strides2,
                self.c_strides2,
                self.workspace,
                self.a_ptr,
                self.b_ptr,
                self.out_ptr,
                self.a_scales_ptr,
                self.b_scales_ptr,
                self.expert_offsets,
                self.problem_sizes1,
                self.problem_sizes2,
                use_fp8_blockscale=True,
                use_mxfp8=use_mxfp8,
                output=symm_output,
                enable_es=(use_mxfp8, use_mxfp8),
                swiglu_limit=self.moe_runner_config.swiglu_limit,
            )
            return StandardCombineInput(hidden_states=output)

        if self.runner.runner_backend.is_flashinfer_megamoe():
            from sglang.srt.layers.moe.flashinfer_megamoe import (
                FlashInferMegaMoeQuantInfo,
                ensure_fp4_moe_layer_for_flashinfer_megamoe,
                ensure_mxfp8_moe_layer_for_flashinfer_megamoe,
            )

            if self.use_mxfp8:
                ensure_megamoe_layer = ensure_mxfp8_moe_layer_for_flashinfer_megamoe
            elif self.is_fp4_expert:
                ensure_megamoe_layer = ensure_fp4_moe_layer_for_flashinfer_megamoe
            else:
                raise ValueError(
                    "FlashInfer MegaMOE does not support standard FP8 MoE "
                    "weights; use MXFP8, NVFP4, or an FP4-expert checkpoint."
                )
            mega = ensure_megamoe_layer(layer)
            quant_info = FlashInferMegaMoeQuantInfo(
                mega=mega,
                mega_forward=layer._flashinfer_megamoe_forward,
                apply_routed_scaling_factor=(
                    not layer.should_fuse_routed_scaling_factor_in_topk
                ),
            )
        elif self.runner.runner_backend.is_deep_gemm():
            quant_info = self.get_deep_gemm_quant_info(layer)
        elif (
            self.runner.runner_backend.is_flashinfer_trtllm()
            or self.runner.runner_backend.is_flashinfer_trtllm_routed()
        ):
            # FlashInfer TRT-LLM backend only supports fused execution and consumes
            # router logits directly (no separate apply_with_router_logits needed).
            # FlashInfer TRT-LLM routed backend consumes SGLang-computed
            # top-k ids/weights (packed into int32) instead of router logits.
            global_num_experts = int(getattr(layer, "num_experts"))
            num_local_experts = int(getattr(layer, "num_local_experts"))
            moe_ep_rank = int(getattr(layer, "moe_ep_rank"))

            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                get_activation_type,
            )

            activation_type = get_activation_type(
                self.moe_runner_config.activation,
                is_gated=self.moe_runner_config.is_gated,
            )

            quant_info = FlashInferTrtllmFp8MoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                global_num_experts=global_num_experts,
                local_expert_offset=moe_ep_rank * num_local_experts,
                local_num_experts=num_local_experts,
                intermediate_size=layer.w2_weight.shape[2],
                routing_method_type=int(layer.routing_method_type),
                block_quant=self.block_quant,
                use_mxfp8=getattr(self.quant_config, "use_mxfp8", False),
                weight_block_k=(
                    None
                    if self.quant_config.weight_block_size is None
                    else self.quant_config.weight_block_size[1]
                ),
                w13_weight_scale_inv=(
                    layer.w13_weight_scale_inv if self.block_quant else None
                ),
                w2_weight_scale_inv=(
                    layer.w2_weight_scale_inv if self.block_quant else None
                ),
                gemm1_alpha=layer._flashinfer_trtllm_gemm1_alpha,
                gemm1_beta=layer._flashinfer_trtllm_gemm1_beta,
                gemm1_clamp_limit=layer._flashinfer_trtllm_gemm1_clamp_limit,
                w13_input_scale=layer.w13_input_scale if not self.block_quant else None,
                output1_scales_scalar=(
                    getattr(layer, "output1_scales_scalar", None)
                    if not self.block_quant
                    else None
                ),
                output1_scales_gate_scalar=(
                    getattr(layer, "output1_scales_gate_scalar", None)
                    if not self.block_quant
                    else None
                ),
                output2_scales_scalar=(
                    getattr(layer, "output2_scales_scalar", None)
                    if not self.block_quant
                    else None
                ),
                activation_type=activation_type,
            )
        elif self.runner.runner_backend.is_flashinfer_prims_ts():
            from sglang.srt.layers.moe.moe_runner.flashinfer_prims_ts import (
                FlashInferPrimsTsMoeQuantInfo,
            )

            quant_info = FlashInferPrimsTsMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w13_scale=layer.w13_weight_scale_inv,
                w2_weight=layer.w2_weight,
                w2_scale=layer.w2_weight_scale_inv,
                num_experts=layer.num_experts,
                num_local_experts=layer.num_local_experts,
                intermediate_size=layer.intermediate_size_per_partition,
            )
        elif self.runner.runner_backend.is_hpc_ops():
            quant_info = self._get_hpc_ops_quant_info(layer)
        elif self.runner.runner_backend.is_triton():
            quant_info = self.get_triton_quant_info(layer)
        else:
            raise NotImplementedError(
                "Unsupported runner backend: %s" % self.runner.runner_backend
            )

        return self.runner.run(dispatch_output, quant_info)

    def _ensure_cutlass_buffers_initialized(self, layer: Module) -> None:
        if getattr(self, "_cutlass_buffers_ready", False):
            return

        device = layer.w13_weight.device
        num_experts = layer.w13_weight.shape[0]
        hidden_size = layer.w2_weight.shape[1]
        intermediate_size_per_partition = layer.intermediate_size_per_partition
        w13_num_shards = 2 if layer.moe_runner_config.is_gated else 1

        self.ab_strides1 = torch.full(
            (num_experts,), hidden_size, device=device, dtype=torch.int64
        )
        self.c_strides1 = torch.full(
            (num_experts,),
            w13_num_shards * intermediate_size_per_partition,
            device=device,
            dtype=torch.int64,
        )
        self.ab_strides2 = torch.full(
            (num_experts,),
            intermediate_size_per_partition,
            device=device,
            dtype=torch.int64,
        )
        self.c_strides2 = torch.full(
            (num_experts,), hidden_size, device=device, dtype=torch.int64
        )
        self.workspace = torch.empty(90000, device=device, dtype=torch.uint8)
        self.a_ptr = torch.empty(num_experts, device=device, dtype=torch.int64)
        self.b_ptr = torch.empty(num_experts, device=device, dtype=torch.int64)
        self.out_ptr = torch.empty(num_experts, device=device, dtype=torch.int64)
        self.a_scales_ptr = torch.empty(num_experts, device=device, dtype=torch.int64)
        self.b_scales_ptr = torch.empty(num_experts, device=device, dtype=torch.int64)
        self.expert_offsets = torch.empty(
            num_experts + 1, device=device, dtype=torch.int32
        )
        self.problem_sizes1 = torch.empty(
            num_experts, 3, device=device, dtype=torch.int32
        )
        self.problem_sizes2 = torch.empty(
            num_experts, 3, device=device, dtype=torch.int32
        )

        self._cutlass_buffers_ready = True

    def _aiter_moe_quant_type(self):
        """The quant_type this method hands AITER, which the dispatcher also
        needs: it separates the two fp8 activation formats."""
        from sglang.srt.layers.moe.moe_runner.aiter import AiterQuantType

        if self.use_mxfp8:
            return AiterQuantType.PER_1X32
        if not self.block_quant:
            return AiterQuantType.PER_TOKEN
        return (
            AiterQuantType.PER_1X32
            if self.is_fp4_expert
            else AiterQuantType.PER_128X128
        )

    def maybe_get_hip_aiter_quant_info(
        self,
        layer: torch.nn.Module,
        no_combine: bool = False,
    ) -> AiterMoeQuantInfo | None:
        if not (_use_aiter or _use_hip_int4):
            return None
        assert not no_combine, f"{no_combine=} is not supported."

        from sglang.srt.layers.moe.moe_runner.aiter import (
            AiterMoeQuantInfo,
            AiterQuantType,
        )

        w13_weight = layer.w13_weight
        w2_weight = layer.w2_weight

        if self.use_mxfp8:
            gemm1_alpha = self.moe_runner_config.gemm1_alpha
            if gemm1_alpha != 1.702:
                raise NotImplementedError(
                    f"AITER MXFP8 MoE only supports swiglu-oai "
                    f"alpha=1.702, got {gemm1_alpha=}."
                )
            from aiter import ActivationType
            from aiter.ops.flydsl.moe_common import GateMode

            return AiterMoeQuantInfo(
                w13_weight=w13_weight,
                w2_weight=w2_weight,
                quant_type=AiterQuantType.PER_1X32,
                w13_scale=layer.w13_weight_scale_inv,
                w2_scale=layer.w2_weight_scale_inv,
                expert_mask=layer.dispatcher.expert_mask_gpu if _use_aiter else None,
                swiglu_limit=self.moe_runner_config.swiglu_limit
                or self.moe_runner_config.gemm1_clamp_limit
                or 0.0,
                hidden_pad=getattr(layer, "hidden_pad", 0),
                intermediate_pad=getattr(layer, "intermediate_pad", 0),
                fused_moe_kwargs={
                    "activation": ActivationType.Swiglu,
                    "gate_mode": GateMode.INTERLEAVE.value,
                },
            )

        if self.block_quant:
            quant_type = (
                AiterQuantType.PER_1X32
                if self.is_fp4_expert
                else AiterQuantType.PER_128X128
            )

            if self.is_fp4_expert:
                fp4_weight_dtype = _require_fp4_dtype()
                w13_weight = w13_weight.view(fp4_weight_dtype)
                w2_weight = w2_weight.view(fp4_weight_dtype)
                if getattr(layer.w13_weight, "is_shuffled", False):
                    w13_weight.is_shuffled = True
                    w2_weight.is_shuffled = True
            w13_scale = layer.w13_weight_scale_inv
            w2_scale = layer.w2_weight_scale_inv
        else:
            quant_type = AiterQuantType.PER_TOKEN
            w13_scale = layer.w13_weight_scale1
            w2_scale = layer.w2_weight_scale1

        fused_moe_kwargs = None
        gate_up_interleaved = getattr(layer, "_aiter_gate_up_interleaved", None)
        swiglu_limit = self.moe_runner_config.swiglu_limit or 0.0
        if gate_up_interleaved is not None and (self.is_fp4_expert or swiglu_limit > 0):
            from aiter.ops.flydsl.moe_common import GateMode

            fused_moe_kwargs = {
                "gate_mode": (
                    GateMode.INTERLEAVE.value
                    if gate_up_interleaved
                    else GateMode.SEPARATED.value
                )
            }

        fp8_activations = getattr(layer, "fp8_activations", None)
        if fp8_activations is None:
            fp8_activations = (
                _is_shuffle_moe_mxfp4
                and gate_up_interleaved is True
                and swiglu_limit == 0.0
            )

        return AiterMoeQuantInfo(
            w13_weight=w13_weight,
            w2_weight=w2_weight,
            quant_type=quant_type,
            w13_scale=w13_scale,
            w2_scale=w2_scale,
            expert_mask=layer.dispatcher.expert_mask_gpu if _use_aiter else None,
            swiglu_limit=swiglu_limit,
            hidden_pad=getattr(layer, "hidden_pad", 0),
            intermediate_pad=getattr(layer, "intermediate_pad", 0),
            fp8_activations=self.is_fp4_expert and fp8_activations,
            fused_moe_kwargs=fused_moe_kwargs,
        )
