# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/layers/quantization/fp8.py
"""Create, load and repack the expert weights of ``Fp8MoEMethod``."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch.nn import Module
from torch.nn.parameter import Parameter

from sglang.kernels.ops.quantization.fp8_kernel import (
    fp8_dtype,
    is_fp8_fnuz,
    scaled_fp8_quant,
)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.gpu.quantization.fp8_aiter import (
    unshuffle_aiter_fp8_weight,
)
from sglang.srt.layers.amx_utils import _amx_process_weight_after_loading
from sglang.srt.layers.moe.host_backed_experts import allocate_host_backed_weight
from sglang.srt.layers.moe.utils import (
    get_moe_a2a_backend,
    get_moe_padding_size,
    get_moe_runner_backend,
    get_moe_weight_sizes,
)
from sglang.srt.layers.quantization.marlin.fp8 import (
    check_lora_marlin_fp8_moe_layer,
    prepare_moe_fp8_layer_for_marlin,
)
from sglang.srt.layers.quantization.ops.fp8_cast import (
    mxfp8_group_quantize,
    normalize_e4m3fn_to_e4m3fnuz,
)
from sglang.srt.layers.quantization.ops.mxfp4 import E2M1_VALUES
from sglang.srt.layers.quantization.ops.ue8m0 import (
    repack_deepgemm_ue8m0_scale,
    requant_block_scale_ue8m0_for_deepgemm,
    stage_deepgemm_ue8m0_scale,
)
from sglang.srt.layers.quantization.ops.weights import (
    all_close_1d,
    per_tensor_dequantize,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import (
    cpu_has_amx_support,
    get_bool_env_var,
    is_cpu,
    is_cuda,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    is_npu,
    is_xpu,
    print_warning_once,
)
from sglang.srt.utils.aiter import use_aiter

if TYPE_CHECKING:
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.quantization.fp8.config import Fp8Config

_is_hip = is_hip()
_is_cuda = is_cuda()
_is_npu = is_npu()
_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()
_is_xpu = is_xpu()
_is_fp8_fnuz = is_fp8_fnuz()
_is_gfx95_supported = is_gfx95_supported()
_use_hip_int4 = get_bool_env_var("SGLANG_INT4_WEIGHT") and _is_hip
_use_aiter = use_aiter()
_is_shuffle_moe_mxfp4 = is_gfx95_supported()
_is_gfx1250_supported = is_gfx1250_supported()

if _use_aiter or _use_hip_int4:
    from aiter.ops.shuffle import (
        moe_shuffle_scale,
        moe_shuffle_weight,
        shuffle_scale,
        shuffle_weight,
    )

logger = logging.getLogger(__name__)

DSV4_DEQUANT_FP4_TABLE = torch.tensor(E2M1_VALUES, dtype=torch.float32)


def _require_fp4_dtype():
    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    if fp4_dtype is None:
        raise RuntimeError(
            "DeepSeek-V4 FP4 experts require torch.float4_e2m1fn_x2 support."
        )
    return fp4_dtype


def unshuffle_fp8_weight(weight: torch.Tensor) -> torch.Tensor:
    """Restore the logical layout of a backend-shuffled FP8 weight."""
    if not _use_aiter:
        raise RuntimeError("FP8 weight unshuffle requires AITER")
    return unshuffle_aiter_fp8_weight(weight)


def _refined_block_scale_loader(weight_loader, *, repeats: tuple[int, int]):
    """Repeat checkpoint block scales onto the finer grid before TP sharding."""

    def load(param, loaded_weight, *args, **kwargs):
        loaded_weight = loaded_weight.repeat_interleave(
            repeats[0], dim=-2
        ).repeat_interleave(repeats[1], dim=-1)
        return weight_loader(param, loaded_weight, *args, **kwargs)

    return load


def _rocm_deterministic_fp8_moe_on_triton() -> bool:
    """gfx950 with AITER, deterministic inference and the auto MoE runner: AITER's
    FP8 MoE gives a token a result that depends on its batch, while the Triton runner
    uses one fixed config in deterministic mode. False at once off gfx950 (the
    platform flags are module constants), so CUDA and gfx1250 keep their behaviour.
    The runner backend is read on every call: a draft model may use another one."""
    if not (_is_hip and _use_aiter and _is_gfx95_supported):
        return False
    from sglang.srt.runtime_context import get_exec

    return (
        get_exec().deterministic.enable_deterministic_inference
        and get_moe_runner_backend().is_auto()
    )


# True only while Fp8MoEMethod.create_weights builds experts that deterministic mode
# runs on Triton (gfx950); other callers of create_fp8_moe_weight_, such as Quark's
# FP8 staging for MXFP4 requantization, keep AITER's layout.
_rocm_triton_expert_layout = False


def zero_pad_w13_bias(layer: Module) -> None:
    # AITER pads the w13 rows but the bias keeps the checkpoint width; the triton kernel
    # loads the bias unmasked, so padded rows would read the next expert's bias.
    bias = getattr(layer, "w13_weight_bias", None)
    padded_width = layer.w13_weight.shape[1]
    if bias is None or bias.shape[1] >= padded_width:
        return
    layer.w13_weight_bias = torch.nn.Parameter(
        F.pad(bias.data, (0, padded_width - bias.shape[1])),
        requires_grad=False,
    )


def _block_fp8_experts_on_triton(
    *, block_quant: bool, is_fp4_expert: bool, use_mxfp8: bool
) -> bool:
    """Whether this layer's experts run on Triton for deterministic mode: block-FP8
    only. Per-tensor FP8, MXFP4 / MXFP8 experts and INT4 weights keep their runner."""
    return (
        _rocm_deterministic_fp8_moe_on_triton()
        and block_quant
        and not is_fp4_expert
        and not use_mxfp8
        and not _use_hip_int4
    )


def _check_rocm_deterministic_block_fp8_moe(
    *, intermediate_size_per_partition: int, block_n: int
) -> None:
    """Startup check for block-FP8 experts moved to Triton by deterministic mode."""
    a2a_backend = get_moe_a2a_backend()
    if not a2a_backend.is_none():
        # Other dispatchers hand the runner a layout Triton has no adapter for.
        raise ValueError(
            "Deterministic inference runs block-FP8 MoE experts through the Triton "
            "runner on gfx950, which needs the standard token dispatcher, but "
            f"--moe-a2a-backend is {a2a_backend.value}. Drop --moe-a2a-backend or "
            "--enable-deterministic-inference."
        )
    if intermediate_size_per_partition % block_n != 0:
        # Triton reads the gate and up halves on the scale grid unpadded; a shard off
        # that grid (192 wide with 128 x 128 blocks at TP1) loads only padded for AITER.
        raise ValueError(
            "Deterministic inference runs block-FP8 MoE experts through the Triton "
            "runner on gfx950, which needs the expert width per GPU "
            f"({intermediate_size_per_partition}) to be a multiple of the weight scale "
            f"block ({block_n}); this checkpoint is served only by AITER's padded "
            "layout. Use a TP size that splits the experts on the block grid, or drop "
            "--enable-deterministic-inference."
        )


class Fp8MoEWeightsMixin:
    """Expert weight creation, post-load layout and reload for ``Fp8MoEMethod``."""

    quant_config: Fp8Config
    use_mxfp8: bool
    block_quant: bool
    convert_mxfp8_to_block: bool
    weight_block_size: list[int] | None
    w2_weight_block_size: list[int] | None
    is_fp4_expert: bool
    dequant_fp4_to_fp8: bool
    use_marlin: bool
    moe_runner_config: MoeRunnerConfig

    @staticmethod
    def create_fp8_moe_weight_(
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        block_quant: bool,
        quant_config,
        use_mxfp8: bool,
        is_checkpoint_fp8_serialized: bool,
        is_fp4_expert: bool,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        fp4_scale_dtype: torch.dtype | None = None,
        weight_block_size: list[int] | None = None,
        w2_weight_block_size: list[int] | None = None,
        allow_fp8_blockwise_tail: bool = False,
        **extra_weight_attrs,
    ):
        """
        Registers weights into `layer`. This static method can be reused by other quantization methods that require loading FP8 checkpoints first (e.g. requantization to other formats as MXFP4).
        """
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        if is_checkpoint_fp8_serialized:
            params_dtype = torch.uint32 if _use_hip_int4 else torch.float8_e4m3fn

        tp_size = layer.moe_tp_size
        w13_num_shards = 2 if layer.moe_runner_config.is_gated else 1
        # Whether the experts are laid out (padded) for AITER's MoE runner; not when
        # deterministic mode runs these block-FP8 experts on Triton (gfx950 only).
        is_aiter_moe = _use_aiter and not _rocm_triton_expert_layout

        w13_up_dim, w2_up_dim, weight_padded = get_moe_weight_sizes(
            intermediate_size_per_partition,
            is_aiter_moe=is_aiter_moe,
            is_concat=layer.moe_runner_config.is_gated,
            is_packed=False,
        )

        # The grids w13's and w2's block scales are stored on, finer than the
        # checkpoint's along the dimension a TP shard splits mid-block.
        if weight_block_size is None:
            weight_block_size = quant_config.weight_block_size
        if w2_weight_block_size is None:
            w2_weight_block_size = weight_block_size
        if block_quant:
            block_n, block_k = weight_block_size[0], w2_weight_block_size[1]

            padding_size = get_moe_padding_size(is_aiter_moe)
            if not (
                (is_aiter_moe and padding_size == block_n == block_k)
                or allow_fp8_blockwise_tail
            ):
                # NOTE(HandH1998): To ensure proper alignment of the block-wise quantization scales, the output_size of the weights for both the gate and up layers must be divisible by block_n.
                # Required by column parallel or enabling merged weights
                if intermediate_size_per_partition % block_n != 0:
                    raise ValueError(
                        f"The output_size of gate's and up's weight = "
                        f"{intermediate_size_per_partition} is not divisible by "
                        f"weight quantization block_n = {block_n}."
                    )
                if tp_size > 1:
                    # Required by row parallel
                    if intermediate_size_per_partition % block_k != 0:
                        raise ValueError(
                            f"The input_size of down's weight = "
                            f"{intermediate_size_per_partition} is not divisible by "
                            f"weight quantization block_k = {block_k}."
                        )

        # WEIGHTS
        if is_fp4_expert:
            w13_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    w13_num_shards * intermediate_size_per_partition,
                    hidden_size // 2,
                    dtype=torch.int8,
                ),
                requires_grad=False,
            )
            w2_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition // 2,
                    dtype=torch.int8,
                ),
                requires_grad=False,
            )
        elif _is_hip and _use_hip_int4:
            # INT4 MoE weight - INT32 packed
            w13_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    w13_num_shards * intermediate_size_per_partition,
                    hidden_size // 8,
                    dtype=params_dtype,
                ),
                requires_grad=False,
            )
            w2_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition // 8,
                    dtype=params_dtype,
                ),
                requires_grad=False,
            )
        else:
            if getattr(layer, "_has_host_backed_weights", False):
                w13_data = allocate_host_backed_weight(
                    layer,
                    "w13_weight",
                    (num_experts, w13_up_dim, hidden_size),
                    dtype=params_dtype,
                )
                w2_data = allocate_host_backed_weight(
                    layer,
                    "w2_weight",
                    (num_experts, hidden_size, w2_up_dim),
                    dtype=params_dtype,
                )
            else:
                w13_data = torch.empty(
                    num_experts,
                    w13_up_dim,
                    hidden_size,
                    dtype=params_dtype,
                )
                w2_data = torch.empty(
                    num_experts,
                    hidden_size,
                    w2_up_dim,
                    dtype=params_dtype,
                )
            w13_weight = torch.nn.Parameter(w13_data, requires_grad=False)
            w2_weight = torch.nn.Parameter(w2_data, requires_grad=False)

        extra_weight_attrs.update(
            {"weight_padded": weight_padded},
        )

        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        # BIAS (optional, e.g. GPT-OSS)
        if with_bias:
            w13_weight_bias = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    w13_num_shards * intermediate_size_per_partition,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_bias", w13_weight_bias)
            set_weight_attrs(w13_weight_bias, extra_weight_attrs)

            w2_weight_bias = torch.nn.Parameter(
                torch.empty(num_experts, hidden_size, dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_bias", w2_weight_bias)
            set_weight_attrs(w2_weight_bias, extra_weight_attrs)

        # WEIGHT_SCALES
        if is_fp4_expert:
            fp4_block_k = 32
            if fp4_scale_dtype is None:
                fp4_scale_dtype = (
                    torch.float8_e8m0fnu if _use_aiter or is_xpu() else torch.float32
                )
            w13_weight_scale = torch.nn.Parameter(
                torch.ones(
                    num_experts,
                    w13_num_shards * intermediate_size_per_partition,
                    hidden_size // fp4_block_k,
                    dtype=fp4_scale_dtype,
                ),
                requires_grad=False,
            )
            w2_weight_scale = torch.nn.Parameter(
                torch.ones(
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition // fp4_block_k,
                    dtype=fp4_scale_dtype,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_scale_inv", w13_weight_scale)
            layer.register_parameter("w2_weight_scale_inv", w2_weight_scale)
        elif block_quant:
            scale_dtype = torch.uint8 if use_mxfp8 else torch.float32
            scale_init = torch.zeros if scale_dtype == torch.uint8 else torch.ones
            w13_block_n, w13_block_k = weight_block_size
            w2_block_n, w2_block_k = w2_weight_block_size
            # A blockwise tail keeps one merged w13 grid of ceil(2 * I / block_n) rows.
            w13_scale_rows = (
                (w13_num_shards * intermediate_size_per_partition + w13_block_n - 1)
                // w13_block_n
                if allow_fp8_blockwise_tail
                else w13_num_shards
                * ((intermediate_size_per_partition + w13_block_n - 1) // w13_block_n)
            )
            w13_weight_scale = torch.nn.Parameter(
                scale_init(
                    num_experts,
                    w13_scale_rows,
                    (hidden_size + w13_block_k - 1) // w13_block_k,
                    dtype=scale_dtype,
                ),
                requires_grad=False,
            )
            w2_weight_scale = torch.nn.Parameter(
                scale_init(
                    num_experts,
                    (hidden_size + w2_block_n - 1) // w2_block_n,
                    (intermediate_size_per_partition + w2_block_k - 1) // w2_block_k,
                    dtype=scale_dtype,
                ),
                requires_grad=False,
            )
            # w13_weight and w2_weight are always requanted together
            w13_weight_scale.format_ue8m0 = use_mxfp8
            w2_weight_scale.format_ue8m0 = use_mxfp8
            layer.register_parameter("w13_weight_scale_inv", w13_weight_scale)
            layer.register_parameter("w2_weight_scale_inv", w2_weight_scale)

            assert quant_config.activation_scheme == "dynamic"

        else:
            # One scale per w13 shard; a gated layer combines its two into a
            # single scale after weight loading.
            w13_weight_scale = torch.nn.Parameter(
                torch.ones(num_experts, w13_num_shards, dtype=torch.float32),
                requires_grad=False,
            )
            w2_weight_scale = torch.nn.Parameter(
                torch.ones(num_experts, dtype=torch.float32), requires_grad=False
            )
            layer.register_parameter("w13_weight_scale", w13_weight_scale)
            layer.register_parameter("w2_weight_scale", w2_weight_scale)

            if _is_hip:  # _use_aiter: TODO: add check back after triton kernel
                # ROCm - using column scaling, duplicate scaling numbers in case per tensor scaling
                w13_weight_scale1 = torch.nn.Parameter(
                    torch.ones(
                        num_experts,
                        w13_num_shards * intermediate_size_per_partition,
                        dtype=torch.float32,
                    ),
                    requires_grad=False,
                )
                w2_weight_scale1 = torch.nn.Parameter(
                    torch.ones(num_experts, hidden_size, dtype=torch.float32),
                    requires_grad=False,
                )
                layer.register_parameter("w13_weight_scale1", w13_weight_scale1)
                layer.register_parameter("w2_weight_scale1", w2_weight_scale1)

        # Add the quantization method used (per tensor/grouped/channel)
        # to ensure the weight scales are loaded in properly
        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value}
            if block_quant
            else {"quant_method": FusedMoeWeightScaleSupported.TENSOR.value}
        )

        # If loading fp8 checkpoint, pass the weight loaders.
        # If loading an fp16 checkpoint, do not (we will quantize in
        #   process_weights_after_loading()
        # Online MXFP8 keeps them too: a weight update may deliver the experts
        # already quantized, with their scales.
        if quant_config.is_checkpoint_fp8_serialized or use_mxfp8:
            for weight_scale, scale_block_size in (
                (w13_weight_scale, weight_block_size),
                (w2_weight_scale, w2_weight_block_size),
            ):
                scale_attrs = extra_weight_attrs
                if block_quant and scale_block_size != quant_config.weight_block_size:
                    checkpoint_n, checkpoint_k = quant_config.weight_block_size
                    scale_attrs = {
                        **extra_weight_attrs,
                        "weight_loader": _refined_block_scale_loader(
                            extra_weight_attrs["weight_loader"],
                            repeats=(
                                checkpoint_n // scale_block_size[0],
                                checkpoint_k // scale_block_size[1],
                            ),
                        ),
                    }
                set_weight_attrs(weight_scale, scale_attrs)

            if quant_config.is_checkpoint_fp8_serialized and _is_hip and _use_hip_int4:
                extra_weight_attrs.update(
                    {"quant_method": FusedMoeWeightScaleSupported.CHANNEL.value}
                )
                set_weight_attrs(w13_weight_scale1, extra_weight_attrs)
                set_weight_attrs(w2_weight_scale1, extra_weight_attrs)

        # INPUT_SCALES
        if quant_config.activation_scheme == "static":
            if not quant_config.is_checkpoint_fp8_serialized:
                raise ValueError(
                    "Found static activation scheme for checkpoint that "
                    "was not serialized fp8."
                )

            w13_input_scale = torch.nn.Parameter(
                torch.ones(num_experts, dtype=torch.float32), requires_grad=False
            )
            layer.register_parameter("w13_input_scale", w13_input_scale)
            set_weight_attrs(w13_input_scale, extra_weight_attrs)

            w2_input_scale = torch.nn.Parameter(
                torch.ones(num_experts, dtype=torch.float32), requires_grad=False
            )
            layer.register_parameter("w2_input_scale", w2_input_scale)
            set_weight_attrs(w2_input_scale, extra_weight_attrs)

        else:
            layer.w13_input_scale = None
            layer.w2_input_scale = None

    def create_weights(
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        if self.use_marlin:
            check_lora_marlin_fp8_moe_layer(params_dtype, with_bias=with_bias)
        a2a_backend = get_moe_a2a_backend()
        if getattr(layer, "_has_host_backed_weights", False) and (
            a2a_backend.is_megamoe() or a2a_backend.is_flashinfer_megamoe()
        ):
            raise ValueError(
                "Host-backed FP8/MXFP8 experts "
                f"(rank={getattr(layer, 'moe_ep_rank', None)}, "
                f"layer={getattr(layer, 'layer_id', None)}) cannot be combined "
                f"with --moe-a2a-backend {a2a_backend.value!r}."
            )

        self.weight_block_size, self.w2_weight_block_size = self._tp_weight_block_sizes(
            layer=layer,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
        )
        # The LoRA runners and HPC-Ops fuse_moe_mxfp8 read FP4-expert scales as
        # native E8M0.
        moe_runner_backend = get_moe_runner_backend()
        if self.is_fp4_expert and (
            moe_runner_backend.is_lora() or moe_runner_backend.is_hpc_ops()
        ):
            extra_weight_attrs["fp4_scale_dtype"] = torch.float8_e8m0fnu
        global _rocm_triton_expert_layout
        triton_layout = _block_fp8_experts_on_triton(
            block_quant=self.block_quant,
            is_fp4_expert=self.is_fp4_expert,
            use_mxfp8=self.use_mxfp8,
        )
        if triton_layout:
            _check_rocm_deterministic_block_fp8_moe(
                intermediate_size_per_partition=intermediate_size_per_partition,
                block_n=self.weight_block_size[0],
            )
        # A failed create raises out of model loading, so no reset is needed then.
        _rocm_triton_expert_layout = triton_layout
        self.create_fp8_moe_weight_(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            block_quant=self.block_quant,
            quant_config=self.quant_config,
            use_mxfp8=self.use_mxfp8,
            is_checkpoint_fp8_serialized=self.quant_config.is_checkpoint_fp8_serialized,
            is_fp4_expert=self.is_fp4_expert,
            params_dtype=params_dtype,
            with_bias=with_bias,
            weight_block_size=self.weight_block_size,
            w2_weight_block_size=self.w2_weight_block_size,
            allow_fp8_blockwise_tail=self._supports_blockwise_fp8_tail(layer),
            **extra_weight_attrs,
        )
        _rocm_triton_expert_layout = False

        if (
            not self.is_fp4_expert
            and self.block_quant
            and get_moe_runner_backend().is_cutlass()
        ):
            self._ensure_cutlass_buffers_initialized(layer)

        if (
            self.use_mxfp8
            and not (_is_hip or _is_xpu)
            and get_moe_a2a_backend().is_megamoe()
        ):
            # lazy: mega_moe imports dsv4 JIT ops and breaks quantization -> moe import order
            from sglang.srt.layers.moe.mega_moe import MEGA_MOE_ONLINE_UPDATE_ERROR

            layer._derived_weight_cache_error = MEGA_MOE_ONLINE_UPDATE_ERROR
        elif self.use_mxfp8 and get_moe_runner_backend().is_flashinfer_prims_ts():
            from sglang.srt.layers.moe.moe_runner.flashinfer_prims_ts import (
                PRIMS_TS_ONLINE_UPDATE_ERROR,
            )

            layer._derived_weight_cache_error = PRIMS_TS_ONLINE_UPDATE_ERROR

    def _dequantize_aiter_fp4_experts(self, layer: Module) -> None:
        """Convert packed FP4 expert weights to block-FP8 in place."""
        from sglang.srt.layers.quantization.fp8.config import cast_e2m1fn_to_e4m3fn

        for weight_param, scale_param in [
            (layer.w13_weight, layer.w13_weight_scale_inv),
            (layer.w2_weight, layer.w2_weight_scale_inv),
        ]:
            num_experts = weight_param.shape[0]
            new_weights = []
            new_scales = []
            for e in range(num_experts):
                w, s = cast_e2m1fn_to_e4m3fn(weight_param.data[e], scale_param.data[e])
                new_weights.append(w)
                new_scales.append(s)
            weight_param.data = torch.stack(new_weights)
            scale_param.data = torch.stack(new_scales).float()
            scale_param.format_ue8m0 = False
        self.is_fp4_expert = False
        logger.warning_once("Dequantized FP4 MoE expert weights to FP8.")

    def process_weights_after_loading_block_quant(self, layer: Module) -> None:
        a2a_backend = get_moe_a2a_backend()
        if getattr(layer, "_has_host_backed_weights", False) and (
            a2a_backend.is_megamoe() or a2a_backend.is_flashinfer_megamoe()
        ):
            raise ValueError(
                "Host-backed FP8/MXFP8 experts "
                f"(rank={getattr(layer, 'moe_ep_rank', None)}, "
                f"layer={getattr(layer, 'layer_id', None)}) cannot be combined "
                f"with --moe-a2a-backend {a2a_backend.value!r}."
            )
        if _use_aiter and self.is_fp4_expert:
            if get_moe_a2a_backend().is_megamoe() and self.dequant_fp4_to_fp8:
                raise ValueError(
                    "SGLANG_DSV4_FP4_DEQUANT strips the packed FP4 layout that "
                    "aiter MegaMoE builds from; unset it, or pick another "
                    "--moe-a2a-backend."
                )
            # aiter MegaMoEv2 builds from the packed FP4 layout, so it has to
            # claim the experts before the native-MXFP4 arm; the gfx1250 MegaMoE
            # runs aiter fused_moe on that arm's layout.
            if get_moe_a2a_backend().is_megamoe() and not _is_gfx1250_supported:
                from sglang.srt.layers.moe.mega_moe import (
                    build_mega_moe_experts_weights,
                )

                fp4_weight_dtype = _require_fp4_dtype()
                layer.w13_weight.data = layer.w13_weight.data.view(fp4_weight_dtype)
                layer.w2_weight.data = layer.w2_weight.data.view(fp4_weight_dtype)
                build_mega_moe_experts_weights(layer)
                return

            # AMD FP4 experts: use aiter's native MXFP4 MoE path.
            elif not self.dequant_fp4_to_fp8:
                gu_intv = envs.SGLANG_USE_AITER_MOE_GU_ITLV.get()
                fp4_weight_dtype = _require_fp4_dtype()

                # DeepSeek V4 MoE is implemented by the FlyDSL kernel, which supports
                # tile_k=128, so we only need to pad dim to 128. This lets DeepSeek-V4-Pro
                # at TP8 skip padding 384 -> 512, reducing routed-expert memory by ~25%.
                # shuffle_scale also supports non-256 shapes since aiter PR#4130.
                fp4_k_align = 128
                E, w13_N, w13_K_packed = layer.w13_weight.shape
                _, w2_N, w2_K_packed = layer.w2_weight.shape
                inter_per_part = w13_N // 2
                padded_inter = (
                    (inter_per_part + fp4_k_align - 1) // fp4_k_align * fp4_k_align
                )
                # Record the padding so fused_moe is told the real intermediate size
                # (aiter fused_moe needs intermediate_pad = padded - real; ATOM passes
                # 128, SGLang previously defaulted to 0 -> computed the padded region).
                layer.intermediate_pad = padded_inter - inter_per_part
                layer.hidden_pad = 0
                if padded_inter != inter_per_part:
                    fp4_block_k = 32

                    # Pad w13_weight: (E, 2*inter, K_packed) → (E, 2*padded, K_packed)
                    old_w13 = layer.w13_weight.data
                    new_w13 = torch.zeros(
                        E,
                        2 * padded_inter,
                        w13_K_packed,
                        dtype=old_w13.dtype,
                        device=old_w13.device,
                    )
                    new_w13[:, :inter_per_part, :] = old_w13[:, :inter_per_part, :]
                    new_w13[:, padded_inter : padded_inter + inter_per_part, :] = (
                        old_w13[:, inter_per_part:, :]
                    )
                    layer.w13_weight = torch.nn.Parameter(new_w13, requires_grad=False)

                    # Pad w2_weight: (E, N, inter_packed) → (E, N, padded_packed)
                    old_w2 = layer.w2_weight.data
                    new_w2 = torch.zeros(
                        E,
                        w2_N,
                        padded_inter // 2,
                        dtype=old_w2.dtype,
                        device=old_w2.device,
                    )
                    new_w2[:, :, :w2_K_packed] = old_w2
                    layer.w2_weight = torch.nn.Parameter(new_w2, requires_grad=False)

                    # Pad w13 scale: (E, 2*inter, K/block_k) → (E, 2*padded, K/block_k)
                    old_s13 = layer.w13_weight_scale_inv.data
                    _, _, s13_K = old_s13.shape
                    new_s13 = torch.zeros(
                        E,
                        2 * padded_inter,
                        s13_K,
                        dtype=old_s13.dtype,
                        device=old_s13.device,
                    )
                    new_s13[:, :inter_per_part, :] = old_s13[:, :inter_per_part, :]
                    new_s13[:, padded_inter : padded_inter + inter_per_part, :] = (
                        old_s13[:, inter_per_part:, :]
                    )
                    layer.w13_weight_scale_inv = torch.nn.Parameter(
                        new_s13, requires_grad=False
                    )

                    # Pad w2 scale: (E, N, inter/block_k) → (E, N, padded/block_k)
                    old_s2 = layer.w2_weight_scale_inv.data
                    new_s2 = torch.zeros(
                        E,
                        w2_N,
                        padded_inter // fp4_block_k,
                        dtype=old_s2.dtype,
                        device=old_s2.device,
                    )
                    new_s2[:, :, : old_s2.shape[2]] = old_s2
                    layer.w2_weight_scale_inv = torch.nn.Parameter(
                        new_s2, requires_grad=False
                    )

                for scale_name in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
                    scale = getattr(layer, scale_name)
                    num_experts, num_rows, _ = scale.shape
                    is_w13_scale = scale_name == "w13_weight_scale_inv"
                    if _is_gfx1250_supported:
                        scale.data = moe_shuffle_scale(
                            scale.contiguous(),
                            experts_cnt=num_experts,
                            is_guinterleave=gu_intv,
                            gate_up=is_w13_scale,
                        )
                    else:
                        scale_2d = scale.reshape(-1, scale.shape[-1])
                        scale.data = shuffle_scale(
                            scale_2d, num_experts, gu_intv, is_w13_scale
                        )

                layer.w13_weight.data = layer.w13_weight.data.view(fp4_weight_dtype)
                layer.w2_weight.data = layer.w2_weight.data.view(fp4_weight_dtype)

                if _is_gfx1250_supported:
                    is_shuffled = True
                    layer.w13_weight.data = moe_shuffle_weight(
                        layer.w13_weight,
                        is_guinterleave=gu_intv,
                        gate_up=True,
                    )
                    layer.w2_weight.data = moe_shuffle_weight(
                        layer.w2_weight,
                        is_guinterleave=gu_intv,
                        gate_up=False,
                    )
                else:
                    is_shuffled = _is_shuffle_moe_mxfp4
                    if is_shuffled:
                        layer.w13_weight.data = shuffle_weight(
                            layer.w13_weight,
                            is_guinterleave=gu_intv,
                            gate_up=True,
                        )
                        layer.w2_weight.data = shuffle_weight(
                            layer.w2_weight,
                            is_guinterleave=gu_intv,
                            gate_up=False,
                        )
                layer.w13_weight.is_shuffled = is_shuffled
                layer.w2_weight.is_shuffled = is_shuffled
                if is_shuffled:
                    layer._aiter_gate_up_interleaved = bool(gu_intv)
                if get_moe_a2a_backend().is_megamoe():
                    from sglang.srt.layers.moe.mega_moe import (
                        build_mega_moe_experts_weights,
                    )

                    build_mega_moe_experts_weights(layer)
                return

            # DSV4 dequant requested: convert to block-FP8 and use the standard
            # block-FP8 MoE path.
            else:
                self._dequantize_aiter_fp4_experts(layer)
                self.weight_block_size = [128, 128]

                # gfx942/gfx950 native FP8 is e4m3fnuz, not e4m3fn.
                if _is_fp8_fnuz:
                    w13_weight, w13_weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                        weight=layer.w13_weight,
                        weight_scale=layer.w13_weight_scale_inv,
                        input_scale=None,
                    )
                    w2_weight, w2_weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                        weight=layer.w2_weight,
                        weight_scale=layer.w2_weight_scale_inv,
                        input_scale=None,
                    )
                    layer.w13_weight = Parameter(w13_weight, requires_grad=False)
                    layer.w13_weight_scale_inv = Parameter(
                        w13_weight_scale, requires_grad=False
                    )
                    layer.w2_weight = Parameter(w2_weight, requires_grad=False)
                    layer.w2_weight_scale_inv = Parameter(
                        w2_weight_scale, requires_grad=False
                    )
                    layer.w13_input_scale = None
                    layer.w2_input_scale = None

                # Only aiter-shuffle when the MoE runner is aiter; the triton runner
                # consumes un-shuffled weights (shuffling the wrong runner corrupts output).
                runner_is_aiter = (
                    getattr(self, "runner", None) is not None
                    and self.runner.runner_backend.is_aiter()
                )
                if _use_aiter and runner_is_aiter:
                    layer.w13_weight.data = shuffle_weight(
                        layer.w13_weight.contiguous(), (16, 16)
                    )
                    layer.w2_weight.data = shuffle_weight(
                        layer.w2_weight.contiguous(), (16, 16)
                    )
                return

        if self.use_mxfp8 and get_moe_runner_backend().is_hpc_ops():
            # fuse_moe_mxfp8 consumes the per-32 UE8M0 checkpoint scales as-is,
            # so skip both the block-fp8 conversion and the SM100 swizzle;
            # process_weights_after_loading runs _prepare_hpc_ops_weights.
            if not self.quant_config.is_checkpoint_fp8_serialized:
                raise ValueError(
                    "--moe-runner-backend hpc_ops requires a serialized MXFP8 "
                    "checkpoint; online MXFP8 quantization is not supported."
                )
            return

        if self.convert_mxfp8_to_block:
            # Only aiter-shuffle when the MoE runner is aiter; the triton runner
            # consumes un-shuffled weights (shuffling the wrong runner corrupts output).
            self._convert_mxfp8_moe_to_block_fp8(layer)
            self.use_mxfp8 = False
            self.convert_mxfp8_to_block = False
            self.weight_block_size = [128, 128]
            if _is_fp8_fnuz:
                w13_weight, w13_weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                    weight=layer.w13_weight,
                    weight_scale=layer.w13_weight_scale_inv,
                    input_scale=None,
                )
                w2_weight, w2_weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                    weight=layer.w2_weight,
                    weight_scale=layer.w2_weight_scale_inv,
                    input_scale=None,
                )
                layer.w13_weight = Parameter(w13_weight, requires_grad=False)
                layer.w13_weight_scale_inv = Parameter(
                    w13_weight_scale, requires_grad=False
                )
                layer.w2_weight = Parameter(w2_weight, requires_grad=False)
                layer.w2_weight_scale_inv = Parameter(
                    w2_weight_scale, requires_grad=False
                )
                layer.w13_input_scale = None
                layer.w2_input_scale = None
            runner_is_aiter = (
                getattr(self, "runner", None) is not None
                and self.runner.runner_backend.is_aiter()
            )
            if _use_aiter and runner_is_aiter:
                layer.w13_weight.data = shuffle_weight(
                    layer.w13_weight.contiguous(), (16, 16)
                )
                layer.w2_weight.data = shuffle_weight(
                    layer.w2_weight.contiguous(), (16, 16)
                )
                layer.w13_weight.is_shuffled = True
                layer.w2_weight.is_shuffled = True
                layer._aiter_gate_up_interleaved = False
            return
        elif self.use_mxfp8 and get_moe_a2a_backend().is_megamoe():
            from sglang.srt.layers.moe.mega_moe import build_mega_moe_experts_weights

            # DeepGEMM MegaMoE builds its own scale layout (transform_sf_into_required_layout),
            # so keep the canonical per-32 UE8M0 scales instead of a runner-specific packing.
            self._process_mxfp8_moe_weights(
                layer, quantize=not self.quant_config.is_checkpoint_fp8_serialized
            )
            build_mega_moe_experts_weights(layer)
            return
        elif self.use_mxfp8 and get_moe_a2a_backend().is_flashinfer_megamoe():
            from sglang.srt.layers.moe.flashinfer_megamoe import (
                prepare_mxfp8_moe_weights_for_flashinfer_megamoe,
            )

            if not self.quant_config.is_checkpoint_fp8_serialized:
                # Online MXFP8: quantize to the canonical per-32 UE8M0 layout that
                # serialized MXFP8 checkpoints carry; FlashInfer re-lays it out.
                self._process_mxfp8_moe_weights(layer, quantize=True)
            prepare_mxfp8_moe_weights_for_flashinfer_megamoe(layer)
            return
        elif self.use_mxfp8:
            # A weight update may have loaded the experts already quantized.
            is_quantized = layer.w13_weight.dtype in (
                torch.float8_e4m3fn,
                torch.float8_e4m3fnuz,
            )
            self._process_mxfp8_moe_weights(
                layer,
                quantize=not self.quant_config.is_checkpoint_fp8_serialized
                and not is_quantized,
            )
            return

        runner_backend = self.get_moe_runner_backend(layer)
        runner_is_aiter = runner_backend is not None and runner_backend.is_aiter()

        # If ROCm, normalize the weights and scales to e4m3fnuz
        if _is_fp8_fnuz:
            # activation_scheme: dynamic
            w13_weight, w13_weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                weight=layer.w13_weight,
                weight_scale=layer.w13_weight_scale_inv,
                input_scale=None,
            )
            w2_weight, w2_weight_scale, _ = normalize_e4m3fn_to_e4m3fnuz(
                weight=layer.w2_weight,
                weight_scale=layer.w2_weight_scale_inv,
                input_scale=None,
            )
            # Reset the parameter
            layer.w13_weight = torch.nn.Parameter(w13_weight, requires_grad=False)
            layer.w13_weight_scale_inv = torch.nn.Parameter(
                w13_weight_scale, requires_grad=False
            )
            layer.w13_input_scale = None
            layer.w2_weight = torch.nn.Parameter(w2_weight, requires_grad=False)
            layer.w2_weight_scale_inv = torch.nn.Parameter(
                w2_weight_scale, requires_grad=False
            )
            layer.w2_input_scale = None
            if _use_aiter and runner_is_aiter:
                layer.w13_weight.data = shuffle_weight(
                    layer.w13_weight.contiguous(), (16, 16)
                )
                layer.w2_weight.data = shuffle_weight(
                    layer.w2_weight.contiguous(), (16, 16)
                )
                layer.w13_weight.is_shuffled = True
                layer.w2_weight.is_shuffled = True
                layer._aiter_gate_up_interleaved = False
        elif _use_aiter:
            if runner_is_aiter:
                # Pre-shuffle weights
                t = shuffle_weight(layer.w13_weight, (16, 16))
                layer.w13_weight.copy_(t)
                del t
                t = shuffle_weight(layer.w2_weight, (16, 16))
                layer.w2_weight.copy_(t)
                del t
                layer.w13_weight.is_shuffled = True
                layer.w2_weight.is_shuffled = True
                layer._aiter_gate_up_interleaved = False
        elif _is_cpu:
            assert _is_cpu_amx_available, (
                "Fp8MoEMethod on CPU requires that CPU has AMX support"
            )
            _amx_process_weight_after_loading(layer, ["w13_weight", "w2_weight"])
        else:
            # For fp8 moe run with deepgemm, the expert weights and scales need be requantized to ue8m0
            from sglang.srt.layers import deep_gemm_wrapper

            # Check if MoE will actually use DeepGEMM runner
            will_use_deepgemm = self.is_deepgemm_moe_runner_backend_enabled()

            if self.is_fp4_expert and self.dequant_fp4_to_fp8:
                from sglang.srt.layers.quantization.fp8.config import (
                    cast_e2m1fn_to_e4m3fn,
                )

                for weight_param, scale_param in [
                    (layer.w13_weight, layer.w13_weight_scale_inv),
                    (layer.w2_weight, layer.w2_weight_scale_inv),
                ]:
                    num_experts = weight_param.shape[0]
                    new_weights = []
                    new_scales = []
                    for e in range(num_experts):
                        w, s = cast_e2m1fn_to_e4m3fn(
                            weight_param.data[e], scale_param.data[e]
                        )
                        new_weights.append(w)
                        new_scales.append(s)
                    weight_param.data = torch.stack(new_weights)
                    scale_param.data = torch.stack(new_scales).float()
                    scale_param.format_ue8m0 = False
                self.is_fp4_expert = False
                logger.warning_once("Dequantized FP4 expert weights to FP8.")

            if self.is_fp4_expert:
                if _is_npu:
                    from sglang.srt.hardware_backend.npu.quantization.moe_utils import (
                        process_npu_fp4_expert_weights,
                    )

                    process_npu_fp4_expert_weights(layer)
                    return

                if get_moe_runner_backend().is_marlin():
                    layer.w13_weight.data = layer.w13_weight.data.view(torch.int8)
                    layer.w2_weight.data = layer.w2_weight.data.view(torch.int8)
                    return

                fp4_weight_dtype = _require_fp4_dtype() if _use_aiter else torch.int8
                layer.w13_weight.data = layer.w13_weight.data.view(fp4_weight_dtype)
                layer.w2_weight.data = layer.w2_weight.data.view(fp4_weight_dtype)

                if get_moe_a2a_backend().is_megamoe():
                    from sglang.srt.layers.moe.mega_moe import (
                        build_mega_moe_experts_weights,
                    )

                    build_mega_moe_experts_weights(layer)
                    return

                if get_moe_a2a_backend().is_flashinfer_megamoe():
                    from sglang.srt.layers.moe.flashinfer_megamoe import (
                        prepare_fp4_moe_weights_for_flashinfer_megamoe,
                    )

                    prepare_fp4_moe_weights_for_flashinfer_megamoe(layer)
                    return

                if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0 and will_use_deepgemm:
                    from deep_gemm import transform_sf_into_required_layout

                    for scale_param, weight_param in [
                        (layer.w13_weight_scale_inv, layer.w13_weight),
                        (layer.w2_weight_scale_inv, layer.w2_weight),
                    ]:
                        num_experts, n, _ = scale_param.data.shape
                        k = weight_param.shape[2] * 2
                        scale_param.data = transform_sf_into_required_layout(
                            scale_param.data,
                            mn=n,
                            k=k,
                            recipe=(1, 32),
                            num_groups=num_experts,
                            disable_ue8m0_cast=False,
                        )
                    layer.w13_weight_scale_inv.format_ue8m0 = True
                    layer.w2_weight_scale_inv.format_ue8m0 = True

            if get_moe_a2a_backend().is_megamoe() and get_platform().is_sm90:
                from sglang.srt.layers.moe.mega_moe_sm90 import (
                    build_sm90_mega_moe_experts_weights,
                )

                assert not self.is_fp4_expert
                build_sm90_mega_moe_experts_weights(layer)
                return

            if not self.is_fp4_expert:
                for weight, weight_scale, weight_block_size in (
                    (
                        layer.w13_weight,
                        layer.w13_weight_scale_inv,
                        self.weight_block_size,
                    ),
                    (
                        layer.w2_weight,
                        layer.w2_weight_scale_inv,
                        self.w2_weight_block_size or self.weight_block_size,
                    ),
                ):
                    requant_block_scale_ue8m0_for_deepgemm(
                        weight,
                        weight_scale,
                        weight_block_size,
                        use_deepgemm_runner=will_use_deepgemm,
                        output_dtype=torch.bfloat16,
                        weight_shape=weight.shape[-2:],
                        grouped_moe=True,
                    )

    def _convert_mxfp8_moe_to_block_fp8(self, layer: Module) -> None:
        from sglang.srt.layers.quantization.fp8.block_convert import (
            convert_mxfp8_weight_to_block_fp8,
        )

        def convert(w, s):
            E, N, K = w.shape
            qw = torch.empty_like(w)
            sn = (N + 127) // 128
            sk = (K + 127) // 128
            scale = torch.empty((E, sn, sk), dtype=torch.float32, device=w.device)
            for e in range(E):
                qe, se = convert_mxfp8_weight_to_block_fp8(w[e], s[e], block=128)
                qw[e] = qe
                scale[e] = se
            return qw, scale

        w13_q, w13_s = convert(layer.w13_weight.data, layer.w13_weight_scale_inv.data)
        w2_q, w2_s = convert(layer.w2_weight.data, layer.w2_weight_scale_inv.data)
        layer.w13_weight = Parameter(w13_q, requires_grad=False)
        layer.w2_weight = Parameter(w2_q, requires_grad=False)
        layer.w13_weight_scale_inv = Parameter(w13_s, requires_grad=False)
        layer.w2_weight_scale_inv = Parameter(w2_s, requires_grad=False)
        layer.w13_input_scale = None
        layer.w2_input_scale = None

    def _stages_deepgemm_scales(self) -> bool:
        a2a = get_moe_a2a_backend()
        mega = a2a.is_megamoe() or a2a.is_flashinfer_megamoe()
        dg = get_moe_runner_backend().is_deep_gemm()
        return bool(self.use_mxfp8 and not (_is_hip or _is_xpu or mega) and dg)

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        if not self._stages_deepgemm_scales():
            return
        for p in ("w13", "w2"):
            w = getattr(layer, f"{p}_weight")
            sh = (*w.shape[:2], w.shape[2] // 32)
            stage_deepgemm_ue8m0_scale(layer, f"{p}_weight_scale_inv", sh)

    def _process_mxfp8_moe_weights(self, layer: Module, quantize: bool = True) -> None:

        if not (
            (_is_cuda and get_platform().is_sm100)
            or (_is_hip and _is_gfx95_supported)
            or _is_xpu
        ):
            raise RuntimeError(
                "MXFP8 MoE quantization requires SM100, ROCm gfx95, or Intel XPU "
                "(gfx942 converts MXFP8 to block-fp8 at load instead)."
            )

        def _quantize_and_swizzle_with_cutlass_es_kernel(weight: torch.Tensor):
            from sgl_kernel import es_sm100_mxfp8_blockscaled_grouped_quant

            weight = weight.contiguous()
            num_experts, m, k = weight.shape
            assert k % 32 == 0, f"{k=} must be divisible by 32 for MXFP8"

            weight_flat = weight.view(-1, k).contiguous()
            problem_sizes = torch.empty(
                (num_experts, 3), dtype=torch.int32, device=weight.device
            )
            problem_sizes[:, 0] = m
            problem_sizes[:, 1] = 0
            problem_sizes[:, 2] = k
            expert_offsets = torch.arange(
                0, num_experts * m, m, dtype=torch.int32, device=weight.device
            )
            aligned_m = ((m + 127) // 128) * 128
            blockscale_offsets = torch.arange(
                0,
                num_experts * aligned_m,
                aligned_m,
                dtype=torch.int32,
                device=weight.device,
            )
            qweight = torch.empty_like(weight_flat, dtype=torch.float8_e4m3fn)
            scale = torch.empty(
                (num_experts * aligned_m, k // 32),
                dtype=torch.uint8,
                device=weight.device,
            )
            es_sm100_mxfp8_blockscaled_grouped_quant(
                weight_flat,
                problem_sizes,
                expert_offsets,
                blockscale_offsets,
                qweight,
                scale,
            )
            qweight = qweight.view_as(weight)
            scale = scale.view(num_experts, aligned_m, k // 32)
            if aligned_m != m:
                scale = scale[:, :m, :]
            return qweight, scale

        def _unsupported_runner_backend():
            # Mirrors the check in the Triton MoE runner, which has no NVIDIA
            # MXFP8 kernel; fail at load time instead of on the first forward.
            return NotImplementedError(
                "NVIDIA MXFP8 MoE does not support "
                f"--moe-runner-backend {get_moe_runner_backend().value}; use "
                "deep_gemm, cutlass, flashinfer_trtllm, flashinfer_trtllm_routed "
                "or flashinfer_prims_ts."
            )

        def _quantize_with_flashinfer_trtllm(weight: torch.Tensor):
            weight = weight.contiguous()
            num_experts, m, k = weight.shape
            assert k % 32 == 0, f"{k=} must be divisible by 32 for MXFP8"
            from sglang.srt.layers.quantization.ops.fp8_block import (
                flashinfer_mxfp8_quantize,
            )

            weight_flat = weight.view(-1, k).contiguous()
            qweight, scale = flashinfer_mxfp8_quantize(weight_flat, False)
            scale_u8 = (
                scale.view(torch.uint8).contiguous().view(num_experts, m, k // 32)
            )
            return qweight.view_as(weight), scale_u8

        from sglang.srt.layers.quantization.fp8.block_convert import _ue8m0_to_fp32

        runner_backend = get_moe_runner_backend()
        uses_trtllm_gen_layout = (
            runner_backend.is_flashinfer_trtllm()
            or runner_backend.is_flashinfer_trtllm_routed()
            or runner_backend.is_flashinfer_prims_ts()
        )

        def _quantize_canonical(weight: torch.Tensor):
            """MXFP8 with the canonical row-major per-32 UE8M0 scale kept as-is.

            MegaMoE (``build_mega_moe_experts_weights``) and FlashInfer MegaMoE
            (``prepare_mxfp8_moe_weights_for_flashinfer_megamoe``) derive their
            own scale layouts from ``w13_weight_scale_inv``, so no runner-specific
            packing here.
            """
            weight = weight.contiguous()
            num_experts, m, k = weight.shape
            assert k % 32 == 0, f"{k=} must be divisible by 32 for MXFP8"

            weight_flat = weight.view(-1, k).contiguous()
            qweight, scale_u8 = mxfp8_group_quantize(weight_flat)
            return qweight.view_as(weight), scale_u8.view(num_experts, m, k // 32)

        def _quantize_for_deepgemm(weight: torch.Tensor):
            weight = weight.contiguous()
            num_experts, m, k = weight.shape
            assert k % 32 == 0, f"{k=} must be divisible by 32 for MXFP8"

            weight_flat = weight.view(-1, k).contiguous()
            qweight, scale_u8 = mxfp8_group_quantize(weight_flat)
            qweight = qweight.view_as(weight)
            scale_fp32 = _ue8m0_to_fp32(scale_u8).view(num_experts, m, k // 32)
            scale_packed = _pack_moe_scale_for_deepgemm(scale_fp32)
            return qweight, scale_packed

        def _pack_moe_scale_for_deepgemm(scale_fp32: torch.Tensor) -> torch.Tensor:
            """Blackwell: int32 MN-major TMA-packed. Hopper returns fp32 (FP4 API converts)."""
            from sglang.srt.layers.deep_gemm_wrapper.configurer import (
                DEEPGEMM_SCALE_UE8M0,
            )

            if DEEPGEMM_SCALE_UE8M0:
                import deep_gemm.utils.layout

                return (
                    deep_gemm.utils.layout.get_mn_major_tma_aligned_packed_ue8m0_tensor(
                        scale_fp32
                    )
                )
            return scale_fp32

        def _convert_ue8m0_scales_for_deepgemm(
            scale_u8: torch.Tensor, shape: tuple
        ) -> torch.Tensor:
            num_experts, m, k_groups = shape[0], shape[1], scale_u8.shape[-1]
            scale_fp32 = _ue8m0_to_fp32(scale_u8.contiguous().view(-1)).view(
                num_experts, m, k_groups
            )
            return _pack_moe_scale_for_deepgemm(scale_fp32)

        if quantize:
            if (
                get_moe_a2a_backend().is_megamoe()
                or get_moe_a2a_backend().is_flashinfer_megamoe()
            ):
                w13_q, w13_s = _quantize_canonical(layer.w13_weight.data)
                w2_q, w2_s = _quantize_canonical(layer.w2_weight.data)
            elif _is_hip or _is_xpu:
                w13_q, w13_s_u8 = mxfp8_group_quantize(
                    layer.w13_weight.data.contiguous().view(
                        -1, layer.w13_weight.data.shape[-1]
                    )
                )
                w2_q, w2_s_u8 = mxfp8_group_quantize(
                    layer.w2_weight.data.contiguous().view(
                        -1, layer.w2_weight.data.shape[-1]
                    )
                )
                w13_q = w13_q.view_as(layer.w13_weight.data)
                w2_q = w2_q.view_as(layer.w2_weight.data)
                w13_s = w13_s_u8.view(
                    layer.w13_weight.data.shape[0],
                    layer.w13_weight.data.shape[1],
                    layer.w13_weight.data.shape[2] // 32,
                )
                w2_s = w2_s_u8.view(
                    layer.w2_weight.data.shape[0],
                    layer.w2_weight.data.shape[1],
                    layer.w2_weight.data.shape[2] // 32,
                )
            elif get_moe_runner_backend().is_cutlass():
                w13_q, w13_s = _quantize_and_swizzle_with_cutlass_es_kernel(
                    layer.w13_weight.data
                )
                w2_q, w2_s = _quantize_and_swizzle_with_cutlass_es_kernel(
                    layer.w2_weight.data
                )
            elif get_moe_runner_backend().is_deep_gemm():
                w13_q, w13_s = _quantize_for_deepgemm(layer.w13_weight.data)
                w2_q, w2_s = _quantize_for_deepgemm(layer.w2_weight.data)
            elif uses_trtllm_gen_layout or get_moe_runner_backend().is_lora():
                # Match FlashInfer TRT-LLM MoE test contracts:
                # 1) quantize in canonical (non-swizzled) scale layout, and
                # 2) do row/layout shuffling in align_mxfp8_moe_weights_for_flashinfer_trtllm.
                w13_q, w13_s = _quantize_with_flashinfer_trtllm(layer.w13_weight.data)
                w2_q, w2_s = _quantize_with_flashinfer_trtllm(layer.w2_weight.data)
            else:
                raise _unsupported_runner_backend()
        else:
            if (
                _is_hip
                or _is_xpu
                or get_moe_a2a_backend().is_megamoe()
                or get_moe_runner_backend().is_cutlass()
                or uses_trtllm_gen_layout
                or get_moe_runner_backend().is_lora()
            ):
                # Keep serialized per-32 UE8M0 scales. MegaMoE re-lays them out later.
                w13_q = layer.w13_weight.data
                w2_q = layer.w2_weight.data
                w13_s = layer.w13_weight_scale_inv.data
                w2_s = layer.w2_weight_scale_inv.data
            elif get_moe_runner_backend().is_deep_gemm():
                w13_q = layer.w13_weight.data
                w2_q = layer.w2_weight.data
                cv = _convert_ue8m0_scales_for_deepgemm
                w13_s = repack_deepgemm_ue8m0_scale(
                    layer, "w13_weight_scale_inv", lambda s: cv(s, w13_q.shape)
                )
                w2_s = repack_deepgemm_ue8m0_scale(
                    layer, "w2_weight_scale_inv", lambda s: cv(s, w2_q.shape)
                )
            else:
                raise _unsupported_runner_backend()

        # Keep parameter objects to preserve weight_loader attrs for hot reload.
        # Prefer in-place copy; rebind only when shape/dtype changes (online quantize).
        has_host_backed_weights = getattr(layer, "_has_host_backed_weights", False)

        def _copy_or_rebind(param: Parameter, new_value: torch.Tensor) -> None:
            if param.data is new_value:
                return
            # A host-backed device view cannot be the destination of a D2D copy.
            if (
                has_host_backed_weights
                and param.data.data_ptr() == new_value.data_ptr()
                and param.data.shape == new_value.shape
                and param.data.dtype == new_value.dtype
                and param.data.stride() == new_value.stride()
                and param.data.device == new_value.device
            ):
                return
            if (
                param.data.shape == new_value.shape
                and param.data.dtype == new_value.dtype
            ):
                param.data.copy_(new_value)
            else:
                param.data = new_value

        _copy_or_rebind(layer.w13_weight, w13_q)
        _copy_or_rebind(layer.w2_weight, w2_q)
        _copy_or_rebind(layer.w13_weight_scale_inv, w13_s)
        _copy_or_rebind(layer.w2_weight_scale_inv, w2_s)
        layer.w13_weight.requires_grad_(False)
        layer.w2_weight.requires_grad_(False)
        layer.w13_weight_scale_inv.requires_grad_(False)
        layer.w2_weight_scale_inv.requires_grad_(False)
        layer.w13_weight_scale_inv.format_ue8m0 = True
        layer.w2_weight_scale_inv.format_ue8m0 = True
        layer.w13_input_scale = None
        layer.w2_input_scale = None

        if uses_trtllm_gen_layout:
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                align_mxfp8_moe_weights_for_flashinfer_trtllm,
            )

            align_mxfp8_moe_weights_for_flashinfer_trtllm(layer)
            if (
                runner_backend.is_flashinfer_prims_ts()
                and not get_moe_a2a_backend().is_megamoe()
            ):
                from sglang.srt.layers.moe.moe_runner.flashinfer_prims_ts import (
                    PRIMS_TS_ONLINE_UPDATE_ERROR,
                )

                layer._derived_weight_cache_error = PRIMS_TS_ONLINE_UPDATE_ERROR

        if _is_hip and _is_gfx95_supported and get_moe_runner_backend().is_aiter():
            from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4
            from aiter.utility import fp4_utils

            num_experts = layer.w13_weight.shape[0]
            layer.w13_weight.data = shuffle_weight_a16w4(
                layer.w13_weight.data.contiguous(), 16, True
            )
            w13_s3d = layer.w13_weight_scale_inv.data
            layer.w13_weight_scale_inv.data = shuffle_scale_a16w4(
                w13_s3d.reshape(-1, w13_s3d.shape[-1]).contiguous(),
                num_experts,
                True,
            )
            layer.w2_weight.data = shuffle_weight_a16w4(
                layer.w2_weight.data.contiguous(), 16, False
            )
            w2_s3d = layer.w2_weight_scale_inv.data
            layer.w2_weight_scale_inv.data = fp4_utils.e8m0_shuffle(
                w2_s3d.reshape(-1, w2_s3d.shape[-1]).contiguous()
            )
            layer.w13_weight.is_shuffled = True
            layer.w2_weight.is_shuffled = True

    def process_weights_after_loading_online_quant(self, layer: Module) -> None:
        # If ROCm, fp8_dtype will be float8_e4m3fnuz (MI300x HW)
        w13_weight = torch.empty_like(layer.w13_weight.data, dtype=fp8_dtype)
        w2_weight = torch.empty_like(layer.w2_weight.data, dtype=fp8_dtype)

        # Re-initialize w13_scale because we directly quantize
        # merged w13 weights and generate a single scaling factor.
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.ones(
                layer.num_local_experts,
                dtype=torch.float32,
                device=w13_weight.device,
            ),
            requires_grad=False,
        )
        for expert in range(layer.num_local_experts):
            w13_weight[expert, :, :], layer.w13_weight_scale[expert] = scaled_fp8_quant(
                layer.w13_weight.data[expert, :, :]
            )
            w2_weight[expert, :, :], layer.w2_weight_scale[expert] = scaled_fp8_quant(
                layer.w2_weight.data[expert, :, :]
            )
        layer.w13_weight = torch.nn.Parameter(w13_weight, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_weight, requires_grad=False)

        if _is_hip:
            self.process_weights_hip_scale_padding(layer)

    def _process_weights_for_marlin(self, layer: Module) -> None:
        if not self.use_mxfp8:
            prepare_moe_fp8_layer_for_marlin(
                layer, self.weight_block_size, torch.bfloat16
            )
            return
        if not self.quant_config.is_checkpoint_fp8_serialized:
            # Online MXFP8 uses the serialized checkpoint layout before repacking.
            for name in ("w13", "w2"):
                weight = getattr(layer, f"{name}_weight").data
                experts, rows, k = weight.shape
                qweight, scale = mxfp8_group_quantize(
                    weight.reshape(-1, k).contiguous()
                )
                setattr(
                    layer,
                    f"{name}_weight",
                    Parameter(qweight.view(experts, rows, k), requires_grad=False),
                )
                setattr(
                    layer,
                    f"{name}_weight_scale_inv",
                    Parameter(scale.view(experts, rows, k // 32), requires_grad=False),
                )
        # BF16 Marlin scales are faster than the E8M0-scale kernel.
        prepare_moe_fp8_layer_for_marlin(layer, [1, 32], torch.bfloat16)

    def process_weights_after_loading(self, layer: Module) -> None:
        if self.use_marlin:
            self._process_weights_for_marlin(layer)
            return

        if _is_hip and _use_hip_int4:
            self.process_weights_hip_int4(layer)

        elif self.block_quant:
            # Block quant doesn't need to process weights after loading
            self.process_weights_after_loading_block_quant(layer)

        # If checkpoint is fp16 or bfloat16, quantize in place.
        elif not self.quant_config.is_checkpoint_fp8_serialized:
            self.process_weights_after_loading_online_quant(layer)

        # If checkpoint is fp8, we need to handle that the
        # MoE kernels require single activation scale and single weight
        # scale for w13 per expert.
        else:
            # Fp8 moe kernels require a single activation scale.
            # We take the max of all the scales in case they differ.
            if self.quant_config.activation_scheme == "static":
                if layer.w13_input_scale is None or layer.w2_input_scale is None:
                    raise ValueError(
                        "QuantConfig has static quantization, but found "
                        "activation scales are None."
                    )
                if not all_close_1d(layer.w13_input_scale) or not all_close_1d(
                    layer.w2_input_scale
                ):
                    print_warning_once(
                        "Found input_scales that are not equal for "
                        "fp8 MoE layer. Using the maximum across experts "
                        "for each layer. "
                    )
                layer.w13_input_scale = torch.nn.Parameter(
                    layer.w13_input_scale.max(), requires_grad=False
                )
                layer.w2_input_scale = torch.nn.Parameter(
                    layer.w2_input_scale.max(), requires_grad=False
                )

            # If ROCm, normalize the weights and scales to e4m3fnuz
            if _is_fp8_fnuz:
                # Normalize the weights and scales
                w13_weight, w13_weight_scale, w13_input_scale = (
                    normalize_e4m3fn_to_e4m3fnuz(
                        layer.w13_weight, layer.w13_weight_scale, layer.w13_input_scale
                    )
                )
                w2_weight, w2_weight_scale, w2_input_scale = (
                    normalize_e4m3fn_to_e4m3fnuz(
                        layer.w2_weight, layer.w2_weight_scale, layer.w2_input_scale
                    )
                )
                # Reset the parameter
                layer.w13_weight = torch.nn.Parameter(w13_weight, requires_grad=False)
                layer.w13_weight_scale = torch.nn.Parameter(
                    w13_weight_scale, requires_grad=False
                )
                if w13_input_scale is not None:
                    layer.w13_input_scale = torch.nn.Parameter(
                        w13_input_scale, requires_grad=False
                    )
                layer.w2_weight = torch.nn.Parameter(w2_weight, requires_grad=False)
                layer.w2_weight_scale = torch.nn.Parameter(
                    w2_weight_scale, requires_grad=False
                )
                if w2_input_scale is not None:
                    layer.w2_input_scale = torch.nn.Parameter(
                        w2_input_scale, requires_grad=False
                    )
            # Fp8 moe kernel needs single weight scale for w13 per expert.
            # We take the max then dequant and requant each expert.
            assert layer.w13_weight_scale is not None
            w13_num_shards = 2 if layer.moe_runner_config.is_gated else 1
            shard_size = layer.intermediate_size_per_partition
            max_w13_scales = layer.w13_weight_scale.max(dim=1).values
            # A single shard already carries one scale per expert; nothing to fuse.
            if w13_num_shards > 1:
                for expert_id in range(layer.num_local_experts):
                    start = 0
                    for shard_id in range(w13_num_shards):
                        dq_weight = per_tensor_dequantize(
                            layer.w13_weight[expert_id][start : start + shard_size, :],
                            layer.w13_weight_scale[expert_id][shard_id],
                        )
                        (
                            layer.w13_weight[expert_id][start : start + shard_size, :],
                            _,
                        ) = scaled_fp8_quant(dq_weight, max_w13_scales[expert_id])
                        start += shard_size

            layer.w13_weight_scale = torch.nn.Parameter(
                max_w13_scales, requires_grad=False
            )

            if _is_hip:
                self.process_weights_hip_scale_padding(layer)

            # Align FP8 weights to FlashInfer per-tensor kernel layout if enabled
            if (
                get_moe_runner_backend().is_flashinfer_trtllm()
                or get_moe_runner_backend().is_flashinfer_trtllm_routed()
            ):
                from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                    align_fp8_moe_weights_for_flashinfer_trtllm,
                )

                align_fp8_moe_weights_for_flashinfer_trtllm(layer)

        # The runner backend is global, so it is also true for a borrowed delegate,
        # which has no moe_runner_config and whose kernel ignores these params.
        if (
            get_moe_runner_backend().is_flashinfer_trtllm()
            or get_moe_runner_backend().is_flashinfer_trtllm_routed()
        ) and self._owns_moe_runner:
            self._prepare_flashinfer_trtllm_activation_params(layer)

        if get_moe_runner_backend().is_hpc_ops():
            self._prepare_hpc_ops_weights(layer)

        if hasattr(layer, "dispatcher"):
            from sglang.srt.layers.moe.token_dispatcher.base import (
                build_dispatcher_quant_config,
            )

            # Execution kernels may declare the dispatch wire format they
            # need (DISPATCHER_QUANT_CONFIG, e.g. the NPU W4A8 MXFP GMMs
            # consume MXFP8 activations); otherwise report the checkpoint
            # dtype and let the dispatcher pick.
            kernel_quant_config = getattr(
                getattr(layer, "w13_kernel", None), "DISPATCHER_QUANT_CONFIG", None
            )
            layer.dispatcher.set_quant_config(
                kernel_quant_config
                if kernel_quant_config is not None
                else {
                    **build_dispatcher_quant_config(
                        layer,
                        _require_fp4_dtype()
                        if self.is_fp4_expert
                        else layer.w13_weight.dtype,
                        self._aiter_moe_quant_type(),
                        gate_up_interleaved=True
                        if self.use_mxfp8
                        else getattr(layer, "_aiter_gate_up_interleaved", None),
                    ),
                    "use_mxfp8": self.use_mxfp8,
                }
            )

        if get_moe_runner_backend().is_gluon():
            from sglang.srt.layers.moe.gluon_backend import prepare_gluon_moe_weights

            prepare_gluon_moe_weights(layer)

    def _prepare_flashinfer_trtllm_activation_params(self, layer: Module) -> None:
        """Materialize optional TRT-LLM SwiGLU parameters once per expert."""
        num_experts = int(layer.num_local_experts)
        device = layer.w13_weight.device
        clamp_limit = (
            self.moe_runner_config.gemm1_clamp_limit
            if self.moe_runner_config.gemm1_clamp_limit is not None
            else self.moe_runner_config.swiglu_limit
        )
        for name, value in (
            ("gemm1_alpha", self.moe_runner_config.gemm1_alpha),
            ("gemm1_beta", self.moe_runner_config.gemm1_beta),
            ("gemm1_clamp_limit", clamp_limit),
        ):
            tensor = (
                None
                if value is None
                else torch.full(
                    (num_experts,),
                    float(value),
                    dtype=torch.float32,
                    device=device,
                )
            )
            setattr(layer, f"_flashinfer_trtllm_{name}", tensor)

    def _prepare_hpc_ops_weights(self, layer: Module) -> None:
        """Precompute the scale layouts consumed by the HPC-Ops fused MoE kernels.

        - SM120: MXFP8 / MXFP4 experts are used as-is and 128-block FP8 is
          requantized to MXFP8; gate/up rows are interleaved and scales moved
          to ``layout_128x4`` for ``fuse_moe_mxfp8``.
        - Hopper blockwise FP8: the kernel wants [E, N/128, K/128] float32
          dequant scales with the K dim padded to a multiple of 4.
        - Hopper per-tensor FP8: the kernel wants per-expert dequant alphas
          (weight_scale * input_scale) and a static w2 input scale; this
          requires the static activation scheme.
        """
        from sglang.srt.layers.moe.moe_runner.hpc_ops import (
            is_hpc_ops_sm120,
            pad_hpc_ops_block_scale,
        )

        if is_hpc_ops_sm120():
            self._prepare_hpc_ops_sm120_weights(layer)
            return

        if self.use_mxfp8 or self.is_fp4_expert:
            raise ValueError(
                "--moe-runner-backend hpc_ops runs MXFP8 / MXFP4 experts only on "
                "SM120 (fuse_moe_mxfp8); Hopper supports FP8 blockwise or "
                "per-tensor MoE."
            )

        if self.block_quant:
            layer.hpc_ops_w13_weight_scale = pad_hpc_ops_block_scale(
                layer.w13_weight_scale_inv.data.float()
            )
            layer.hpc_ops_w2_weight_scale = pad_hpc_ops_block_scale(
                layer.w2_weight_scale_inv.data.float()
            )
        else:
            if layer.w13_input_scale is None or layer.w2_input_scale is None:
                raise ValueError(
                    "The hpc_ops MoE runner backend requires static activation "
                    "scales for per-tensor FP8 models (activation_scheme="
                    "'static' in the checkpoint quantization config)."
                )
            layer.hpc_ops_gate_up_alphas = (
                layer.w13_weight_scale.data.float() * layer.w13_input_scale.data.float()
            )
            layer.hpc_ops_down_alphas = (
                layer.w2_weight_scale.data.float() * layer.w2_input_scale.data.float()
            )

    def _prepare_hpc_ops_sm120_weights(self, layer: Module) -> None:
        from sglang.srt.layers.moe.moe_runner.hpc_ops import (
            as_ue8m0_uint8,
            check_hpc_sm120_moe_shape,
            is_sm120_mx_group_scale,
            is_sm120_packed_mxfp4,
            prepare_fp8_moe_layer_for_hpc_sm120,
            prepare_mx_moe_layer_for_hpc_sm120,
        )

        if not self.block_quant:
            raise ValueError(
                "The hpc_ops SM120 MoE kernel does not support per-tensor FP8; "
                "use a 128-block FP8 (W8A8) or MXFP4 (W4A8) checkpoint, or "
                "run Hopper with --moe-runner-backend hpc_ops."
            )
        w13_w = layer.w13_weight.data
        w2_w = layer.w2_weight.data
        w13_s = layer.w13_weight_scale_inv.data
        w2_s = layer.w2_weight_scale_inv.data
        # DeepSeek-V4-Flash stores MXFP4 experts under an FP8 128-block
        # quantization_config (expert_dtype=fp4). Detect that layout from
        # the scale tensor instead of trusting the config.
        mx_layout = is_sm120_mx_group_scale(w13_w, w13_s) and is_sm120_mx_group_scale(
            w2_w, w2_s
        )
        use_mx_prep = mx_layout or self.use_mxfp8 or self.is_fp4_expert
        if use_mx_prep and not mx_layout:
            raise ValueError(
                "The hpc_ops SM120 MoE kernel expects per-32 UE8M0 scales for "
                f"MXFP8 / MXFP4 experts; got w13 weight {tuple(w13_w.shape)} "
                f"with scale {tuple(w13_s.shape)}, w2 weight "
                f"{tuple(w2_w.shape)} with scale {tuple(w2_s.shape)}."
            )
        if use_mx_prep:
            hidden = int(w2_w.shape[1])
            intermediate = int(w13_w.shape[1] // 2)
        else:
            hidden = int(w13_w.shape[-1])
            intermediate = int(w2_w.shape[-1])
        check_hpc_sm120_moe_shape(hidden, intermediate, layer.num_local_experts)
        if use_mx_prep:
            # fuse_moe_mxfp8 picks the weight precision from the dtype:
            # uint8 is packed MXFP4, float8_e4m3fn is MXFP8.
            weight_dtype = (
                torch.uint8
                if is_sm120_packed_mxfp4(w13_w, w13_s)
                else torch.float8_e4m3fn
            )
            w13, w2, s13, s2 = prepare_mx_moe_layer_for_hpc_sm120(
                w13_w.view(weight_dtype),
                w2_w.view(weight_dtype),
                as_ue8m0_uint8(w13_s),
                as_ue8m0_uint8(w2_s),
            )
        else:
            block_shape = self.quant_config.weight_block_size
            if block_shape != [128, 128]:
                raise ValueError(
                    "The hpc_ops SM120 W8A8 path converts 128x128 block FP8 "
                    f"to MXFP8; got weight_block_size={block_shape}."
                )
            w13, w2, s13, s2 = prepare_fp8_moe_layer_for_hpc_sm120(
                w13_w,
                w2_w,
                w13_s.float(),
                w2_s.float(),
            )
        layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        # Replace the checkpoint scales instead of keeping a second copy.
        layer.w13_weight_scale_inv = torch.nn.Parameter(s13, requires_grad=False)
        layer.w2_weight_scale_inv = torch.nn.Parameter(s2, requires_grad=False)
        layer.hpc_ops_sm120_mx = True

    def process_weights_hip_int4(self, layer: Module):
        # TODO: _use_aiter: add after triton kernel added
        # INT4-FP8 (INT4 MoE Weight, FP8 Compute)
        # Weight Permutation
        layer.w13_weight = torch.nn.Parameter(
            shuffle_weight(layer.w13_weight.data, (16, 16)),
            requires_grad=False,
        )
        torch.cuda.empty_cache()
        layer.w2_weight = torch.nn.Parameter(
            shuffle_weight(layer.w2_weight.data, (16, 16)),
            requires_grad=False,
        )
        torch.cuda.empty_cache()

        # INT4-FP8 : offset INT4 w13_weight_scale1 to single w13_weight_scale
        # Fp8 moe kernel needs single fp8 w13_weight_scale for w13 per expert.
        # We won't do requant each expert's fp8 weight (not direct available),
        # instead we adjust half of INT4 w13_weight_scale1 numbers
        assert layer.w13_weight_scale is not None
        w13_num_shards = 2 if layer.moe_runner_config.is_gated else 1
        shard_size = layer.intermediate_size_per_partition
        max_w13_scales = layer.w13_weight_scale.max(dim=1).values
        for expert_id in range(layer.num_local_experts):
            start = 0
            max_w13_scale_fp8 = max_w13_scales[expert_id]
            for shard_id in range(w13_num_shards):
                if layer.w13_weight_scale[expert_id][shard_id] != max_w13_scale_fp8:
                    int4_rescale = (
                        layer.w13_weight_scale[expert_id][shard_id] / max_w13_scale_fp8
                    )
                    layer.w13_weight_scale1[expert_id][start : start + shard_size] *= (
                        int4_rescale
                    )
                start += shard_size

        layer.w13_weight_scale = torch.nn.Parameter(max_w13_scales, requires_grad=False)

        # special hack to asm_moe, which takes (weight_scale1 * weight_scale) as post GEMM scaling
        # optimal design - shall apply per-column weight_scale1 before GEMM, and weight_scale post
        for expert_id in range(layer.num_local_experts):
            layer.w13_weight_scale1[expert_id] *= max_w13_scales[expert_id]
            layer.w2_weight_scale1[expert_id] *= layer.w2_weight_scale[expert_id]

    def process_weights_hip_scale_padding(self, layer: Module):
        zero_pad_w13_bias(layer)
        padding_size = get_moe_padding_size(_use_aiter)
        # Only aiter-shuffle when the MoE runner is aiter: on gfx1250 fp8 MoE runs on the triton
        # runner, which reads un-shuffled weights and (with aiter enabled) expects no padding.
        runner_backend = self.get_moe_runner_backend(layer)
        runner_is_aiter = runner_backend is not None and runner_backend.is_aiter()
        if _use_aiter and runner_is_aiter:
            layer.w13_weight = torch.nn.Parameter(
                shuffle_weight(layer.w13_weight.data, (16, 16)),
                requires_grad=False,
            )
            torch.cuda.empty_cache()
            layer.w2_weight = torch.nn.Parameter(
                shuffle_weight(layer.w2_weight.data, (16, 16)),
                requires_grad=False,
            )
            torch.cuda.empty_cache()
            # The Parameter wrap drops the is_shuffled tag shuffle_weight sets;
            # aiter's gfx950 fp8 CK MoE rejects untagged per-tensor weights.
            layer.w13_weight.is_shuffled = True
            layer.w2_weight.is_shuffled = True
            layer._aiter_gate_up_interleaved = False

            # ROCm (_use_aiter): using column-wise scaling
            layer.w13_weight_scale1 *= layer.w13_weight_scale.unsqueeze(-1)
            layer.w2_weight_scale1 *= layer.w2_weight_scale.unsqueeze(-1)
        elif padding_size and not _use_aiter:
            # padding_size is non-zero whenever aiter is on, so `not _use_aiter` is what
            # keeps non-aiter runners (e.g. triton on gfx1250) un-padded.
            # If ROCm, apply weight padding (min. Mem channel contention) only if set
            layer.w13_weight = torch.nn.Parameter(
                F.pad(layer.w13_weight.data, (0, padding_size), "constant", 0),
                requires_grad=False,
            )
            torch.cuda.empty_cache()
            layer.w2_weight = torch.nn.Parameter(
                F.pad(layer.w2_weight.data, (0, padding_size), "constant", 0),
                requires_grad=False,
            )
            torch.cuda.empty_cache()
