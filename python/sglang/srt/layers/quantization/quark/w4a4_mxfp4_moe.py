# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

import torch

from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend
from sglang.srt.layers.moe.utils import get_moe_weight_sizes
from sglang.srt.layers.quantization.base import BaseMoEScheme
from sglang.srt.layers.quantization.fp8.config import Fp8Config
from sglang.srt.layers.quantization.fp8.moe import Fp8MoEMethod
from sglang.srt.layers.quantization.mxfp4.weights import (
    _aiter_situ_uses_gu_interleaved_weights,
)
from sglang.srt.layers.quantization.ops.mx_input import batch_invariant_or_deterministic
from sglang.srt.layers.quantization.quark.conversion import Nvfp4SourceConfig
from sglang.srt.layers.quantization.quark.moe_load import (
    _rank_chunk_padding_loader,
    _use_aiter_moe_layout,
    create_weights_from_nvfp4_moe,
    get_online_fp8_to_mxfp4_weight_loader,
    get_online_weight_loader,
    quantize_shared_expert,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import (
    get_bool_env_var,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
)

if TYPE_CHECKING:
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.aiter import AiterMoeQuantInfo
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

logger = logging.getLogger(__name__)

__all__ = ["QuarkW4A4MXFp4MoE"]

_is_hip = is_hip()
_is_gfx95 = is_gfx95_supported()
_is_shuffle_moe_mxfp4 = _use_aiter_moe_layout and _is_gfx95
_aiter_k3_opt = _use_aiter_moe_layout and get_bool_env_var("SGLANG_AITER_K3_OPT")
if _use_aiter_moe_layout:
    from aiter.ops.shuffle import (
        moe_shuffle_scale,
        moe_shuffle_weight,
        shuffle_scale_a16w4,
        shuffle_weight,
        shuffle_weight_a16w4,
    )
    from aiter.utility.fp4_utils import e8m0_shuffle


# gfx1250's grouped MoE GEMM reads weight scales in the n32k4 layout
# (moe_shuffle_scale -> shuffle_scale_n32k4), not the e8m0_shuffle layout used by
# gfx950. Using the wrong layout silently corrupts the dequant scales.
_is_gfx1250 = is_gfx1250_supported()

OCP_MX_BLOCK_SIZE = 32

# Consumer RDNA (gfx11 and gfx120, e.g. gfx1100 / gfx1151 Strix Halo / gfx1201)
# has neither FP4 hardware nor an AITER FP4 MoE kernel, so the AITER path cannot
# run there: its scales are laid out for gfx950 and its kernels produce garbage.
# Run the MoE as W4A16 instead: keep the packed MXFP4 weights and upcast them
# inside triton_kernels' matmul, with bf16 activations.
_arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] if _is_hip else ""
# gfx120, not gfx12: gfx1250 (MI455) also starts with gfx12 and must stay on AITER.
_is_consumer_rdna = _arch.startswith(("gfx11", "gfx120"))
# gfx942 (CDNA3) has no FP4 MoE kernel (FP4 instances are gfx950-only), so it
# runs the MXFP4 MoE through the same W4A16 upcast path as consumer RDNA.
_use_triton_w4a16 = _is_consumer_rdna or _arch == "gfx942"


def _route_w4a16_experts(arch, topk_ids, topk_weights, num_experts):
    """Expert-major routing for the W4A16 grouped GEMMs.

    On gfx942, within the fused kernel's slot limit, this is the one-launch Triton
    routing; otherwise (consumer RDNA, or a batch past the limit) it is the PyTorch
    stable-argsort fallback. Both return identical
    ``(combine, gather, gammas, counts)``. Kept as a module-level helper so the
    production Triton/PyTorch switch is unit-testable without the grouped GEMMs.
    """
    import sglang.kernels.ops.moe.w4a16_expert_routing as _routing

    if arch == "gfx942" and _routing.can_use_w4a16_expert_routing(topk_ids):
        return _routing.w4a16_expert_routing(topk_ids, topk_weights, num_experts)
    top_k = topk_ids.shape[-1]
    flat_ids = torch.where(
        topk_ids.reshape(-1) >= 0, topk_ids.reshape(-1), num_experts
    ).to(torch.int64)
    combine = torch.argsort(flat_ids, stable=True).to(torch.int32)
    gather = torch.div(combine, top_k, rounding_mode="trunc")
    counts = torch.zeros(num_experts + 1, dtype=torch.int32, device=topk_ids.device)
    counts.scatter_add_(0, flat_ids, torch.ones_like(flat_ids, dtype=torch.int32))
    gammas = topk_weights.reshape(-1).to(torch.float32)[combine]
    return combine, gather, gammas, counts


_TRITON_W4A16_NUM_WARPS = 8
# The most rows gfx942 runs in moe.w4a16_experts_gfx942, which takes no more a call;
# it measured faster than triton_kernels on MI300X at 1, 2, 4 ... 64 rows.
_W4A16_EXPERTS_GFX942_MAX_ROWS = 64
# An expert's w13 rows as _process_weights_triton_w4a16 swizzles them: as loaded,
# its gate rows, then its up rows. moe.w4a16_experts_gfx942 takes this order alone.
_W4A16_W13_ROWS = "gate rows first"

# gfx942 (MI300X / MI325X) tile overrides for the two W4A16 grouped GEMMs, keyed by
# (num_experts, hidden_size, per-rank intermediate_size) and then by a token bucket.
# triton_kernels' default picks num_warps=2 and block_k=128 for small decode batches,
# which leaves most of the CUs idle on gfx942. Swept on MI325X for
# MiniMax-M3.1-Flash at TP2 (intermediate 1536) and TP4 (768); each entry matches
# the default output. Prefill buckets (> 512 tokens) keep block_k <= 128 at the
# default block_m=128, since block_k=256 there exceeds gfx942's 64 KiB LDS.
_GFX942_W4A16_OPT_FLAGS = {
    (128, 6144, 1536): {
        "w13": {
            1: dict(block_m=64, block_n=128, block_k=128, num_warps=8, split_k=1),
            8: dict(block_m=16, block_n=64, block_k=256, num_warps=4, split_k=1),
            32: dict(block_m=16, block_n=128, block_k=256),
            128: dict(block_m=16, block_n=128, block_k=256, num_warps=8, split_k=1),
            512: dict(block_k=256, num_warps=8),
            1024: dict(block_m=64, block_n=128, num_warps=4),
            2048: dict(block_m=64, block_n=128, block_k=128, num_warps=4),
            4096: dict(block_m=64, block_n=128, block_k=128, num_warps=4, split_k=1),
            8192: dict(block_m=64, block_n=128, num_warps=4),
            16384: dict(block_k=64, num_warps=4, split_k=1),
        },
        "w2": {
            1: {},
            8: {},
            32: dict(block_m=16, block_n=64, block_k=256, num_warps=4),
            128: dict(block_m=16, block_n=128, num_warps=4, split_k=1),
            512: dict(block_k=256),
            1024: dict(block_m=64, block_n=128, num_warps=4, split_k=1),
            2048: dict(block_m=64, block_n=128, block_k=64, num_warps=4),
            4096: dict(block_m=64, block_n=128, block_k=64, num_warps=4, split_k=1),
            8192: dict(block_m=128, block_n=128, block_k=64, num_warps=4, split_k=1),
            16384: dict(block_n=128, block_k=64, num_warps=4),
        },
    },
    (128, 6144, 768): {
        "w13": {
            1: dict(block_m=64, block_n=64, block_k=128, num_warps=4),
            8: dict(block_m=64, block_n=64, block_k=128, num_warps=4),
            32: dict(block_m=16, block_n=64, block_k=256, num_warps=4),
            128: dict(block_m=16, block_n=128, block_k=256, num_warps=8),
            512: dict(block_m=32, block_k=256, num_warps=8),
            1024: dict(block_m=64, block_n=128, num_warps=4),
            2048: dict(block_n=128, num_warps=4, split_k=1),
            4096: dict(block_n=128, num_warps=4, split_k=1),
            8192: dict(block_n=128, block_k=128, num_warps=4, split_k=1),
            16384: dict(block_m=128, block_k=64, num_warps=8),
        },
        "w2": {
            1: {},
            8: {},
            32: {},
            128: dict(block_m=16, block_n=64, block_k=128, num_warps=4, split_k=1),
            512: dict(block_m=32, block_n=128, block_k=128, num_warps=4, split_k=1),
            1024: dict(block_m=64, block_n=128, block_k=64, num_warps=4, split_k=1),
            2048: dict(block_n=128, block_k=64, num_warps=4, split_k=1),
            4096: dict(block_n=128, block_k=64, num_warps=4, split_k=1),
            8192: dict(block_n=128, block_k=64, num_warps=4),
            16384: dict(block_n=128, block_k=64, num_warps=4, split_k=1),
        },
    },
}
# (largest num_tokens in the bucket, bucket key); larger calls use the 16384 entry.
_GFX942_W4A16_TOKEN_BUCKETS = (
    (4, 1),
    (16, 8),
    (64, 32),
    (256, 128),
    (512, 512),
    (1536, 1024),
    (3072, 2048),
    (6144, 4096),
    (12288, 8192),
)


def _w4a16_opt_flags_table(
    num_experts: int, hidden_size: int, intermediate_size: int
) -> dict | None:
    if _arch != "gfx942":
        return None
    return _GFX942_W4A16_OPT_FLAGS.get((num_experts, hidden_size, intermediate_size))


def _w4a16_opt_flags(table: dict | None, gemm: str, num_tokens: int) -> dict:
    if table is None:
        return {}
    for upper, bucket in _GFX942_W4A16_TOKEN_BUCKETS:
        if num_tokens <= upper:
            return table[gemm][bucket]
    return table[gemm][16384]


def _w4a16_tuned_matmuls(matmul, table: dict, num_tokens: int):
    """Return the w13 and w2 matmuls, each scoped to its table entry if it has one."""
    w13_flags = _w4a16_opt_flags(table, "w13", num_tokens)
    w2_flags = _w4a16_opt_flags(table, "w2", num_tokens)
    if not (w13_flags or w2_flags):
        return matmul, matmul
    try:
        from triton_kernels.matmul_details import opt_flags as tk_opt_flags

        scoped_constraints = tk_opt_flags.scoped_opt_flags_constraints
        outer_flags = tk_opt_flags._opt_flags.get()
        outer_constraints = tk_opt_flags._get_opt_flags_constraints()
    except (ImportError, AttributeError):
        return matmul, matmul
    # The caller's flags or constraints win: mixing them with an entry can trip a
    # triton_kernels assert or overflow gfx942's 64 KiB LDS.
    if outer_flags is not None or outer_constraints:
        return matmul, matmul

    def tuned(flags):
        if not flags:
            return matmul

        def run(*args, **kwargs):
            with scoped_constraints(flags):
                return matmul(*args, **kwargs)

        return run

    return tuned(w13_flags), tuned(w2_flags)


def _clamped_swiglu_oai(
    gate_up: torch.Tensor, intermediate_size: int, alpha: float, limit: float
) -> torch.Tensor:
    """Clamped SwiGLU-OAI (gpt-oss / MiniMax-M3) over split gate/up halves.
    Mirrors aiter.fused_moe.swiglu(); assumes gemm1_beta == 1."""
    gate_up = gate_up.view(-1, 2 * intermediate_size)
    gate = gate_up[..., :intermediate_size].clamp(max=limit)
    up = gate_up[..., intermediate_size:].clamp(min=-limit, max=limit)
    return gate * torch.sigmoid(alpha * gate) * (up + 1)


def _swizzle_mxfp4(quant_tensor, scale, num_warps):
    """Convert packed MXFP4 weights and their scales to the triton_kernels matmul
    layouts. triton_kernels comes from the ROCm image, not the sglang-kernel wheel."""
    from triton_kernels.numerics import InFlexData
    from triton_kernels.tensor import FP4, convert_layout, wrap_torch_tensor
    from triton_kernels.tensor_details import layout

    value_layout = layout.make_default_matmul_mxfp4_w_layout(mx_axis=-2)
    scale_layout = layout.make_default_matmul_mxfp4_w_scale_layout(
        mx_axis=-2, num_warps=num_warps
    )
    # transpose the tensor so that the quantization axis is on dim1
    quant_tensor = quant_tensor.transpose(-2, -1)
    scale = scale.transpose(-2, -1)
    quant_tensor = convert_layout(
        wrap_torch_tensor(quant_tensor, dtype=FP4), value_layout
    )
    scale = convert_layout(wrap_torch_tensor(scale), scale_layout)
    return quant_tensor, InFlexData(), scale


class QuarkW4A4MXFp4MoE(BaseMoEScheme):
    # FusedMoE calls this to load a BF16 shared expert into the fused MXFP4 slot.
    quantize_shared_expert = staticmethod(quantize_shared_expert)

    def __init__(
        self,
        weight_config: dict[str, Any],
        input_config: dict[str, Any],
        is_checkpoint_mxfp4_serialized: bool = True,
        dequantization_config: Fp8Config | Nvfp4SourceConfig | None = None,
        quantize_shared_expert_online: bool = False,
    ):
        self.weight_quant = weight_config
        self.input_quant = input_config
        self.is_checkpoint_mxfp4_serialized = is_checkpoint_mxfp4_serialized
        self.dequantization_config = dequantization_config
        self.quantize_shared_expert_online = quantize_shared_expert_online

        weight_qscheme = self.weight_quant.get("qscheme")
        input_qscheme = self.input_quant.get("qscheme")
        if not (weight_qscheme == "per_group" and input_qscheme == "per_group"):
            raise ValueError(
                "For MX(FP4) Fused MoE layers, only per-group scales "
                "for weights and activations are supported. Found "
                f"{weight_qscheme}, {input_qscheme}"
            )  # noqa E501

        self.static_input_scales = not self.input_quant.get("is_dynamic")
        self.with_bias = False
        # Set where the W4A16 weights are processed, on gfx942, for a covered layer.
        self._w4a16_experts = None

        if not self.is_checkpoint_mxfp4_serialized:
            if not is_gfx95_supported():
                raise NotImplementedError(
                    "Online MXFP4 quantization for MoE layers requires an AMD ROCm "
                    "device with FP4 hardware support (gfx95x, e.g. MI355x)."
                )
            logger.info_once(
                "Using online MXFP4 quantization for MoE layers from a higher precision checkpoint. "
                "Beware that this optimization may degrade prediction quality - please validate your model accuracy. "
                "More details at https://docs.sglang.io/advanced_features/quantization.html#online-quantization."
            )

        if self.quantize_shared_expert_online:
            logger.warning_once(
                "Quantizing the BF16 shared expert to MXFP4 while loading so it can be fused "
                "into the routed experts. Its weights and its input activations are then both "
                "quantized to MXFP4 by the shared W4A4 grouped GEMM, where the standalone path "
                "it replaces ran in BF16. Beware that this optimization may degrade prediction "
                "quality - please validate your model accuracy. Drop "
                "--enforce-shared-experts-fusion to keep the shared expert standalone."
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
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        # Set by process_weights_after_loading when it preshuffles w13 gate/up-interleaved.
        layer.w13_gu_interleaved = False
        original_weight_loader = extra_weight_attrs.get("weight_loader")

        # Handle source-checkpoint -> MXFP4 requantization at load time. The
        # source may be NVFP4 (ModelOpt/Quark) or FP8 (block-quantized).
        if self.dequantization_config is not None:
            if isinstance(self.dequantization_config, Nvfp4SourceConfig):
                create_weights_from_nvfp4_moe(
                    layer=layer,
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    intermediate_size_per_partition=intermediate_size_per_partition,
                    original_weight_loader=original_weight_loader,
                    extra_weight_attrs=extra_weight_attrs,
                )
            elif isinstance(self.dequantization_config, Fp8Config):
                with_bias = extra_weight_attrs.pop("with_bias", False)
                self.with_bias = with_bias

                if self.dequantization_config.use_mxfp8:
                    raise NotImplementedError(
                        "use_mxfp8=True is not supported in Quark MXFP4 requantization."
                    )

                block_quant = self.dequantization_config.weight_block_size is not None

                if not block_quant:
                    raise NotImplementedError(
                        "Only block_quant=True is supported in Quark MXFP4 requantization, got block_quant=False."
                    )

                # `_fp8_loaded_numel` is used to trigger FP8 -> MXFP4 requantization once all weights are loaded.
                # `_fp8_materialized` is used to ensure only one thread materializes weights from meta device.
                layer._fp8_loaded_numel = 0
                layer._fp8_materialized = False
                layer._load_device = torch.get_default_device()
                layer._fp8_loading_lock = threading.Lock()

                # Custom weight loader handling FP8->MXFP4 conversion.
                fp8_to_mxfp4_weight_loader = get_online_fp8_to_mxfp4_weight_loader(
                    layer,
                    original_weight_loader,
                    self.dequantization_config.weight_block_size,
                )

                extra_weight_attrs["weight_loader"] = fp8_to_mxfp4_weight_loader
                # Create FP8 MoE weight parameters on meta device to avoid device memory overhead during weight loading, as the resulting model uses MXFP4 using less device memory.
                # The weight loader handles progressive FP8 weight materialization on device.
                with torch.device("meta"):
                    Fp8MoEMethod.create_fp8_moe_weight_(
                        layer=layer,
                        num_experts=num_experts,
                        hidden_size=hidden_size,
                        intermediate_size_per_partition=intermediate_size_per_partition,
                        block_quant=block_quant,
                        quant_config=self.dequantization_config,
                        use_mxfp8=False,
                        is_checkpoint_fp8_serialized=True,
                        is_fp4_expert=False,
                        params_dtype=params_dtype,
                        with_bias=with_bias,
                        **extra_weight_attrs,
                    )
            else:
                raise NotImplementedError(
                    f"Requantization in QuarkW4A4MXFp4MoE from {self.dequantization_config.__class__.__name__} is not supported."
                )
            return

        # Generic AITER kernels align the packed W2 dimension to 128. For K3
        # TP8 that changes the native 384 intermediate width (192 packed) into
        # 512 (256 packed), adding 33% zero work and preventing the native-shape
        # MXMoE tuning table from binding. The K3 FlyDSL path supports 128-wide
        # alignment in the unpacked dimension, so retain the checkpoint shape.
        pad_for_aiter = _use_aiter_moe_layout and not (
            _aiter_k3_opt or _use_triton_w4a16
        )
        w13_up_dim, w2_down_dim, weight_padded = get_moe_weight_sizes(
            intermediate_size_per_partition,
            is_aiter_moe=pad_for_aiter,
            is_concat=True,
            is_packed=True,
        )
        layer.hidden_pad = 0
        layer.intermediate_pad = w13_up_dim // 2 - intermediate_size_per_partition
        if layer.intermediate_pad and not layer.use_presharded_weights:
            original_weight_loader = _rank_chunk_padding_loader(
                original_weight_loader, tp_size=layer.moe_tp_size
            )

        # Add the quantization method used (per tensor/grouped/channel)
        # to ensure the weight scales are loaded in properly
        extra_weight_attrs.update(
            {
                "quant_method": FusedMoeWeightScaleSupported.BLOCK.value,
                "weight_padded": weight_padded,
            },
        )

        if self.quantize_shared_expert_online and getattr(
            layer, "_has_fused_shared", False
        ):
            if hidden_size % OCP_MX_BLOCK_SIZE:
                raise ValueError(
                    f"Quantizing the shared expert at load time needs a hidden "
                    f"size that is a multiple of the MX block size "
                    f"{OCP_MX_BLOCK_SIZE}, got {hidden_size}: it is the K "
                    f"dimension the gate and up projections are block-scaled "
                    f"along."
                )
            if intermediate_size_per_partition % OCP_MX_BLOCK_SIZE:
                raise ValueError(
                    f"Quantizing the shared expert at load time needs an "
                    f"intermediate size per partition that is a multiple of the "
                    f"MX block size {OCP_MX_BLOCK_SIZE}, got "
                    f"{intermediate_size_per_partition}. Otherwise a block of the "
                    f"down projection would straddle a TP rank boundary and the "
                    f"fused slot would not match an offline-quantized checkpoint."
                )

        if self.is_checkpoint_mxfp4_serialized:
            weight_loader = original_weight_loader
            weight_device = torch.get_default_device()
            weight_dtype = torch.uint8
        else:
            # Online quantization: use original dtype and meta device
            weight_loader = get_online_weight_loader(layer, original_weight_loader)
            weight_device = torch.device("meta")
            weight_dtype = params_dtype

        params_dtype = torch.uint8

        layer._load_device = torch.get_default_device()
        layer._w13_loaded_numel = 0
        layer._w2_loaded_numel = 0

        extra_weight_attrs["weight_loader"] = weight_loader

        # WEIGHTS
        # Serialized MXFP4 must keep the aiter-aligned dims from
        # get_moe_weight_sizes(): w13_weight_scale / w2_weight_scale below are
        # still sized off w13_up_dim / w2_down_dim, and `weight_padded` is
        # advertised to the loader, so allocating the raw (unpadded) dims here
        # desyncs the weights from their scales.
        w13_shape = (
            num_experts,
            (
                w13_up_dim
                if self.is_checkpoint_mxfp4_serialized
                else 2 * intermediate_size_per_partition
            ),
            hidden_size // 2 if self.is_checkpoint_mxfp4_serialized else hidden_size,
        )
        w13_weight = torch.nn.Parameter(
            torch.empty(
                w13_shape,
                dtype=weight_dtype,
                device=weight_device,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)

        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_shape = (
            num_experts,
            hidden_size,
            (
                w2_down_dim
                if self.is_checkpoint_mxfp4_serialized
                else intermediate_size_per_partition
            ),
        )
        w2_weight = torch.nn.Parameter(
            torch.empty(
                w2_shape,
                dtype=weight_dtype,
                device=weight_device,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)

        set_weight_attrs(w2_weight, extra_weight_attrs)

        # WEIGHT_SCALES
        extra_weight_attrs["weight_loader"] = original_weight_loader

        w13_weight_scale = torch.nn.Parameter(
            torch.ones(
                num_experts,
                w13_up_dim,
                hidden_size // OCP_MX_BLOCK_SIZE,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )

        # 1. w2 scale is floor division of inter_dim by blockscale.
        # 2. w2 scale needs to scale up just as w2.
        # We combine 1. and 2. to keep the integer precision.
        w2_weight_scale = torch.nn.Parameter(
            torch.ones(
                num_experts,
                hidden_size,
                (w2_down_dim * 2) // OCP_MX_BLOCK_SIZE,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

    def _runs_aiter_deterministic_moe(self, layer: torch.nn.Module) -> bool:
        """Whether deterministic mode runs these experts through AITER's
        fused_moe(deterministic=True), which takes gate/up-interleaved weights: on
        the AITER runner, without expert parallelism, with bf16 output and shapes
        within its limits. Other layers keep the default layout and path."""
        from sglang.srt.layers.moe.moe_runner.aiter import (
            aiter_deterministic_moe_covers,
            aiter_deterministic_moe_fits,
            deterministic_inference_enabled,
        )

        return (
            deterministic_inference_enabled()
            and _is_gfx95
            and self._owns_moe_runner
            # the standard dispatcher builds its expert mask at the first dispatch
            and layer.moe_ep_size == 1
            and layer.dispatcher.expert_mask_gpu is None
            and layer.moe_runner_config.params_dtype == torch.bfloat16
            and aiter_deterministic_moe_covers(layer.moe_runner_config)
            and aiter_deterministic_moe_fits(
                layer.w13_weight,
                layer.w2_weight,
                # the same pads apply_weights passes (NVFP4-source layers set none)
                hidden_pad=getattr(layer, "hidden_pad", 0),
                intermediate_pad=self._aiter_intermediate_pad(
                    layer, layer.moe_runner_config
                ),
                # apply_weights passes no expert biases to the runner
                has_b13=False,
                has_b2=False,
            )
            and self._aiter_stage2_runs_deterministic(layer)
        )

    def _aiter_stage2_runs_deterministic(self, layer: torch.nn.Module) -> bool:
        """The runtime check also keeps layers with a stage-2 activation scale or a
        scattered stage-2 output on the default path; read both from the quant info
        apply_weights builds, so the load-time and runtime rules match."""
        quant_info = self._aiter_quant_info(layer)
        return (
            quant_info.a2_scale is None
            and (quant_info.fused_moe_kwargs or {}).get("stage2_scatter") is None
        )

    def _aiter_intermediate_pad(
        self, layer: torch.nn.Module, config: MoeRunnerConfig
    ) -> int:
        from sglang.srt.layers.moe.moe_runner.aiter import aiter_swiglu_oai_limit

        # The pad rows are zero-filled, so computing them is exact; declaring them
        # makes AITER's CK-Tile SwiGLU-OAI stage 1 wrong on the separated gate/up
        # layout (ROCm/aiter#3862).
        if aiter_swiglu_oai_limit(config) is not None:
            return 0
        return getattr(layer, "intermediate_pad", 0)

    def _shuffle_gu_interleaved(self, layer: torch.nn.Module) -> None:
        """Preshuffle into the GU-interleaved layout the a16w4/a8w4 kernels read.

        Scales stay 2-D; opus_moe rejects the 3-D form the a4w4 path keeps.
        """
        num_experts = layer.w13_weight_scale.shape[0]

        layer.w13_weight.data = shuffle_weight_a16w4(layer.w13_weight, 16, True)
        w13_weight_scale = shuffle_scale_a16w4(
            layer.w13_weight_scale.view(-1, layer.w13_weight_scale.shape[-1]),
            num_experts,
            True,
        )
        layer.w2_weight.data = shuffle_weight_a16w4(layer.w2_weight, 16, False)
        w2_weight_scale = shuffle_scale_a16w4(
            layer.w2_weight_scale.view(-1, layer.w2_weight_scale.shape[-1]),
            num_experts,
            False,
        )

        # Tagged so apply_weights can carry the flag across .view(float4_e2m1fn_x2)
        # and aiter's fused_moe selects the preshuffle_on kernel family.
        layer.w13_weight.is_shuffled = True
        layer.w2_weight.is_shuffled = True

        layer.w13_weight_scale = torch.nn.Parameter(
            w13_weight_scale, requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(w2_weight_scale, requires_grad=False)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from sglang.srt.layers.moe.moe_runner.aiter import AiterQuantType
        from sglang.srt.layers.moe.token_dispatcher.base import (
            build_dispatcher_quant_config,
        )

        if _use_triton_w4a16:
            self._process_weights_triton_w4a16(layer)
            return
        if (
            not _use_aiter_moe_layout
            and getattr(layer, "_gluon_moe_backend", None) is None
        ):
            raise RuntimeError(
                "Quark MXFP4 MoE weight post-processing requires aiter on this "
                "device (set SGLANG_USE_AITER=1 and install aiter). Consumer RDNA "
                "(gfx11 / gfx120) uses the W4A16 triton path."
            )
        if not getattr(self, "_owns_moe_weight_layout", False):
            raise RuntimeError(
                "Quark MXFP4 weight preshuffling requires a backend that owns "
                "the resulting weight layout."
            )

        if (
            not self.is_checkpoint_mxfp4_serialized
            or self.dequantization_config is not None
        ):
            # Quantization already happened during weight loading.
            # This covers both:
            # - Online quantization from BF16/FP16 -> MXFP4
            # - Requantization from FP8 -> MXFP4
            assert layer.w13_weight.dtype == torch.uint8
            assert layer.w2_weight.dtype == torch.uint8
            assert layer.w13_weight_scale.dtype == torch.uint8
            assert layer.w2_weight_scale.dtype == torch.uint8

        # AITER picks the SiTUv2 activation dtype at runtime: A8W4 and the
        # A16W4 default read the preshuffled GU-interleaved layout, only A4W4
        # reads the separated layout below. The mxfp4 MoE method agrees.
        if (
            _is_shuffle_moe_mxfp4
            and not _is_gfx1250
            and layer.moe_runner_config.activation == "situ"
            and _aiter_situ_uses_gu_interleaved_weights()
        ):
            self._shuffle_gu_interleaved(layer)
            if hasattr(layer, "dispatcher"):
                layer.dispatcher.set_quant_config(
                    build_dispatcher_quant_config(
                        layer,
                        torch.float4_e2m1fn_x2,
                        AiterQuantType.PER_1X32,
                        gate_up_interleaved=_is_gfx1250,
                    )
                )
            return

        if (
            _is_shuffle_moe_mxfp4
            and not _is_gfx1250
            and self._runs_aiter_deterministic_moe(layer)
        ):
            self._shuffle_gu_interleaved(layer)
            layer.w13_gu_interleaved = True
            if hasattr(layer, "dispatcher"):
                layer.dispatcher.set_quant_config(
                    {"weight_dtype": torch.float4_e2m1fn_x2}
                )
            return

        # Pre-shuffle weight scales
        if _is_gfx1250:
            # gfx1250 grouped MoE GEMM consumes B-scales in the n32k4 layout.
            num_experts = layer.w13_weight_scale.shape[0]
            layer.w13_weight_scale.data = moe_shuffle_scale(
                layer.w13_weight_scale.contiguous(),
                experts_cnt=num_experts,
                is_guinterleave=True,
                gate_up=True,
            )
            layer.w2_weight_scale.data = moe_shuffle_scale(
                layer.w2_weight_scale.contiguous(), experts_cnt=num_experts
            )
        else:
            s0, s1, _ = layer.w13_weight_scale.shape
            w13_weight_scale = layer.w13_weight_scale.view(s0 * s1, -1)
            w13_weight_scale = e8m0_shuffle(w13_weight_scale)
            layer.w13_weight_scale.data = w13_weight_scale.view(s0, s1, -1)

            s0, s1, _ = layer.w2_weight_scale.shape
            w2_weight_scale = layer.w2_weight_scale.view(s0 * s1, -1)
            w2_weight_scale = e8m0_shuffle(w2_weight_scale)
            layer.w2_weight_scale.data = w2_weight_scale.view(s0, s1, -1)
        # Pre-shuffle weight
        if _is_gfx1250:
            # gfx1250 grouped kernel expects GUGU (gate/up row-interleaved) layout.
            # moe_shuffle_weight does interleave_gate_up_rows then tile shuffle,
            # which is what grouped_gemm_gfx1250_a8w4 reads.
            layer.w13_weight.data = moe_shuffle_weight(
                layer.w13_weight.contiguous(), is_guinterleave=True, gate_up=True
            )
            layer.w2_weight.data = moe_shuffle_weight(layer.w2_weight.contiguous())
            layer.w13_weight.is_shuffled = True
            layer.w2_weight.is_shuffled = True
        elif _is_shuffle_moe_mxfp4:
            layer.w13_weight.data = shuffle_weight(
                layer.w13_weight.contiguous(), (16, 16)
            )
            layer.w2_weight.data = shuffle_weight(
                layer.w2_weight.contiguous(), (16, 16)
            )
            layer.w13_weight.is_shuffled = True
            layer.w2_weight.is_shuffled = True

        if hasattr(layer, "dispatcher"):
            # Weights are stored as torch.uint8 but semantically MXFP4
            layer.dispatcher.set_quant_config(
                build_dispatcher_quant_config(
                    layer,
                    torch.float4_e2m1fn_x2,
                    AiterQuantType.PER_1X32,
                    gate_up_interleaved=_is_gfx1250,
                )
            )

        from sglang.srt.layers.moe.gluon_backend import prepare_gluon_moe_weights

        prepare_gluon_moe_weights(layer)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        from sglang.srt.layers.moe.utils import (
            get_moe_a2a_backend,
            get_moe_runner_backend,
        )

        self.moe_runner_config = moe_runner_config
        self._owns_moe_runner = False
        self._owns_moe_weight_layout = False
        if _use_triton_w4a16:
            return
        moe_runner_backend = get_moe_runner_backend()
        if moe_runner_backend.is_auto() and get_moe_a2a_backend().supports_aiter():
            moe_runner_backend = MoeRunnerBackend.AITER

        if moe_runner_backend.is_gluon():
            # Gluon consumes the serialized MXFP4 weights through the
            # whole-layer DeepseekV2MoE backend before this scheme's ordinary
            # routed-expert apply path.
            self.runner = None
            self._owns_moe_weight_layout = True
        elif moe_runner_backend.is_aiter():
            self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
            self._owns_moe_runner = True
            self._owns_moe_weight_layout = True
        else:
            raise NotImplementedError(
                "Quark MXFP4 MoE currently requires the AITER runner; "
                f"got {moe_runner_backend.value!r}."
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if _use_triton_w4a16:
            return self._apply_triton_w4a16(dispatch_output)

        return self.runner.run(dispatch_output, self._aiter_quant_info(layer))

    def _aiter_quant_info(self, layer: torch.nn.Module) -> AiterMoeQuantInfo:
        """The quant info apply_weights passes to the AITER runner; the load-time
        check in _runs_aiter_deterministic_moe reads the same object."""
        from sglang.srt.layers.moe.moe_runner.aiter import (
            AiterMoeQuantInfo,
            AiterQuantType,
            aiter_swiglu_oai_limit,
        )

        if hasattr(torch, "float4_e2m1fn_x2"):
            w13_weight = layer.w13_weight.view(torch.float4_e2m1fn_x2)
            w2_weight = layer.w2_weight.view(torch.float4_e2m1fn_x2)
        else:
            w13_weight = layer.w13_weight
            w2_weight = layer.w2_weight

        if hasattr(layer.w13_weight, "is_shuffled"):
            w13_weight.is_shuffled = True
            w2_weight.is_shuffled = True

        if _is_gfx1250:
            from aiter.ops.flydsl.moe_common import GateMode

            _fused_moe_kwargs = {"gate_mode": GateMode.INTERLEAVE.value}
        elif _is_gfx95:
            from aiter.ops.flydsl.moe_common import GateMode

            # Quark checkpoints store gate and up projections as separate
            # contiguous row ranges. Keep that ordering for correctness, unless the
            # weights were preshuffled GU-interleaved (deterministic mode).
            _fused_moe_kwargs = {
                "gate_mode": (
                    GateMode.INTERLEAVE.value
                    if layer.w13_gu_interleaved
                    else GateMode.SEPARATED.value
                )
            }
        else:
            _fused_moe_kwargs = None

        swiglu_oai_limit = aiter_swiglu_oai_limit(self.moe_runner_config)

        quant_info = AiterMoeQuantInfo(
            w13_weight=w13_weight,
            w2_weight=w2_weight,
            quant_type=AiterQuantType.PER_1X32,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            expert_mask=layer.dispatcher.expert_mask_gpu,
            hidden_pad=getattr(layer, "hidden_pad", 0),
            intermediate_pad=self._aiter_intermediate_pad(
                layer, self.moe_runner_config
            ),
            swiglu_limit=(
                swiglu_oai_limit or self.moe_runner_config.swiglu_limit or 0.0
            ),
            fused_moe_kwargs=_fused_moe_kwargs,
        )
        return quant_info

    def _process_weights_triton_w4a16(self, layer: torch.nn.Module) -> None:
        from triton_kernels.matmul import FlexCtx, PrecisionConfig

        assert (
            self.is_checkpoint_mxfp4_serialized and self.dequantization_config is None
        ), "The W4A16 triton path only supports serialized MXFP4 checkpoints."
        assert self.moe_runner_config.activation == "silu", (
            f"The W4A16 triton path only supports silu, got {self.moe_runner_config.activation}"
        )
        cfg = self.moe_runner_config
        if cfg.gemm1_beta not in (None, 1, 1.0):
            raise NotImplementedError(
                f"W4A16 triton path supports gemm1_beta=1, got {cfg.gemm1_beta}"
            )
        # The W4A16 fallback consumes StandardDispatchOutput (it needs
        # topk_output). An all-to-all backend such as DeepEP dispatches a
        # different result with no topk_output and would fail in the forward,
        # so reject it here, at load, instead of mid-forward.
        from sglang.srt.layers.moe.utils import get_moe_a2a_backend

        if not get_moe_a2a_backend().is_none():
            raise NotImplementedError(
                "Quark MXFP4 W4A16 MoE fallback only supports standard dispatch; "
                "an all-to-all MoE backend (e.g. DeepEP) has no topk_output. "
                "Disable --moe-a2a-backend for this path."
            )
        # Resolve the activation once, here, so the eager forward does no per-call
        # work. The clamped SwiGLU-OAI (up + 1) bias is correct only for the
        # OpenAI variant, which sets gemm1_alpha; a clamp configured without an
        # alpha is a different mode and is not supported (it would wrongly apply
        # the +1 bias, e.g. gate=1, up=0 -> ~0.846 instead of 0).
        clamp_limit = float(cfg.gemm1_clamp_limit or cfg.swiglu_limit or 0.0)
        alpha = cfg.gemm1_alpha
        if clamp_limit and alpha is None:
            raise NotImplementedError(
                "W4A16 clamped MoE supports only the SwiGLU-OAI variant "
                "(gemm1_alpha set); got a clamp with no alpha."
            )
        self._w4a16_clamp_limit = clamp_limit
        self._w4a16_alpha = float(alpha) if alpha is not None else None
        logger.info_once(
            "Quark MXFP4 MoE on consumer RDNA: no FP4 hardware, running the W4A4 MXFP4 "
            "checkpoint as W4A16 (bf16 activations, MXFP4 weights upcast in "
            "triton_kernels)."
        )
        self.num_experts = layer.w13_weight.shape[0]
        self.intermediate_size = layer.w13_weight.shape[1] // 2
        self._w4a16_tile_table = _w4a16_opt_flags_table(
            self.num_experts, layer.w2_weight.shape[1], self.intermediate_size
        )
        # A change of the w13 row order below names its order here: the kernel reads
        # the rows in place and cannot tell one order from another.
        w13_rows = _W4A16_W13_ROWS
        precision_configs = []
        for name in ("w13", "w2"):
            weight, flex, scale = _swizzle_mxfp4(
                getattr(layer, f"{name}_weight").data,
                getattr(layer, f"{name}_weight_scale").data,
                _TRITON_W4A16_NUM_WARPS,
            )
            setattr(self, f"{name}_triton_weight", weight)
            precision_configs.append(
                PrecisionConfig(
                    b_mx_scale=scale,
                    b_microblock_size=OCP_MX_BLOCK_SIZE,
                    flex_ctx=FlexCtx(rhs_data=flex),
                    # w2's scattered rows are summed over top_k below; keep them
                    # in fp32 until then.
                    out_dtype=torch.float32 if name == "w2" else None,
                )
            )
        self.w13_precision_config, self.w2_precision_config = precision_configs
        # Holds the swizzled tensors' addresses: build it again if one is replaced.
        self._w4a16_experts = self._prepare_w4a16_experts_gfx942(
            layer, w13_rows=w13_rows
        )
        # The swizzled copies above own the data now; drop the loaded tensors.
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            delattr(layer, name)
        torch.cuda.empty_cache()

    def _prepare_w4a16_experts_gfx942(self, layer: torch.nn.Module, *, w13_rows: str):
        cfg = self.moe_runner_config
        # The kernel has no unclamped SwiGLU and takes top_k routed columns alone;
        # its sums follow the batch's routing, so deterministic inference skips it.
        if (
            _arch != "gfx942"
            or not self._w4a16_clamp_limit
            or cfg.num_fused_shared_experts
            or batch_invariant_or_deterministic()
        ):
            return None
        from sglang.kernels.ops.moe.w4a16_experts_gfx942 import MAX_ROWS, prepare

        assert _W4A16_EXPERTS_GFX942_MAX_ROWS <= MAX_ROWS
        experts = prepare(
            w13=self.w13_triton_weight.storage.data,
            s13=self.w13_precision_config.b_mx_scale.storage.data,
            w2=self.w2_triton_weight.storage.data,
            s2=self.w2_precision_config.b_mx_scale.storage.data,
            w13_rows=w13_rows,
            num_experts=self.num_experts,
            # fp4x2: two K a byte
            hidden_size=2 * layer.w13_weight.shape[2],
            intermediate_size=self.intermediate_size,
            top_k=cfg.top_k,
            alpha=self._w4a16_alpha,
            limit=self._w4a16_clamp_limit,
        )
        if experts is not None:
            logger.info_once(
                "Quark MXFP4 W4A16 on gfx942: batches of up to "
                f"{_W4A16_EXPERTS_GFX942_MAX_ROWS} rows run in "
                "moe.w4a16_experts_gfx942."
            )
        return experts

    def _apply_triton_w4a16(
        self, dispatch_output: StandardDispatchOutput
    ) -> CombineInput:
        from sgl_kernel import silu_and_mul
        from triton_kernels.matmul import matmul
        from triton_kernels.reduce import reduce
        from triton_kernels.tensor import make_ragged_tensor_metadata

        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_weights, topk_ids, _ = dispatch_output.topk_output
        num_tokens, top_k = topk_ids.shape

        if num_tokens == 0:
            # Idle rank (e.g. attention-DP): with no tokens the final
            # view(num_tokens, top_k, -1) cannot infer the hidden dim. Return the
            # empty combine input before the grouped GEMMs. x is (0, hidden_size).
            return StandardCombineInput(hidden_states=x)

        # A batch of up to 64 rows, a decode step or a prefill that short,
        # runs on gfx942 in a hand-written kernel over the same weights.
        if (
            self._w4a16_experts is not None
            and num_tokens <= _W4A16_EXPERTS_GFX942_MAX_ROWS
            and top_k == self.moe_runner_config.top_k
            and x.dtype == torch.bfloat16
        ):
            from sglang.kernels.ops.moe.w4a16_experts_gfx942 import (
                w4a16_experts_gfx942,
            )

            out = w4a16_experts_gfx942(
                layer=self._w4a16_experts,
                x=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
            )
            return StandardCombineInput(hidden_states=out)

        # Expert-major routing for triton_kernels: row i of the grouped GEMM is flat
        # slot combine[i] (= token * top_k + j), sorted by expert id. Everything
        # stays on device (no bincount) so this is CUDA-graph capturable.
        # -1 ids (experts on other EP ranks) go to an extra bucket that sorts last,
        # gets no GEMM rows, and is zeroed before the top_k reduction.
        valid = topk_ids.reshape(-1) >= 0
        # The one-kernel routing is validated on gfx942; consumer RDNA keeps torch.
        combine, gather, gammas, counts = _route_w4a16_experts(
            _arch, topk_ids, topk_weights, self.num_experts
        )
        ragged = make_ragged_tensor_metadata(counts[:-1], num_tokens * top_k)

        w13_matmul = w2_matmul = matmul
        if self._w4a16_tile_table is not None:
            w13_matmul, w2_matmul = _w4a16_tuned_matmuls(
                matmul, self._w4a16_tile_table, num_tokens
            )

        gate_up = w13_matmul(
            x,
            self.w13_triton_weight,
            None,
            a_ragged_metadata=ragged,
            gather_indx=gather,
            precision_config=self.w13_precision_config,
        )
        if self._w4a16_clamp_limit:
            act = _clamped_swiglu_oai(
                gate_up,
                self.intermediate_size,
                self._w4a16_alpha,
                self._w4a16_clamp_limit,
            ).to(x.dtype)
        else:
            act = torch.empty(
                (gate_up.shape[0], self.intermediate_size),
                dtype=x.dtype,
                device=x.device,
            )
            silu_and_mul(gate_up.view(-1, 2 * self.intermediate_size), act)
        out = w2_matmul(
            act,
            self.w2_triton_weight,
            None,
            a_ragged_metadata=ragged,
            scatter_indx=combine,
            gammas=gammas,
            precision_config=self.w2_precision_config,
        )
        # The scatter writes row i to flat slot combine[i] (num_tokens * top_k
        # rows) without reducing over top_k, so reduce here, in one kernel that
        # skips the other ranks' slots and writes x.dtype.
        out = out.view(num_tokens, top_k, -1)
        out = reduce(
            out,
            dim=1,
            mask=valid.view(num_tokens, top_k, 1).expand(out.shape),
            y_dtype=x.dtype,
        )[0]
        return StandardCombineInput(hidden_states=out)
