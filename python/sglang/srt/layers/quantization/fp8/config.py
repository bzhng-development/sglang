# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/layers/quantization/fp8.py
"""Config for FP8 and MXFP8 checkpoints and for online FP8 / MXFP8."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.layers.quantization.base import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.dense.linear import UnquantizedLinearMethod
from sglang.srt.layers.quantization.dense.moe import UnquantizedFusedMoEMethod
from sglang.srt.layers.quantization.fp8.block_convert import (
    _mxfp8_to_block_fp8_required,
)
from sglang.srt.layers.quantization.fp8.linear import (
    Fp8LinearMethod,
    _use_marlin_fp8,
)
from sglang.srt.layers.quantization.fp8.moe import Fp8MoEMethod
from sglang.srt.layers.quantization.fp8.moe_weights import DSV4_DEQUANT_FP4_TABLE
from sglang.srt.layers.quantization.kv.scales import CheckpointKVScales
from sglang.srt.layers.quantization.matching import is_layer_skipped
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import (
    is_cuda,
    is_gfx95_supported,
    is_hip,
    is_musa,
    is_npu,
    is_xpu,
    log_info_on_rank0,
)

if TYPE_CHECKING:
    from sglang.srt.model_loader.auto_loader import WeightsMapper

_is_hip = is_hip()
_is_cuda = is_cuda()
_is_musa = is_musa()
_is_xpu = is_xpu()
_is_gfx95_supported = is_gfx95_supported()

ACTIVATION_SCHEMES = ["static", "dynamic"]

# channelwise FP8 Marlin tiles (thread_k, thread_n) instantiated in gptq_marlin.cuh
_MARLIN_FP8_TILE_SHAPES = ((128, 64), (64, 128))

logger = logging.getLogger(__name__)


def cast_e2m1fn_to_e4m3fn(
    x: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Casts a tensor from e2m1fn to e4m3fn losslessly.
    """
    assert x.dtype == torch.int8
    assert x.ndim == 2
    out_dim, in_dim = x.size()
    in_dim *= 2
    fp8_block_size = 128
    fp4_block_size = 32
    assert in_dim % fp8_block_size == 0 and out_dim % fp8_block_size == 0
    assert scale.size(0) == out_dim and scale.size(1) == in_dim // fp4_block_size

    x = x.view(torch.uint8)
    low = x & 0x0F
    high = (x >> 4) & 0x0F
    table = DSV4_DEQUANT_FP4_TABLE.to(x.device)
    x = torch.stack([table[low.long()], table[high.long()]], dim=-1).flatten(2)

    # max_fp4 (6.0) * MAX_OFFSET must fit in e4m3fn (max 448)
    # 6.0 * 2^6 = 384 < 448; 6.0 * 2^7 = 768 > 448; so MAX_OFFSET_BITS = 6
    MAX_OFFSET_BITS = 6

    bOut = out_dim // fp8_block_size
    bIn = in_dim // fp8_block_size
    # bOut, bIn, 128, 128
    x = x.view(bOut, fp8_block_size, bIn, fp8_block_size).transpose(1, 2)
    # bOut, bIn, 128*4
    scale = scale.float().view(bOut, fp8_block_size, bIn, -1).transpose(1, 2).flatten(2)
    ## bOut, bIn, 1
    scale_max_offset_bits = scale.amax(dim=-1, keepdim=True) / (2**MAX_OFFSET_BITS)
    # bOut, bIn, 128*4
    offset = scale / scale_max_offset_bits
    # bOut, bIn, 128, 128
    offset = offset.unflatten(-1, (fp8_block_size, -1)).repeat_interleave(
        fp4_block_size, dim=-1
    )
    x = (x * offset).transpose(1, 2).reshape(out_dim, in_dim)
    return x.to(torch.float8_e4m3fn), scale_max_offset_bits.squeeze(-1).to(
        torch.float8_e8m0fnu
    )


class Fp8Config(QuantizationConfig):
    """Config class for FP8."""

    def __init__(
        self,
        is_checkpoint_fp8_serialized: bool = False,
        activation_scheme: str = "dynamic",
        ignored_layers: list[str] | None = None,
        weight_block_size: list[int] | None = None,
        packed_modules_mapping: dict[str, list[str]] | None = None,
        use_mxfp8: bool = False,
        is_fp4_experts: bool = False,
        kv_cache_quant_algo: str | None = None,
        scale_fmt: str | None = None,
        require_online_shape_alignment: bool = False,
    ) -> None:
        super().__init__()
        # DSV4 mxfp4-packed (True) vs converted FP8 (False); injected by
        # model_loader from ModelConfig. Default False off the DSV4 path.
        self.is_fp4_experts = is_fp4_experts
        self.dequant_fp4_to_fp8 = False
        self.is_dsv4_fp4_experts = False
        self.is_checkpoint_fp8_serialized = is_checkpoint_fp8_serialized
        self.require_online_shape_alignment = require_online_shape_alignment
        self._logged_online_shape_fallback = False
        if is_checkpoint_fp8_serialized:
            log_info_on_rank0(logger, "Detected fp8 checkpoint.")
        if activation_scheme not in ACTIVATION_SCHEMES:
            raise ValueError(f"Unsupported activation scheme {activation_scheme}")
        self.activation_scheme = activation_scheme
        self.ignored_layers = ignored_layers or []
        if ignored_layers_str := envs.SGLANG_FP8_IGNORED_LAYERS.get():
            self.ignored_layers.extend(
                [
                    layer.strip()
                    for layer in ignored_layers_str.split(",")
                    if layer.strip()
                ]
            )
        self.packed_modules_mapping = packed_modules_mapping or {}
        self.use_mxfp8 = use_mxfp8
        self.kv_cache_quant_algo = kv_cache_quant_algo
        # "ue8m0" checkpoints quantize activations with power-of-two scales.
        self.scale_fmt = scale_fmt
        if weight_block_size is not None:
            if not is_checkpoint_fp8_serialized:
                raise ValueError(
                    "The block-wise quantization only supports fp8-serialized checkpoint for now."
                )
            if len(weight_block_size) != 2:
                raise ValueError(
                    f"The quantization block size of weight must have 2 dimensions, but got {len(weight_block_size)} dimensions."
                )
            if activation_scheme != "dynamic":
                raise ValueError(
                    f"The block-wise quantization only supports dynamic activation scheme for now, but got {activation_scheme} activation scheme."
                )
        if self.use_mxfp8:
            if weight_block_size is None:
                weight_block_size = [1, 32]
            elif weight_block_size != [1, 32]:
                raise ValueError("MXFP8 requires weight_block_size=[1, 32].")
        self.weight_block_size = weight_block_size

    def get_name(self) -> str:
        return "mxfp8" if self.use_mxfp8 else "fp8"

    def can_fuse_shared_expert(self) -> bool:
        if not self.ignored_layers:
            return True
        prefixes = set()
        max_id = -1
        for raw in self.ignored_layers:
            entry = raw.rstrip(".")
            if entry.startswith("layers."):
                entry = f"model.{entry}"
            if m := re.match(r"^(.*?(?:^|\.)(?:mlp|block_sparse_moe))(?:\.|$)", entry):
                prefixes.add(m.group(1))
            if lm := re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", entry):
                max_id = max(max_id, int(lm.group(1)))
                base = entry[: lm.end()].rstrip(".")
                prefixes.update((f"{base}.mlp", f"{base}.block_sparse_moe"))
        prefixes.update(
            (
                f"model.layers.{max_id + 1}.mlp",
                f"model.layers.{max_id + 1}.block_sparse_moe",
            )
        )
        for prefix in prefixes:
            routed = is_layer_skipped(
                f"{prefix}.experts", self.ignored_layers, self.packed_modules_mapping
            )
            for proj in ("gate_proj", "up_proj", "down_proj"):
                shared = any(
                    is_layer_skipped(
                        f"{prefix}.{name}.{proj}",
                        self.ignored_layers,
                        self.packed_modules_mapping,
                    )
                    for name in ("shared_experts", "shared_expert")
                )
                if routed != shared:
                    return False
        return True

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    def get_min_capability(self) -> int:
        if is_npu():
            return 0  # NPU bypasses CUDA capability checks
        if _is_musa:
            return 31
        if self.use_mxfp8 and _is_hip and _is_gfx95_supported:
            return 95
        if self.use_mxfp8 and _mxfp8_to_block_fp8_required:
            return 94
        # TODO: torch.xpu.get_device_capability
        if self.use_mxfp8 and is_xpu():
            return 20
        if self.use_mxfp8 and _is_cuda and get_moe_runner_backend().is_lora_marlin():
            # SM90 support covers the MXFP8 MoE experts, which lora_marlin
            # serves as W8A16. Dense MXFP8 layers with (1, 32) block scales
            # are outside it: they still need an SM100 MXFP8 GEMM.
            return 90

        return 100 if self.use_mxfp8 else 80

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Fp8Config:
        quant_method = cls.get_from_keys(config, ["quant_method"])
        use_mxfp8 = "mxfp8" in quant_method
        is_checkpoint_fp8_serialized = ("fp8" in quant_method) or use_mxfp8
        activation_scheme = cls.get_from_keys(config, ["activation_scheme"])
        packed_modules_mapping = (
            cls.get_from_keys_or(config, ["packed_modules_mapping"], {}) or {}
        )
        ignored_layers = cls.get_from_keys_or(
            config, ["ignored_layers", "modules_to_not_convert", "ignore"], None
        )
        if ignored_layers:
            # Keep both "model." and non-"model." variants for robust prefix matching.
            normalized = []
            for layer in ignored_layers:
                base = layer.removeprefix("model.")
                normalized.append(base)
                normalized.append(f"model.{base}")
            ignored_layers = normalized
        weight_block_size = cls.get_from_keys_or(config, ["weight_block_size"], None)
        kv_cache_quant_algo = cls.get_from_keys_or(
            config, ["kv_cache_quant_algo"], None
        )
        scale_fmt = cls.get_from_keys_or(config, ["scale_fmt"], None)
        if use_mxfp8:
            # MXFP8 (OCP) spec fixes block size to [1, 32]; ckpt field is metadata only.
            if weight_block_size is not None and weight_block_size != [1, 32]:
                logger.warning(
                    "MXFP8 overriding weight_block_size=%s from config.json -> [1, 32].",
                    weight_block_size,
                )
            weight_block_size = [1, 32]
        return cls(
            is_checkpoint_fp8_serialized=is_checkpoint_fp8_serialized,
            activation_scheme=activation_scheme,
            ignored_layers=ignored_layers,
            weight_block_size=weight_block_size,
            packed_modules_mapping=packed_modules_mapping,
            use_mxfp8=use_mxfp8,
            kv_cache_quant_algo=kv_cache_quant_algo,
            scale_fmt=scale_fmt,
        )

    def _online_fp8_shape_supported(self, layer: torch.nn.Module, prefix: str) -> bool:
        from sglang.srt.distributed.utils import get_group_rank_size
        from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear

        # online FP8 CUTLASS requires 16-aligned local (K, N); unaligned shards
        # fall onto slow triton_scaled_mm or fail K % 4 quant, and channelwise
        # Marlin FP8 supports (thread_k, thread_n) tiles (128, 64) and (64, 128)
        tp_rank, tp_size = get_group_rank_size(layer.tp_group)
        if isinstance(layer, RowParallelLinear):
            local_k = layer.input_size // tp_size
            local_n = layer.output_size
        elif isinstance(layer, ColumnParallelLinear):
            local_k = layer.input_size
            local_n = layer.output_size // tp_size
        else:
            local_k = layer.input_size
            local_n = layer.output_size
        use_marlin = _use_marlin_fp8()
        if use_marlin:
            supported = any(
                local_k % tk == 0 and local_n % tn == 0
                for tk, tn in _MARLIN_FP8_TILE_SHAPES
            )
        else:
            supported = local_k % 16 == 0 and local_n % 16 == 0
        if not supported and not self._logged_online_shape_fallback:
            self._logged_online_shape_fallback = True
            if tp_rank == 0:
                backend = "Marlin FP8" if use_marlin else "online FP8"
                logger.info(
                    "Keeping unaligned layer %s (local K=%d, N=%d) in source "
                    "precision for %s; subsequent unaligned layers will follow silently.",
                    prefix or "<unnamed>",
                    local_k,
                    local_n,
                    backend,
                )
        return supported

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.radix_attention import RadixAttention

        if isinstance(layer, LinearBase):
            if self.is_linear_unquantized(prefix):
                return UnquantizedLinearMethod()
            if (
                self.require_online_shape_alignment
                and not self.is_checkpoint_fp8_serialized
                and not self.use_mxfp8
                and self.weight_block_size is None
                and not self._online_fp8_shape_supported(layer, prefix)
            ):
                return UnquantizedLinearMethod()
            if is_npu() and self.use_mxfp8:
                from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                    NPUMXFP8LinearMethod,
                )

                return NPUMXFP8LinearMethod(self)
            if (
                _is_xpu
                and not self.is_checkpoint_fp8_serialized
                and not self.use_mxfp8
                and self.weight_block_size is None
                # Only models that leave their linear weights alone until
                # process_weights_after_loading, built on the XPU.
                and self.model_quantize_while_loading
                and torch.get_default_device().type == "xpu"
            ):
                from sglang.srt.hardware_backend.xpu.quantization.fp8_online_linear import (
                    XPUOnlineFp8LinearMethod,
                )

                return XPUOnlineFp8LinearMethod(self)
            return Fp8LinearMethod(self)
        elif isinstance(layer, FusedMoE):
            if is_layer_skipped(
                prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping
            ):
                return UnquantizedFusedMoEMethod(layer.use_flashinfer_trtllm_moe)

            if is_npu() and self.use_mxfp8:
                from sglang.srt.hardware_backend.npu.quantization.online_moe_methods import (
                    NPUMXFP8OnlineMoEMethod,
                )

                return NPUMXFP8OnlineMoEMethod(self)

            if (
                is_npu_arch35()
                and self.is_checkpoint_fp8_serialized
                and not self.is_fp4_experts
                and self.weight_block_size == [128, 128]
            ):
                from sglang.srt.hardware_backend.npu.quantization.block_fp8_moe import (
                    NPUBlockFp8MoEMethod,
                )

                return NPUBlockFp8MoEMethod(self)

            if (
                _is_xpu
                and not self.is_checkpoint_fp8_serialized
                and not self.use_mxfp8
                and not self.is_fp4_experts
            ):
                from sglang.srt.hardware_backend.xpu.quantization.fp8_online_moe import (
                    XPUOnlineFp8MoEMethod,
                )

                return XPUOnlineFp8MoEMethod(self)

            if (
                self.use_mxfp8
                and not self.is_fp4_experts
                and _is_cuda
                and get_moe_runner_backend().is_flashinfer_cutedsl()
            ):
                from sglang.srt.layers.quantization.fp8.cutedsl_moe import (
                    Mxfp8CuteDslMoEMethod,
                )

                return Mxfp8CuteDslMoEMethod(self)

            fp8_method = Fp8MoEMethod(self)

            if self.is_fp4_experts and self.dequant_fp4_to_fp8:
                assert get_moe_runner_backend().is_auto(), (
                    f"{get_moe_runner_backend()} is not compatible with SGLANG_DSV4_FP4_DEQUANT=1"
                )
                return fp8_method

            if (
                self.is_fp4_experts
                and is_npu_arch35()
                # NPUW4A4Fp4MoEMethod is DSV4-specific (deepep dispatch,
                # swiglu_limit); other FP4-expert checkpoints fall through
                # to Fp8MoEMethod.
                and self.is_dsv4_fp4_experts
            ):
                from sglang.srt.hardware_backend.npu.quantization.fp4_moe_methods import (
                    NPUW4A8MXFP4FusedMoEMethod,
                )

                return NPUW4A8MXFP4FusedMoEMethod(prefix=prefix)

            backend = get_moe_runner_backend()
            # With lora_marlin, the LoRA MoE runner owns the expert forward.
            if self.is_fp4_experts and (
                backend.is_marlin() or backend.is_lora_marlin()
            ):
                from sglang.srt.layers.quantization.mxfp4.marlin import (
                    Mxfp4MarlinMoEMethod,
                )

                return Mxfp4MarlinMoEMethod(fp8_method, prefix=prefix)

            if self.is_fp4_experts and get_moe_runner_backend().is_humming():
                from sglang.srt.layers.quantization.mxfp4.humming import (
                    Mxfp4HummingMoEMethod,
                )

                return Mxfp4HummingMoEMethod(fp8_method, prefix=prefix)

            if self.is_fp4_experts and get_moe_runner_backend().is_flashinfer_mxfp4():
                # SM100 uses TRT-LLM; SM90 uses W4A16 and SM120 uses MXFP8xMXFP4.
                if get_platform().is_sm90 or get_platform().is_sm120:
                    from sglang.srt.layers.quantization.mxfp4.flashinfer_cutlass import (
                        Mxfp4FlashinferCutlassMoEMethod,
                    )

                    return Mxfp4FlashinferCutlassMoEMethod(fp8_method, prefix=prefix)

                from sglang.srt.layers.quantization.mxfp4.flashinfer_trtllm import (
                    Mxfp4FlashinferTrtllmMoEMethod,
                )

                return Mxfp4FlashinferTrtllmMoEMethod(fp8_method, prefix=prefix)
            return fp8_method
        elif isinstance(layer, RadixAttention):
            return CheckpointKVScales(self)
        return None

    def is_linear_unquantized(self, prefix: str) -> bool:
        # The online shape-alignment fallback depends on the layer, not its name.
        return is_layer_skipped(
            prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping
        )

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper) -> None:
        if self.ignored_layers:
            self.ignored_layers = list(
                dict.fromkeys(hf_to_sglang_mapper.apply_list(self.ignored_layers))
            )
