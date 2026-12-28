# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/modelopt.py
"""ModelOpt checkpoints that mix formats across layers."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import regex as re
import torch

from sglang.srt.layers.moe import get_moe_runner_backend
from sglang.srt.layers.quantization.base import QuantizeMethodBase
from sglang.srt.layers.quantization.dense.linear import UnquantizedLinearMethod
from sglang.srt.layers.quantization.fp8.config import Fp8Config
from sglang.srt.layers.quantization.fp8.linear import Fp8LinearMethod
from sglang.srt.layers.quantization.fp8.moe import Fp8MoEMethod
from sglang.srt.layers.quantization.kv.scales import CheckpointKVScales
from sglang.srt.layers.quantization.matching import is_layer_skipped
from sglang.srt.layers.quantization.modelopt.config import (
    ModelOptQuantConfig,
    _excludes_shared_expert_body,
)
from sglang.srt.layers.quantization.modelopt.fp4 import (
    ModelOptFp4Config,
    ModelOptFp4LinearMethod,
    ModelOptNvFp4A16LinearMethod,
    ModelOptNvFp4EmbeddingMethod,
)
from sglang.srt.layers.quantization.modelopt.fp4_moe import ModelOptNvFp4FusedMoEMethod
from sglang.srt.layers.quantization.modelopt.fp8 import (
    ModelOptFp8Config,
    ModelOptFp8LinearMethod,
    ModelOptFp8MoEMethod,
)
from sglang.srt.layers.quantization.ops.fp4_dispatch import _worker_device_capability
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.common import round_up
from sglang.srt.utils.device import is_cuda

if TYPE_CHECKING:
    from sglang.srt.model_loader.auto_loader import WeightsMapper


def _routed_expert_quant_algos(quantized_layers: dict[str, Any]) -> set[str]:
    return {
        str(info["quant_algo"]).upper()
        for name, info in quantized_layers.items()
        if ".experts" in name
        and "shared_expert" not in name
        and isinstance(info, dict)
        and info.get("quant_algo")
    }


_BARE_LAYER_EXPERTS = re.compile(r"(?:^|\.)layers\.\d+\.experts\b")


def _has_bare_layer_expert_names(quantized_layers: dict[str, Any]) -> bool:
    # Mistral Large 4's checkpoint names (layers.N.experts, no .mlp. module);
    # the per-layer walk in can_fuse_shared_expert cannot parse them.
    return not any(".mlp." in name for name in quantized_layers) and any(
        _BARE_LAYER_EXPERTS.search(name) for name in quantized_layers
    )


def _shared_expert_algos_match_routed(quantized_layers: dict[str, Any]) -> bool:
    shared_algos = {
        str(info["quant_algo"]).upper()
        for name, info in quantized_layers.items()
        if "shared_expert" in name and "shared_expert_gate" not in name
    }
    routed_algos = _routed_expert_quant_algos(quantized_layers)
    return not (shared_algos and routed_algos and shared_algos != routed_algos)


# ``FP8_PB_WO`` is ModelOpt's canonical 2D block-FP8 name. Early composed
# Qwen3.8-Flash-Next checkpoints label the same tensor layout (fp8 weight +
# per-block ``weight_scale_inv``) ``FP8_BLOCK_SCALES``; keep it as an alias.
_BLOCK_FP8_ALGOS = ("FP8_PB_WO", "FP8_BLOCK_SCALES")

# Formats that have a linear method; ``get_quant_method`` maps each to its class.
_LINEAR_ALGOS = (
    "FP8",
    *_BLOCK_FP8_ALGOS,
    "MXFP8",
    "NVFP4",
    "W4A16_NVFP4",
    "Q8_0",
    "IQ2_XXS",
)


class ModelOptMixedPrecisionConfig(ModelOptQuantConfig):
    """Configuration for ModelOpt MIXED_PRECISION checkpoints."""

    def __init__(
        self,
        kv_cache_quant_algo: str | None,
        exclude_modules: list[str] | None,
        packed_modules_mapping: dict[str, list[str]] | None,
        quantized_layers: dict[str, dict[str, Any]],
        fp8_config: ModelOptFp8Config,
        nvfp4_config: ModelOptFp4Config,
        nvfp4a16_config: ModelOptFp4Config,
        mxfp8_config: Fp8Config,
        fp8_block_config: Fp8Config,
        mxfp8_linear_config: Fp8Config | None = None,
    ) -> None:
        super().__init__(kv_cache_quant_algo, exclude_modules, packed_modules_mapping)
        self.quantized_layers = quantized_layers
        self.fp8_config = fp8_config
        self.mxfp8_config = mxfp8_config
        self.mxfp8_linear_config = mxfp8_linear_config or mxfp8_config
        self.fp8_block_config = fp8_block_config
        self.nvfp4_config = nvfp4_config
        self.nvfp4a16_config = nvfp4a16_config
        self.block_fp8_moe_online_config: ModelOptFp4Config | None = None

    @classmethod
    def get_name(cls) -> str:
        return "modelopt_mixed"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return ModelOptFp4Config.get_min_capability()

    @classmethod
    def has_nvfp4_routed_experts(
        cls, quant_cfg: dict[str, Any], quantization: str | None
    ) -> bool:
        """Whether a modelopt_mixed quantization config quantizes every routed expert to NVFP4."""
        if quantization != "modelopt_mixed":
            return False
        quantized_layers = quant_cfg.get("quantized_layers")
        if quantized_layers is None:
            # hf_quant_config.json nests the layer table under "quantization".
            quantized_layers = (quant_cfg.get("quantization") or {}).get(
                "quantized_layers"
            )
        return _routed_expert_quant_algos(quantized_layers or {}) == {"NVFP4"}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ModelOptMixedPrecisionConfig:
        kv_cache_scheme = config.get("kv_cache_scheme")
        if isinstance(kv_cache_scheme, dict):
            if (
                kv_cache_scheme.get("type") == "float"
                and kv_cache_scheme.get("num_bits") == 8
            ):
                kv_cache_quant_algo = "FP8"
            elif (
                kv_cache_scheme.get("type") == "float"
                and kv_cache_scheme.get("num_bits") == 4
            ):
                kv_cache_quant_algo = "NVFP4"
            else:
                kv_cache_quant_algo = "auto"
        else:
            kv_cache_quant_algo = config.get("kv_cache_quant_algo")
        exclude_modules = config.get("ignore", config.get("exclude_modules"))
        quantized_layers = config.get("quantized_layers", {})

        # ModelOpt emits `ignore: []` or omits it; is_layer_skipped iterates it.
        exclude_modules = list(exclude_modules or [])

        if config.get("quant_algo") != "MIXED_PRECISION":
            raise ValueError(
                "ModelOptMixedPrecisionConfig only supports MIXED_PRECISION checkpoints."
            )
        if not quantized_layers:
            raise ValueError(
                "MIXED_PRECISION quantization requires a non-empty quantized_layers map."
            )

        for name, recipe in quantized_layers.items():
            quant_algo_for_layer = recipe.get("quant_algo", "").upper()
            if quant_algo_for_layer in ("Q8_0", "IQ2_XXS"):
                from sglang.srt.layers.quantization.modelopt.ggml import (
                    validate_ggml_recipe,
                )

                try:
                    validate_ggml_recipe(quant_algo_for_layer, recipe)
                except ValueError as exc:
                    raise ValueError(f"Invalid GGML recipe for {name}: {exc}") from exc

        group_size = None
        for layer_info in quantized_layers.values():
            if layer_info.get("quant_algo", "").upper() in (
                "NVFP4",
                "W4A16_NVFP4",
            ):
                group_size = layer_info.get("group_size", 16)
                break
        if group_size is None:
            group_size = 16

        # Block-FP8 layers carry their block size as ``group_size``
        # (default 128). One Fp8Config serves every such layer, so they must
        # all agree.
        block_sizes = {
            int(layer_info.get("group_size", 128))
            for layer_info in quantized_layers.values()
            if layer_info.get("quant_algo", "").upper() in _BLOCK_FP8_ALGOS
        }
        if len(block_sizes) > 1:
            raise ValueError(
                "MIXED_PRECISION currently requires all block-FP8 layers to "
                f"use one group_size, got {sorted(block_sizes)}."
            )
        block_size = next(iter(block_sizes), 128)

        packed_modules_mapping = config.get("packed_modules_mapping")
        fp8_config = ModelOptFp8Config(
            is_checkpoint_fp8_serialized=True,
            kv_cache_quant_method=kv_cache_quant_algo,
            exclude_modules=[],
            packed_modules_mapping=packed_modules_mapping,
        )
        mxfp8_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[1, 32],
            packed_modules_mapping=packed_modules_mapping,
            use_mxfp8=True,
        )
        # On CUDA GPUs other than Blackwell no dense GEMM takes 1x32 MXFP8 scales
        # (DeepGEMM asserts on them on Hopper), so dense MXFP8 layers are
        # converted to block-FP8 [128,128] at load. MoE keeps the MXFP8 config.
        mxfp8_linear_config = mxfp8_config
        if is_cuda() and not get_platform().is_blackwell:
            mxfp8_linear_config = copy.copy(mxfp8_config)
            mxfp8_linear_config.convert_mxfp8_to_block_fp8 = True
        # Block-FP8 (FP8_PB_WO / FP8_BLOCK_SCALES): fp8 weight with a per-block
        # weight_scale_inv; the block size comes from the checkpoint's
        # group_size (128 by default). One config serves Linear and FusedMoE.
        fp8_block_config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[block_size, block_size],
            packed_modules_mapping=packed_modules_mapping,
        )
        nvfp4_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=kv_cache_quant_algo,
            exclude_modules=[],
            packed_modules_mapping=packed_modules_mapping,
            group_size=group_size,
        )
        nvfp4a16_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=kv_cache_quant_algo,
            exclude_modules=[],
            packed_modules_mapping=packed_modules_mapping,
            group_size=group_size,
            use_per_token_activation=False,
        )
        nvfp4a16_config.is_w4a16 = True

        return cls(
            kv_cache_quant_algo=kv_cache_quant_algo,
            exclude_modules=exclude_modules,
            packed_modules_mapping=packed_modules_mapping,
            quantized_layers=quantized_layers,
            fp8_config=fp8_config,
            mxfp8_config=mxfp8_config,
            fp8_block_config=fp8_block_config,
            mxfp8_linear_config=mxfp8_linear_config,
            nvfp4_config=nvfp4_config,
            nvfp4a16_config=nvfp4a16_config,
        )

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper):
        super().apply_weight_name_mapper(hf_to_sglang_mapper)
        if self.quantized_layers:
            self.quantized_layers = hf_to_sglang_mapper.apply_dict(
                self.quantized_layers
            )

    def _resolve_quant_algo(self, prefix: str) -> str | None:
        for candidate in self._quantized_layer_prefix_candidates(prefix):
            if candidate in self.quantized_layers:
                return self.quantized_layers[candidate]["quant_algo"].upper()

        proj_name = prefix.rsplit(".", 1)[-1]
        if self.packed_modules_mapping and proj_name in self.packed_modules_mapping:
            algos = set()
            base = prefix.rsplit(".", 1)[0]
            for base_candidate in self._quantized_layer_prefix_candidates(base):
                for shard_name in self.packed_modules_mapping[proj_name]:
                    shard_prefix = f"{base_candidate}.{shard_name}"
                    if shard_prefix in self.quantized_layers:
                        algos.add(
                            self.quantized_layers[shard_prefix]["quant_algo"].upper()
                        )
            if len(algos) == 1:
                return algos.pop()
            if len(algos) > 1:
                raise ValueError(
                    f"Mixed quant_algo within fused layer {prefix}: {algos}. "
                    "All shards must use the same quantization."
                )

        for candidate in self._quantized_layer_prefix_candidates(prefix):
            prefix_dot = candidate + "."
            for key, info in self.quantized_layers.items():
                if key.startswith(prefix_dot):
                    return info["quant_algo"].upper()

        return None

    @staticmethod
    def _quantized_layer_prefix_candidates(prefix: str) -> tuple[str, ...]:
        candidates = [prefix]

        if prefix.endswith(".lm_head"):
            candidates.append("lm_head")

        if prefix.startswith("language_model.model."):
            candidates.append(
                "model.language_model." + prefix[len("language_model.model.") :]
            )
        elif prefix.startswith("model.language_model."):
            candidates.append(
                "language_model.model." + prefix[len("model.language_model.") :]
            )
            candidates.append("model." + prefix[len("model.language_model.") :])
        elif prefix.startswith("model."):
            # VL models such as Qwen4-Exp name the text stack `model.layers.*`
            # while ModelOpt keys it `model.language_model.layers.*`.
            candidates.append("model.language_model." + prefix[len("model.") :])

        return tuple(dict.fromkeys(candidates))

    def resolve_quant_algo(self, prefix: str) -> str | None:
        return self._resolve_quant_algo(prefix)

    def can_fuse_shared_expert(self) -> bool:
        # Fusion puts shared and routed experts in the same packed buffers.
        # MIXED_PRECISION can leave shared experts in BF16 beside NVFP4 experts.
        if _has_bare_layer_expert_names(self.quantized_layers):
            # The fusion gate runs before the model renames these checkpoint modules.
            return not _excludes_shared_expert_body(
                self.exclude_modules
            ) and _shared_expert_algos_match_routed(self.quantized_layers)

        def algo(prefix: str, *, linear: bool = False) -> str | None:
            if self.is_layer_excluded(prefix) or (
                linear
                and is_layer_skipped(
                    prefix, self.exclude_modules, self.packed_modules_mapping or {}
                )
            ):
                return None
            return self._resolve_quant_algo(prefix)

        layers = {
            key.split(".mlp.", 1)[0]
            for key in self.quantized_layers
            if ".mlp.experts" in key or ".mlp.shared_expert" in key
        }
        for layer in layers:
            routed = algo(f"{layer}.mlp.experts")
            shared = f"{layer}.mlp.shared_expert"
            if not any(
                key == shared or key.startswith(shared + ".")
                for key in self.quantized_layers
            ):
                shared += "s"
            # Check checkpoint names even if the model has no gate_up_proj mapping.
            for proj in ("gate_proj", "up_proj", "down_proj"):
                if algo(f"{shared}.{proj}", linear=True) != routed:
                    return False
        return True

    def convert_block_fp8_experts_to_nvfp4(self) -> None:
        """Quantize block-FP8 MoE experts to NVFP4 while they load.

        An explicit `modelopt_fp4` draft does this for the BF16 MTP experts of
        NVFP4 checkpoints; MIXED_PRECISION exports that ship block-FP8 MTP
        experts get the same NVFP4 draft experts.
        """
        self.block_fp8_moe_online_config = ModelOptFp4Config.from_config(
            {
                "quant_method": "fp8",
                "weight_block_size": self.fp8_block_config.weight_block_size,
                "packed_modules_mapping": self.packed_modules_mapping,
            }
        )

    def is_linear_unquantized(self, prefix: str) -> bool:
        quant_algo = self._resolve_quant_algo(prefix)
        return self._is_module_excluded(prefix) or quant_algo not in _LINEAR_ALGOS

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )

        quant_algo = self._resolve_quant_algo(prefix)

        if isinstance(layer, (LinearBase, ParallelLMHead)):
            if self._is_module_excluded(prefix):
                return UnquantizedLinearMethod()
            if quant_algo == "FP8":
                return ModelOptFp8LinearMethod(self.fp8_config)
            if quant_algo in _BLOCK_FP8_ALGOS:
                return Fp8LinearMethod(self.fp8_block_config)
            if quant_algo == "MXFP8":
                return Fp8LinearMethod(self.mxfp8_linear_config)
            if quant_algo == "NVFP4":
                return ModelOptFp4LinearMethod(self.nvfp4_config)
            if quant_algo == "W4A16_NVFP4":
                return ModelOptNvFp4A16LinearMethod(self.nvfp4a16_config)
            if quant_algo in ("Q8_0", "IQ2_XXS"):
                from sglang.srt.layers.quantization.modelopt.ggml import (
                    ModelOptGGMLLinearMethod,
                )

                return ModelOptGGMLLinearMethod(quant_algo)
            return UnquantizedLinearMethod()

        # Must stay after the ParallelLMHead branch: ParallelLMHead subclasses
        # VocabParallelEmbedding, and a tied lm_head IS the embedding module.
        if isinstance(layer, VocabParallelEmbedding):
            if self._is_module_excluded(prefix):
                return None
            if quant_algo == "NVFP4":
                return ModelOptNvFp4EmbeddingMethod(self.nvfp4_config)
            if quant_algo == "W4A16_NVFP4":
                return ModelOptNvFp4EmbeddingMethod(self.nvfp4a16_config)
            return None

        if self.kv_cache_quant_algo and isinstance(layer, RadixAttention):
            return CheckpointKVScales(self.fp8_config)

        if isinstance(layer, FusedMoE):
            if self.is_layer_excluded(prefix):
                return None
            if quant_algo == "FP8":
                return ModelOptFp8MoEMethod(self.fp8_config)
            if quant_algo == "MXFP8":
                return Fp8MoEMethod(self.mxfp8_config)
            if quant_algo in _BLOCK_FP8_ALGOS:
                if self.block_fp8_moe_online_config is not None:
                    return self.block_fp8_moe_online_config.get_quant_method(
                        layer, prefix
                    )
                return Fp8MoEMethod(self.fp8_block_config)
            if quant_algo == "NVFP4":
                return ModelOptNvFp4FusedMoEMethod(self.nvfp4_config)
            if quant_algo == "W4A16_NVFP4":
                return ModelOptNvFp4FusedMoEMethod(self.nvfp4a16_config)
            if quant_algo == "Q8_0":
                raise ValueError("ModelOpt Q8_0 experts are not supported")
            if quant_algo == "IQ2_XXS":
                from sglang.srt.layers.quantization.modelopt.ggml import (
                    ModelOptGGMLMoEMethod,
                )

                expert_algos = {
                    info["quant_algo"].upper()
                    for candidate in self._quantized_layer_prefix_candidates(prefix)
                    for name, info in self.quantized_layers.items()
                    if name == candidate or name.startswith(candidate + ".")
                }
                if expert_algos != {quant_algo}:
                    raise ValueError(
                        f"Mixed GGML expert formats in {prefix}: {expert_algos}"
                    )
                return ModelOptGGMLMoEMethod(quant_algo)
            return None

        return None


class HybridFp8NvFp4Config(Fp8Config):
    """FP8 (linear/attention/MTP MoE) + NVFP4 (FusedMoE) hybrid quantization.

    For checkpoints like nvidia/DeepSeek-V4-Pro-NVFP4 where
    config.json:quantization_config declares quant_method=fp8 and
    moe_quant_algo=NVFP4. FusedMoE layers route through
    ModelOptNvFp4FusedMoEMethod; linear / attention layers
    delegate to the inherited Fp8Config dispatch.
    """

    def __init__(self, fp8_config: Fp8Config, nvfp4_config: ModelOptFp4Config):
        # Inherit all of fp8_config's state without re-running its
        # validation / logging (already happened at fp8_config build time).
        self.__dict__.update(fp8_config.__dict__)
        self.nvfp4_config = nvfp4_config

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, FusedMoE):
            if not self.nvfp4_config.is_layer_excluded(prefix):
                return ModelOptNvFp4FusedMoEMethod(self.nvfp4_config)
            # Fall back to MXFP4 for draft MoE layers.
            if self.is_fp4_experts:
                platform = get_platform()
                if (
                    platform.is_sm90 or platform.is_sm120
                ) and get_moe_runner_backend().is_marlin():
                    return super().get_quant_method(layer, prefix)

                # TRT-LLM's MXFP4 MoE ships SM100 cubins only. Ask this worker's
                # GPU; the platform flags describe device 0.
                capability = _worker_device_capability() if is_cuda() else (0, 0)
                if capability[0] in (9, 12):
                    from sglang.srt.layers.quantization.mxfp4.flashinfer_cutlass import (
                        Mxfp4FlashinferCutlassMoEMethod,
                    )
                    from sglang.srt.layers.quantization.mxfp4.marlin import (
                        Mxfp4MarlinMoEMethod,
                    )

                    # CUTLASS needs 128-aligned widths (e.g. not 576 at TP4 without
                    # EP); Marlin pads its tiles. FusedMoE pads TRT-LLM-configured
                    # widths to 128 before create_weights.
                    width = layer.intermediate_size_per_partition
                    if layer.use_flashinfer_trtllm_moe:
                        width = round_up(width, 128)
                    if width % 128 != 0:
                        return Mxfp4MarlinMoEMethod(Fp8MoEMethod(self), prefix=prefix)

                    return Mxfp4FlashinferCutlassMoEMethod(
                        Fp8MoEMethod(self), prefix=prefix
                    )

                from sglang.srt.layers.quantization.mxfp4.flashinfer_trtllm import (
                    Mxfp4FlashinferTrtllmMoEMethod,
                )

                return Mxfp4FlashinferTrtllmMoEMethod(Fp8MoEMethod(self), prefix=prefix)
        return super().get_quant_method(layer, prefix)

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper):
        super().apply_weight_name_mapper(hf_to_sglang_mapper)
        self.nvfp4_config.apply_weight_name_mapper(hf_to_sglang_mapper)
