# Adapted from https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization/compressed_tensors
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
from compressed_tensors.config import (
    CompressionFormat,
    SparsityCompressionConfig,
    SparsityStructure,
)
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)

from sglang.srt.layers.moe import MoeRunnerConfig, get_moe_runner_backend
from sglang.srt.layers.quantization.base import (
    BaseLinearScheme,
    BaseMoEScheme,
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
    SchemeLinearMethodMixin,
)
from sglang.srt.layers.quantization.compressed_tensors.matching import (
    check_equal_or_regex_match,
    find_matched_target,
    is_activation_quantization_format,
    should_ignore_layer,
)
from sglang.srt.layers.quantization.compressed_tensors.select import (
    is_mxfp4_linear,
    select_linear_scheme,
    select_moe_scheme,
)
from sglang.srt.layers.quantization.compressed_tensors.w8a8_int8 import (
    CompressedTensorsW8A8Int8,
)
from sglang.srt.layers.quantization.compressed_tensors.w8a16_fp8 import (
    CompressedTensorsW8A16Fp8,
)
from sglang.srt.layers.quantization.dense.linear import UnquantizedLinearMethod
from sglang.srt.layers.quantization.dense.moe import UnquantizedFusedMoEMethod
from sglang.srt.layers.quantization.fp8.linear import Fp8LinearMethod
from sglang.srt.layers.quantization.kv.scales import CheckpointKVScales
from sglang.srt.platforms.device_mixin import DeviceCapability
from sglang.srt.utils import is_cpu, is_npu, is_xpu

_is_cpu = is_cpu()
_is_npu = is_npu()
_is_xpu = is_xpu()

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.model_loader.auto_loader import WeightsMapper

logger = logging.getLogger(__name__)

SPARSITY_CONFIG_NAME: Literal["sparsity_config"] = "sparsity_config"
QUANTIZATION_SCHEME_MAP_TYPE = dict[str, dict[str, QuantizationArgs] | None]


# The MLP prefix of a plain `ignore` entry that names its layer.
_LAYER_MLP_PREFIX = re.compile(r"^(?!re:)(.*\.layers\.\d+\.mlp)\.")
# Layers probed for `ignore` entries that name none (regexes, bare suffixes).
_FUSION_PROBE_LAYERS = 256
_EXPERT_PROJS = ("gate_proj", "up_proj", "down_proj")
_SHARED_EXPERT_NAMES = ("shared_experts", "shared_expert")
_EXPERT_PROBE_TAILS = tuple(
    f"mlp.{expert}.{proj}"
    for expert in ("experts.0", *_SHARED_EXPERT_NAMES)
    for proj in _EXPERT_PROJS
)


def _iter_config_groups(groups: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Visit parents before their children. Group names are local to each parent."""
    for group in groups.values():
        if not isinstance(group, Mapping):
            continue
        if "targets" in group:
            yield group
        yield from _iter_config_groups(group)


def _lm_head_supports_block_quant(layer: torch.nn.Module, block_n: int) -> bool:
    """Whether ``layer`` is a ParallelLMHead whose vocab shards align to ``block_n``."""
    org_vocab_size = getattr(layer, "org_vocab_size", None)
    num_embeddings = getattr(layer, "num_embeddings", None)
    num_embeddings_padded = getattr(layer, "num_embeddings_padded", None)
    tp_size = getattr(layer, "tp_size", None)
    if None in (org_vocab_size, num_embeddings, num_embeddings_padded, tp_size):
        return False
    if num_embeddings != org_vocab_size or num_embeddings_padded != org_vocab_size:
        return False
    if num_embeddings_padded % tp_size != 0:
        return False
    return (num_embeddings_padded // tp_size) % block_n == 0


def _is_supported_kv_cache_scheme(kv_cache_scheme: dict[str, Any]) -> bool:
    """Static symmetric per-tensor FP8 — all CheckpointKVScales can
    represent. Dynamic schemes serialize no k_scale/v_scale tensors."""
    return (
        kv_cache_scheme.get("type") == "float"
        and kv_cache_scheme.get("num_bits") == 8
        and kv_cache_scheme.get("strategy") == "tensor"
        and kv_cache_scheme.get("symmetric", True)
        and not kv_cache_scheme.get("dynamic", False)
    )


class CompressedTensorsConfig(QuantizationConfig):
    def __init__(
        self,
        target_scheme_map: dict[str, Any],
        ignore: list[str],
        quant_format: str,
        sparsity_scheme_map: dict[str, SparsityCompressionConfig],
        sparsity_ignore_list: list[str],
        kv_cache_scheme: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        packed_modules_mapping: dict[str, list[str]] | None = None,
        linear_fp8_config: Any | None = None,
    ):
        super().__init__()
        self.ignore = ignore
        self.quant_format = quant_format
        # Map from [target -> scheme]
        self.target_scheme_map = target_scheme_map
        self.kv_cache_scheme = kv_cache_scheme
        self.sparsity_scheme_map = sparsity_scheme_map
        self.sparsity_ignore_list = sparsity_ignore_list
        self.config = config
        self.packed_modules_mapping = packed_modules_mapping or {}
        self.linear_fp8_config = linear_fp8_config
        # Model adapters set these when their checkpoints name only quantized
        # modules in `targets`, when layer prefixes differ from those names, or
        # when every routed expert of a fused bank must resolve one scheme.
        self.ignore_unmatched_layers = False
        self.checkpoint_layer_name: Callable[[str], str] | None = None
        self.check_all_experts = False

    @property
    def kv_cache_quant_algo(self) -> str | None:
        """Duck-typed by configure_kv_cache_dtype to resolve --kv-cache-dtype
        auto: loaded scales need the fp8 pool they calibrate, never bf16."""
        if self.kv_cache_scheme is not None and _is_supported_kv_cache_scheme(
            self.kv_cache_scheme
        ):
            return "FP8"
        return None

    @property
    def quant_description(self) -> list:
        names = []
        for targets in self.target_scheme_map:
            names.extend(targets if isinstance(targets, (list, tuple)) else [targets])
        names.extend(self.ignore)
        return names

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    def get_name(self) -> str:
        return "compressed-tensors"

    def can_fuse_shared_expert(self) -> bool:
        """Whether shared experts can fuse into the routed-expert FusedMoE.

        Not where `ignore` gives any projection of a layer's shared expert a
        different precision from the same projection of its routed experts,
        in either direction: fusion would load BF16 weights into quantized
        expert buffers, or quantized weights into BF16 ones. Each projection
        is resolved per MoE layer with should_ignore_layer, so names and
        regexes match alike.
        """
        prefixes = set()
        for name in self.ignore:
            match = _LAYER_MLP_PREFIX.match(name)
            if match is not None:
                prefixes.add(match.group(1))
            elif name.startswith("re:") or any(
                f".{tail}".endswith(f".{name}") for tail in _EXPERT_PROBE_TAILS
            ):
                # Names no layer but may match expert modules: probe them all.
                prefixes.update(
                    f"model.layers.{i}.mlp" for i in range(_FUSION_PROBE_LAYERS)
                )

        def ignored(layer_name: str) -> bool:
            return should_ignore_layer(
                layer_name,
                ignore=self.ignore,
                fused_mapping=self.packed_modules_mapping,
            )

        for prefix in prefixes:
            for proj in _EXPERT_PROJS:
                routed = ignored(f"{prefix}.experts.0.{proj}")
                # A model names its shared expert one way, so an ignored
                # projection under either name counts as ignored.
                shared = any(
                    ignored(f"{prefix}.{name}.{proj}") for name in _SHARED_EXPERT_NAMES
                )
                if shared != routed:
                    return False
        return True

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper):
        from sglang.srt.model_loader.auto_loader import WeightsMapper

        non_path_mapper = WeightsMapper(
            orig_to_new_substr=hf_to_sglang_mapper.orig_to_new_substr,
            orig_to_new_prefix={
                k: v for k, v in hf_to_sglang_mapper.orig_to_new_prefix.items() if k
            },
            orig_to_new_suffix=hf_to_sglang_mapper.orig_to_new_suffix,
        )

        def map_target(name: str) -> str | None:
            mapper = (
                hf_to_sglang_mapper
                if "." in name and not name.startswith("re:")
                else non_path_mapper
            )
            mapped = mapper.apply_list([name])
            return mapped[0] if mapped else None

        self.target_scheme_map = {
            new: value
            for name, value in self.target_scheme_map.items()
            if (new := map_target(name)) is not None
        }
        self.ignore = [
            new for name in self.ignore if (new := map_target(name)) is not None
        ]
        self.sparsity_scheme_map = {
            new: value
            for name, value in self.sparsity_scheme_map.items()
            if (new := map_target(name)) is not None
        }
        self.sparsity_ignore_list = [
            new
            for name in self.sparsity_ignore_list
            if (new := map_target(name)) is not None
        ]
        # kv_cache_scheme is deliberately not remapped: it holds schema fields
        # (type/num_bits/strategy), never module names, and apply_dict drops
        # keys a mapper deletion rule happens to match.

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        from sglang.srt.layers.linear import LinearBase

        if self.checkpoint_layer_name is not None:
            prefix = self.checkpoint_layer_name(prefix)

        if isinstance(layer, LinearBase):
            # If linear_fp8_config is set, use FP8 for linear layers
            # This allows mixed quantization: experts with int4, linear layers with fp8
            if self.linear_fp8_config is not None:
                return Fp8LinearMethod(self.linear_fp8_config)
            scheme = self.get_linear_scheme(layer=layer, layer_name=prefix)
            if scheme is None:
                return UnquantizedLinearMethod()
            layer.scheme = scheme
            return CompressedTensorsLinearMethod(self)

        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

        if isinstance(layer, ParallelLMHead):
            scheme = self.get_lm_head_scheme(layer=layer, layer_name=prefix)
            if scheme is None:
                # Unquantized head: fall back to the embedding default.
                return None
            layer.scheme = scheme
            return CompressedTensorsLinearMethod(self)

        from sglang.srt.layers.radix_attention import RadixAttention

        if isinstance(layer, RadixAttention):
            if self.kv_cache_scheme is None:
                return None
            if not _is_supported_kv_cache_scheme(self.kv_cache_scheme):
                # Degrade, don't refuse to boot: unquantized-scale KV serves fine.
                logger.warning_once(
                    f"Ignoring compressed-tensors kv_cache_scheme "
                    f"{self.kv_cache_scheme}: only static symmetric "
                    f"per-tensor FP8 scales are supported."
                )
                return None
            return CheckpointKVScales(self)

        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, FusedMoE):
            scheme_dict = self._get_moe_scheme_dict(layer, prefix)
            config = self.config or {}
            expert_layout = config.get("expert_layout")
            is_split_mxfp4 = (
                _is_xpu
                and scheme_dict is not None
                and (scheme_dict.get("format") or self.quant_format)
                == CompressionFormat.mxfp4_pack_quantized.value
                and (
                    expert_layout == "split"
                    or (
                        expert_layout is None
                        and str(config.get("provider", "")).lower()
                        in {"auto-round", "autoround", "auto_round"}
                    )
                )
            )
            # Detect MXFP4 before the scheme-based path: MXFP4 uses a
            # dedicated FusedMoEMethodBase (Mxfp4MoEMethod) that already
            # handles all MoE backends, bypassing the scheme abstraction.
            # On NPU the dedicated Mxfp4MoEMethod does not apply, so fall
            # through to the scheme-based path and let get_moe_scheme select
            # NPUCompressedTensorsW4A8mxfp4MoE. A model that keeps the
            # `weight_packed` expert names falls through too: Mxfp4MoEMethod
            # registers the fused `w13_weight`/`w2_weight` instead.
            if (
                scheme_dict is not None
                and is_mxfp4_linear(scheme_dict.get("weights"))
                and not is_split_mxfp4
                and layer.serves_fused_mxfp4
                and not _is_npu
            ):
                from sglang.srt.layers.quantization.mxfp4.moe import Mxfp4MoEMethod

                logger.info_once(
                    "Using Mxfp4MoEMethod for MXFP4 compressed-tensors MoE"
                )
                return Mxfp4MoEMethod(prefix=prefix)

            layer.scheme = select_moe_scheme(
                self, scheme_dict, getattr(layer, "moe_runner_config", None)
            )
            if layer.scheme is None:  # ignored layer
                use_flashinfer_trtllm_moe = (
                    get_moe_runner_backend().is_flashinfer_trtllm()
                )
                use_deep_gemm = get_moe_runner_backend().is_deep_gemm()
                return UnquantizedFusedMoEMethod(
                    use_flashinfer_trtllm_moe, use_deep_gemm
                )
            return CompressedTensorsFusedMoEMethod(self)
        return None

    def is_linear_unquantized(self, prefix: str) -> bool:
        if self.linear_fp8_config is not None:
            return False
        if self.checkpoint_layer_name is not None:
            prefix = self.checkpoint_layer_name(prefix)
        # Module-type targets such as "Linear" match the layer class name.
        scheme_dict = self._match_scheme_dict("LinearBase", prefix)
        return scheme_dict is None or scheme_dict.get("weights") is None

    def _add_fused_moe_to_target_scheme_map(self) -> None:
        """
        Helper function to update target_scheme_map
        since linear layers get fused into FusedMoE
        targeting 'Linear' needs to also match
        FusedMoE modules.
        """
        if (
            "Linear" not in self.target_scheme_map
            or "FusedMoE" in self.target_scheme_map
        ):
            return
        self.target_scheme_map["FusedMoE"] = self.target_scheme_map["Linear"]
        self.target_scheme_map["DeepEPMoE"] = self.target_scheme_map["Linear"]

    @property
    def weight_block_size(self) -> list[int] | None:
        """Get the weight block size from the quantization config."""
        if "Linear" in self.target_scheme_map:
            weights_config = self.target_scheme_map["Linear"].get("weights")
            if weights_config and hasattr(weights_config, "block_structure"):
                return weights_config.block_structure
            return None
        # Name-targeted configs publish a block size only when every weighted
        # group shares it; a non-block group must not inherit another's blocks.
        block_structures = {
            tuple(weights.block_structure) if weights.block_structure else None
            for scheme in self.target_scheme_map.values()
            if (weights := scheme.get("weights")) is not None
        }
        if len(block_structures) == 1 and (block := block_structures.pop()):
            return list(block)
        return None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> CompressedTensorsConfig:
        ignore: list[str] = cast(list[str], config.get("ignore", []))
        quant_format = cast(str, config.get("format"))
        target_scheme_map = cls._quantization_scheme_map_from_config(config=config)
        sparsity_scheme_map, sparsity_ignore_list = cls._parse_sparsity_config(
            config=config
        )
        packed_modules_mapping = config.get("packed_modules_mapping", {})

        # Parse linear_fp8_config if present (for mixed quantization scenarios)
        # Format: {"activation_scheme": "dynamic", "fmt": "e4m3",
        #          "quant_method": "fp8", "weight_block_size": [128, 128]}
        linear_fp8_config = None
        if "linear_fp8_config" in config:
            from sglang.srt.layers.quantization.fp8.config import Fp8Config

            fp8_cfg = config["linear_fp8_config"]
            # Check if it's fp8 format based on quant_method field
            is_fp8 = fp8_cfg.get("quant_method") == "fp8"
            linear_fp8_config = Fp8Config(
                is_checkpoint_fp8_serialized=is_fp8,
                activation_scheme=fp8_cfg.get("activation_scheme", "dynamic"),
                ignored_layers=fp8_cfg.get("ignored_layers"),
                weight_block_size=fp8_cfg.get("weight_block_size"),
            )

        return cls(
            target_scheme_map=target_scheme_map,
            ignore=ignore,
            quant_format=quant_format,
            sparsity_scheme_map=sparsity_scheme_map,
            sparsity_ignore_list=sparsity_ignore_list,
            kv_cache_scheme=config.get("kv_cache_scheme"),
            config=config,
            packed_modules_mapping=packed_modules_mapping,
            linear_fp8_config=linear_fp8_config,
        )

    @classmethod
    def _parse_sparsity_config(
        cls, config: dict[str, Any]
    ) -> tuple[dict[str, SparsityCompressionConfig], list[str]]:
        """
        :param config: The `quantization_config` dictionary from config.json
        :return: A tuple with two elements
            1. A dictionary mapping target layer names to their corresponding
                sparsity_config
            2. A list of layer names to ignore for sparsity
        """
        if not (sparsity_config := config.get(SPARSITY_CONFIG_NAME)):
            return dict(), []

        sparsity_config = SparsityCompressionConfig.model_validate(sparsity_config)
        sparse_scheme_map: dict[str, SparsityCompressionConfig] = {
            target: sparsity_config for target in sparsity_config.targets or list()
        }
        sparsity_ignore_list = sparsity_config.ignore or list()
        return sparse_scheme_map, sparsity_ignore_list

    @classmethod
    def _quantization_scheme_map_from_config(
        cls, config: dict[str, Any]
    ) -> QUANTIZATION_SCHEME_MAP_TYPE:
        """
        :param config: The `quantization_config` dictionary from config.json
        :return: A dictionary mapping target layer names to their corresponding
            quantization_args for weights and input activations
        """
        target_scheme_map: dict[str, Any] = dict()
        quant_format = cast(str, config.get("format"))

        # The quant_config has multiple config_groups, each containing
        # an input_activations key with details about how the activations are
        # quantized, a weights key indicating how the weights are quantized,
        # and a list of targets under the `targets` key, dictating which
        # layers are impacted by the quantization details. The quantization
        # details follow the structure defined by the QuantizationArgs
        # pydantic model, which is used to verify the structure of the
        # quant_config and also store the details for later use.

        for quant_config in _iter_config_groups(config.get("config_groups", {})):
            targets = quant_config.get("targets")
            for target in targets:
                target_scheme_map[target] = {}
                target_scheme_map[target]["weights"] = QuantizationArgs.model_validate(
                    quant_config.get("weights")
                )

                target_scheme_map[target]["input_activations"] = None

                # A config_group may carry its own format. When several groups
                # use different formats, compressed-tensors sets the top-level
                # format to "mixed-precision" and the real format lives on each
                # group, so the per-group value must win.
                group_format = quant_config.get("format")
                target_scheme_map[target]["format"] = group_format
                act_quant_format = is_activation_quantization_format(
                    group_format if group_format is not None else quant_format
                )

                if act_quant_format:
                    input_activations = quant_config.get("input_activations")
                    # When activation quant format is set but no
                    # input_activations provided: valid for w8a16fp8 (FLOAT
                    # weights) and pack-quantized without activation quant
                    # (INT weights, W4A16 style).
                    if not input_activations:
                        weight_type = target_scheme_map[target]["weights"].type
                        if weight_type == QuantizationType.INT:
                            pass
                        else:
                            assert weight_type == QuantizationType.FLOAT
                    else:
                        target_scheme_map[target]["input_activations"] = (
                            QuantizationArgs.model_validate(  # noqa: E501
                                quant_config.get("input_activations")
                            )
                        )
        return target_scheme_map

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    def _check_scheme_supported(self, min_capability: int, error: bool = True) -> bool:
        if _is_cpu:
            if error:
                raise RuntimeError(
                    f"Quantization scheme requiring compute capability "
                    f"{min_capability} is not supported on CPU."
                )
            return False
        if _is_xpu:
            # TODO: torch.xpu.get_device_capability
            device = torch.xpu.current_device()
            device_capability = torch.ops.sgl_kernel.query_device.default(device)
        else:
            device_capability = torch.cuda.get_device_capability()

        capability = DeviceCapability(*device_capability).to_int()
        supported = capability >= min_capability
        if error and not supported:
            raise RuntimeError(
                "Quantization scheme is not supported for "
                f"the current GPU. Min capability: {min_capability}. "
                f"Current capability: {capability}."
            )
        return supported

    def get_moe_scheme(
        self, layer: torch.nn.Module, layer_name: str | None = None
    ) -> BaseMoEScheme | None:
        return select_moe_scheme(
            self,
            self._get_moe_scheme_dict(layer, layer_name),
            getattr(layer, "moe_runner_config", None),
        )

    def _get_moe_scheme_dict(
        self, layer: torch.nn.Module, layer_name: str | None
    ) -> dict[str, QuantizationArgs | str | None] | None:
        """
        compressed-tensors supports non uniform in the following way:

        targets of config_groups: There can be N config_groups which each
            have a quantization scheme. Each config_group has a list of targets
            which can be a full layer_name, a regex for a layer_name, or
            an nn.Module name.

        Detect whether a layer_name is found in any target and
        use the quantization scheme corresponding to the matched target
        to select the MoE scheme used for inference.
        """

        # FusedMoE was made by combining multiple Linears so need to
        # make sure quantization config for Linear can target it
        self._add_fused_moe_to_target_scheme_map()
        # One scheme serves the whole bank: under unmatched-layer fallback, or
        # when a model opts in, every routed expert must resolve to it.
        expert_ids = (
            range(layer.num_global_routed_experts)
            if self.ignore_unmatched_layers or self.check_all_experts
            else (0,)
        )
        unfused_names = [
            f"{layer_name or ''}.{expert_id}.{proj_name}"
            for expert_id in expert_ids
            for proj_name in ("gate_proj", "up_proj", "down_proj")
        ]
        # TODO: refactor this to use expert_mapping and check all layer numbers
        all_scheme_dicts = [self.get_scheme_dict(layer, name) for name in unfused_names]
        scheme_dict = all_scheme_dicts[0] if all_scheme_dicts else None

        # multiple schemes found
        if not all(d == scheme_dict for d in all_scheme_dicts):
            raise ValueError(
                "All MoE projections need to have same "
                f"quantization scheme but found multiple in {layer_name}"
            )

        return scheme_dict

    def get_linear_scheme(
        self,
        layer: torch.nn.Module,
        layer_name: str | None = None,
        matched_target: str | None = None,
    ) -> BaseLinearScheme | None:
        """
        compressed-tensors supports non uniform in the following way:

        targets of config_groups: There can be N config_groups which each
            have a quantization scheme. Each config_group has a list of targets
            which can be a full layer_name, a regex for a layer_name, or
            an nn.Module name.

        Detect whether a layer_name is found in any target and
        use the quantization scheme corresponding to the matched target
        to select the linear scheme used for inference.
        """

        # Find the "target" in the compressed-tensors config
        # that our layer conforms to.
        # TODO : add compressed-tensors as dep
        # so we do not have to re-write these functions
        # need to make accelerate optional in ct to do this

        # Use the new get_scheme_dict method to extract QuantizationArgs
        scheme_dict = self.get_scheme_dict(layer, layer_name, matched_target)
        weight_quant = None
        input_quant = None
        scheme_format = None
        if scheme_dict:
            weight_quant = scheme_dict.get("weights")
            input_quant = scheme_dict.get("input_activations")
            scheme_format = scheme_dict.get("format")

        # Find the sparsity scheme of the layer
        # assume that fused layers inerhit first component's sparsity scheme
        sparsity_targets = self.sparsity_scheme_map.keys() - set(
            self.sparsity_ignore_list
        )
        sparsity_scheme: SparsityCompressionConfig | None = None
        with suppress(ValueError):
            matched_target = find_matched_target(
                layer_name=layer_name,
                module_class_name=layer.__class__.__name__,
                targets=sparsity_targets,
                fused_mapping=self.packed_modules_mapping,
            )
            sparsity_scheme = self.sparsity_scheme_map[matched_target]

        if self.supports_cutlass_24(
            weight_quant=weight_quant,
            input_quant=input_quant,
            sparsity_scheme=sparsity_scheme,
        ):
            raise ImportError("CompressedTensors24 is not supported now")
        elif weight_quant is None:
            logger.warning_once(
                "Acceleration for non-quantized schemes is "
                "not supported by Compressed Tensors. "
                "Falling back to UnquantizedLinearMethod"
            )
            return None

        else:
            # Find the quant_scheme
            scheme = select_linear_scheme(
                self,
                weight_quant=weight_quant,
                input_quant=input_quant,
                scheme_format=scheme_format,
            )

        # Raise error if device does not support the scheme
        # (e.g. fp8 needs ada lovelace)
        # Note: NPU devices do not support min_capability function
        if _is_cpu:
            if not isinstance(
                scheme, (CompressedTensorsW8A16Fp8, CompressedTensorsW8A8Int8)
            ):
                raise RuntimeError(
                    f"{scheme.__class__.__name__} is not supported on CPU "
                    "(no CPU kernel implementation)."
                )
        elif not _is_npu:
            self._check_scheme_supported(scheme.get_min_capability())
        logger.debug("Using scheme: %s for %s", scheme.__class__.__name__, layer_name)
        return scheme

    def get_lm_head_scheme(
        self, layer: torch.nn.Module, layer_name: str | None = None
    ) -> BaseLinearScheme | None:
        """Resolve the scheme for a ParallelLMHead, or None if the checkpoint
        stores the head unquantized.

        The head is treated as quantized only when a config target names it by
        layer name (exact or ``re:`` regex, e.g. ``re:.*lm_head``). Module-type
        targets like ``Linear`` are not consulted: llm-compressor emits those
        for decoder linears, and checkpoints following the common convention
        leave the head out of both ``targets`` and ``ignore`` — matching by
        name keeps such heads on the unquantized path instead of tripping
        ``find_matched_target``'s unmatched-layer error.
        """
        if layer_name is None or not self.target_scheme_map:
            return None
        if should_ignore_layer(
            layer_name, ignore=self.ignore, fused_mapping=self.packed_modules_mapping
        ):
            return None
        # check_equal_or_regex_match also accepts dotted-suffix targets
        # (e.g. target "lm_head" for a "language_model.lm_head" prefix), which
        # find_matched_target's exact/regex name pass would miss — so the match
        # made here is carried through instead of being re-derived downstream.
        # When several config groups name the head, the first target in config
        # order wins — the same first-match rule find_matched_target applies
        # to every other layer.
        matched_target = next(
            (
                target
                for target in self.target_scheme_map
                if check_equal_or_regex_match(layer_name=layer_name, targets=[target])
            ),
            None,
        )
        if matched_target is None:
            return None
        weights = self.target_scheme_map[matched_target].get("weights")
        if (
            weights is not None
            and weights.block_structure
            and not _lm_head_supports_block_quant(layer, weights.block_structure[0])
        ):
            # The vocab-parallel weight loader can only shard a block
            # weight_scale when every TP rank's vocab slice aligns to block_n.
            raise NotImplementedError(
                "Block-quantized lm_head requires unpadded vocab shards aligned "
                "to the weight block size; otherwise use channel or tensor "
                "weight scales for the head."
            )
        return self.get_linear_scheme(
            layer=layer, layer_name=layer_name, matched_target=matched_target
        )

    # Calibration-only QuantizationArgs fields; the loader never reads them.
    _CALIBRATION_ONLY_ARGS = frozenset({"observer", "observer_kwargs"})

    # What the loader builds for a target: the group format with its top-level
    # fallback resolved, and the args without calibration-only fields.
    def _loaded_scheme_key(self, target: str) -> tuple:
        scheme = self.target_scheme_map[target]

        def args_key(args: QuantizationArgs | None):
            if args is None:
                return None
            return args.model_dump(exclude=self._CALIBRATION_ONLY_ARGS)

        group_format = scheme.get("format")
        return (
            group_format if group_format is not None else self.quant_format,
            args_key(scheme.get("weights")),
            args_key(scheme.get("input_activations")),
        )

    def get_scheme_dict(
        self,
        layer: torch.nn.Module,
        layer_name: str | None = None,
        matched_target: str | None = None,
    ) -> dict[str, QuantizationArgs | str | None] | None:
        """
        Extract the QuantizationArgs for a given layer.

        A caller that already resolved the layer's target (e.g. via
        suffix-aware matching) passes it as ``matched_target`` to skip
        ``find_matched_target``'s stricter exact/regex lookup.

        Returns:
            dict with {
                "weights": QuantizationArgs,
                "input_activations": QuantizationArgs | None,
                "format": str | None
            } | None
        """
        return self._match_scheme_dict(
            layer.__class__.__name__, layer_name, matched_target
        )

    def _match_scheme_dict(
        self,
        module_class_name: str,
        layer_name: str | None,
        matched_target: str | None = None,
    ) -> dict[str, QuantizationArgs | str | None] | None:
        if should_ignore_layer(
            layer_name, ignore=self.ignore, fused_mapping=self.packed_modules_mapping
        ):
            return None

        # Will be empty for models with only sparsity
        if self.target_scheme_map:
            if matched_target is None:
                try:
                    matched_target = find_matched_target(
                        layer_name=layer_name,
                        module_class_name=module_class_name,
                        targets=self.target_scheme_map.keys(),
                        fused_mapping=self.packed_modules_mapping,
                        scheme_key=self._loaded_scheme_key,
                    )
                except ValueError as err:
                    if (
                        self.ignore_unmatched_layers
                        and "Unable to find matching target" in str(err)
                    ):
                        return None
                    raise

            return self.target_scheme_map[matched_target]

        return None

    def get_cache_scale(self, name: str) -> str | None:
        """
        Check whether the param name matches the format for k/v cache scales
        in compressed-tensors. If this is the case, return its equivalent
        param name expected by vLLM

        :param name: param name
        :return: matching param name for KV cache scale in vLLM
        """
        if name.endswith(".output_scale") and ".k_proj" in name:
            return name.replace(".k_proj.output_scale", ".attn.k_scale")
        if name.endswith(".output_scale") and ".v_proj" in name:
            return name.replace(".v_proj.output_scale", ".attn.v_scale")
        # If no matches, return None
        return None

    @staticmethod
    def supports_cutlass_24(
        weight_quant: QuantizationArgs | None,
        input_quant: QuantizationArgs | None,
        sparsity_scheme: SparsityCompressionConfig | None = None,
    ) -> bool:
        """
        Check if the layer is supported by the Cutlass 2:4 Kernel
        Conditions:
            - Overarching condition: Sparsity Structure is 2:4
            - Unquantized cases are supported
            - Weight only quantization is not-supported
            - Supported weight quantization strategies are TENSOR and CHANNEL
            - Supported input quantization strategies are TENSOR and TOKEN
            - Only 8 bit quantization is supported

        :return: True if the layer is supported by the Cutlass 2:4 Kernel
            False otherwise
        """
        if sparsity_scheme is None:
            return False

        is_valid_sparsity_structure: bool = (
            sparsity_scheme.sparsity_structure == SparsityStructure.TWO_FOUR.value
        )

        valid_compressors = {
            CompressionFormat.dense.value,
            CompressionFormat.sparse_24_bitmask.value,
        }

        is_valid_sparsity = (
            is_valid_sparsity_structure and sparsity_scheme.format in valid_compressors
        )

        if not is_valid_sparsity:
            return False

        # Unquantized cases are supported
        if weight_quant is None and input_quant is None:
            return True

        # Weight only quantization is not-supported
        if weight_quant is not None and input_quant is None:
            return False

        supported_weight_quant_strategies = [
            QuantizationStrategy.TENSOR.value,
            QuantizationStrategy.CHANNEL.value,
        ]

        assert weight_quant is not None
        assert input_quant is not None
        if weight_quant.strategy not in supported_weight_quant_strategies:
            return False

        supported_input_quant_strategies = [
            QuantizationStrategy.TENSOR.value,
            QuantizationStrategy.TOKEN.value,
        ]

        if input_quant.strategy not in supported_input_quant_strategies:
            return False

        return weight_quant.num_bits == input_quant.num_bits == 8


class CompressedTensorsLinearMethod(SchemeLinearMethodMixin, LinearMethodBase):
    requires_weight_loader_v2 = True

    def __init__(self, quantization_config: CompressedTensorsConfig):
        self.quantization_config = quantization_config
        self.quant_config = quantization_config

    def apply_into(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        output: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the linear into the caller-owned ``output`` (RowParallelLinear's
        ``output_tensor``). Schemes with ``apply_weights_into`` may write it
        directly; the others compute normally and copy."""
        scheme = layer.scheme
        if scheme is None:
            raise ValueError("A scheme must be defined for each layer")
        # layer.output_size, not weight.shape[0]: per-tensor / per-channel FP8
        # transpose the weight to [K, N] after loading
        rows = (x[0] if isinstance(x, tuple) else x).shape[:-1]
        expected = (*rows, layer.output_size)
        if output.shape != expected:
            raise ValueError(
                f"caller-owned linear output has shape {tuple(output.shape)}, "
                f"expected {expected}"
            )
        apply_weights_into = getattr(scheme, "apply_weights_into", None)
        if apply_weights_into is not None:
            return apply_weights_into(layer, x, output, bias=bias)
        return output.copy_(scheme.apply_weights(layer, x, bias=bias))


class CompressedTensorsFusedMoEMethod(FusedMoEMethodBase):
    def __init__(self, quantization_config: CompressedTensorsConfig):
        self.quantization_config = quantization_config
        self.quant_config = quantization_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.scheme.process_weights_after_loading(layer)

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        layer.scheme.restore_weights_before_loading(layer)

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        """
        Use the scheme associated with each layer to create
        the necessary parameters for the layer. See LinearMethodBase for param
        details
        """
        self.load_up_proj_weight_first = layer.scheme.load_up_proj_weight_first
        layer.scheme.create_weights(
            layer=layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        result = layer.scheme.create_moe_runner(layer, moe_runner_config)
        # Read by FusedMoE once the runner exists.
        self.fuse_routed_scaling_factor_in_topk = (
            layer.scheme.fuse_routed_scaling_factor_in_topk
        )
        self.runner = layer.scheme.runner
        return result

    def get_moe_runner_backend(self, layer):
        return layer.scheme.get_moe_runner_backend(layer)

    def get_triton_quant_info(self, layer: torch.nn.Module):
        return layer.scheme.get_triton_quant_info(layer)

    def get_marlin_quant_info(self, layer: torch.nn.Module):
        return layer.scheme.get_marlin_quant_info(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        """
        Use the output of create_weights and the scheme
        associated with the layer to apply the forward pass with the
        layer input.  See LinearMethodBase for param details

        """
        scheme = layer.scheme
        if scheme is None:
            raise ValueError("A scheme must be defined for each layer")
        return scheme.apply_weights(layer, dispatch_output)
