# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Humming quantization config and the checkpoint schemas it builds per layer."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import regex as re
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.base import QuantizationConfig, QuantizeMethodBase
from sglang.srt.layers.quantization.dense.linear import UnquantizedLinearMethod
from sglang.srt.layers.quantization.dense.moe import UnquantizedFusedMoEMethod

if TYPE_CHECKING:
    from sglang.srt.model_loader.auto_loader import WeightsMapper


DataType = None
BaseInputSchema = None
BaseWeightSchema = None
HummingInputSchema = None
HummingWeightSchema = None


def _lazy_import_humming() -> None:
    global DataType, BaseInputSchema, BaseWeightSchema
    global HummingInputSchema, HummingWeightSchema

    if HummingWeightSchema is not None:
        return

    try:
        # methods.py needs humming.layer; import it here to fail with the message below.
        import humming.layer  # noqa: F401
        from humming.dtypes import DataType as _DataType
        from humming.schema import BaseInputSchema as _BaseInputSchema
        from humming.schema import BaseWeightSchema as _BaseWeightSchema
        from humming.schema import HummingInputSchema as _HummingInputSchema
        from humming.schema import HummingWeightSchema as _HummingWeightSchema
    except ImportError as err:
        if isinstance(err, ModuleNotFoundError) and err.name == "humming":
            message = (
                "Humming quantization requires `humming-kernels`. "
                "Please install it to use `--quantization humming`."
            )
        else:
            message = (
                "Failed to import Humming quantization dependencies from "
                f"`humming-kernels`: {err}"
            )
        raise ImportError(message) from err

    DataType = _DataType
    BaseInputSchema = _BaseInputSchema
    BaseWeightSchema = _BaseWeightSchema
    HummingInputSchema = _HummingInputSchema
    HummingWeightSchema = _HummingWeightSchema


def compressed_tensors_get_config(config: dict[str, Any], key: str):
    assert key in ["weights", "input_activations"]
    target_group_config = None
    for group_config in config["config_groups"].values():
        if "Linear" in group_config["targets"]:
            if "weights" not in group_config:
                return None
            if key not in group_config or group_config[key] is None:
                return None
            target_group_config = group_config[key].copy()
            break

    if target_group_config is None:
        return None
    target_group_config["quant_method"] = config["quant_method"]
    if config["quant_method"] == "compressed-tensors":
        quant_format = group_config.get("format", config.get("format"))
        if quant_format is not None:
            target_group_config["format"] = quant_format
    elif config["quant_method"] == "modelopt":
        target_group_config["quant_algo"] = config["quant_algo"]
    return target_group_config


class _CheckpointWeightSchema:
    def process_loaded_weight(self, tensor: torch.Tensor, name: str) -> torch.Tensor:
        return tensor

    def get_padded_tensors_attrs(
        self,
        shape_n: int,
        shape_k: int,
        param_dtype: torch.dtype,
        num_experts: int | None = None,
        has_bias: bool = False,
        pad_n_to_multiple: int = 1,
        pad_k_to_multiple: int = 1,
        stack_size: int = 1,
    ) -> dict[str, dict[str, Any]]:
        _lazy_import_humming()
        return BaseWeightSchema.get_padded_tensors_attrs(
            self,
            shape_n=shape_n,
            shape_k=shape_k,
            param_dtype=param_dtype,
            num_experts=num_experts,
            has_bias=has_bias,
            pad_n_to_multiple=pad_n_to_multiple,
            pad_k_to_multiple=pad_k_to_multiple,
            stack_size=stack_size,
        )


class _W4AFp8CheckpointWeightSchema(_CheckpointWeightSchema):
    quant_method = "w4afp8"

    def __init__(self, group_size: int = 128):
        if (
            not isinstance(group_size, int)
            or isinstance(group_size, bool)
            or group_size <= 0
        ):
            raise ValueError(
                f"W4AFP8 group_size must be a positive integer, got {group_size!r}."
            )
        self.group_size = group_size

    def get_tensors_attrs(
        self,
        shape_n: int,
        shape_k: int,
        param_dtype: torch.dtype,
        num_experts: int | None = None,
        has_bias: bool = False,
        stack_size: int = 1,
    ) -> dict[str, dict[str, Any]]:
        if shape_k % self.group_size != 0:
            raise ValueError(
                f"W4AFP8 shape_k = {shape_k} must be divisible by group_size = "
                f"{self.group_size}. Choose a tensor-parallel configuration whose "
                "local K dimension preserves quantization groups."
            )
        if shape_k % 8 != 0:
            raise ValueError(
                f"W4AFP8 shape_k = {shape_k} must be divisible by 8 for int32 "
                "packed-weight storage."
            )

        tensors_attrs = {
            "weight": {
                "shape": (shape_n, shape_k // 2),
                "dtype": torch.int8,
                "extra_attrs": {"output_dim": 0, "input_dim": 1},
            },
            "weight_scale_inv": {
                "shape": (shape_n, shape_k // self.group_size),
                "dtype": param_dtype,
                "extra_attrs": {
                    "output_dim": 0,
                    "input_dim": 1,
                    "scale_type": "group",
                },
            },
        }
        if has_bias:
            tensors_attrs["bias"] = {
                "shape": (shape_n,),
                "dtype": param_dtype,
                "extra_attrs": {"output_dim": 0},
            }
        _lazy_import_humming()
        return BaseWeightSchema.may_add_expert_dim(tensors_attrs, num_experts)

    def convert_humming(
        self,
        tensors: dict[str, torch.Tensor],
        shape_n_stacks: list[int],
        shape_k_stacks: list[int],
        param_dtype: torch.dtype,
        num_experts: int | None = None,
    ):
        _lazy_import_humming()
        schema = HummingWeightSchema(
            b_dtype=DataType.from_str("uint4"),
            bs_dtype=DataType.from_torch_dtype(param_dtype),
            weight_scale_group_size=self.group_size,
        )
        weight = tensors["weight"].view(torch.uint8).bitwise_xor(0x88)
        output_tensors = {
            "weight": weight.contiguous().view(torch.int32),
            "weight_scale": tensors["weight_scale_inv"].to(param_dtype),
        }
        if "bias" in tensors:
            output_tensors["bias"] = tensors["bias"]
        return schema, output_tensors


class _StackedBlockFp8CheckpointWeightSchema(_CheckpointWeightSchema):
    def __init__(self, schema):
        self.schema = schema
        self.quant_method = schema.quant_method
        weight_block_size = tuple(schema.weight_block_size)
        if len(weight_block_size) != 2 or any(
            not isinstance(size, int) or isinstance(size, bool) or size <= 0
            for size in weight_block_size
        ):
            raise ValueError(
                "FP8 weight_block_size must contain two positive integers, "
                f"got {schema.weight_block_size!r}."
            )
        self.weight_block_size = weight_block_size
        self.weight_scale_key = schema.weight_scale_key

    def get_tensors_attrs(
        self,
        shape_n: int,
        shape_k: int,
        param_dtype: torch.dtype,
        num_experts: int | None = None,
        has_bias: bool = False,
        stack_size: int = 1,
    ) -> dict[str, dict[str, Any]]:
        tensors_attrs = self.schema.get_tensors_attrs(
            shape_n=shape_n,
            shape_k=shape_k,
            param_dtype=param_dtype,
            num_experts=num_experts,
            has_bias=has_bias,
            stack_size=stack_size,
        )
        block_n, block_k = self.weight_block_size
        scale_shape = (math.ceil(shape_n / block_n), math.ceil(shape_k / block_k))
        if num_experts:
            scale_shape = (num_experts,) + scale_shape
        tensors_attrs[self.weight_scale_key]["shape"] = scale_shape
        return tensors_attrs

    def get_stacked_tensors_attrs(
        self,
        shape_n_stacks: list[int],
        shape_k: int,
        param_dtype: torch.dtype,
        has_bias: bool = False,
    ) -> dict[str, dict[str, Any]]:
        tensors_attrs = self.get_tensors_attrs(
            shape_n=sum(shape_n_stacks),
            shape_k=shape_k,
            param_dtype=param_dtype,
            has_bias=has_bias,
            stack_size=len(shape_n_stacks),
        )
        block_n, block_k = self.weight_block_size
        tensors_attrs[self.weight_scale_key]["shape"] = (
            sum(math.ceil(shape_n / block_n) for shape_n in shape_n_stacks),
            math.ceil(shape_k / block_k),
        )
        return tensors_attrs

    def convert_humming(
        self,
        tensors: dict[str, torch.Tensor],
        shape_n_stacks: list[int],
        shape_k_stacks: list[int],
        param_dtype: torch.dtype,
        num_experts: int | None = None,
    ):
        schema, output_tensors = self.schema.convert_humming(
            tensors=tensors,
            shape_n_stacks=shape_n_stacks,
            shape_k_stacks=shape_k_stacks,
            param_dtype=param_dtype,
            num_experts=num_experts,
        )
        if len(shape_n_stacks) == 1:
            return schema, output_tensors

        block_n, _ = self.weight_block_size
        scale_rows = [math.ceil(shape_n / block_n) for shape_n in shape_n_stacks]
        scale_stacks = tensors[self.weight_scale_key].split(scale_rows, dim=-2)
        output_tensors["weight_scale"] = (
            torch.cat(
                [
                    scale.repeat_interleave(block_n, -2)[..., :shape_n, :]
                    for scale, shape_n in zip(scale_stacks, shape_n_stacks, strict=True)
                ],
                dim=-2,
            )
            .to(param_dtype)
            .contiguous()
        )
        return schema, output_tensors


def _build_checkpoint_weight_schema(layer_config: dict[str, Any]):
    quant_method = layer_config.get("quant_method")
    if quant_method is None:
        return None
    if quant_method == "w4afp8":
        return _W4AFp8CheckpointWeightSchema(
            group_size=layer_config.get("group_size", 128)
        )

    schema = BaseWeightSchema.from_config(layer_config)
    if quant_method == "fp8" and getattr(schema, "weight_block_size", None):
        return _StackedBlockFp8CheckpointWeightSchema(schema)
    return schema


class HummingConfig(QuantizationConfig):
    packed_modules_mapping: dict[str, list[str]] = {}

    def __init__(self, full_config: dict[str, Any] | None = None):
        _lazy_import_humming()
        self.full_config: dict[str, Any] = full_config or {}
        self._w4afp8_config = None
        if self.full_config.get("quant_method") == "w4afp8":
            from sglang.srt.layers.quantization.fp8.w4afp8 import W4AFp8Config

            self._w4afp8_config = W4AFp8Config.from_config(self.full_config)
            # W4AFp8Config.from_config() hardcodes group_size and
            # weight_block_size; carry the declared values (including an
            # explicit null) instead of silently quantizing with the defaults.
            # Unsupported values are rejected by checkpoint schema validation.
            if "group_size" in self.full_config:
                self._w4afp8_config.group_size = self.full_config["group_size"]
            if "weight_block_size" in self.full_config:
                self._w4afp8_config.weight_block_size = self.full_config[
                    "weight_block_size"
                ]
        # DeepSeek's MLA weight post-processing reads the dense FP8 block size
        # from the model-level quantization config before per-layer Humming
        # post-processing runs. Keep that checkpoint metadata available here
        # as well as on HummingLayerQuantizationConfig.
        self.weight_block_size = (
            self._w4afp8_config.weight_block_size
            if self._w4afp8_config is not None
            else self.full_config.get("weight_block_size")
        )
        self.is_fp4_experts: bool = False

    @classmethod
    def get_name(cls) -> str:
        return "humming"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> HummingConfig:
        return cls(full_config=config)

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant) -> str | None:
        if hf_quant_cfg.get("quant_method") == "mxfp4":
            # NOTE: gpt-oss has a special weight loading logic, so we don't support it now.
            # TODO: integrate humming kernels to mxfp4.py
            return None
        return "humming" if user_quant == "humming" else None

    def apply_weight_name_mapper(self, hf_to_sglang_mapper: WeightsMapper):
        self.hf_to_sglang_mapper = hf_to_sglang_mapper

    def is_layer_skipped(self, config: dict[str, Any], prefix: str):
        keys = ["ignored_layers", "ignore", "modules_to_not_convert"]
        ignored_layers = self.get_from_keys_or(config, keys, []) or []
        if hasattr(self, "hf_to_sglang_mapper"):
            ignored_layers = self.hf_to_sglang_mapper.apply_list(ignored_layers)

        for entry in ignored_layers:
            if isinstance(entry, str) and entry.startswith("re:"):
                if re.match(entry[3:], prefix):
                    return True
            elif entry in prefix:
                return True

        if "lm_head" in prefix:
            return True

        for regex in config.get("dynamic", {}):
            if regex[:1] != "-":
                continue
            if re.match(regex[2:], prefix):
                return True

        return False

    def get_layer_weight_schema(self, config: dict[str, Any], prefix: str):
        if self.is_layer_skipped(config, prefix):
            return None

        if "config_groups" in config:
            group_config = compressed_tensors_get_config(config, "weights")
            if group_config is None:
                return None
            config = group_config

        layer_config = config
        layer_dynamic = config.get("dynamic", {})
        if not isinstance(layer_dynamic, dict):
            layer_dynamic = {}
        for regex, override_config in layer_dynamic.items():
            if regex[:1] != "+":
                continue
            if re.match(regex[2:], prefix):
                layer_config = config.copy()
                layer_config.update(override_config)
                break

        return _build_checkpoint_weight_schema(layer_config)

    def get_layer_input_schema(self, config: dict[str, Any], prefix: str):
        if self.is_layer_skipped(config, prefix):
            return None
        if "config_groups" in config:
            group_config = compressed_tensors_get_config(config, "input_activations")
            if group_config is None and config["quant_method"] == "modelopt":
                group_config = compressed_tensors_get_config(config, "weights")
            if group_config is None:
                return None
            config = group_config

        if (
            config.get("quant_method") == "modelopt"
            and config["quant_algo"].lower() != "nvfp4"
        ):
            return None
        if config.get("quant_method", None) in BaseInputSchema.INPUT_SCHEMA_MAP:
            return BaseInputSchema.from_config(config)
        return None

    def get_checkpoint_configs_for_layer(
        self, layer_type: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self._w4afp8_config is None:
            return self.full_config, self.full_config

        activation_scheme = (
            self._w4afp8_config.moe_activation_scheme
            if layer_type == "moe"
            else self._w4afp8_config.linear_activation_scheme
        )
        fp8_config = {
            "quant_method": "fp8",
            "activation_scheme": activation_scheme,
            "weight_block_size": self._w4afp8_config.weight_block_size,
            "ignored_layers": self._w4afp8_config.ignored_layers,
        }
        weight_config = (
            {
                "quant_method": "w4afp8",
                "group_size": self._w4afp8_config.group_size,
            }
            if layer_type == "moe"
            else fp8_config
        )
        return weight_config, fp8_config

    def get_quant_config_for_layer(
        self, prefix: str, layer_type: str
    ) -> HummingLayerQuantizationConfig | None:
        weight_schema: BaseWeightSchema | None = None
        force_weight_schema: HummingWeightSchema | None = None

        checkpoint_weight_config, checkpoint_input_config = (
            self.get_checkpoint_configs_for_layer(layer_type)
        )
        if checkpoint_weight_config:
            weight_schema = self.get_layer_weight_schema(
                checkpoint_weight_config, prefix
            )

        is_online_quant = False
        online_quant_config = envs.SGLANG_HUMMING_ONLINE_QUANT_CONFIG.get() or {}
        if online_quant_config and (
            not self.full_config or online_quant_config.get("force_requant", False)
        ):
            online_quant_config["quant_method"] = "humming"
            schema = self.get_layer_weight_schema(online_quant_config, prefix)
            if not self.full_config:
                weight_schema = schema
                is_online_quant = True
            else:
                force_weight_schema = schema

        if weight_schema is not None:
            input_schema = None
            force_input_schema = None

            if checkpoint_input_config:
                input_schema = self.get_layer_input_schema(
                    checkpoint_input_config, prefix
                )

            if envs.SGLANG_HUMMING_INPUT_QUANT_CONFIG.get():
                quant_config = envs.SGLANG_HUMMING_INPUT_QUANT_CONFIG.get().copy()
                quant_config["quant_method"] = "humming"
                force_input_schema = self.get_layer_input_schema(quant_config, prefix)
                if input_schema is None:
                    has_static_override = (
                        force_input_schema is not None
                        and force_input_schema.static_tensor_scale_name is not None
                    )
                    if has_static_override:
                        raise ValueError(
                            "Static Humming input quantization requires calibrated "
                            "checkpoint input scales; online weight quantization "
                            "does not provide them."
                        )
                    input_schema = force_input_schema

            if force_weight_schema is not None and force_input_schema is None:
                force_input_schema = HummingInputSchema()

            return HummingLayerQuantizationConfig(
                weight_schema=weight_schema,
                input_schema=input_schema,
                force_weight_schema=force_weight_schema,
                force_input_schema=force_input_schema,
                is_online_quant=is_online_quant,
            )
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        layer_type = "other"
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        if isinstance(layer, FusedMoE):
            layer_type = "moe"
        elif isinstance(layer, LinearBase):
            layer_type = "linear"

        if (
            isinstance(layer, FusedMoE)
            and self.full_config.get("quant_method") == "fp8"
            and self.is_fp4_experts
        ):
            from sglang.srt.layers.quantization.fp8.config import Fp8Config

            fp8_config = Fp8Config.from_config(self.full_config)
            fp8_config.is_fp4_experts = True
            return fp8_config.get_quant_method(layer, prefix)

        quant_config = self.get_quant_config_for_layer(prefix, layer_type)
        if quant_config is None:
            if isinstance(layer, FusedMoE):
                return UnquantizedFusedMoEMethod()
            elif isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
            return None

        # methods.py imports humming-kernels, which this module must not require:
        # model code imports HummingConfig for isinstance checks.
        from sglang.srt.layers.quantization.humming.methods import (
            HummingLinearMethod,
            HummingMoEMethod,
        )

        if isinstance(layer, LinearBase):
            return HummingLinearMethod(quant_config)
        elif isinstance(layer, FusedMoE):
            return HummingMoEMethod(quant_config)
        return None

    def is_linear_unquantized(self, prefix: str) -> bool:
        return self.get_quant_config_for_layer(prefix, "linear") is None


class HummingLayerQuantizationConfig(HummingConfig):
    def __init__(
        self,
        weight_schema: BaseWeightSchema,
        input_schema: BaseInputSchema | None = None,
        force_weight_schema: HummingWeightSchema | None = None,
        force_input_schema: HummingInputSchema | None = None,
        is_online_quant: bool = False,
    ):
        _lazy_import_humming()
        self.weight_schema = weight_schema
        self.weight_block_size = getattr(weight_schema, "weight_block_size", None)
        if input_schema is None:
            input_schema = HummingInputSchema()
        self.input_schema = input_schema
        self.force_weight_schema = force_weight_schema
        self.force_input_schema = force_input_schema
        self.is_online_quant = is_online_quant

    @classmethod
    def from_config(cls, config):
        _lazy_import_humming()
        weight_schema = BaseWeightSchema.from_config(config)
        return cls(weight_schema)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        raise NotImplementedError
