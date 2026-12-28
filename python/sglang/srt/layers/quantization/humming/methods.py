# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Humming linear and MoE methods. Importing this module requires humming-kernels."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from humming.layer import HummingMethod
from humming.schema import HummingWeightSchema

from sglang.srt.environ import envs
from sglang.srt.layers.moe import (
    MoeRunner,
    MoeRunnerBackend,
    MoeRunnerConfig,
    get_moe_runner_backend,
)
from sglang.srt.layers.parameter import (
    BasevLLMParameter,
    BlockQuantScaleParameter,
    ChannelQuantScaleParameter,
    GroupQuantScaleParameter,
    ModelWeightParameter,
    PackedvLLMParameter,
    PerTensorScaleParameter,
    RowvLLMParameter,
)
from sglang.srt.layers.quantization.base import FusedMoEMethodBase, LinearMethodBase
from sglang.srt.layers.quantization.dense.linear import UnquantizedLinearMethod
from sglang.srt.layers.quantization.humming.config import (
    HummingLayerQuantizationConfig,
    _StackedBlockFp8CheckpointWeightSchema,
)
from sglang.srt.layers.quantization.humming.dispatch import (
    configure_humming_deepep_dispatch,
    make_humming_deepep_input_schema,
)
from sglang.srt.layers.utils.common import set_weight_attrs

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput


def _expand_tensor_scale_attrs(tensors_attrs, stack_size, num_experts=None):
    # Native Humming schemas describe runtime scalars. Keep one checkpoint scale
    # per logical shard until convert_humming merges the loaded tensors.
    for attrs in tensors_attrs.values():
        scale_type = attrs.get("extra_attrs", {}).get("scale_type")
        if scale_type not in ("tensor", "input_scale"):
            continue
        shape = (stack_size,)
        if num_experts is not None:
            shape = (num_experts, stack_size) if stack_size > 1 else (num_experts,)
        attrs["shape"] = shape


def _convert_humming_tensors(
    weight_schema,
    input_schema,
    tensors,
    shape_n_stacks,
    shape_k_stacks,
    param_dtype,
    num_experts=None,
    force_weight_schema=None,
    force_input_schema=None,
):
    conversion_args = {
        "shape_n_stacks": shape_n_stacks,
        "shape_k_stacks": shape_k_stacks,
        "param_dtype": param_dtype,
        "num_experts": num_experts,
    }
    input_tensor_attrs = input_schema.get_tensors_attrs(
        shape_k=sum(shape_k_stacks),
        param_dtype=param_dtype,
        num_experts=num_experts,
        stack_size=max(len(shape_n_stacks), len(shape_k_stacks)),
    )
    input_schema, input_tensors = input_schema.convert_humming(
        tensors=tensors.copy(), **conversion_args
    )
    weight_tensors = {
        name: tensor
        for name, tensor in tensors.items()
        if name not in input_tensor_attrs
    }
    weight_schema, weight_tensors = weight_schema.convert_humming(
        tensors=weight_tensors, **conversion_args
    )

    if force_weight_schema is not None and weight_schema != force_weight_schema:
        bias = weight_tensors.get("bias")
        weight_tensors = weight_schema.requant_tensors(
            tensors=weight_tensors,
            target_weight_schema=force_weight_schema,
            param_dtype=param_dtype,
        )
        if bias is not None:
            weight_tensors["bias"] = bias
        weight_schema = force_weight_schema

    if force_input_schema is not None:
        static_scale_name = force_input_schema.static_tensor_scale_name
        if static_scale_name is None:
            input_tensors = {}
        else:
            has_matching_scale = (
                static_scale_name in input_tensors
                and input_schema.a_dtype == force_input_schema.a_dtype
                and input_schema.input_quant_mode == force_input_schema.input_quant_mode
            )
            if not has_matching_scale:
                raise ValueError(
                    "Static Humming input quantization requires checkpoint scales "
                    "calibrated for the requested activation dtype and quantization mode."
                )
        input_schema = force_input_schema

    return weight_schema, input_schema, weight_tensors | input_tensors


def _replace_humming_parameters(layer, tensors, sublayer_name=""):
    prefix = f"{sublayer_name}_" if sublayer_name else ""
    for name, _ in list(layer.named_parameters(recurse=False)):
        if name.startswith(prefix):
            delattr(layer, name)
    for name, tensor in tensors.items():
        setattr(layer, prefix + name, torch.nn.Parameter(tensor, requires_grad=False))


def prepare_param(tensor, name, extra_attrs):
    extra_attrs = extra_attrs.copy()
    scale_type = extra_attrs.pop("scale_type", None)
    param_cls_name_map = {
        "block": BlockQuantScaleParameter,
        "tensor": PerTensorScaleParameter,
        "group": GroupQuantScaleParameter,
        "channel": ChannelQuantScaleParameter,
        "input_scale": PerTensorScaleParameter,
    }

    param_cls: type[BasevLLMParameter]
    if "packed_dim" in extra_attrs:
        param_cls = PackedvLLMParameter
    elif scale_type in param_cls_name_map:
        param_cls = param_cls_name_map[scale_type]
    elif "output_dim" in extra_attrs and "input_dim" in extra_attrs:
        param_cls = ModelWeightParameter
    elif "input_dim" in extra_attrs:
        param_cls = RowvLLMParameter
    elif "output_dim" in extra_attrs:
        param_cls = ChannelQuantScaleParameter
    else:
        param_cls = BasevLLMParameter

    kwargs_keys = [
        "input_dim",
        "output_dim",
        "packed_dim",
        "packed_factor",
        "weight_loader",
    ]
    cls_kwargs = {}
    for key in extra_attrs.copy():
        if key in kwargs_keys:
            cls_kwargs[key] = extra_attrs.pop(key)

    param = param_cls(data=tensor, **cls_kwargs)
    set_weight_attrs(param, extra_attrs)

    param.param_name = name
    param.ignore_warning = True
    if scale_type in ["tensor", "input_scale"]:
        param.needs_scalar_to_array = True

    return param


def prepare_moe_param(tensor, name, extra_attrs):
    param = torch.nn.Parameter(tensor, requires_grad=False)
    if "scale_type" in extra_attrs:
        scale_type = extra_attrs["scale_type"]
        extra_attrs["quant_method"] = (
            "tensor" if scale_type == "input_scale" else scale_type
        )
        extra_attrs["is_humming_input_scale"] = scale_type == "input_scale"

    if "input_dim" in extra_attrs and "output_dim" in extra_attrs:
        input_dim = extra_attrs["input_dim"]
        output_dim = extra_attrs["output_dim"]
        extra_attrs["is_transposed"] = input_dim < output_dim

    set_weight_attrs(param, extra_attrs)
    param.param_name = name
    return param


def _validate_block_fp8_partition_shape(
    layer: torch.nn.Module,
    weight_schema,
    input_size: int,
    output_size: int,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    skip_block_quant_check: bool = False,
) -> None:
    if skip_block_quant_check or not isinstance(
        weight_schema, _StackedBlockFp8CheckpointWeightSchema
    ):
        return

    from sglang.srt.layers.quantization.ops.fp8_linear import validate_fp8_block_shape

    validate_fp8_block_shape(
        layer=layer,
        input_size=input_size,
        output_size=output_size,
        input_size_per_partition=input_size_per_partition,
        output_partition_sizes=output_partition_sizes,
        block_size=list(weight_schema.weight_block_size),
    )


class HummingLinearMethod(LinearMethodBase):
    requires_weight_loader_v2 = True

    def __init__(self, quant_config: HummingLayerQuantizationConfig):
        self.quant_config = quant_config
        self.weight_schema = quant_config.weight_schema
        self.input_schema = quant_config.input_schema
        self.force_weight_schema = quant_config.force_weight_schema
        self.force_input_schema = quant_config.force_input_schema
        self.is_online_quant = self.quant_config.is_online_quant

    def prepare_weight_loader(self, layer: torch.nn.Module, weight_loader: Callable):
        def new_weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            shard_id: str | int | None = None,
        ):
            name = param.param_name
            float_dtypes = [torch.float16, torch.bfloat16, torch.float32]
            is_unquantized = name == "weight" and loaded_weight.dtype in float_dtypes
            if is_unquantized and self.is_online_quant:
                # online quant (fp16/bf16 -> quant_type)
                assert isinstance(self.weight_schema, HummingWeightSchema)
                if self.weight_schema.hadamard_block_size > 1:
                    # Hadamard runs before Humming moves checkpoint weights to CUDA.
                    quant_device = (
                        param.device if param.is_cuda else torch.device("cuda")
                    )
                    loaded_weight = loaded_weight.to(device=quant_device)
                tensors = self.weight_schema.quant_tensor(
                    tensor=loaded_weight,
                    schema=self.weight_schema,
                    param_dtype=layer.param_dtype,
                )
                for key, tensor in tensors.items():
                    param = getattr(layer, key)
                    param.weight_loader(param, tensor, shard_id)

                return None
            elif is_unquantized and not self.is_online_quant:
                # fallback to unquantized linear
                # some model skip some layer when quantizing model, but
                # don't mark the layer as unquantized.
                if not layer.is_fallback:
                    layer.is_fallback = True
                    for name, _ in list(layer.named_parameters()):
                        if name != "bias":
                            delattr(layer, name)
                    delattr(layer, "locks")
                    self.__class__ = UnquantizedLinearMethod  # type: ignore
                    tensor = torch.empty(
                        (
                            layer.output_partition_sizes_sum,
                            layer.input_size_per_partition,
                        ),
                        dtype=layer.param_dtype,
                        device=param.device,
                    )
                    extra_weight_attrs = layer.extra_weight_attrs.copy()
                    orig_weight_loader = extra_weight_attrs.pop("weight_loader")
                    layer.weight = ModelWeightParameter(
                        data=tensor,
                        input_dim=1,
                        output_dim=0,
                        weight_loader=orig_weight_loader,
                    )
                    set_weight_attrs(layer.weight, extra_weight_attrs)

                param = layer.weight
                if shard_id is not None:
                    return layer.weight.weight_loader(param, loaded_weight, shard_id)
                return layer.weight.weight_loader(param, loaded_weight)

            # weight processing logic for specific quantization schema
            loaded_weight = self.weight_schema.process_loaded_weight(
                tensor=loaded_weight,
                name=name,
            )
            if shard_id is not None:
                return weight_loader(param, loaded_weight, shard_id)
            return weight_loader(param, loaded_weight)

        return new_weight_loader

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        skip_block_quant_check: bool = False,
        **extra_weight_attrs,
    ):
        from sglang.srt.model_loader.weight_utils import default_weight_loader

        layer.is_fallback = False
        layer.param_dtype = params_dtype
        layer.input_size = input_size
        layer.output_size = output_size
        layer.input_size_per_partition = input_size_per_partition
        layer.output_partition_sizes_sum = sum(output_partition_sizes)
        layer.output_partition_sizes = output_partition_sizes
        layer.extra_weight_attrs = extra_weight_attrs.copy()

        _validate_block_fp8_partition_shape(
            layer=layer,
            weight_schema=self.weight_schema,
            input_size=input_size,
            output_size=output_size,
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            skip_block_quant_check=skip_block_quant_check,
        )

        weight_loader = extra_weight_attrs.get("weight_loader", default_weight_loader)
        new_weight_loader = self.prepare_weight_loader(layer, weight_loader)
        extra_weight_attrs["weight_loader"] = new_weight_loader

        for key in ["weight_block_size", "block_structure"]:
            block_size = getattr(self.weight_schema, key, None)
            if block_size is not None:
                layer.weight_block_size = block_size

        get_stacked_tensors_attrs = getattr(
            self.weight_schema, "get_stacked_tensors_attrs", None
        )
        if get_stacked_tensors_attrs is not None:
            weight_tensor_attrs = get_stacked_tensors_attrs(
                shape_n_stacks=layer.output_partition_sizes,
                shape_k=layer.input_size_per_partition,
                param_dtype=params_dtype,
                has_bias=False,
            )
        else:
            weight_tensor_attrs = self.weight_schema.get_tensors_attrs(
                shape_n=layer.output_partition_sizes_sum,
                shape_k=layer.input_size_per_partition,
                param_dtype=params_dtype,
                stack_size=len(layer.output_partition_sizes),
            )

        input_tensor_attrs = self.input_schema.get_tensors_attrs(
            shape_k=layer.input_size_per_partition,
            param_dtype=params_dtype,
            stack_size=len(layer.output_partition_sizes),
        )

        tensors_attrs = weight_tensor_attrs | input_tensor_attrs
        _expand_tensor_scale_attrs(tensors_attrs, len(layer.output_partition_sizes))

        for name, attrs in tensors_attrs.items():
            tensor = torch.empty(attrs["shape"], dtype=attrs["dtype"])
            extra_attrs = attrs.get("extra_attrs", {}).copy()
            extra_attrs.update(extra_weight_attrs)
            param = prepare_param(tensor, name, extra_attrs)
            setattr(layer, name, param)

        locks = torch.zeros(1024, dtype=torch.int32)
        layer.register_buffer("locks", locks)

        if not hasattr(layer, "weight"):
            param = prepare_param(torch.tensor(0), "weight", extra_weight_attrs)
            layer.weight = param

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.is_fallback:
            return None

        tensors = {
            name: param.data for name, param in layer.named_parameters(recurse=False)
        }
        self.weight_schema, self.input_schema, tensors = _convert_humming_tensors(
            weight_schema=self.weight_schema,
            input_schema=self.input_schema,
            tensors=tensors,
            shape_n_stacks=layer.output_partition_sizes,
            shape_k_stacks=[layer.input_size_per_partition],
            param_dtype=layer.param_dtype,
            force_weight_schema=self.force_weight_schema,
            force_input_schema=self.force_input_schema,
        )

        # prepare layer config from humming kernel
        HummingMethod.prepare_layer_meta(
            layer=layer,
            shape_n=layer.output_partition_sizes_sum,
            shape_k=layer.input_size_per_partition,
            weight_schema=self.weight_schema,
            input_schema=self.input_schema,
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            has_bias=layer.with_bias,
            torch_dtype=layer.param_dtype,
            tensors=tensors,
        )
        _replace_humming_parameters(layer, tensors)

        # preprocess weight for inference
        HummingMethod.transform_humming_layer(layer)

        # compute_config: kernel configs that do not directly affect weights
        # but significantly impact kernel behavior or computation precision.
        # see https://github.com/inclusionAI/humming/blob/main/docs/config.md
        compute_config = {
            "use_f16_accum": envs.SGLANG_HUMMING_USE_F16_ACCUM.get(),
            "gemm_type": "dense",
        }
        self.compute_config = json.dumps(compute_config)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        flatten_inputs = x.view(-1, x.size(-1))
        output = HummingMethod.forward_layer(
            layer=layer,
            inputs=flatten_inputs,
            compute_config=self.compute_config,
            hadamard_block_size=self.weight_schema.hadamard_block_size,
        )
        output = output.view(*x.shape[:-1], output.size(-1))
        return output


class HummingMoEMethod(FusedMoEMethodBase):
    def __init__(self, quant_config: HummingLayerQuantizationConfig) -> None:
        self.quant_config = quant_config
        self.weight_schema = quant_config.weight_schema
        self.input_schema = quant_config.input_schema
        self.force_weight_schema = quant_config.force_weight_schema
        self.force_input_schema = quant_config.force_input_schema
        self.is_online_quant = quant_config.is_online_quant

    def prepare_weight_loader(self, layer, weight_loader):
        def new_weight_loader(
            param: torch.nn.Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int | None = None,
        ):
            name = param.param_name
            float_dtypes = [torch.float16, torch.bfloat16, torch.float32]
            is_unquantized = name == "weight" and loaded_weight.dtype in float_dtypes
            # online quant (fp16/bf16 -> quant_type)
            if is_unquantized and self.is_online_quant:
                assert isinstance(self.weight_schema, HummingWeightSchema)
                if self.weight_schema.hadamard_block_size > 1:
                    quant_device = (
                        param.device if param.is_cuda else torch.device("cuda")
                    )
                    loaded_weight = loaded_weight.to(device=quant_device)
                tensors = self.weight_schema.quant_tensor(
                    tensor=loaded_weight,
                    schema=self.weight_schema,
                    param_dtype=layer.param_dtype,
                )
                for key, tensor in tensors.items():
                    sublayer_name = "w2" if shard_id == "w2" else "w13"

                    param = getattr(layer, sublayer_name + "_" + key)
                    param.weight_loader(
                        param=param,
                        loaded_weight=tensor,
                        weight_name=shard_id + "_" + key,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )

                return None

            # weight processing logic for specific quantization schema
            loaded_weight = self.weight_schema.process_loaded_weight(
                tensor=loaded_weight,
                name=name,
            )
            if getattr(param, "is_humming_input_scale", False):
                # Preserve checkpoint w1/w3 scales until Humming normalizes them;
                # the generic input-scale loader overwrites both gate/up slots.
                weight_name = f"{shard_id}_weight_scale"
            return weight_loader(
                param,
                loaded_weight,
                weight_name,
                shard_id=shard_id,
                expert_id=expert_id,
            )

        return new_weight_loader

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
        from sglang.srt.model_loader.weight_utils import default_weight_loader

        layer.num_experts = num_experts
        layer.param_dtype = params_dtype
        layer.intermediate_size = intermediate_size_per_partition
        layer.with_bias = with_bias
        weight_loader = extra_weight_attrs.get("weight_loader", default_weight_loader)
        weight_loader = self.prepare_weight_loader(layer, weight_loader)
        extra_weight_attrs["weight_loader"] = weight_loader

        # sublayer: a layer contains multiple sets of weights for quantized GEMM
        # (e.g., weight, weight_scale, etc.).
        # The weight names of sublayer start with the prefix "{sublayer_name}_"
        layer.sublayer_configs = {
            "w13": {
                "shape_n": intermediate_size_per_partition * 2,
                "shape_k": hidden_size,
                "stack_size": 2,
                "tensors_attrs": self.weight_schema.get_padded_tensors_attrs(
                    shape_n=intermediate_size_per_partition * 2,
                    shape_k=hidden_size,
                    num_experts=num_experts,
                    param_dtype=params_dtype,
                    has_bias=with_bias,
                    stack_size=2,
                ),
            },
            "w2": {
                "shape_n": hidden_size,
                "shape_k": intermediate_size_per_partition,
                "stack_size": 1,
                "tensors_attrs": self.weight_schema.get_padded_tensors_attrs(
                    shape_n=hidden_size,
                    shape_k=intermediate_size_per_partition,
                    num_experts=num_experts,
                    param_dtype=params_dtype,
                    has_bias=with_bias,
                ),
            },
        }

        for sublayer_name, configs in layer.sublayer_configs.items():
            input_tensor_attrs = self.input_schema.get_tensors_attrs(
                shape_k=configs["shape_k"],
                param_dtype=params_dtype,
                num_experts=num_experts,
                stack_size=configs["stack_size"],
            )
            tensors_attrs = configs["tensors_attrs"] | input_tensor_attrs
            _expand_tensor_scale_attrs(
                tensors_attrs, configs["stack_size"], num_experts
            )
            for name, attrs in tensors_attrs.items():
                tensor = torch.empty(attrs["shape"], dtype=attrs["dtype"])
                param = torch.nn.Parameter(tensor, requires_grad=False)
                extra_attrs = attrs.get("extra_attrs", {}).copy()
                extra_attrs.update(extra_weight_attrs)
                param = prepare_moe_param(tensor, name, extra_attrs)
                setattr(layer, f"{sublayer_name}_{name}", param)

        locks = torch.zeros(1024, dtype=torch.int32)
        layer.register_buffer("locks", locks)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(self, "processed", False):
            return
        use_deepep_fp8_dispatch = configure_humming_deepep_dispatch(layer)
        self.weight_schemas = {}
        self.input_schemas = {}
        layer.weight_schemas = self.weight_schemas
        layer.input_schemas = self.input_schemas
        for sublayer_name, configs in layer.sublayer_configs.items():
            self._process_sublayer_after_loading(
                layer, sublayer_name, configs, use_deepep_fp8_dispatch
            )
            # Free the replaced blocks before later allocations split them and
            # strand the rest.
            torch.cuda.empty_cache()
        self.processed = True

    def _process_sublayer_after_loading(
        self,
        layer: torch.nn.Module,
        sublayer_name: str,
        configs: dict[str, Any],
        use_deepep_fp8_dispatch: bool,
    ) -> None:
        # Release old-weight references before the next sublayer.
        prefix = sublayer_name + "_"
        tensors = {
            name.removeprefix(prefix): param.data
            for name, param in layer.named_parameters(recurse=False)
            if name.startswith(prefix)
        }
        stack_size = configs["stack_size"]
        shape_n_stacks = [configs["shape_n"] // stack_size] * stack_size
        weight_schema, input_schema, tensors = _convert_humming_tensors(
            weight_schema=self.weight_schema,
            input_schema=self.input_schema,
            tensors=tensors,
            shape_n_stacks=shape_n_stacks,
            shape_k_stacks=[configs["shape_k"]],
            param_dtype=layer.param_dtype,
            num_experts=layer.num_experts,
            force_weight_schema=self.force_weight_schema,
            force_input_schema=self.force_input_schema,
        )
        self.weight_schemas[sublayer_name] = weight_schema

        if use_deepep_fp8_dispatch:
            input_schema = make_humming_deepep_input_schema(
                sublayer_name,
                configs["shape_k"],
                weight_schema=weight_schema,
                param_dtype=layer.param_dtype,
            )
            tensors.pop("input_scale", None)
            tensors.pop("input_scale_2", None)
        self.input_schemas[sublayer_name] = input_schema

        # prepare layer config from humming kernel
        HummingMethod.prepare_layer_meta(
            layer=layer,
            shape_n=configs["shape_n"],
            shape_k=configs["shape_k"],
            pad_n_to_multiple=256,
            pad_k_to_multiple=128,
            input_schema=input_schema,
            weight_schema=weight_schema,
            has_bias=layer.with_bias,
            num_experts=layer.num_experts,
            torch_dtype=layer.param_dtype,
            sublayer_name=sublayer_name,
            tensors=tensors,
        )
        _replace_humming_parameters(layer, tensors, sublayer_name)

        # preprocess weight for inference
        HummingMethod.transform_humming_layer(layer, sublayer_name=sublayer_name)

    def create_moe_runner(
        self,
        layer: torch.nn.Module,
        moe_runner_config: MoeRunnerConfig,
    ):
        moe_runner_backend = get_moe_runner_backend()
        if not (moe_runner_backend.is_auto() or moe_runner_backend.is_humming()):
            raise ValueError(
                "Humming quantization for MoE only supports "
                f"moe_runner_backend='auto' or 'humming', got "
                f"{moe_runner_backend.value!r}."
            )
        self.runner = MoeRunner(MoeRunnerBackend.HUMMING, moe_runner_config)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: DispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.humming import HummingMoeQuantInfo

        quant_info = HummingMoeQuantInfo(layer=layer)
        return self.runner.run(dispatch_output, quant_info)
