# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://raw.githubusercontent.com/vllm-project/vllm/v0.5.5/vllm/model_executor/layers/quantization/base_config.py
"""Base classes for quantization configs, methods and schemes."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner import MoeRunner, MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.base import MoeQuantInfo
    from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
    from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput
    from sglang.srt.layers.moe.utils import MoeRunnerBackendLike, RoutingMethodType
    from sglang.srt.model_loader.auto_loader import WeightsMapper


class QuantizeMethodBase(ABC):
    """Base class for different quantized methods."""

    # Parameters only implement load_{column,row,merged_column,qkv}_weight.
    requires_weight_loader_v2: bool = False
    supports_embedding: bool = False

    def create_weights(
        self, layer: nn.Module, *weight_args: Any, **extra_weight_attrs: Any
    ) -> None:
        """Create the layer's weights and set them as attributes of the layer."""
        raise NotImplementedError

    @abstractmethod
    def apply(self, layer: nn.Module, *args: Any, **kwargs: Any) -> Any:
        """Apply the layer's weights, which ``create_weights`` made, to the input."""
        raise NotImplementedError

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Process the loaded weights, for example transpose them for the kernel."""
        return

    def restore_weights_before_loading(self, layer: nn.Module) -> None:
        """Undo an in-place repack so checkpoint-format weights can be loaded again.

        Needed only when ``process_weights_after_loading`` changes parameter shapes.
        """
        return


class LinearMethodBase(QuantizeMethodBase):
    """Base class for different (maybe quantized) linear methods."""

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        """Create the weights of a linear layer.

        ``output_partition_sizes`` holds the output size of each logical weight on
        this rank, for example the Wq, Wk and Wv widths of a QKV linear. The sizes
        without ``partition`` in the name are totals across all ranks.
        """
        raise NotImplementedError

    @abstractmethod
    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError


class BaseLinearScheme(ABC):
    """Weight creation and forward pass of one linear quantization scheme."""

    # Set on the scheme when other schemes of the same linear method use the v1 loader.
    requires_weight_loader_v2: bool = False

    @abstractmethod
    def create_weights(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def process_weights_after_loading(self, layer: nn.Module) -> None:
        raise NotImplementedError

    def restore_weights_before_loading(self, layer: nn.Module) -> None:
        return

    @abstractmethod
    def apply_weights(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError


class BaseMoEScheme(ABC):
    """Weight creation and forward pass of one MoE quantization scheme."""

    runner: MoeRunner | None = None
    load_up_proj_weight_first: bool = False
    fuse_routed_scaling_factor_in_topk: bool = False

    def get_moe_runner_backend(self, layer: nn.Module) -> MoeRunnerBackendLike | None:
        """Return the runner contract, or None for a direct standard/local-ID kernel."""
        return self.runner.runner_backend if self.runner is not None else None

    @abstractmethod
    def create_weights(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError

    @abstractmethod
    def process_weights_after_loading(self, layer: nn.Module) -> None:
        raise NotImplementedError

    def restore_weights_before_loading(self, layer: nn.Module) -> None:
        return


class SchemeLinearMethodMixin:
    """Linear methods whose quantization scheme is attached to ``layer.scheme``."""

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.scheme.create_weights(
            layer=layer,
            input_size=input_size,
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            output_size=output_size,
            params_dtype=params_dtype,
            weight_loader=weight_loader,
        )

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        layer.scheme.process_weights_after_loading(layer)

    def restore_weights_before_loading(self, layer: nn.Module) -> None:
        layer.scheme.restore_weights_before_loading(layer)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scheme = layer.scheme
        if scheme is None:
            raise ValueError("A scheme must be defined for each layer")
        return scheme.apply_weights(layer, x, bias=bias)


class FusedMoEMethodBase(QuantizeMethodBase):
    """Base class for different (maybe quantized) fused MoE methods."""

    runner: MoeRunner | None = None

    def create_weights(
        self,
        layer: nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        raise NotImplementedError

    def create_moe_runner(
        self, layer: nn.Module, moe_runner_config: MoeRunnerConfig
    ) -> None:
        raise NotImplementedError

    def get_moe_runner_backend(self, layer: nn.Module) -> MoeRunnerBackendLike | None:
        """Return the execution contract after create_moe_runner.

        None declares a direct kernel consuming standard TopK with local IDs.
        Override when apply uses a different path from the owned runner.
        """
        return self.runner.runner_backend if self.runner is not None else None

    def get_moe_routing_method_type(
        self, layer: nn.Module, requested_method: RoutingMethodType | None
    ) -> RoutingMethodType | None:
        """Return the routing policy consumed by the selected execution path."""
        return requested_method

    @abstractmethod
    def apply(self, layer: nn.Module, dispatch_output: DispatchOutput) -> CombineInput:
        raise NotImplementedError

    def get_triton_quant_info(self, layer: nn.Module) -> TritonMoeQuantInfo:
        """Describe the layer's base weights to ``invoke_fused_moe_kernel``.

        The LoRA MoE runner reads this, so it must match what ``apply()`` builds.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement get_triton_quant_info()"
        )

    def get_moe_quant_info(
        self, layer: nn.Module, runner_backend: MoeRunnerBackendLike
    ) -> MoeQuantInfo:
        if runner_backend.is_triton():
            return self.get_triton_quant_info(layer)
        raise NotImplementedError(
            f"{type(self).__name__} does not expose quant info for {runner_backend.value!r}"
        )


class QuantizationConfig(ABC):
    """Base class for quantization configs."""

    weight_block_size: list[int] | None = None
    # None means the global default applies; a config sets it to decide for
    # itself whether its MXFP8 weights are converted to block-FP8 at load.
    convert_mxfp8_to_block_fp8: bool | None = None
    # Set by the model loader from the model class's ``quantize_while_loading``: the
    # model neither reads nor rewrites its linear weights between construction and
    # ``process_weights_after_loading`` (no packing in ``__init__``, no folding or
    # absorption in ``load_weights`` / ``post_load_weights``), so a method may
    # quantize each weight as soon as it is loaded.
    model_quantize_while_loading: bool = False

    def __init__(self) -> None:
        super().__init__()
        # Models update this mapping as they initialize.
        self.packed_modules_mapping: dict[str, list[str]] = {}

    def update_packed_modules_mapping(self, mapping: dict[str, list[str]]) -> None:
        self.packed_modules_mapping = dict(mapping)

    def can_fuse_shared_expert(self) -> bool:
        """Whether shared experts can fuse into the routed-expert FusedMoE."""
        return True

    @abstractmethod
    def get_name(self) -> str:
        """Name of the quantization method."""
        raise NotImplementedError

    @abstractmethod
    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        """List of supported activation dtypes."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def get_min_capability(cls) -> int:
        """Minimum CUDA capability of the method's kernels, e.g. 80 for Ampere."""
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_config_filenames() -> list[str]:
        """List of filenames to search for in the model directory."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def from_config(cls, config: dict[str, Any]) -> QuantizationConfig:
        """Create a config class from the model's quantization config."""
        raise NotImplementedError

    # TODO: remove both override hooks once checkpoint metadata resolves the method.
    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg: dict[str, Any], user_quant: str | None
    ) -> str | None:
        """Return the method to use instead of ``user_quant`` for this checkpoint."""
        return None

    @classmethod
    def _modelopt_override_quantization_method(
        cls, hf_quant_config: dict[str, Any] | None, user_quant: str | None
    ) -> str | None:
        """Shared ModelOpt quantization method override logic."""
        if hf_quant_config is None:
            return None

        from sglang.srt.configs.model_config import REQUANTIZATION_METHODS
        from sglang.srt.layers.modelopt_utils import canonicalize_modelopt_quant_algo

        # If the user explicitly requested an online requantization (e.g.
        # quark_mxfp4 on top of an NVFP4 checkpoint), do not override it back
        # to the source format.
        if user_quant == "nvfp4_online" or user_quant in REQUANTIZATION_METHODS:
            return None

        # Check if this is a ModelOpt config
        quant_algo = hf_quant_config.get("quant_algo", "").upper()

        # If user specified generic "modelopt", auto-detect the specific method
        if user_quant == "modelopt":
            canonical_method = canonicalize_modelopt_quant_algo(quant_algo)
            if canonical_method is not None:
                return canonical_method

        # The hf_quant_config may be a parsed quant config, so we need to check the
        # quant_method.
        quant_method = hf_quant_config.get("quant_method", "")
        if quant_method in ("modelopt_fp8", "modelopt_fp4"):
            return quant_method

        return None

    @staticmethod
    def get_from_keys(config: dict[str, Any], keys: list[str]) -> Any:
        """Get a value from the model's quantization config."""
        for key in keys:
            if key in config:
                return config[key]
        raise ValueError(
            f"Cannot find any of {keys} in the model's quantization config."
        )

    @staticmethod
    def get_from_keys_or(config: dict[str, Any], keys: list[str], default: Any) -> Any:
        """Get an optional value from the model's quantization config."""
        for key in keys:
            if key in config:
                return config[key]
        return default

    @abstractmethod
    def get_quant_method(
        self, layer: nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        """Get the quantize method for the layer, or None if it has none.

        ``prefix`` is the full name of the layer in the state dict.
        """
        raise NotImplementedError

    # TODO: return False here once every config that skips linears overrides this.
    def is_linear_unquantized(self, prefix: str) -> bool:
        """Whether a linear layer at ``prefix`` keeps its checkpoint precision.

        A query for deciding module layouts before layers are built, so an
        override must not register ``prefix`` as a quantized layer.
        """
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        return isinstance(
            self.get_quant_method(LinearBase(1, 1), prefix=prefix),
            UnquantizedLinearMethod,
        )

    def apply_weight_name_mapper(  # noqa: B027
        self, hf_to_sglang_mapper: WeightsMapper
    ) -> None:
        """Rename the modules this config refers to from the HF to the SGLang layout."""
        return


class CopyNumelCounter(TorchDispatchMode):
    """Count the elements written with ``copy_``.

    Tracks weight loading where the target may be transformed (such as with
    ``narrow``) before the copy.
    """

    # Adapted from https://github.com/vllm-project/vllm/pull/31914

    def __init__(self) -> None:
        super().__init__()
        self.copied_numel: int = 0

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        out = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.copy_.default:
            self.copied_numel += args[0].numel()
        return out


def uses_weight_loader_v2(
    method: QuantizeMethodBase, scheme: BaseLinearScheme | None = None
) -> bool:
    return method.requires_weight_loader_v2 or (
        scheme is not None and scheme.requires_weight_loader_v2
    )


# TODO: remove once every embedding method sets ``supports_embedding``.
def method_has_implemented_embedding(method_class: type[QuantizeMethodBase]) -> bool:
    """Whether the class overrides ``embedding`` from the base implementation."""
    base_embedding = inspect.getattr_static(QuantizeMethodBase, "embedding", None)
    class_embedding = inspect.getattr_static(method_class, "embedding", None)

    return class_embedding is not None and class_embedding is not base_embedding
