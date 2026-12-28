# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/modelopt.py
"""ModelOpt NVFP4 checkpoints, and load-time NVFP4 conversion of MoE experts."""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch.nn.parameter import Parameter

from sglang.srt.environ import envs
from sglang.srt.layers.parameter import ModelWeightParameter, RowvLLMParameter
from sglang.srt.layers.quantization.base import LinearMethodBase, QuantizeMethodBase
from sglang.srt.layers.quantization.dense.linear import UnquantizedLinearMethod
from sglang.srt.layers.quantization.fp8.config import Fp8Config
from sglang.srt.layers.quantization.fp8.linear import Fp8LinearMethod
from sglang.srt.layers.quantization.fp8.moe import Fp8MoEMethod
from sglang.srt.layers.quantization.fp8.row import is_row_fp8_checkpoint
from sglang.srt.layers.quantization.marlin.fp4 import (
    apply_fp4_marlin_linear,
    prepare_nvfp4_layer_for_marlin,
)
from sglang.srt.layers.quantization.modelopt.config import (
    ModelOptQuantConfig,
    _excludes_shared_expert_body,
    _make_per_tensor_scale_parameter,
    env_fp4_ignored_layers,
    normalize_ignored_layers,
    source_ignored_layers,
)
from sglang.srt.layers.quantization.modelopt.fp4_moe import ModelOptNvFp4FusedMoEMethod
from sglang.srt.layers.quantization.modelopt.online import (
    ModelOptNvFp4OnlineFusedMoEMethod,
)
from sglang.srt.layers.quantization.ops.fp4_dispatch import (
    fp4_quantize,
    get_fp4_gemm_runner_backend,
)
from sglang.srt.layers.quantization.ops.nvfp4 import (
    enable_flashinfer_fp4_gemm,
    fp4_gemm,
    pad_nvfp4_activation_for_cutlass,
    pad_nvfp4_weight,
    round_up_to_multiple,
    slice_nvfp4_output,
)
from sglang.srt.layers.quantization.ops.packing import swizzle_blockscale
from sglang.srt.layers.utils import alias_or_bind_derived_param, copy_or_rebind_param
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


class ModelOptFp4Config(ModelOptQuantConfig):
    """Supported ModelOpt FP4 paths:

    - Serialized + per-tensor FP32 activation scales: load packed NVFP4 weights
      and checkpoint-provided scales.
    - Serialized + per-token FP32 activation scales: set
      `SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=1`; use
      `flashinfer_trtllm`, `flashinfer_trtllm_routed`, or `flashinfer_cutedsl`
      v2 with no A2A or FlashInfer A2A.
    - BF16/FP16/FP8 MoE + per-tensor FP32 activation scales: quantize expert
      weights on load, keep dense weights in source precision or FP8, and use
      1.0 when the checkpoint has no NVFP4 activation scale.
    - BF16/FP16/FP8 MoE + per-token FP32 activation scales: use `nvfp4`.
    """

    needs_hf_config_for_sidecar = True

    def __init__(
        self,
        is_checkpoint_nvfp4_serialized: bool = False,
        kv_cache_quant_algo: str | None = None,
        group_size: int | None = None,
        exclude_modules: list[str] | None = None,
        packed_modules_mapping: dict[str, list[str]] | None = None,
        use_per_token_activation: bool | None = None,
        is_awq: bool = False,
        excluded_linear_fp8_config: Fp8Config | None = None,
        *,
        is_checkpoint_fp8_serialized: bool = False,
        activation_scheme: str = "dynamic",
        weight_block_size: list[int] | None = None,
    ) -> None:
        super().__init__(kv_cache_quant_algo, exclude_modules, packed_modules_mapping)
        self.is_checkpoint_nvfp4_serialized = is_checkpoint_nvfp4_serialized
        if is_checkpoint_nvfp4_serialized:
            logger.info("Detected nvfp4 checkpoint.")
        self.is_awq = is_awq
        self.group_size = group_size
        self.excluded_linear_fp8_config = excluded_linear_fp8_config
        # The FP8 methods read these when load-time conversion keeps a layer in
        # its FP8 source format.
        self.is_checkpoint_fp8_serialized = is_checkpoint_fp8_serialized
        self.activation_scheme = activation_scheme
        self.weight_block_size = weight_block_size
        self.use_mxfp8 = False
        self.is_fp4_experts = False
        self.dequant_fp4_to_fp8 = False
        if not is_checkpoint_nvfp4_serialized:
            if use_per_token_activation:
                raise ValueError(
                    "Non-serialized modelopt_fp4 uses per-tensor FP32 "
                    "activation scales. Use nvfp4 for online per-token "
                    "FP32 activation scales."
                )
            self.use_per_token_activation = False
            self.fp4_ignored_layers = normalize_ignored_layers(
                [*self.exclude_modules, *env_fp4_ignored_layers()]
            )
        else:
            self.use_per_token_activation = (
                envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.get()
                if use_per_token_activation is None
                else use_per_token_activation
            )

    @classmethod
    def get_name(cls) -> str:
        return "modelopt_fp4"

    @classmethod
    def for_online_weight_quantization(
        cls,
        packed_modules_mapping: dict[str, list[str]] | None = None,
    ) -> ModelOptFp4Config:
        """Use per-tensor FP32 activation scales for load-time MoE quantization."""
        return cls(group_size=16, packed_modules_mapping=packed_modules_mapping)

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half, torch.float8_e4m3fn]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    def can_fuse_shared_expert(self) -> bool:
        # A shared-expert body kept BF16 via exclude_modules cannot share the packed
        # FP4 FusedMoE buffers.
        return (
            not self.is_checkpoint_nvfp4_serialized
            or not _excludes_shared_expert_body(self.exclude_modules)
        )

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ModelOptFp4Config:
        if str(config.get("quant_method", "")).lower() == "fp8":
            # Convert the experts of an FP8 checkpoint while they load.
            return cls(
                group_size=16,
                exclude_modules=normalize_ignored_layers(source_ignored_layers(config)),
                packed_modules_mapping=config.get("packed_modules_mapping"),
                is_checkpoint_fp8_serialized=True,
                activation_scheme=config.get("activation_scheme", "dynamic"),
                weight_block_size=config.get("weight_block_size"),
            )

        quant_method = config.get("quant_algo")
        if quant_method is None:
            raise ValueError(
                "Cannot find 'quant_algo' in the model's quantization config."
            )

        # Derive kv_cache_quant_algo from kv_cache_scheme dict
        kv_cache_scheme = config.get("kv_cache_scheme")
        if isinstance(kv_cache_scheme, dict):
            if (
                kv_cache_scheme.get("type") == "float"
                and kv_cache_scheme.get("num_bits") == 8
            ):
                kv_cache_quant_algo = "FP8"
            else:
                kv_cache_quant_algo = "auto"
        elif isinstance(kv_cache_scheme, str):
            scheme_name = kv_cache_scheme.strip().upper()
            if scheme_name in ("FP8", "FLOAT8"):
                kv_cache_quant_algo = "FP8"
            elif scheme_name in ("FP4", "FLOAT4", "NVFP4"):
                kv_cache_quant_algo = "NVFP4"
            else:
                kv_cache_quant_algo = "auto"
        else:
            kv_cache_quant_algo = config.get("kv_cache_quant_algo") or "auto"

        group_size = config.get("group_size")
        # If group_size is not at top level, try to extract from config_groups
        if group_size is None:
            config_groups = config.get("config_groups", {})
            if config_groups:
                # Get group_size from the first group's weights config
                first_group = next(iter(config_groups.values()), {})
                weights_config = first_group.get("weights", {})
                group_size = weights_config.get("group_size")
        # NVFP4 (incl. NVFP4_AWQ) always uses group_size 16
        if group_size is None and quant_method and "NVFP4" in quant_method:
            group_size = 16

        exclude_modules = config.get(
            "ignore",
            config.get("modules_to_not_convert", config.get("exclude_modules", [])),
        )

        if quant_method not in ["FP8", "NVFP4", "NVFP4_AWQ", "W4A16_NVFP4"]:
            raise ValueError(
                "ModelOpt currently only supports: FP8, NVFP4, NVFP4_AWQ, "
                "W4A16_NVFP4 "
                "quantizations in sglang. Please check the "
                "quantization config for your model's configuration."
            )
        is_checkpoint_nvfp4_serialized = "NVFP4" in quant_method

        if group_size is None or exclude_modules is None:
            logger.warning(
                f"group_size: {group_size},"
                f"kv_cache_quant_algo: {kv_cache_quant_algo},"
                f"exclude_modules: {exclude_modules}"
            )
            raise ValueError(
                "NVFP4 quantization requires group_size and exclude_modules "
                "specified in the quantization config"
            )
        excluded_linear_fp8_config = (
            Fp8Config(is_checkpoint_fp8_serialized=False, activation_scheme="dynamic")
            if is_checkpoint_nvfp4_serialized
            and is_row_fp8_checkpoint(config.get("hf_config"))
            else None
        )
        quant_config = cls(
            is_checkpoint_nvfp4_serialized,
            kv_cache_quant_algo,
            group_size,
            exclude_modules,
            config.get("packed_modules_mapping"),
            is_awq="AWQ" in quant_method,
            use_per_token_activation=(False if quant_method == "W4A16_NVFP4" else None),
            excluded_linear_fp8_config=excluded_linear_fp8_config,
        )
        quant_config.is_w4a16 = quant_method == "W4A16_NVFP4"
        return quant_config

    def _is_row_fp8_linear(self, prefix: str) -> bool:
        # Hybrid NVFP4-MLP + per-row FP8 attention/GDN checkpoints store
        # excluded decoder projections as per-row FP8 and run them via native
        # dynamic per-channel FP8 while keeping lm_head and vision BF16.
        return (
            self.excluded_linear_fp8_config is not None
            and self._is_module_excluded(prefix)
            and (".self_attn." in prefix or ".linear_attn." in prefix)
        )

    def is_linear_unquantized(self, prefix: str) -> bool:
        if not self.is_checkpoint_nvfp4_serialized:
            # Load-time quantization applies only to MoE weights.
            return not self.is_checkpoint_fp8_serialized or self._is_module_excluded(
                prefix
            )
        return self._is_module_excluded(prefix) and not self._is_row_fp8_linear(prefix)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if not self.is_checkpoint_nvfp4_serialized:
            if isinstance(layer, LinearBase):
                if self.is_linear_unquantized(prefix):
                    return UnquantizedLinearMethod()
                return Fp8LinearMethod(self)
            if isinstance(layer, FusedMoE):
                if self._is_module_excluded(prefix):
                    return None
                if self._is_fp4_ignored(prefix):
                    if self.is_checkpoint_fp8_serialized:
                        return Fp8MoEMethod(self)
                    return None
                return ModelOptNvFp4OnlineFusedMoEMethod(self, prefix)
            return None

        if isinstance(layer, LinearBase) and self._is_row_fp8_linear(prefix):
            return Fp8LinearMethod(self.excluded_linear_fp8_config)

        return self._get_quant_method(
            layer,
            prefix,
            Linear=(
                ModelOptNvFp4A16LinearMethod
                if self.is_w4a16
                else ModelOptFp4LinearMethod
            ),
            Moe=ModelOptNvFp4FusedMoEMethod,
        )


# E2M1 code -> value, indexed by the 4-bit code (sign << 3 | magnitude).
_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


class ModelOptNvFp4EmbeddingMethod(QuantizeMethodBase):
    """NVFP4 token embedding, dequantized on gather."""

    supports_embedding = True

    def __init__(self, quant_config: ModelOptFp4Config):
        self.quant_config = quant_config
        self.params_dtype = torch.bfloat16

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.params_dtype = params_dtype
        group_size = self.quant_config.group_size
        if input_size_per_partition % group_size != 0:
            raise ValueError(
                f"NVFP4 embedding needs embedding_dim divisible by {group_size}, "
                f"got {input_size_per_partition}."
            )
        num_rows = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        weight = ModelWeightParameter(
            data=torch.empty(
                num_rows, input_size_per_partition // 2, dtype=torch.uint8
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        weight_scale = ModelWeightParameter(
            data=torch.empty(
                num_rows,
                input_size_per_partition // group_size,
                dtype=torch.float8_e4m3fn,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

        weight_scale_2 = Parameter(
            torch.empty(1, dtype=torch.float32), requires_grad=False
        )
        set_weight_attrs(
            weight_scale_2,
            {"weight_loader": lambda p, w: p.data.copy_(w.reshape(p.shape).float())},
        )
        layer.register_parameter("weight_scale_2", weight_scale_2)

        # A buffer; CUDA graph capture rejects host->device copies.
        layer.register_buffer(
            "e2m1_lut",
            torch.tensor(_E2M1_LUT, dtype=torch.float32),
            persistent=False,
        )

    def apply(self, *args, **kwargs):
        raise NotImplementedError(
            "NVFP4 embedding is gather-only. Reaching here means a tied lm_head "
            "is sharing this module; exclude the embedding from NVFP4 in the "
            "quantization recipe to serve such a checkpoint."
        )

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        index_shape = input_.shape
        flat = input_.reshape(-1)
        packed = layer.weight[flat]  # [T, H/2] uint8
        scale = layer.weight_scale[flat]  # [T, H/16] e4m3
        rows, half = packed.shape
        hidden = half * 2

        codes = packed.new_empty((rows, hidden))
        codes[:, 0::2] = packed & 0x0F
        codes[:, 1::2] = packed >> 4

        mag = layer.e2m1_lut[(codes & 0x7).long()]
        vals = torch.where(codes & 0x8 != 0, -mag, mag)

        group_size = self.quant_config.group_size
        eff = scale.float() * layer.weight_scale_2.float()
        out = vals.view(rows, hidden // group_size, group_size) * eff.unsqueeze(-1)
        return out.view(*index_shape, hidden).to(self.params_dtype)


class ModelOptFp4LinearMethod(LinearMethodBase):
    """Linear method for NVFP4.
    Supports loading NVFP4 checkpoints with the following structure:

    |Tensor Name           | datatype      |  shape      |
    |----------------------------------------------------|
    |input_scale           | torch.float32 | scalar      |
    |weight                | NVFP4(SE2M1)  | [1, X, y/2] |
    |weight_scale          | FP8-E4M3      | [X, Y]      |
    |weight_scale_2        | torch.float32 | scalar      |

    The weights are quantized per block of 16 elements.
    Args: quant_config: The ModelOpt quantization config.
    """

    requires_weight_loader_v2 = True

    def __init__(self, quant_config: ModelOptFp4Config):
        self.quant_config = quant_config
        self.quant_mode = (
            "w4a16"
            if (
                envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.get()
                and get_fp4_gemm_runner_backend().is_flashinfer_cutedsl()
            )
            else "w4a4"
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del input_size, output_size
        if not self.quant_config.is_checkpoint_nvfp4_serialized:
            raise ValueError(
                "NVFP4 quantization was selected, "
                " dynamic quantization is not supported."
            )

        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        layer.logical_widths = output_partition_sizes

        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.params_dtype = params_dtype
        layer.quant_config = self.quant_config
        if input_size_per_partition % 16 != 0:
            raise ValueError(
                "Unsupported model when in features size is not multiple of 16"
            )

        weight_dtype = (
            torch.float8_e4m3fn
            if self.quant_config.is_checkpoint_nvfp4_serialized
            else params_dtype
        )

        weight = ModelWeightParameter(
            data=torch.empty(
                # 2 fp4 data is packed in one uint8 in the input dimension
                output_size_per_partition,
                input_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        input_scale = _make_per_tensor_scale_parameter(
            (len(output_partition_sizes),),
            weight_loader=weight_loader,
            fill_value=1.0,
            needs_scalar_to_array=True,
        )
        layer.register_parameter("input_scale", input_scale)

        # NVFP4_AWQ: per-input-channel activation pre-scale baked into the weights
        # offline. Length == input_size_per_partition; shards along the input dim
        # (input_dim=0) so it splits correctly on row-parallel linears.
        if self.quant_config.is_awq:
            pre_quant_scale = RowvLLMParameter(
                data=torch.ones(input_size_per_partition, dtype=params_dtype),
                input_dim=0,
                weight_loader=weight_loader,
            )
            layer.register_parameter("pre_quant_scale", pre_quant_scale)

        weight_scale_2 = _make_per_tensor_scale_parameter(
            (len(output_partition_sizes),),
            weight_loader=weight_loader,
            needs_scalar_to_array=True,
        )
        layer.register_parameter("weight_scale_2", weight_scale_2)

        weight_scale = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // self.quant_config.group_size,
                dtype=weight_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )

        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        input_scale_2 = layer.input_scale.max().to(torch.float32)
        weight_scale_2 = layer.weight_scale_2.max().to(torch.float32)

        if self.quant_mode == "w4a16":
            from flashinfer import prepare_bf16_fp4_weights

            weight, weight_scale, alpha = prepare_bf16_fp4_weights(
                layer.weight,
                swizzle_blockscale(layer.weight_scale),
                weight_scale_2.reshape(1),
                backend=get_fp4_gemm_runner_backend().get_flashinfer_backend(),
            )
            copy_or_rebind_param(layer, "weight", weight)
            copy_or_rebind_param(layer, "weight_scale_interleaved", weight_scale)
            copy_or_rebind_param(layer, "alpha", alpha)
            return
        elif self.quant_mode != "w4a4":
            raise ValueError(f"Unsupported FP4 GEMM quant mode: {self.quant_mode}")

        # alpha / input_scale_inv stay as scalar Parameters. Aliasing them into
        # the [N_partitions] source slot breaks fused-QKV linears whose
        # downstream kernels assume scalar input scale.
        copy_or_rebind_param(
            layer, "alpha", (input_scale_2 * weight_scale_2).to(torch.float32)
        )
        copy_or_rebind_param(
            layer, "input_scale_inv", (1 / input_scale_2).to(torch.float32)
        )

        # Store original output size before any padding
        layer.output_size_per_partition = layer.weight.shape[0]

        if get_fp4_gemm_runner_backend().is_marlin():
            if self.quant_config.group_size != 16:
                raise ValueError(
                    f"NVFP4 Marlin requires group_size=16, got {self.quant_config.group_size}."
                )
            copy_or_rebind_param(layer, "input_global_scale", input_scale_2)
            copy_or_rebind_param(layer, "weight_global_scale", weight_scale_2)
            layer.quant_config = self.quant_config
            prepare_nvfp4_layer_for_marlin(layer)
            layer.weights_padding_cols = 0
            return

        if not get_platform().is_blackwell:
            raise ValueError(
                "ModelOpt NVFP4 native dense GEMM backends require SM100+. "
                "Use --fp4-gemm-backend marlin on SM80-SM90."
            )

        if get_fp4_gemm_runner_backend().is_flashinfer_trtllm():
            # FlashInfer TRTLLM FP4 GEMM requires a different weight layout.
            # FlashInfer provides nvfp4_quantize to quantize + shuffle the
            # layout but we use our own quantization so we have to call
            # shuffles ourselves.
            #
            # Alignment requirements:
            #   - shuffle_matrix_a: weight.shape[0] (N) % 32 == 0
            #   - shuffle_matrix_sf_a: scale.shape[0] (N) % 128 == 0, scale.shape[1] (K/16) % 4 == 0
            # We pad N to multiple of 128 and K/16 to multiple of 4.
            from flashinfer import shuffle_matrix_a, shuffle_matrix_sf_a

            # Pad weight N dimension to 128
            weight, _ = pad_nvfp4_weight(
                layer.weight.data, n_alignment=128, k_alignment=0
            )
            # Pad scale N dimension to match weight
            scale = layer.weight_scale
            if scale.shape[0] != weight.shape[0]:
                pad_n = weight.shape[0] - scale.shape[0]
                scale = torch.nn.functional.pad(scale, (0, 0, 0, pad_n))

            # Pad K dimension: scale K/16 must be multiple of 4
            scale_k = scale.shape[1]  # K/16
            weights_padding_cols = 0
            if scale_k % 4 != 0:
                padded_scale_k = round_up_to_multiple(scale_k, 4)
                pad_scale_k = padded_scale_k - scale_k
                # Pad scale K/16 dimension
                scale = torch.nn.functional.pad(scale, (0, pad_scale_k, 0, 0))
                # Pad weight K/2 dimension correspondingly (K/2 = K/16 * 8)
                pad_weight_k = pad_scale_k * 8
                weight = torch.nn.functional.pad(weight, (0, pad_weight_k, 0, 0))
                # Store K padding for activation padding in apply()
                weights_padding_cols = pad_weight_k

            # Shuffle for TRTLLM layout
            epilogue_tile_m = 128
            shuffled_scale_shape = scale.shape
            weight = shuffle_matrix_a(weight.view(torch.uint8), epilogue_tile_m)
            scale = (
                shuffle_matrix_sf_a(scale.view(torch.uint8), epilogue_tile_m)
                .reshape(shuffled_scale_shape)
                .view(torch.float8_e4m3fn)
            )

            alias_or_bind_derived_param(
                layer, "weight_scale", "weight_scale_interleaved", scale
            )
            copy_or_rebind_param(layer, "weight", weight)
            layer.weights_padding_cols = weights_padding_cols
            return

        # Pad weights for CUTLASS/FlashInfer kernel alignment (K and N divisible by 32)
        weight, weights_padding_cols = pad_nvfp4_weight(layer.weight.data)
        layer.weights_padding_cols = weights_padding_cols
        copy_or_rebind_param(layer, "weight", weight)

        # Pad and blockwise interleave weight_scale
        scales = layer.weight_scale
        scale_ndim = scales.ndim
        if scale_ndim == 2:
            scales = scales.unsqueeze(0)
        assert scales.ndim == 3
        B, M, K = scales.shape
        M_padded = round_up_to_multiple(M, 128)
        K_padded = round_up_to_multiple(K, 4)
        padded_scales = torch.zeros((B, M_padded, K_padded), dtype=scales.dtype)
        padded_scales[:B, :M, :K] = scales

        # Snapshot the raw (pre-swizzle) scale BEFORE alias_or_bind_derived_param
        # overwrites layer.weight_scale.data in-place via .copy_() on the broadcast
        # path. Without this, the swiglu side-channel below would read the swizzled
        # bytes when it later re-reads layer.weight_scale.
        raw_scale_snapshot = (
            (scales.squeeze(0) if scale_ndim == 2 else scales).detach().clone()
        )

        batches, rows, cols = padded_scales.shape
        assert rows % 128 == 0
        assert cols % 4 == 0
        padded_scales = padded_scales.reshape(batches, rows // 128, 4, 32, cols // 4, 4)
        padded_scales = padded_scales.permute((0, 1, 4, 3, 2, 5))
        padded_scales = padded_scales.contiguous().cuda()
        padded_scales = (
            padded_scales.reshape(M_padded, K_padded)
            if scale_ndim == 2
            else padded_scales.reshape(B, M_padded, K_padded)
        )
        alias_or_bind_derived_param(
            layer, "weight_scale", "weight_scale_interleaved", padded_scales
        )

        if getattr(layer, "_interleave_for_swiglu_fusion", False):
            from sglang.kernels.ops.gemm.nvfp4_gemm_swiglu_nvfp4_quant import (
                interleave_linear_and_gate,
                swizzle_blockscale_2d,
            )

            w = layer.weight.data
            assert weights_padding_cols == 0, (
                "_interleave_for_swiglu_fusion does not support K-padded weights; "
                f"got weights_padding_cols={weights_padding_cols}."
            )
            assert raw_scale_snapshot.shape[0] == w.shape[0], (
                "_interleave_for_swiglu_fusion requires no N-padding; "
                f"raw_scale rows={raw_scale_snapshot.shape[0]} vs weight rows={w.shape[0]}."
            )
            assert w.shape[0] % 128 == 0, (
                "_interleave_for_swiglu_fusion requires N % 128 == 0 (group_size=64 "
                f"with gate+up halves); got N={w.shape[0]}."
            )

            gate_w, up_w = w.chunk(2, dim=0)
            w_swiglu = interleave_linear_and_gate(
                torch.cat((up_w, gate_w), dim=0), group_size=64, dim=0
            )

            gate_s, up_s = raw_scale_snapshot.chunk(2, dim=0)
            w_scale_swiglu = swizzle_blockscale_2d(
                interleave_linear_and_gate(
                    torch.cat((up_s, gate_s), dim=0), group_size=64, dim=0
                )
            )

            layer.weight_swiglu_interleaved = w_swiglu
            layer.weight_scale_swiglu_interleaved = w_scale_swiglu

            # Keep the Parameter objects alive so weight reload can refill
            # them and re-run this hook; free their storage in the meantime.
            layer.weight.data = torch.empty(
                0, dtype=layer.weight.dtype, device=layer.weight.device
            )
            layer.weight_scale_interleaved.data = torch.empty(
                0,
                dtype=layer.weight_scale_interleaved.dtype,
                device=layer.weight_scale_interleaved.device,
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if get_fp4_gemm_runner_backend().is_marlin():
            if self.quant_config.is_awq:
                x = x * layer.pre_quant_scale
            return apply_fp4_marlin_linear(
                input=x,
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                weight_global_scale=layer.weight_global_scale,
                workspace=layer.workspace,
                size_n=layer.output_size_per_partition,
                size_k=layer.input_size_per_partition,
                bias=bias,
            )

        if self.quant_mode == "w4a4":
            # `_accepts_prequantized_fp4` is the explicit opt-in so an accidental
            # tuple from unrelated code can't silently bypass quantization.
            if getattr(layer, "_accepts_prequantized_fp4", False) and isinstance(
                x, tuple
            ):
                x_fp4, x_scale_interleaved = x
                x_m = x_fp4.shape[0]
                output_dtype = layer.params_dtype
            else:
                # NVFP4_AWQ: apply the per-input-channel pre_quant_scale.
                if self.quant_config.is_awq:
                    x = x * layer.pre_quant_scale
                x_fp4, x_scale_interleaved = fp4_quantize(x, layer.input_scale_inv)
                x_m, _ = x.shape
                output_dtype = x.dtype

            output_size = layer.output_size_per_partition
            w_n, _ = layer.weight.shape
            output_shape = [x_m, output_size]

            assert x_fp4.dtype == torch.uint8
            assert layer.weight.dtype == torch.uint8
            assert layer.weight_scale_interleaved.dtype == torch.float8_e4m3fn
            assert layer.alpha.dtype == torch.float32

            # Pad activations to match weight K-dimension padding
            weights_padding_cols = getattr(layer, "weights_padding_cols", 0)
            x_fp4 = pad_nvfp4_activation_for_cutlass(x_fp4, weights_padding_cols)

            w = layer.weight
            w_scale_interleaved = layer.weight_scale_interleaved
            if enable_flashinfer_fp4_gemm:
                w = layer.weight.T
                w_scale_interleaved = layer.weight_scale_interleaved.T

            out = fp4_gemm(
                x_fp4,
                w,
                x_scale_interleaved,
                w_scale_interleaved,
                layer.alpha,
                output_dtype,
                w_n,
            )

            # Slice output to remove N-dimension padding
            out = slice_nvfp4_output(out, output_size)

            if bias is not None:
                out = out + bias
            return out.view(*output_shape)
        elif self.quant_mode == "w4a16":
            if self.quant_config.is_awq:
                x = x * layer.pre_quant_scale
            out = fp4_gemm(
                x.reshape(-1, x.shape[-1]),
                layer.weight,
                None,
                layer.weight_scale_interleaved,
                layer.alpha,
                torch.bfloat16,
                layer.output_size_per_partition,
                self.quant_mode,
            )
            if bias is not None:
                out = out + bias
            return out.view(*x.shape[:-1], layer.output_size_per_partition)
        else:
            raise ValueError(f"Unsupported FP4 GEMM quant mode: {self.quant_mode}")


class ModelOptNvFp4A16LinearMethod(LinearMethodBase):
    """Linear method for ModelOpt NVFP4A16 checkpoints.

    Loads packed NVFP4 weights with fp16/bf16 activations. ModelOpt may still
    provide input_scale tensors for fused loader compatibility; they are
    consumed during loading and discarded before runtime.
    """

    requires_weight_loader_v2 = True

    def __init__(self, quant_config: ModelOptFp4Config):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        del input_size, output_size
        if not self.quant_config.is_checkpoint_nvfp4_serialized:
            raise ValueError(
                "W4A16_NVFP4 quantization was selected, "
                "dynamic quantization is not supported."
            )

        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.params_dtype = params_dtype
        layer.quant_config = self.quant_config

        if input_size_per_partition % 16 != 0:
            raise ValueError(
                "Unsupported model when input feature size is not a multiple of 16"
            )

        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)

        weight_scale_2 = _make_per_tensor_scale_parameter(
            (len(output_partition_sizes),),
            weight_loader=weight_loader,
            needs_scalar_to_array=True,
        )
        layer.register_parameter("weight_scale_2", weight_scale_2)

        weight_scale = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // self.quant_config.group_size,
                dtype=torch.float8_e4m3fn,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_scale", weight_scale)

        # Some ModelOpt checkpoints may still include input_scale entries in
        # fused-loader paths. NVFP4A16 does not use them, but registering the
        # placeholder lets the generic loader consume those tensors harmlessly.
        input_scale = _make_per_tensor_scale_parameter(
            (len(output_partition_sizes),),
            weight_loader=weight_loader,
            needs_scalar_to_array=True,
        )
        layer.register_parameter("input_scale", input_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if hasattr(layer, "input_scale"):
            del layer.input_scale

        if torch.unique(layer.weight_scale_2).numel() != 1:
            logger.warning(
                "In NVFP4A16 linear, weight_scale_2 differs across fused "
                "parallel layers. Accuracy may be degraded."
            )

        copy_or_rebind_param(
            layer,
            "weight_global_scale",
            layer.weight_scale_2.max().to(torch.float32),
        )
        del layer.weight_scale_2

        if self.quant_config.group_size != 16:
            raise ValueError(
                f"NVFP4A16 Marlin requires group_size=16, got {self.quant_config.group_size}."
            )
        layer.quant_config = self.quant_config
        prepare_nvfp4_layer_for_marlin(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return apply_fp4_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            weight_global_scale=layer.weight_global_scale,
            workspace=layer.workspace,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )
