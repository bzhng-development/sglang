# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from: https://github.com/vllm-project/vllm/blob/ab3e80042eac24dd362408e6d63ad98768046359/vllm/model_executor/layers/quantization/gguf.py
from __future__ import annotations

import logging
import warnings
from functools import partial
from typing import TYPE_CHECKING, Any

import gguf
import torch
from gguf import GGMLQuantizationType as WeightType
from torch.nn.parameter import Parameter, UninitializedParameter

from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.layers.quantization.base import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.dense.linear import UnquantizedLinearMethod
from sglang.srt.layers.quantization.matching import is_layer_skipped_substring
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import is_cuda, is_hip, is_musa, is_npu

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_musa = is_musa()
_is_npu = is_npu()
_musa_apply_gguf_moe_weights = None

if _is_cuda:
    from sgl_kernel import moe_sum
    from sgl_kernel.quantization import (
        ggml_dequantize,
        ggml_moe_a8,
        ggml_mul_mat_a8,
        ggml_mul_mat_vec_a8,
    )

    from sglang.kernels.ops.activation.activation import gelu_and_mul, silu_and_mul
    from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec as ggml_moe_a8_vec
    from sglang.kernels.ops.moe.gguf_moe_weights import apply_gguf_moe_weights
elif _is_musa:
    from sgl_kernel import gelu_and_mul, moe_sum, silu_and_mul
    from sgl_kernel.quantization import (
        ggml_dequantize,
        ggml_moe_a8,
        ggml_moe_a8_vec,
        ggml_mul_mat_a8,
        ggml_mul_mat_vec_a8,
    )

    from sglang.kernels.ops.moe.gguf_moe_weights_aot import resolve_gguf_moe_weights

    _musa_apply_gguf_moe_weights = resolve_gguf_moe_weights("musa")

logger = logging.getLogger(__name__)


def _ordered_gguf_shard_ids(shard_ids: list) -> list:
    """Return checkpoint shards in the fused layer's logical output order."""
    if len(shard_ids) == 3 and set(shard_ids) == {"q", "k", "v"}:
        return ["q", "k", "v"]
    if all(isinstance(shard_id, int) for shard_id in shard_ids) and set(
        shard_ids
    ) == set(range(len(shard_ids))):
        return sorted(shard_ids)
    return list(shard_ids)


class GGUFConfig(QuantizationConfig):
    """Config class for GGUF."""

    def __init__(self, modules_to_not_convert: list[str] | None = None) -> None:
        super().__init__()
        if _is_hip or not (_is_cuda or _is_musa or _is_npu):
            warnings.warn(
                "Only CUDA, MUSA and NPU support GGUF quantization currently."
            )
        self.modules_to_not_convert = modules_to_not_convert or []

    def __repr__(self) -> str:
        return "GGUFConfig()"

    def get_name(self) -> str:
        return "gguf"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60 if not _is_musa else 21

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []  # no extra configs.

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> GGUFConfig:
        modules_to_not_convert = cls.get_from_keys_or(
            config, ["modules_to_not_convert"], None
        )
        return cls(modules_to_not_convert)

    def is_linear_unquantized(self, prefix: str) -> bool:
        return is_layer_skipped_substring(prefix, self.modules_to_not_convert)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        if _is_npu:
            from sglang.srt.hardware_backend.npu.quantization.gguf import (
                GGUFEmbeddingAscendMethod,
                GGUFLinearAscendMethod,
                GGUFMoEAscendMethod,
            )

        if isinstance(layer, LinearBase):
            if self.is_linear_unquantized(prefix):
                return UnquantizedLinearMethod()
            if _is_npu:
                return GGUFLinearAscendMethod(self)
            return GGUFLinearMethod(self)
        elif isinstance(layer, VocabParallelEmbedding):
            if _is_npu:
                return GGUFEmbeddingAscendMethod(self)
            return GGUFEmbeddingMethod(self)
        elif isinstance(layer, FusedMoE):
            if _is_npu:
                return GGUFMoEAscendMethod(self)
            return GGUFMoEMethod(self)
        return None


UNQUANTIZED_TYPES = {WeightType.F32, WeightType.F16, WeightType.BF16}
STANDARD_QUANT_TYPES = {
    WeightType.Q4_0,
    WeightType.Q4_1,
    WeightType.Q5_0,
    WeightType.Q5_1,
    WeightType.Q8_0,
    WeightType.Q8_1,
}
KQUANT_TYPES = {
    WeightType.Q2_K,
    WeightType.Q3_K,
    WeightType.Q4_K,
    WeightType.Q5_K,
    WeightType.Q6_K,
}
IMATRIX_QUANT_TYPES = {
    WeightType.IQ1_M,
    WeightType.IQ1_S,
    WeightType.IQ2_XXS,
    WeightType.IQ2_XS,
    WeightType.IQ2_S,
    WeightType.IQ3_XXS,
    WeightType.IQ3_S,
    WeightType.IQ4_XS,
    WeightType.IQ4_NL,
}
# TODO(Isotr0py): Currently, we don't have MMQ kernel for I-Matrix quantization.
# Consolidate DEQUANT_TYPES, MMVQ_QUANT_TYPES and MMQ_QUANT_TYPES after we add
# MMQ kernel for I-Matrix quantization.
DEQUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMVQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES


def ggml_moe_get_block_size(qweight_type: int) -> int:
    # MOE_X in the CUDA/MUSA GGUF MMQ kernels is 4. The released wheel's
    # Tensor-free metadata operator has no catch-all dispatch registration.
    return (
        (8 if _is_hip else 4)
        if qweight_type in MMQ_QUANT_TYPES and qweight_type != WeightType.Q8_1
        else 0
    )


def dequantize_gguf_weight(
    qweight: torch.Tensor, qweight_type: int, dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize a packed GGUF matrix using its inferred logical shape."""
    block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
    shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
    return ggml_dequantize(qweight, qweight_type, *shape, dtype)


def fused_mul_mat_gguf(
    x: torch.Tensor, qweight: torch.Tensor, qweight_type: int
) -> torch.Tensor:
    if qweight_type in IMATRIX_QUANT_TYPES:
        mmvq_safe = 8 if qweight.shape[0] > 5120 else 16
    else:
        mmvq_safe = 2 if qweight.shape[0] > 5120 else 6
    # HACK: when doing chunked prefill we don't generate output tokens
    # so input to logits generator is empty which causes invalid parameter
    if x.shape[0] == 0:
        return torch.empty(x.shape[0], qweight.shape[0], dtype=x.dtype, device=x.device)
    # there is no need to call any kernel for fp16/bf16
    if qweight_type in UNQUANTIZED_TYPES:
        return x @ qweight.T
    # enable MMVQ in contiguous batching with batch_size=1
    if x.shape[0] <= mmvq_safe and qweight_type in MMVQ_QUANT_TYPES:
        y = ggml_mul_mat_vec_a8(qweight, x, qweight_type, qweight.shape[0])
    # Use MMQ Kernel if it's available (standard + k-quants)
    elif qweight_type in MMQ_QUANT_TYPES:
        y = ggml_mul_mat_a8(qweight, x, qweight_type, qweight.shape[0])
    # If there is no available MMQ kernel, fallback to dequantize
    elif qweight_type in DEQUANT_TYPES:
        weight = dequantize_gguf_weight(qweight, qweight_type, x.dtype)
        y = x @ weight.T
    else:
        # Raise an error if the quantization type is not supported.
        # Might be useful if llama.cpp adds a new quantization type.
        # Wrap to GGMLQuantizationType IntEnum to make sure it's a valid type.
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")
    return y


def _padded_ggml_moe_a8(inputs, weight, *args, extra_columns, extra_bytes, mmq=None):
    # MMQ reads a full K tile, including packed scales. Pad each weight row
    # and its corresponding activation columns only for the affected projection.
    return (mmq or ggml_moe_a8)(
        torch.nn.functional.pad(inputs, (0, extra_columns)),
        torch.nn.functional.pad(weight, (0, extra_bytes)),
        *args,
    )


_GGUF_MMQ_INT32_MAX = 2**31 - 1


def _legacy_chunked_ggml_moe_a8(
    inputs,
    weight,
    sorted_ids,
    expert_ids,
    num_padded,
    quant_type,
    row,
    top_k,
    tokens,
    *,
    rows_per_call,
    extra_columns,
    extra_bytes,
):
    # Older wheels address experts with a signed 32-bit byte offset. Repack
    # slices of the output rows so each launch can reach every expert.
    if not rows_per_call:
        raise ValueError(
            "GGUF MMQ needs a kernel with 64-bit expert offsets for this row width"
        )
    if extra_columns:
        inputs = torch.nn.functional.pad(inputs, (0, extra_columns))

    def project(rows):
        packed = (
            torch.nn.functional.pad(rows, (0, extra_bytes))
            if extra_bytes
            else rows.clone(memory_format=torch.contiguous_format)
        )
        return ggml_moe_a8(
            inputs,
            packed,
            sorted_ids,
            expert_ids,
            num_padded,
            quant_type,
            rows.size(1),
            top_k,
            tokens,
        )

    if row <= rows_per_call:
        return project(weight)
    return torch.cat(
        [project(rows) for rows in weight.split(rows_per_call, dim=1)], dim=1
    )


def _select_gguf_mmq(weight: torch.Tensor, quant_type: int):
    # The MMQ loader reads WARP_SIZE_GGUF / QI weight blocks per K tile.
    if quant_type in (WeightType.Q2_K, WeightType.Q3_K):
        tile_width = 512
    elif quant_type in (WeightType.Q8_0, WeightType.Q8_1):
        tile_width = 128
    else:
        tile_width = 256
    block_width, block_bytes = gguf.GGML_QUANT_SIZES[quant_type]
    blocks, remainder = divmod(weight.size(-1), block_bytes)
    if remainder:
        raise ValueError(
            f"Packed weight rows must contain whole {WeightType(quant_type).name} blocks"
        )
    blocks_per_tile = tile_width // block_width
    pad_blocks = -blocks % blocks_per_tile
    extra_columns = pad_blocks * block_width
    extra_bytes = pad_blocks * block_bytes
    row_bytes = weight.size(-1) + extra_bytes
    # Padding compacts the uint8 weights; otherwise MMQ sees the original byte stride.
    expert_stride = weight.size(1) * row_bytes if pad_blocks else weight.stride(0)
    max_stride = _GGUF_MMQ_INT32_MAX // max(1, weight.size(0) - 1)
    mmq = None
    if expert_stride > max_stride:
        # Probe the loaded binary: an older wheel can have the same package version.
        try:
            mmq = torch.ops.sgl_kernel.ggml_moe_a8.wide_expert_offsets
        except AttributeError:
            return partial(
                _legacy_chunked_ggml_moe_a8,
                rows_per_call=max_stride // row_bytes,
                extra_columns=extra_columns,
                extra_bytes=extra_bytes,
            )
    if pad_blocks:
        return partial(
            _padded_ggml_moe_a8,
            extra_columns=extra_columns,
            extra_bytes=extra_bytes,
            mmq=mmq,
        )
    return mmq


def _empty_gguf_moe(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    return torch.zeros_like(x)


def select_gguf_moe(
    w1: torch.Tensor, w2: torch.Tensor, qweight_type: int, qweight_type2: int
):
    """Choose the local expert implementation once the packed widths are known."""
    if w2.size(-1) == 0:
        return _empty_gguf_moe
    if qweight_type in MMQ_QUANT_TYPES and qweight_type2 in MMQ_QUANT_TYPES:
        mmq_up = _select_gguf_mmq(w1, qweight_type)
        mmq_down = _select_gguf_mmq(w2, qweight_type2)
        if mmq_up or mmq_down:
            return partial(_fused_moe_gguf, mmq_up=mmq_up, mmq_down=mmq_down)
    return _fused_moe_gguf


def fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    is_gated: bool = True,
) -> torch.Tensor:
    """Apply to arbitrary packed weights. Loaded layers cache this selection."""
    return select_gguf_moe(w1, w2, qweight_type, qweight_type2)(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        qweight_type,
        qweight_type2,
        activation,
        is_gated,
    )


def _fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    is_gated: bool = True,
    *,
    mmq_up=None,
    mmq_down=None,
) -> torch.Tensor:
    def relu2(x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x).square()

    def act(x: torch.Tensor, *, routed: bool = False):
        if not is_gated:
            if activation != "relu2":
                raise ValueError(f"Unsupported ungated activation: {activation}")
            activation_fn = relu2
        elif activation == "silu":
            activation_fn = silu_and_mul
        elif activation == "gelu":
            activation_fn = gelu_and_mul
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        if routed and _is_musa and not native_musa:
            x.masked_fill_(inactive.reshape(-1, 1), 0.0)
        return activation_fn(x)

    def sum_expert_outputs(out: torch.Tensor):
        if _is_cuda:
            apply_gguf_moe_weights(out, topk_weights, topk_ids)
        elif native_musa:
            _musa_apply_gguf_moe_weights(out, topk_weights, topk_ids)
        else:
            out.masked_fill_(inactive.reshape(-1, 1), 0.0)
            valid_weights = topk_weights.masked_fill(inactive, 0.0)
            out.view(*topk_ids.shape, -1).mul_(valid_weights.unsqueeze(-1))
        moe_sum(out.view(*topk_ids.shape, -1), out_hidden_states)

    native_musa = _is_musa and _musa_apply_gguf_moe_weights is not None
    if _is_musa and not native_musa:
        inactive = topk_ids < 0
    out_hidden_states = torch.empty_like(x)
    # unless we decent expert reuse we are better off running moe_vec kernel
    if (
        qweight_type2 in MMQ_QUANT_TYPES
        and qweight_type in MMQ_QUANT_TYPES
        and x.shape[0] > 64
    ):
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]
        BLOCK_SIZE = ggml_moe_get_block_size(qweight_type)

        # Alignment reads flat IDs. Preserve logical order for strided route tensors.
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids.contiguous(), BLOCK_SIZE, E, pad_expert_ids=_is_cuda
        )
        if _is_musa and not native_musa:
            # Released MMQ kernels inspect a slack block before their bound check.
            block_starts = (
                torch.arange(expert_ids.numel(), device=expert_ids.device) * BLOCK_SIZE
            )
            expert_ids.masked_fill_(block_starts >= num_tokens_post_padded, -1)
        out = (mmq_up or ggml_moe_a8)(
            x,
            w1,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type,
            N,
            top_k,
            num_tokens,
        )
        out = act(out, routed=True)
        out = (mmq_down or ggml_moe_a8)(
            out,
            w2,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type2,
            w2.shape[1],
            1,
            num_tokens * top_k,
        )
        # TODO(FlamingoPg): maybe we can use moe_sum_reduce here?
        sum_expert_outputs(out)
    elif qweight_type2 in MMVQ_QUANT_TYPES and qweight_type in MMVQ_QUANT_TYPES:
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]

        if _is_cuda or native_musa:
            # The vector ABI reads compact int32 IDs. Normal routes keep their
            # storage; exceptional int64 routes canonicalize negative IDs.
            safe_ids = (
                topk_ids.contiguous()
                if topk_ids.dtype == torch.int32
                else topk_ids.clamp_min(-1).to(torch.int32).contiguous()
            )
        else:
            # Older vector kernels form weight addresses before checking -1.
            safe_ids = topk_ids.clamp_min(0)
        out = ggml_moe_a8_vec(x, w1, safe_ids, top_k, qweight_type, N, num_tokens)
        out = act(out, routed=True)

        out = ggml_moe_a8_vec(
            out, w2, safe_ids, 1, qweight_type2, w2.shape[1], num_tokens * top_k
        )
        sum_expert_outputs(out)
    else:
        logger.warning_once(
            "There is no support for fast MoE kernel "
            "for current quantization method. "
            "Falling back to slow implementation. "
        )
        for tok, (w, idx) in enumerate(zip(topk_weights, topk_ids)):
            inp = x[tok].reshape((1,) + x.shape[1:])
            current_hidden_state = None
            for ww, ii in zip(w, idx):
                if ii < 0:
                    continue
                expert_up = w1[ii]

                out = fused_mul_mat_gguf(inp, expert_up, qweight_type)
                out = act(out)

                expert_down = w2[ii]
                current_state = fused_mul_mat_gguf(
                    out, expert_down, qweight_type2
                ).mul_(ww)
                if current_hidden_state is None:
                    current_hidden_state = current_state
                else:
                    current_hidden_state.add_(current_state)
            if current_hidden_state is None:
                out_hidden_states[tok].zero_()
            else:
                out_hidden_states[tok] = current_hidden_state
    return out_hidden_states


def apply_gguf_embedding(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    hidden_size: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if qweight_type in UNQUANTIZED_TYPES:
        return torch.embedding(qweight, x)
    elif qweight_type in DEQUANT_TYPES:
        block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
        x_flat = x.flatten()
        assert hidden_size == qweight.shape[1] // type_size * block_size
        quant = torch.index_select(qweight, dim=0, index=x_flat)
        dequant = ggml_dequantize(
            quant, qweight_type, hidden_size, x_flat.shape[0], dtype
        )
        return dequant.view(*x.shape, hidden_size)
    else:
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")


def register_gguf_linear_weights(
    layer: torch.nn.Module,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    extra_weight_attrs: dict[str, Any],
) -> None:
    output_size_per_partition = sum(output_partition_sizes)

    tensor_shape = (output_size_per_partition, input_size_per_partition)
    qweight = GGUFUninitializedParameter(requires_grad=False)
    set_weight_attrs(
        qweight,
        {
            "input_dim": 1,
            "output_dim": 0,
            "tensor_shape": tensor_shape,
            "is_gguf_weight": True,
            "data_container": [],
            "shard_id": [],
            "shard_id_map": {},
        },
    )
    set_weight_attrs(qweight, extra_weight_attrs)
    layer.register_parameter("qweight", qweight)

    qweight_type = Parameter(
        torch.empty(len(output_partition_sizes), dtype=torch.uint8),
        requires_grad=False,
    )
    set_weight_attrs(
        qweight_type,
        {
            "is_gguf_weight_type": True,
            "weight_type": 0,
            "shard_weight_type": {},
            "ignore_warning": True,
        },
    )
    set_weight_attrs(qweight_type, extra_weight_attrs)
    layer.register_parameter("qweight_type", qweight_type)


class GGUFLinearMethod(LinearMethodBase):
    """Linear method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def __init__(self, quant_config: GGUFConfig):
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
        self.params_dtype = params_dtype
        register_gguf_linear_weights(
            layer, input_size_per_partition, output_partition_sizes, extra_weight_attrs
        )

    def process_weights_after_loading(self, layer: torch.nn.Module):
        qweight_type = layer.qweight_type.weight_type
        if not (qweight_type in UNQUANTIZED_TYPES or qweight_type in DEQUANT_TYPES):
            qweight_type = WeightType(qweight_type)
            raise ValueError(
                f"Unsupported GGUF quantization type {qweight_type} in layer {layer}."
            )
        # For MergedColumnParallelLinear and QKVParallelLinear, we need to
        # materialize the padded weight parameter for CUDA Graph compatibility.
        self._create_padded_weight_param(layer)

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Create padded weight parameter for GGUF MergedLinear layer."""
        qweight = layer.qweight
        shard_id_map = qweight.shard_id_map
        shard_id = qweight.shard_id
        if len(data_container := qweight.data_container) > 1:
            dtype = {data.dtype for data in data_container}
            assert len(dtype) == 1, ValueError(
                f"Data container has mixed dtypes: {dtype}"
            )
            dtype = next(iter(dtype))
            # concat dim0 and pad dim1
            padded_side = max(x.size(1) for x in data_container)
            concat_side = sum(x.size(0) for x in data_container)
            # Pad the quantized weights to dense tensor, and create a map
            # with the location of each shard in the padded tensor.
            padded_data = torch.zeros(
                (concat_side, padded_side), dtype=dtype, device=qweight.device
            )
            # (dim0_start, dim0_end, dim1_size)
            shard_offset_map = dict[str, tuple[int, int, int]]()
            ordered_shard_ids = _ordered_gguf_shard_ids(shard_id)
            cursor = 0
            for idx in ordered_shard_ids:
                id_in_container = shard_id_map[idx]
                start = cursor
                end = start + data_container[id_in_container].size(0)
                size = data_container[id_in_container].size(1)
                padded_data[start:end, :size] = data_container[id_in_container]
                shard_offset_map[idx] = (start, end, size)
                cursor = end
            qweight.data_container.clear()
            padded_param = Parameter(padded_data, requires_grad=False)
            set_weight_attrs(padded_param, vars(qweight))
            padded_param.shard_id = ordered_shard_ids
            set_weight_attrs(padded_param, {"shard_offset_map": shard_offset_map})
            layer.register_parameter("qweight", padded_param)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shard_id = layer.qweight.shard_id

        if shard_id:
            # dequantize shard weights respectively
            shard_id = _ordered_gguf_shard_ids(shard_id)
            qweight = layer.qweight
            result = []
            for idx in shard_id:
                start, end, offset = layer.qweight.shard_offset_map[idx]
                qweight_type = layer.qweight_type.shard_weight_type[idx]
                result.append(
                    fused_mul_mat_gguf(
                        x, qweight[start:end, :offset].contiguous(), qweight_type
                    )
                )
            out = torch.cat(result, axis=1)
        else:
            qweight = layer.qweight
            qweight_type = layer.qweight_type.weight_type
            out = fused_mul_mat_gguf(x, qweight, qweight_type)
        if bias is not None:
            out.add_(bias)
        return out


class GGUFMoEMethod(FusedMoEMethodBase):
    """MoE method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    # GGUF applies the routing weights during the final expert reduction.
    fuse_routed_scaling_factor_in_topk = True

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config
        self._run_experts = fused_moe_gguf

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        # gate up proj
        w13_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w13_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        # gate down proj
        w2_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w2_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )

        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        layer.materialize_gguf_weights()
        if isinstance(layer.w13_qweight, UninitializedParameter) or isinstance(
            layer.w2_qweight, UninitializedParameter
        ):
            return
        self._run_experts = select_gguf_moe(
            layer.w13_qweight,
            layer.w2_qweight,
            layer.w13_qweight_type.weight_type,
            layer.w2_qweight_type.weight_type,
        )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        assert self.moe_runner_config.activation == "silu", (
            "Only SiLU activation is supported."
        )

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        moe_runner_config = self.moe_runner_config

        topk_weights, topk_ids, _ = topk_output
        output = self._run_experts(
            x=x,
            w1=layer.w13_qweight,
            w2=layer.w2_qweight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            qweight_type=layer.w13_qweight_type.weight_type,
            qweight_type2=layer.w2_qweight_type.weight_type,
            activation=moe_runner_config.activation,
        )
        return StandardCombineInput(hidden_states=output)


class GGUFEmbeddingMethod(GGUFLinearMethod):
    """Embedding method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    supports_embedding = True

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        qweight = layer.qweight
        qweight_type = layer.qweight_type.weight_type
        hidden_size = qweight.tensor_shape[1]

        return apply_gguf_embedding(
            x, qweight, qweight_type, hidden_size, dtype=self.params_dtype
        )


class GGUFUninitializedParameter(UninitializedParameter):
    cls_to_become = Parameter
    data_container: list[torch.Tensor]
