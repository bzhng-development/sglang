"""Unquantized linear and embedding methods."""

from __future__ import annotations

import collections
import logging

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from sglang.kernels.ops.gemm.sm120_pdl_gemv import sm120_pdl_gemv
from sglang.srt.environ import envs
from sglang.srt.layers.amx_utils import (
    _amx_process_weight_after_loading,
    amx_process_weight_after_loading,
    dim_is_supported,
    dtype_is_supported,
)
from sglang.srt.layers.quantization.base import LinearMethodBase, QuantizeMethodBase
from sglang.srt.layers.quantization.dense import bf16
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_gfx95_supported,
    is_gfx115_supported,
    is_gfx1250_supported,
    is_hip,
    use_intel_amx_backend,
)
from sglang.srt.utils.aiter import use_aiter

logger = logging.getLogger(__name__)

_is_cpu_amx_available = cpu_has_amx_support()
_is_hip = is_hip()
_is_cpu = is_cpu()
_use_aiter = use_aiter()
_is_gfx95 = _is_hip and is_gfx95_supported()
_is_gfx115 = _is_hip and is_gfx115_supported()
_is_gfx1250 = is_gfx1250_supported()

# Only the row-major small-M GEMM has a gfx1250 tuning table.
_rowmajor_ok = _is_gfx95 or _is_gfx1250

if _use_aiter:
    from aiter.ops.triton.gemm_a16w16 import gemm_a16w16 as _aiter_triton_a16w16
    from aiter.tuned_gemm import tgemm

    from sglang.srt.hardware_backend.gpu.quantization.bf16_hip import (
        a16w16_into,
        prefer_hipblaslt,
    )

_use_tlx_gemm = _is_gfx95 and envs.SGLANG_USE_TLX_GEMM.get()
if _use_tlx_gemm:
    from sglang.kernels.ops.gemm import tlx as tlx_gemm

if _rowmajor_ok:
    from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
        flydsl_gemm,
        flydsl_gemm_applies,
        prepare_tiled_weight,
        rowmajor_gemm,
        rowmajor_gemm_applies,
        tiled_gemm,
        tiled_gemm_applies,
    )
    from sglang.kernels.ops.gemm.fp8w_small_m_gemm import (
        quantize_weight as quantize_fp8w_weight,
    )

# gfx1250 (Muse Spark TP8): at verify widths of 129..512 rows hipBLASLt beats the untuned
# default of aiter's tgemm on QKV [2304, 8192], attention O [8192, 1024], DFlash draft QKV
# [1280, 8192], conv [2048, 8192], gate/up [7168, 8192] and down [8192, 3584].
# At 128 rows tgemm is as fast or faster.
_GFX1250_HIPBLASLT_WEIGHTS = frozenset(
    {(2304, 8192), (8192, 1024), (1280, 8192), (2048, 8192), (7168, 8192), (8192, 3584)}
)
_GFX1250_HIPBLASLT_ROWS = range(129, 513)

# On gfx115x a weight row stride that is a multiple of 2 KiB puts the rows a skinny GEMM
# reads together on the same L2/MALL channel; one 128 B cache line of pad spreads them.
# Same rule as vLLM's cache_aliasing_pad_elems; measured on gfx1151.
_GFX115_ALIASING_ROW_BYTES = 2048
_GFX115_ROW_PAD_BYTES = 128
# Only 16-bit weights were measured; fp32 (e.g. MoE router gates) is left alone.
_GFX115_PADDED_DTYPES = (torch.bfloat16, torch.float16)
# First load logs at INFO; weight updates (e.g. every RL sync) log at DEBUG.
_gfx115_padding_logged = False


def _gfx115_row_pad_elems(*, k: int, itemsize: int) -> int:
    if (k * itemsize) % _GFX115_ALIASING_ROW_BYTES != 0:
        return 0
    return _GFX115_ROW_PAD_BYTES // itemsize


def maybe_pad_weight_for_gfx115(weight: torch.Tensor) -> torch.Tensor:
    """Return ``weight`` as a same-shape view with a non-aliasing row stride on gfx115x.

    K is the tensor's own dim 1, so a tensor-parallel row shard is judged by its
    slice, not the full checkpoint K. Non-contiguous weights, including ones
    already padded, come back unchanged, which keeps a reload from padding twice.
    """
    if not _is_gfx115:
        return weight
    if weight.dim() != 2 or not weight.is_contiguous():
        return weight
    if weight.dtype not in _GFX115_PADDED_DTYPES:
        return weight
    pad = _gfx115_row_pad_elems(k=weight.shape[1], itemsize=weight.element_size())
    if pad == 0:
        return weight
    return F.pad(weight, (0, pad))[:, :-pad]


def finalize_gfx115_weight_padding(model: torch.nn.Module) -> None:
    """Pad unquantized lm_head weights and log which linear and head shapes were padded.

    Runs on the whole model because a tied head is often the input embedding module
    itself (``lm_head = model.embed_tokens``), which its quant method cannot tell
    apart from an untied input embedding; only the model's module names show it.
    Also runs after every weight update; already-padded weights are skipped, so
    storage pointers stay stable for CUDA graphs.
    """
    if not _is_gfx115:
        return
    for head in _unquantized_lm_heads(model):
        head.weight.data = maybe_pad_weight_for_gfx115(head.weight.data)
    _log_gfx115_padding(model)


def _unquantized_lm_heads(model: torch.nn.Module):
    # Imported here to avoid an import cycle; vocab_parallel_embedding imports this module.
    from sglang.srt.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    seen = set()
    # Heads named otherwise (e.g. embed_out) are not found; that costs speed only.
    for name, module in model.named_modules(remove_duplicate=False):
        is_head = isinstance(module, ParallelLMHead) or (
            isinstance(module, VocabParallelEmbedding)
            and name.rsplit(".", 1)[-1] == "lm_head"
        )
        if (
            is_head
            and isinstance(module.quant_method, UnquantizedEmbeddingMethod)
            and id(module) not in seen
        ):
            seen.add(id(module))
            yield module


def _log_gfx115_padding(model: torch.nn.Module) -> None:
    # Imported here to avoid an import cycle through sglang.srt.layers.quantization.
    from sglang.srt.layers.linear import LinearBase

    padded, skipped = collections.Counter(), collections.Counter()
    weights = [
        m.weight
        for m in model.modules()
        if isinstance(m, LinearBase)
        and isinstance(m.quant_method, UnquantizedLinearMethod)
    ] + [head.weight for head in _unquantized_lm_heads(model)]
    for weight in weights:
        is_padded = weight.dim() == 2 and weight.stride(0) > weight.shape[1]
        (padded if is_padded else skipped)[tuple(weight.shape)] += 1
    global _gfx115_padding_logged
    log = logger.debug if _gfx115_padding_logged else logger.info
    _gfx115_padding_logged = True
    log("gfx115x weight padding: padded %s; skipped %s", dict(padded), dict(skipped))


class _UnquantizedWeightMixin:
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
        weight = Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)


class UnquantizedEmbeddingMethod(_UnquantizedWeightMixin, QuantizeMethodBase):
    """Unquantized method for embeddings."""

    supports_embedding = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # The weight still serves the embedding lookup, so pack a separate copy for the head.
        if (
            _is_cpu
            and _is_cpu_amx_available
            and layer.is_tied_lm_head
            and layer.weight.device == torch.device("cpu")
            and dtype_is_supported(layer.weight)
            and dim_is_supported(layer.weight)
        ):
            layer.packed_weight = amx_process_weight_after_loading(layer.weight.data)
            layer.use_intel_amx_backend = True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return F.linear(x, layer.weight, bias)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_, layer.weight)


class UnquantizedLinearMethod(_UnquantizedWeightMixin, LinearMethodBase):
    """Linear method without quantization."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if _is_cpu and _is_cpu_amx_available:
            _amx_process_weight_after_loading(layer, ["weight"])
        else:
            layer.weight.data = maybe_pad_weight_for_gfx115(layer.weight.data)
        # gfx950 only: the tiled launches are tuned there.
        if (
            _is_gfx95
            and bf16._gfx950_tiled_weight_shapes
            and type(layer.weight.data) is torch.Tensor
            and tuple(layer.weight.shape) in bf16._gfx950_tiled_weight_shapes
        ):
            # Remade on every weight load, from the loaded values.
            layer.small_m_tiled_weight = prepare_tiled_weight(layer.weight.data)
        layer.small_m_rowmajor = (
            _rowmajor_ok
            and type(layer.weight.data) is torch.Tensor
            and tuple(layer.weight.shape) in bf16._gfx950_rowmajor_weight_shapes
        )
        # FP8 copy (+ per-channel scales) beside the BF16 weight; remade on every weight load.
        layer.small_m_fp8_weight = (
            quantize_fp8w_weight(layer.weight.data)
            if _is_gfx95
            and envs.SGLANG_ROCM_MUSE_DENSE_FP8.get()
            and type(layer.weight.data) is torch.Tensor
            and tuple(layer.weight.shape) in bf16._gfx950_fp8w_weight_shapes
            else None
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # _skip_aiter_unquant marks deterministic mode; the TLX plan also varies with M.
        if (
            _use_tlx_gemm
            and bias is None
            and not bf16._skip_aiter_unquant
            and type(layer.weight.data) is torch.Tensor
            and tlx_gemm.mm_supported(x, layer.weight)
        ):
            return tlx_gemm.linear(x, layer.weight)
        if (
            getattr(layer, "small_m_rowmajor", False)
            and bias is None
            and rowmajor_gemm_applies(x, layer.weight)
        ):
            return rowmajor_gemm(x, layer.weight)
        tiled = getattr(layer, "small_m_tiled_weight", None)
        if tiled is not None and bias is None and tiled_gemm_applies(x, tiled):
            return tiled_gemm(x, tiled, *layer.weight.shape)
        if use_intel_amx_backend(layer):
            x_shapes = x.shape
            if len(x_shapes) == 3:
                x = x.view(-1, x.shape[-1])
            output = torch.ops.sgl_kernel.weight_packed_linear(
                x,
                layer.weight,
                bias,
                True,  # is_vnni
            )
            if len(x_shapes) == 3:
                output = output.view(x_shapes[0], x_shapes[1], -1)
            return output

        elif (
            _use_aiter
            and x.is_cuda
            and not bf16._skip_aiter_unquant
            and type(layer.weight.data) is torch.Tensor
            # AITER GEMMs only take GPU tensors; CPU inputs use F.linear below.
            and x.is_cuda
        ):
            # Per-layer opt-out of AITER GEMM dispatch.
            if getattr(layer, "skip_aiter_gemm", False):
                return F.linear(x, layer.weight, bias)
            if x.dim() == 2 and prefer_hipblaslt(x.shape[0], *layer.weight.shape):
                return F.linear(x, layer.weight, bias)
            if (
                _rowmajor_ok
                and _is_gfx1250
                and bias is None
                and flydsl_gemm_applies(x, layer.weight, x.dtype)
            ):
                return flydsl_gemm(x, layer.weight)
            if _rowmajor_ok and bf16._prefer_triton_a16w16(x, layer.weight):
                return _aiter_triton_a16w16(x, layer.weight, bias, dtype=x.dtype)
            if (
                _is_gfx1250
                and x.dim() == 2
                and x.shape[0] in _GFX1250_HIPBLASLT_ROWS
                and tuple(layer.weight.shape) in _GFX1250_HIPBLASLT_WEIGHTS
            ):
                return F.linear(x, layer.weight, bias)
            return tgemm.mm(x, layer.weight, bias, otype=x.dtype)

        elif (
            (
                bf16.get_bf16_gemm_backend().is_cutedsl()
                or bf16.get_bf16_gemm_backend().is_gemv()
            )
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and layer.weight.dtype == torch.bfloat16
            and (bias is None or bias.dtype == torch.bfloat16)
            and not layer.weight.requires_grad
            and (bias is None or not bias.requires_grad)
        ):
            if torch.compiler.is_compiling():
                # The m-dependent kernel heuristic would guard on the symbolic
                # token dim under Dynamo and recompile per shape bucket; the
                # opaque op resolves it at runtime with concrete shapes,
                # keeping the per-shape kernel choice.
                return bf16.bf16_gemm_dispatch(x, layer.weight, bias)
            return bf16._bf16_gemm_dispatch_impl(x, layer.weight, bias)

        # SM12x auto path; hopper_bf16_gemv is the opt-in gemv backend's 1-row kernel.
        if bf16._sm120_pdl_gemv_eligible(x, layer.weight, bias, layer):
            return sm120_pdl_gemv(x, layer.weight)
        if bf16._sm12x_bf16_gemv_eligible(x, layer.weight, bias):
            return bf16._sm12x_bf16_gemv(x, layer.weight, bias)
        if bias is not None:
            # RowParallelLinear holds its bias on TP rank 0 only, and FlashInfer
            # syncs each tuning call across TP ranks.
            bf16._bf16_low_m_autotune(x, layer.weight, bias)
        return F.linear(x, layer.weight, bias)

    def apply_with_addend(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        addend: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run an inference-only BF16 linear and add ``addend`` to the result.

        Only the cuBLAS route accumulates through the GEMM beta input,
        returning ``addend`` itself; the other routes add separately,
        leaving it untouched. Callers must treat it as consumed either way.
        """
        if bf16._can_accumulate_into_addend(
            weight=layer.weight, x=x, addend=addend, bias=bias
        ):
            return bf16._bf16_gemm_dispatch_impl(x, layer.weight, bias, addend=addend)
        return self.apply(layer, x, bias).add_(addend)

    def apply_into(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        output: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run an inference-only BF16 linear into caller-owned storage."""
        if (
            x.ndim == 2
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and output.shape == (x.shape[0], layer.weight.shape[0])
            and bf16._bf16_low_m_autotune(x, layer.weight, bias, out=output) is not None
        ):
            return output
        if (
            bf16._enable_bf16_splitk_gemm
            and bias is None
            and x.is_cuda
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and layer.weight.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and output.shape == (x.shape[0], layer.weight.shape[0])
            and not layer.weight.requires_grad
            and bf16.use_bf16_splitk_gemm(
                x.shape[0], layer.weight.shape[0], layer.weight.shape[1]
            )
        ):
            return bf16._bf16_splitk_gemm_out(x, layer.weight, None, output)
        if (
            bf16.get_bf16_gemm_backend().is_cutedsl()
            and x.is_cuda
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and layer.weight.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and output.shape == (x.shape[0], layer.weight.shape[0])
            and (bias is None or bias.dtype == torch.bfloat16)
            and not layer.weight.requires_grad
            and (bias is None or not bias.requires_grad)
            and bf16._use_cutedsl_bf16_gemm(
                x.shape[0], layer.weight.shape[0], layer.weight.shape[1]
            )
        ):
            from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import (
                cutedsl_bf16_gemm_out,
            )

            return cutedsl_bf16_gemm_out(x, layer.weight, output, bias)

        if x.ndim != 2:
            raise ValueError("caller-owned linear output currently requires a 2D input")
        if output.shape != (x.shape[0], layer.weight.shape[0]):
            raise ValueError(
                f"linear output has shape {output.shape}, expected "
                f"{(x.shape[0], layer.weight.shape[0])}"
            )
        if _use_aiter and bias is None and a16w16_into(x, layer.weight, output):
            return output
        if bf16._sm120_pdl_gemv_eligible(
            x, layer.weight, layer=layer
        ) and bf16._sm12x_bf16_gemv_writes(output, x, layer.weight, torch.bfloat16):
            sm120_pdl_gemv(x, layer.weight, out=output)
        elif bf16._sm12x_bf16_gemv_eligible(
            x, layer.weight
        ) and bf16._sm12x_bf16_gemv_writes(output, x, layer.weight, torch.bfloat16):
            bf16._sm12x_bf16_gemv(x, layer.weight, out=output)
        else:
            torch.mm(x, layer.weight.t(), out=output)
        if bias is not None:
            output.add_(bias)
        return output
