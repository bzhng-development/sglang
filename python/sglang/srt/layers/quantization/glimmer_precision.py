"""Load-time NVFP4 and MXFP8 recipes for Glimmer 1.5 Megatron rollouts.

Every kernel is FlashInfer's batch-invariant one. The checkpoint stays BF16, so a
live weight update loads BF16 tensors and quantizes them again.
"""

import torch
import torch.distributed as dist

from sglang.srt.layers.quantization.base_config import (
    LinearMethodBase,
    QuantizationConfig,
)
from sglang.srt.layers.quantization.unquant import (
    UnquantizedEmbeddingMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.layers.utils.common import copy_or_rebind_param
from sglang.srt.runtime_context import get_parallel

_RECIPES = ("nvfp4", "mxfp8")
# Largest E4M3 block scale times the largest E2M1 code.
_NVFP4_MAX = 448.0 * 6.0
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _nvfp4_scale(weights: list[torch.Tensor]) -> torch.Tensor:
    """The FP32 global scale shared by the full, unsharded weights."""
    peak = torch.stack([w.abs().amax() for w in weights]).amax().float()
    parallel = get_parallel()
    if parallel.tp_size > 1:
        dist.all_reduce(
            peak, op=dist.ReduceOp.MAX, group=parallel.tp_group.device_group
        )
    # Scalar / tensor would round the reciprocal before multiplying.
    return (torch.full_like(peak, _NVFP4_MAX) / peak.clamp_min(1.0e-12)).reshape(1)


def _round_to_nvfp4_(weight: torch.Tensor, scale: torch.Tensor) -> None:
    from flashinfer import SfLayout, nvfp4_quantize

    values = weight.new_tensor((*_E2M1, *(-v for v in _E2M1)), dtype=torch.float32)
    # Bounds the FP32 scratch of the embedding and LM head.
    for rows in weight.split(8192):
        codes, blocks = nvfp4_quantize(
            rows, scale, sfLayout=SfLayout.layout_linear, batch_invariant=True
        )
        pairs = torch.stack((codes & 15, codes >> 4), dim=-1).int()
        blocks = blocks.view(torch.float8_e4m3fn).float().view(len(rows), -1, 1)
        decoded = values[pairs].view(len(rows), -1, 16) * blocks
        rows.copy_((decoded * scale.reciprocal()).view_as(rows))


class _RoundedGroup:
    """Projections whose BF16 weights share one NVFP4 global scale."""

    def __init__(self) -> None:
        self.layers: list[torch.nn.Module] = []
        self.stale = True

    def round_weights(self) -> None:
        if self.stale:
            weights = [layer.weight.data for layer in self.layers]
            scale = _nvfp4_scale(weights)
            for weight in weights:
                _round_to_nvfp4_(weight, scale)
            self.stale = False


class _RoundedLinear(UnquantizedLinearMethod):
    """W4A16: weights hold NVFP4 values in BF16, so the BF16 kernels run unchanged."""

    def __init__(self, group: _RoundedGroup) -> None:
        self.group = group

    def create_weights(self, layer, *args, **kwargs) -> None:
        super().create_weights(layer, *args, **kwargs)
        self.group.layers.append(layer)

    def restore_weights_before_loading(self, layer) -> None:
        self.group.stale = True

    def process_weights_after_loading(self, layer) -> None:
        self.group.round_weights()
        super().process_weights_after_loading(layer)


class _RoundedEmbedding(UnquantizedEmbeddingMethod):
    def __init__(self, group: _RoundedGroup) -> None:
        self.group = group

    def create_weights(self, layer, *args, **kwargs) -> None:
        super().create_weights(layer, *args, **kwargs)
        self.group.layers.append(layer)

    def restore_weights_before_loading(self, layer) -> None:
        self.group.stale = True

    def process_weights_after_loading(self, layer) -> None:
        self.group.round_weights()
        super().process_weights_after_loading(layer)


class _PackedLinear(LinearMethodBase):
    """BF16 weights packed after each load and restored before the next."""

    def create_weights(self, layer, *args, **kwargs) -> None:
        UnquantizedLinearMethod().create_weights(layer, *args, **kwargs)
        layer.bf16_shape = layer.weight.shape
        layer.packed_weight = None

    def restore_weights_before_loading(self, layer) -> None:
        if layer.weight.dtype != torch.bfloat16:
            layer.packed_weight = layer.weight.data
            layer.weight.data = layer.weight.new_empty(
                layer.bf16_shape, dtype=torch.bfloat16
            )

    def process_weights_after_loading(self, layer) -> None:
        if layer.weight.dtype != torch.bfloat16:
            return
        codes = self.pack(layer, layer.weight.data)
        if layer.packed_weight is not None:
            # CUDA graphs captured before the update hold this address.
            codes = layer.packed_weight.copy_(codes)
            layer.packed_weight = None
        layer.weight.data = codes

    def apply(self, layer, x, bias=None) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        if len(rows):
            out = self.project(layer, rows, bias)
        else:
            out = x.new_empty((0, layer.weight.shape[0]))
        return out.view(*x.shape[:-1], out.shape[-1])


class Mxfp8Linear(_PackedLinear):
    def pack(self, layer, weight) -> torch.Tensor:
        from flashinfer import mxfp8_quantize

        codes, blocks = mxfp8_quantize(weight, batch_invariant=True)
        copy_or_rebind_param(layer, "weight_scale", blocks)
        return codes

    def project(self, layer, x, bias) -> torch.Tensor:
        from flashinfer import mm_mxfp8, mxfp8_quantize

        codes, blocks = mxfp8_quantize(x, batch_invariant=True)
        out = mm_mxfp8(
            codes,
            layer.weight.t(),
            blocks,
            layer.weight_scale,
            out_dtype=x.dtype if bias is None else torch.float32,
            batch_invariant=True,
        )
        return out if bias is None else (out + bias).to(x.dtype)


class _Nvfp4Linear(_PackedLinear):
    """Weights with one global scale, activations with one per token."""

    def apply(self, layer, x, bias=None) -> torch.Tensor:
        if bias is not None:
            raise ValueError("Glimmer NVFP4 text projections have no bias")
        return super().apply(layer, x)

    def pack(self, layer, weight) -> torch.Tensor:
        from flashinfer import nvfp4_quantize

        scale = _nvfp4_scale([weight])
        codes, blocks = nvfp4_quantize(weight, scale, batch_invariant=True)
        copy_or_rebind_param(layer, "weight_scale", blocks)
        copy_or_rebind_param(layer, "weight_scale_2", scale.reciprocal())
        return codes

    def project(self, layer, x, bias) -> torch.Tensor:
        from flashinfer import mm_fp4, nvfp4_quantize

        codes, blocks, token_scale = nvfp4_quantize(
            x, 1.0 / _NVFP4_MAX, per_token_activation=True, batch_invariant=True
        )
        return mm_fp4(
            codes,
            layer.weight.t(),
            blocks,
            layer.weight_scale,
            alpha=token_scale * layer.weight_scale_2,
            out_dtype=x.dtype,
            batch_invariant=True,
        )


class GlimmerPrecisionConfig(QuantizationConfig):
    """``mxfp8`` packs every decoder and vision projection as MXFP8. ``nvfp4`` uses
    NVFP4 for the text MLP, W4A16 for attention, embeddings, LM head and vision fc1,
    and MXFP8 for the other vision projections."""

    def __init__(self, recipe: str) -> None:
        super().__init__()
        if recipe not in _RECIPES:
            raise ValueError(f"glimmer_precision must be one of {_RECIPES}: {recipe!r}")
        self.recipe = recipe
        self.groups: dict[str, _RoundedGroup] = {}

    @staticmethod
    def get_name() -> str:
        return "glimmer_precision"

    @staticmethod
    def get_supported_act_dtypes() -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 100

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config):
        raise ValueError("Set glimmer_precision in the model config instead")

    def get_scaled_act_names(self) -> list[str]:
        return []

    def get_quant_method(self, layer, prefix: str):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        rounded = self.recipe == "nvfp4"
        if isinstance(layer, VocabParallelEmbedding):
            return _RoundedEmbedding(self._group(prefix)) if rounded else None
        if not isinstance(layer, LinearBase):
            return None
        if not prefix.startswith(("model.layers.", "vision_tower.layers.")):
            return UnquantizedLinearMethod()
        if rounded and prefix.startswith("model.layers."):
            attention, _, name = prefix.partition(".self_attn.")
            if name:
                return _RoundedLinear(
                    self._group(prefix if name == "o_proj" else attention)
                )
            return _Nvfp4Linear()
        if rounded and prefix.endswith(".mlp.fc1"):
            return _RoundedLinear(self._group(prefix))
        return Mxfp8Linear()

    def _group(self, name: str) -> _RoundedGroup:
        return self.groups.setdefault(name, _RoundedGroup())
