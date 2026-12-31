"""Opt-in Glimmer 1.5 linear and lookup arithmetic for Megatron rollouts."""

import torch
from torch import nn

from sglang.srt.layers.quantization.base_config import (
    LinearMethodBase,
    QuantizationConfig,
)
from sglang.srt.layers.utils.common import set_weight_attrs

_PACKED = ("released", "qat")
_RECIPES = (*_PACKED, "online", "mxfp8")
_NV = "NVFP4"
_MX = "MXFP8"
_W4 = "W4A16_NVFP4"


def _kind(prefix: str, recipe: str) -> str | None:
    if prefix in ("model.embed_tokens", "lm_head"):
        return None if recipe == "mxfp8" else _W4
    if prefix.startswith("model.layers."):
        if ".self_attn." in prefix:
            return _MX if recipe == "mxfp8" else _W4
        if ".mlp." in prefix:
            return _MX if recipe == "mxfp8" else _NV
    if prefix.startswith("vision_tower.layers."):
        if recipe != "mxfp8" and prefix.endswith(".mlp.fc1"):
            return _W4
        return _MX
    return None


def _group(prefix):
    base, _, leaf = prefix.rpartition(".")
    if base.endswith(".self_attn") and leaf in (
        "q_proj",
        "k_proj",
        "v_proj",
        "output_gate_proj",
    ):
        return base + ".qkvg"
    if base.endswith(".mlp") and leaf in ("gate_proj", "up_proj"):
        return base + ".gate_up_proj"
    return prefix


def _sources(prefix):
    base, _, name = prefix.rpartition(".")
    if name == "gate_up_proj":
        return (base + ".gate_proj", base + ".up_proj")
    if name == "qkv_proj":
        return tuple(base + "." + letter + "_proj" for letter in "qkv")
    return (prefix,)


def glimmer_mxfp8(x):
    """Match Transformer Engine's multiply by FP32(1/448) and E8M0 round up."""
    import flashinfer

    if not x.size(0):
        return x.new_empty(x.shape, dtype=torch.float8_e4m3fn), x.new_empty(
            (0, x.size(1) // 32), dtype=torch.uint8
        )
    q, sf = flashinfer.mxfp8_quantize(
        x, is_sf_swizzled_layout=False, batch_invariant=True
    )
    return q, sf.view(x.size(0), x.size(1) // 32)


class GlimmerPrecisionConfig(QuantizationConfig):
    """Local method factory. Never infer a different recipe from the device."""

    weight_block_size = None

    def __init__(self, recipe, checkpoint):
        super().__init__()
        if recipe not in _RECIPES:
            raise ValueError(
                f"Unknown Glimmer precision {recipe!r}. Expected one of {_RECIPES}"
            )
        self.recipe = recipe
        self.serialized = recipe in _PACKED
        if self.serialized:
            if checkpoint is None or checkpoint.get_name() != "modelopt_mixed":
                raise ValueError(
                    "Glimmer released and qat require the mixed ModelOpt NVFP4 checkpoint"
                )
        elif checkpoint is not None:
            raise ValueError(
                "Glimmer online and mxfp8 require unquantized BF16 weights"
            )
        self.checkpoint = checkpoint
        self.expected = {}
        self.begin()

    @staticmethod
    def get_name():
        return "glimmer_precision"

    @staticmethod
    def get_supported_act_dtypes():
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 100

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        raise ValueError(
            "Use the model's glimmer_precision setting with the original checkpoint configuration"
        )

    def get_scaled_act_names(self):
        return []

    def get_quant_method(self, layer, prefix):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        if not isinstance(layer, (LinearBase, VocabParallelEmbedding)):
            return None
        kind = _kind(prefix, self.recipe)
        if kind is None:
            return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None
        if self.serialized:
            for name in _sources(prefix):
                if self.checkpoint.resolve_quant_algo(name) != kind:
                    raise ValueError(
                        f"Expected {kind} for {name} in the Glimmer checkpoint"
                    )
        return GlimmerProjection(self, prefix, kind)

    def begin(self):
        self.seen = set()
        self.peaks = {}
        self.factors = {}

    def observe(self, name, tensor):
        dtype = self.expected.get(name)
        if dtype is None:
            return
        if name in self.seen or tensor.dtype != dtype:
            raise ValueError(
                f"Duplicate or mistyped Glimmer tensor {name}, expected {dtype}"
            )
        self.seen.add(name)
        prefix, _, field = name.rpartition(".")
        group = _group(prefix)
        if field in ("weight_scale_2", "input_scale"):
            if tensor.numel() != 1:
                raise ValueError(f"Invalid Glimmer scalar {name}")
            key = (group, field)
            value = tensor.reshape(())
            other = self.factors.setdefault(key, value)
            if (
                not torch.equal(other, value)
                or not (torch.isfinite(value) & (value > 0)).item()
            ):
                raise ValueError(f"Invalid or inconsistent Glimmer scale {name}")
        if (
            self.recipe == "online"
            and field == "weight"
            and _kind(prefix, self.recipe) != _MX
        ):
            # Reduce on the original full tensor before TP slicing. In particular
            # gate/up and the four attention projections have one peak each.
            lo, hi = torch.aminmax(tensor)
            peak = torch.maximum(-lo, hi).float().reshape(1)
            if group in self.peaks:
                peak = torch.maximum(peak, self.peaks[group])
            self.peaks[group] = peak

    def finish(self):
        missing = self.expected.keys() - self.seen
        if missing:
            raise ValueError(
                f"Missing {len(missing)} Glimmer tensors, first {min(missing)}"
            )
        self.factors.clear()


def _load_scalar(param, tensor, shard_id=None):
    if tensor.dtype != torch.float32 or tensor.numel() != 1:
        raise ValueError("Expected one FP32 Glimmer scale")
    param.data[0 if shard_id is None else shard_id].copy_(tensor.reshape(()))


class GlimmerProjection(LinearMethodBase):
    def __init__(self, config, prefix, kind):
        self.quant_config = config
        self.prefix = prefix
        self.kind = kind

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **attrs,
    ):
        n = sum(output_partition_sizes)
        k = input_size_per_partition
        if params_dtype != torch.bfloat16 or k % 128:
            raise ValueError(f"{self.prefix} requires BF16 and K divisible by 128")
        self.shape = (n, k)
        self.loader = attrs["weight_loader"]
        config = self.quant_config

        def add(name, dtype, shape=None):
            if shape is None:
                shape = (len(output_partition_sizes),)
                metadata = {"weight_loader": _load_scalar}
            else:
                metadata = {
                    "weight_loader": self.loader,
                    "output_dim": 0,
                    "input_dim": 1,
                }
            param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            set_weight_attrs(param, metadata)
            layer.register_parameter(name, param)
            for original in _sources(self.prefix):
                config.expected[original + "." + name] = dtype

        if not config.serialized:
            add("weight", params_dtype, (n, k))
        elif self.kind == _MX:
            add("weight", torch.float8_e4m3fn, (n, k))
            add("weight_scale_inv", torch.uint8, (n, k // 32))
        else:
            add("weight", torch.uint8, (n, k // 2))
            add("weight_scale", torch.float8_e4m3fn, (n, k // 16))
            add("weight_scale_2", torch.float32)
            if self.kind == _NV:
                add("input_scale", torch.float32)

    def process_weights_after_loading(self, layer):
        if self.quant_config.serialized or layer.weight.dtype != torch.bfloat16:
            return
        weight = layer.weight.detach().contiguous()
        if self.kind == _MX:
            w, s = glimmer_mxfp8(weight)
            layer.weight_scale_inv = nn.Parameter(s, requires_grad=False)
        else:
            from sglang.kernels.ops.quantization.glimmer_fp4 import glimmer_fp4_quant

            peak = self.quant_config.peaks[_group(self.prefix)].to(weight.device)
            w, s, inv = glimmer_fp4_quant(weight, mode="weight", factor=peak)
            layer.weight_scale = nn.Parameter(s, requires_grad=False)
            layer.weight_scale_2 = nn.Parameter(inv, requires_grad=False)
        layer.weight = nn.Parameter(w, requires_grad=False)

    def restore_weights_before_loading(self, layer):
        if self.quant_config.serialized or layer.weight.dtype == torch.bfloat16:
            return
        weight = layer.weight.new_empty(self.shape, dtype=torch.bfloat16)
        layer.weight = nn.Parameter(weight, requires_grad=False)
        set_weight_attrs(
            layer.weight,
            {"weight_loader": self.loader, "output_dim": 0, "input_dim": 1},
        )
        if self.kind == _MX:
            del layer.weight_scale_inv
        else:
            del layer.weight_scale, layer.weight_scale_2

    def apply(self, layer, x, bias=None):
        from sglang.kernels.ops.gemm.glimmer_scaled_mm import glimmer_scaled_mm
        from sglang.kernels.ops.quantization.glimmer_fp4 import glimmer_fp4_quant

        flat = x.reshape(-1, x.shape[-1]).contiguous()
        w = layer.weight
        if self.kind == _MX:
            a, s = glimmer_mxfp8(flat)
            out = glimmer_scaled_mm(
                a, w, layer.weight_scale_inv, kind="mx", xs=s, bias=bias
            )
        elif self.kind == _W4:
            out = glimmer_scaled_mm(
                flat,
                w,
                layer.weight_scale,
                kind="w4a16",
                wi=layer.weight_scale_2[:1],
                bias=bias,
            )
        else:
            static = self.quant_config.recipe == "released"
            a, s, inv = glimmer_fp4_quant(
                flat,
                mode="static" if static else "online",
                factor=layer.input_scale[:1] if static else None,
            )
            out = glimmer_scaled_mm(
                a,
                w,
                layer.weight_scale,
                kind="nv",
                wi=layer.weight_scale_2[:1],
                xs=s,
                xi=inv,
                bias=bias,
            )
        return out.view(*x.shape[:-1], out.shape[-1])

    def embedding(self, layer, x):
        from sglang.kernels.ops.quantization.glimmer_fp4 import glimmer_fp4_unpack

        idx = x.reshape(-1)
        w = layer.weight.index_select(0, idx)
        sf = (
            layer.weight_scale.view(torch.uint8)
            .index_select(0, idx)
            .view(torch.float8_e4m3fn)
        )
        return glimmer_fp4_unpack(w, sf, layer.weight_scale_2).view(
            *x.shape, self.shape[-1]
        )
