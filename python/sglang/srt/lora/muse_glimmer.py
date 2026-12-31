"""Validate Glimmer 1.5 PEFT factors before generic packing loses their module names."""

import logging
import re
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.configs.muse_glimmer import MuseGlimmerConfig
    from sglang.srt.lora.lora_config import LoRAConfig

logger = logging.getLogger("sglang.srt.lora.lora")

_PACKED = {
    "self_attn.qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "mlp.gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"),
}


def _canonical(name: str) -> str:
    name = name.removeprefix("base_model.model.").removeprefix("model.")
    name = name.removeprefix("language_model.")
    if name == "output_gate_proj":
        return "self_attn.gate_proj"
    return name.replace("self_attn.output_gate_proj", "self_attn.gate_proj")


def _dimensions(config: "MuseGlimmerConfig", extra: int) -> dict[str, tuple[int, int]]:
    hidden = config.hidden_size
    q = config.head_dim * config.num_attention_heads
    kv = config.head_dim * config.num_key_value_heads
    mlp = config.intermediate_size
    vocab = config.vocab_size + extra
    dims = {
        "self_attn.q_proj": (hidden, q),
        "self_attn.k_proj": (hidden, kv),
        "self_attn.v_proj": (hidden, kv),
        "self_attn.qkv_proj": (hidden, q + 2 * kv),
        "self_attn.o_proj": (q, hidden),
        "mlp.up_proj": (hidden, mlp),
        "mlp.gate_proj": (hidden, mlp),
        "mlp.gate_up_proj": (hidden, 2 * mlp),
        "mlp.down_proj": (mlp, hidden),
        "embed_tokens": (vocab, hidden),
        "lm_head": (hidden, vocab),
    }
    if config.use_attn_output_gate:
        dims["self_attn.gate_proj"] = (hidden, q)
    return dims


def glimmer_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    config: "MuseGlimmerConfig",
    adapter: "LoRAConfig",
    uid: str,
    strict: bool,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Match declared leaves before packing. Only complete A/B pairs may be padded."""
    rank = adapter.r
    dims = _dimensions(config, adapter.lora_added_tokens_size)
    declared = adapter.target_modules
    targets = None if isinstance(declared, str) else {_canonical(x) for x in declared}
    factors = {}
    prefixes = {}
    skipped = []
    for name, tensor in weights:
        proj, sep, side = name.rpartition(".lora_")
        key = _canonical(proj)
        match = re.fullmatch(r"layers\.(0|[1-9][0-9]*)\.(.+)", key)
        if match:
            layer, module = int(match[1]), match[2]
            if layer >= config.num_hidden_layers:
                raise ValueError(f"Glimmer LoRA layer out of range: {name}")
            if module in ("embed_tokens", "lm_head"):
                skipped.append(name)
                continue
        elif key in ("embed_tokens", "lm_head"):
            layer, module = None, key
        else:
            skipped.append(name)
            continue
        # A bare gate_proj is the MLP gate. PEFT's output_gate_proj is attention.
        leaf = module.rsplit(".", 1)[-1]
        if module not in dims or (
            targets is not None
            and module not in targets
            and key not in targets
            and (leaf not in targets or module == "self_attn.gate_proj")
        ):
            skipped.append(name)
            continue
        if not sep or side not in ("A.weight", "B.weight"):
            raise ValueError(f"Invalid Glimmer LoRA factor: {name}")
        din, dout = dims[module]
        shape = (rank, din) if side == "A.weight" else (dout, rank)
        if tuple(tensor.shape) != shape or not tensor.is_floating_point():
            raise ValueError(
                f"Invalid Glimmer LoRA factor {name}, expected floating shape {shape}, got {tuple(tensor.shape)} {tensor.dtype}"
            )
        pair = factors.setdefault((layer, module), {})
        if side in pair:
            raise ValueError(f"Duplicate Glimmer LoRA factor: {name}")
        pair[side] = tensor.dtype
        # One prefix per layer also joins pairs emitted by different PEFT wrappers.
        if layer is not None:
            prefix = prefixes.setdefault(
                layer, proj[: proj.rindex("layers.")] + f"layers.{layer}."
            )
            proj = prefix + module
        yield f"{proj}.lora_{side}", tensor

    if skipped:
        msg = f"Glimmer LoRA {uid} skipped {len(skipped)} unsupported weights, first: {skipped[0]}"
        if strict:
            raise ValueError(msg)
        logger.warning(msg)
    if not factors:
        raise ValueError("Glimmer LoRA has no supported weights")
    for (layer, module), pair in factors.items():
        for side in ("A", "B"):
            if f"{side}.weight" not in pair:
                raise ValueError(
                    f"Missing Glimmer LoRA {side} for layer {layer} {module}"
                )

    for layer, prefix in prefixes.items():
        for packed, parts in _PACKED.items():
            present = [m for m in parts if (layer, m) in factors]
            if not present:
                continue
            if (layer, packed) in factors:
                raise ValueError(
                    f"Conflicting packed and split Glimmer LoRA factors for {prefix}{packed}"
                )
            # Generic normalization expects Q and V and starts MLP packing at gate.
            # Fill untargeted leaves with the correct width, including GQA K and V.
            types = factors[layer, present[0]]
            for part in parts:
                if part in present:
                    continue
                din, dout = dims[part]
                for side, shape in (
                    ("A.weight", (rank, din)),
                    ("B.weight", (dout, rank)),
                ):
                    yield (
                        f"{prefix}{part}.lora_{side}",
                        torch.zeros(shape, dtype=types[side]),
                    )
