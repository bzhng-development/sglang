# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/utils/quant_utils.py
"""Match module paths against the layer names listed in quantization configs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

# Known fused-linear -> shard names. Used as a fallback when the quant
# config doesn't ship packed_modules_mapping (typical for HF FP8 configs).
FALLBACK_FUSED_SHARDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "qkv_proj": ("q_proj", "k_proj", "v_proj"),
        "gate_up_proj": ("gate_proj", "up_proj"),
    }
)


def module_path_match(pattern: str, prefix: str) -> bool:
    """Whether ``pattern`` names ``prefix`` or a parent on dotted boundaries.

    "mlp.gate" matches "model.layers.0.mlp.gate" and "model.layers.0.mlp.gate.proj",
    but not "model.layers.0.mlp.gate_up_proj".
    """
    pattern = pattern.rstrip(".")
    prefix = prefix.rstrip(".")
    if pattern == prefix or prefix.startswith(pattern + "."):
        return True
    return f".{pattern}." in f".{prefix}."


def resolve_fused_shards(
    prefix: str,
    fused_mapping: Mapping[str, Sequence[str]] | None = None,
    *,
    use_fallback: bool = True,
) -> tuple[str, ...]:
    """Return the checkpoint shard paths of the fused linear at ``prefix``.

    Empty when the layer is one checkpoint tensor, including a mapping back to
    itself (ChatGLM's dense_h_to_4h).
    """
    proj_name = prefix.rsplit(".", 1)[-1]
    leaf: dict[str, Sequence[str]] = {}
    scoped: dict[str, Sequence[str]] = {}
    for key, shards in (fused_mapping or {}).items():
        # NPU backends insert nested module-tree dicts next to the shard lists.
        if not isinstance(shards, (list, tuple)):
            continue
        # Gemma3n writes its keys and shards with a leading dot.
        key = key.lstrip(".")
        (scoped if "." in key else leaf)[key] = shards

    # A dotted key scopes a fusion to the paths ending in it (Qwen2.5-VL's
    # text self_attn.qkv_proj, Gemma 4 K=V layers); the longest match wins.
    matches = [key for key in scoped if prefix == key or prefix.endswith("." + key)]
    if matches:
        fused_name = max(matches, key=len)
        shards = scoped[fused_name]
    elif proj_name in leaf:
        fused_name = proj_name
        shards = leaf[proj_name]
    elif any(key.rsplit(".", 1)[-1] == proj_name for key in scoped):
        # Scoped elsewhere only, so here it is one tensor (Qwen2.5-VL vision).
        return ()
    else:
        fused_name = proj_name
        shards = FALLBACK_FUSED_SHARDS.get(proj_name, ()) if use_fallback else ()

    parent = prefix[: len(prefix) - len(fused_name)]
    shard_paths = tuple(parent + shard.lstrip(".") for shard in shards)
    return () if shard_paths == (prefix,) else shard_paths


def is_layer_skipped(
    prefix: str,
    ignored_layers: Sequence[str],
    fused_mapping: Mapping[str, Sequence[str]] | None = None,
) -> bool:
    """Whether ``ignored_layers`` keeps the layer at ``prefix`` unquantized.

    Raises ValueError when it lists only some shards of a fused layer.
    """
    # prefix: model.layers.0.self_attn.q_proj
    # proj_name: q_proj
    proj_name = prefix.split(".")[-1]

    # Fused layers like gate_up_proj or qkv_proj will not be fused
    # in the safetensors checkpoint. So, we convert the name
    # from the fused version to unfused + check to make sure that
    # each shard of the fused layer has the same scheme.
    if fused_mapping is None or proj_name not in fused_mapping:
        fused_mapping = FALLBACK_FUSED_SHARDS
    if proj_name in fused_mapping:
        # Some configs list the fused layer itself (Step-3.5-Flash-FP8 writes
        # model.layers.0.self_attn.qkv_proj), which covers every shard.
        if any(module_path_match(ignored, prefix) for ignored in ignored_layers):
            return True
        shards_skipped = {
            any(
                module_path_match(ignored, prefix.replace(proj_name, shard))
                for ignored in ignored_layers
            )
            for shard in fused_mapping[proj_name]
        }
        if len(shards_skipped) > 1:
            raise ValueError(
                f"Detected some but not all shards of {prefix} "
                "are quantized. All shards of fused layers "
                "to have the same precision."
            )
        assert shards_skipped, f"{proj_name} maps to no shards"
        return shards_skipped.pop()

    is_skipped = any(module_path_match(ignored, prefix) for ignored in ignored_layers)
    if "gate_up_proj" in prefix:
        prefix_gate = prefix.replace("gate_up_proj", "gate_proj")
        prefix_up = prefix.replace("gate_up_proj", "up_proj")
        if prefix_gate in ignored_layers and prefix_up in ignored_layers:
            is_skipped = True
    elif "experts" in prefix:
        # Expert names can include full module paths; keep coarse prefix matches
        # (e.g., "model.layers.{i}.") while also checking expert-specific entries.
        is_skipped = is_skipped or any(
            prefix in layer_name
            for layer_name in ignored_layers
            if "experts" in layer_name
        )
    return is_skipped


def is_layer_skipped_substring(prefix: str, ignored_layers: Sequence[str]) -> bool:
    """Plain substring check shared by GGUF and MoeWNA16."""
    return any(entry in prefix for entry in ignored_layers)
