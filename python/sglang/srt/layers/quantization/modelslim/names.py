# SPDX-License-Identifier: Apache-2.0
"""Layer and weight names used by ModelSlim quantization descriptions."""

from __future__ import annotations

import re
from copy import copy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sglang.srt.model_loader.auto_loader import WeightsMapper


def remap_dspark_weight_name_npu(
    name: str, *, for_quant_config: bool = False
) -> str | None:
    """Map a checkpoint name without consulting model state.

    The loader selects vocabulary stages and filters disabled confidence-head
    weights. ModelSlim uses the same names to add quantization-config aliases.
    Config aliases retain scale suffixes and rotary entries and omit vocabulary
    weights, matching the original ModelSlim configuration semantics.
    """
    if not name.startswith("mtp."):
        return None
    if not for_quant_config and "rotary_emb.inv_freq" in name:
        return None
    parts = name.split(".", 2)
    if len(parts) < 3:
        return None
    stage_id, rest = parts[1], parts[2]
    if not stage_id.isdigit():
        return None
    if not for_quant_config:
        # Preserve the loader's integer-stage validation; isdigit() alone also
        # accepts characters such as superscript digits that int() rejects.
        int(stage_id)

    if rest.startswith(("embed.", "embed_tokens.", "head.", "lm_head.")):
        if not for_quant_config:
            if rest in ("embed.weight", "embed_tokens.weight"):
                return "embed_tokens.weight"
            if rest in ("head.weight", "lm_head.weight"):
                return "lm_head.weight"
        return None
    if rest.startswith("markov_head."):
        rest = rest.replace("markov_head.embed.", "markov_head.markov_w1.", 1)
        return rest.replace("markov_head.head.", "markov_head.markov_w2.", 1)
    if rest.startswith("confidence_head."):
        return rest

    mapped_rest = rest
    if mapped_rest.startswith("attn."):
        mapped_rest = "self_attn." + mapped_rest.removeprefix("attn.")
    elif mapped_rest.startswith("ffn."):
        mapped_rest = "mlp." + mapped_rest.removeprefix("ffn.")
    elif mapped_rest.startswith("attn_norm."):
        mapped_rest = "input_layernorm." + mapped_rest.removeprefix("attn_norm.")
    elif mapped_rest.startswith("ffn_norm."):
        mapped_rest = "post_attention_layernorm." + mapped_rest.removeprefix(
            "ffn_norm."
        )
    mapped_rest = mapped_rest.replace(".w1.", ".gate_proj.")
    mapped_rest = mapped_rest.replace(".w2.", ".down_proj.")
    mapped_rest = mapped_rest.replace(".w3.", ".up_proj.")
    mapped_rest = mapped_rest.replace(".gate.tid2eid", ".topk.tid2eid")
    mapped_rest = mapped_rest.replace(".gate.bias", ".gate.e_score_correction_bias")
    if not for_quant_config and mapped_rest.endswith(".scale"):
        mapped_rest = mapped_rest.removesuffix(".scale") + ".weight_scale_inv"
    return f"stages.{stage_id}.{mapped_rest}"


def is_quant_entry(name: Any, value: Any) -> bool:
    """Check whether a key-value pair has the format of a quantization entry.

    Args:
        name: A key from quant_description, e.g. "attn.qkv.weight".
        value: Its value, e.g. "W8A8" or a packed_modules_mapping dict.

    Returns:
        True for a string key containing a dot and a string value.
        ("attn.qkv.weight", "W8A8") -> True.
        ("quant_method", "modelslim") -> False.
        ("packed_modules_mapping", {"qkv_proj": ["q_proj", "k_proj", "v_proj"]})
            -> False.
        This checks entry format, not scheme support.
    """
    return isinstance(name, str) and "." in name and isinstance(value, str)


def map_quant_entries(
    entries: dict[str, str], mapper: WeightsMapper
) -> list[tuple[str, str]]:
    """Rename entry keys without changing their values.

    Apply substring/prefix rules, then try suffix rules on the full key.
    If no full-key suffix matches, try the layer name and add the field back.

    Args:
        entries: Entry dict, e.g. {"attn.qkv.weight": "W8A8"}.
        mapper: The model's checkpoint-to-runtime name rules.
            Example: suffix ".qkv" -> ".qkv_proj".

    Returns:
        A list of pairs, e.g. [("attn.qkv_proj.weight", "W8A8")].
        None rules omit entries from this result; unmatched names stay.
        Duplicate names stay in the list so the caller can check conflicts.
    """
    non_suffix_mapper = copy(mapper)
    non_suffix_mapper.orig_to_new_suffix = {}
    suffix_mapper = copy(mapper)
    suffix_mapper.orig_to_new_prefix = {}
    suffix_mapper.orig_to_new_substr = {}

    mapped_entries = []
    for name, value in entries.items():
        mapped = non_suffix_mapper.apply_list([name])
        # An empty result means a rule explicitly skips this name.
        # If no rule matches, apply_list returns the original name.
        if not mapped:
            continue
        name = mapped[0]

        matches_suffix = any(
            name.endswith(suffix) for suffix in mapper.orig_to_new_suffix
        )
        if matches_suffix:
            mapped = suffix_mapper.apply_list([name])
            if not mapped:
                continue
            mapped_name = mapped[0]
        elif "." in name:
            layer_name, field = name.rsplit(".", 1)
            mapped = suffix_mapper.apply_list([layer_name])
            if not mapped:
                continue
            mapped_name = f"{mapped[0]}.{field}"
        else:
            mapped_name = name

        mapped_entries.append((mapped_name, value))

    return mapped_entries


def quant_prefix_candidates(prefix: str) -> list[str]:
    """List possible layer names without looking them up in the description.

    Args:
        prefix: Layer path without .weight or other parameter suffixes.
            Example: model.layers.0.mlp.gate_proj.

    Returns:
        Candidate paths with duplicates removed; the input comes first.
        Example: model.layers.0.mlp.gate_proj -> [
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.block_sparse_moe.gate_proj",
            "model.language_model.layers.0.mlp.gate_proj",
            "language_model.model.layers.0.mlp.gate_proj",
            "model.language_model.layers.0.block_sparse_moe.gate_proj",
            "language_model.model.layers.0.block_sparse_moe.gate_proj",
        ]
    """
    candidates = [prefix]
    for candidate in list(candidates):
        if candidate.startswith(".") and not candidate.startswith(".."):
            candidates.append(candidate[1:])
    # Kimi-K3 uses mlp in code and block_sparse_moe in the checkpoint.
    for candidate in list(candidates):
        if ".mlp." in candidate:
            candidates.append(candidate.replace(".mlp.", ".block_sparse_moe."))

    for candidate in list(candidates):
        if candidate.startswith("model.language_model."):
            candidates.append(
                "model." + candidate.removeprefix("model.language_model.")
            )
        elif candidate.startswith("model."):
            candidates.append(
                "model.language_model." + candidate.removeprefix("model.")
            )
        if candidate.startswith("model.visual."):
            candidates.append(candidate.removeprefix("model."))
        elif candidate.startswith("visual."):
            candidates.append("model." + candidate)
        if candidate.startswith("language_model."):
            candidates.append(candidate.removeprefix("language_model."))
        else:
            candidates.append(f"language_model.{candidate}")

    return list(dict.fromkeys(candidates))


def replace_path_fragment(prefix: str, old: str, new: str) -> str:
    """Replace whole path segments, including at the start or end.

    Args:
        prefix: Layer path without .weight or other parameter suffixes.
            Example: vision_tower.blocks.0.attn.proj.
        old: Path fragment to replace, e.g. attn.proj.
        new: Replacement fragment, e.g. wo.

    Returns:
        The renamed path, e.g. vision_tower.blocks.0.wo.
        Keeps self_attn.proj and attn.projection unchanged.
    """
    # Match attn.proj, but not self_attn.proj or attn.projection.
    # Keep the shared dot: proj.proj -> out_proj.out_proj, not out_proj.proj.
    padded = "." + prefix + "."
    pattern = r"(?<=\.)" + re.escape(old) + r"(?=\.)"
    renamed = re.sub(pattern, lambda match: new, padded)
    return renamed[1:-1]
