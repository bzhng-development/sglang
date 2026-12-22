"""Config-time override declarations for qwen3_5."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    ResolvedView,
    _register_for,
    get_default_attn_backend,
    mamba_extra_buffer_of,
    model_config_of,
    resolving_view,
    use_mla_backend,
)
from sglang.srt.runtime_context import get_platform


@_register_for(
    "Qwen3NextForCausalLM",
    "Qwen3_5MoeForConditionalGeneration",
    "InternS2PreviewForConditionalGeneration",
    "InternS2MobiusForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration",
)
def _qwen3_5_hybrid_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    if not get_platform().is_sm100 or cfg.attention_backend is not None:
        return {}

    # Import lazily: overrides imports the model-provider registry.
    from sglang.srt.arg_groups.overrides import _mamba_radix_cache_resolution

    overrides = {}
    default_attn_backend = get_default_attn_backend(
        server_args,
        use_mla_backend=use_mla_backend(server_args),
        model_config=model_config_of(server_args),
    )
    # Speculative decoding already selects TRT-LLM independently of the cache
    # strategy. Apply its paging requirement before resolving auto, including
    # when overlap is disabled.
    if (
        default_attn_backend == "trtllm_mha"
        and cfg.speculative_algorithm is not None
        and cfg.page_size in (None, 1)
    ):
        overrides["page_size"] = 64
        cfg = ResolvedView(cfg, overlay=overrides)
    overrides.update(_mamba_radix_cache_resolution(cfg))
    cfg = ResolvedView(cfg, overlay=overrides)

    sm100_default_attn_backend = "triton"
    # trtllm_mha requires speculative_eagle_topk == 1 and page_size > 1.
    # get_default_attn_backend handles the eagle_topk check.
    # Without spec decoding, page_size=1 is required when radix cache is
    # enabled and either extra_buffer is disabled, or extra_buffer tracks
    # Mamba state at an interval that is not a whole number of 64-token pages.
    # The active Mamba radix-cache strategy has already been resolved.
    paging = cfg
    if cfg.disaggregation_mode == "decode" and cfg.disable_radix_cache:
        # PD decode keeps no radix cache, but its KV pages must match the
        # prefill's, which keeps one by default.
        paging = ResolvedView(cfg, overlay={"disable_radix_cache": False})
        paging = ResolvedView(paging, overlay=_mamba_radix_cache_resolution(paging))
    if default_attn_backend == "trtllm_mha" and not (
        not paging.disable_radix_cache
        and paging.speculative_algorithm is None
        and (not mamba_extra_buffer_of(paging) or paging.mamba_track_interval % 64 != 0)
    ):
        sm100_default_attn_backend = "trtllm_mha"
    return {
        **overrides,
        "attention_backend": sm100_default_attn_backend,
        "page_size": 64 if sm100_default_attn_backend == "trtllm_mha" else 1,
    }
