"""Config-time override declarations for glm4_moe."""

import logging
from typing import Any, Dict

from sglang.srt.arg_groups.model_override_base import (
    _register_for,
    resolving_view,
)
from sglang.srt.configs.quant_utils import LOADER_RESOLVED_QUANT_METHODS
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)


@_register_for("Glm4MoeForCausalLM")
def _glm4_moe_overrides(server_args: Any, hf_config: Any) -> dict:
    cfg = resolving_view(server_args)
    overrides: Dict[str, Any] = {}
    if get_platform().is_sm100:
        quantization_config = getattr(hf_config, "quantization_config", None)
        quant_method = (
            quantization_config.get("quant_method")
            if quantization_config is not None
            else None
        )
        if (
            cfg.quantization is None
            and not server_args._quantization_explicitly_unset
            and quant_method is not None
            and quant_method not in LOADER_RESOLVED_QUANT_METHODS
        ):
            overrides["quantization"] = quant_method
    logger.info(
        "Enable TF32 matmul for Glm4MoeForCausalLM model to improve gate gemm performance."
    )
    overrides["enable_tf32_matmul"] = True
    return overrides
