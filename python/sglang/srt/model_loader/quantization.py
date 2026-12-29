# SPDX-License-Identifier: Apache-2.0
"""Build the quantization config a model loads with."""

from __future__ import annotations

import glob
import json
import logging
import os
from typing import TYPE_CHECKING

import huggingface_hub
from huggingface_hub import snapshot_download

from sglang.srt.configs.checkpoint_quantization import (
    resolve_checkpoint_quant_spec,
    unwrap_modelopt_quant_config,
)
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.configs.model_config import (
    REQUANTIZATION_METHODS,
    is_deepseek_v4,
    is_qwen3_5_mtp_draft,
)
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.fp8.config import Fp8Config
from sglang.srt.layers.quantization.modelopt.fp4 import ModelOptFp4Config
from sglang.srt.layers.quantization.modelopt.fp8 import ModelOptFp8Config
from sglang.srt.layers.quantization.modelopt.mixed import (
    HybridFp8NvFp4Config,
    ModelOptMixedPrecisionConfig,
)
from sglang.srt.layers.quantization.registry import config_type
from sglang.srt.model_loader.utils import _is_moe_model, get_model_architecture
from sglang.srt.model_loader.weight_utils import (
    DisabledTqdm,
    get_lock,
    inspect_safetensors_tensor_names,
    replace_prefix,
)
from sglang.srt.runtime_context import get_model, get_spec
from sglang.srt.utils import get_device_capability, is_hip, is_npu

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.quantization.base import QuantizationConfig

logger = logging.getLogger(__name__)

_is_npu = is_npu()


def build_quant_config(
    model_config: ModelConfig, load_config: LoadConfig
) -> QuantizationConfig | None:
    """The quant config the default loader constructs the model with."""
    if model_config.quantization is None:
        return None

    model_class, _ = get_model_architecture(model_config)
    packed_modules_mapping = getattr(model_class, "packed_modules_mapping", {})
    # TODO: we should remove this code and switch to the packed_modules_mapping declared inside the modeling files
    if model_config.quantization == "quark":
        packed_modules_mapping.update(
            {
                "gate_up_proj": ["gate_proj", "up_proj"],
                "fused_qkv_a_proj_with_mqa": ["q_a_proj", "kv_a_proj_with_mqa"],
            }
        )

    quant_config = quant_config_from_checkpoint(
        model_config,
        load_config,
        packed_modules_mapping,
        getattr(model_class, "remap_prefix", None),
    )
    # (yizhang2077) workaround for nvidia/Llama-4-Maverick-17B-128E-Eagle3
    if quant_config is None:
        return None

    if _is_npu and model_config.quantization == "modelslim":
        _configure_modelslim_kv_cache(model_config, quant_config)
    if isinstance(quant_config, Fp8Config):
        quant_config = _configure_fp8_experts(model_config, quant_config)
    elif quant_config.get_name() == "humming":
        quant_config.is_fp4_experts = model_config.is_fp4_experts
    _check_platform_support(model_config, quant_config)

    get_hf_to_sglang_mapper = getattr(model_class, "get_hf_to_sglang_mapper", None)
    if get_hf_to_sglang_mapper is not None:
        hf_to_sglang_mapper = get_hf_to_sglang_mapper(model_config.hf_config)
    else:
        hf_to_sglang_mapper = getattr(model_class, "hf_to_sglang_mapper", None)
    # pass mappings by reference to quant_config
    if hf_to_sglang_mapper is not None:
        quant_config.apply_weight_name_mapper(hf_to_sglang_mapper)
    quant_config.model_quantize_while_loading = getattr(
        model_class, "quantize_while_loading", False
    )
    return quant_config


def built_quant_config(
    model_config: ModelConfig, load_config: LoadConfig
) -> QuantizationConfig | None:
    """The quant config the built model keeps: the loader's, unless its class
    narrows it with ``own_quant_config(hf_config, quant_config)``, which the
    constructor must apply too."""
    quant_config = build_quant_config(model_config, load_config)
    model_class, _ = get_model_architecture(model_config)
    own_quant_config = getattr(model_class, "own_quant_config", None)
    if own_quant_config is None:
        return quant_config
    return own_quant_config(model_config.hf_config, quant_config)


def _configure_modelslim_kv_cache(
    model_config: ModelConfig, quant_config: QuantizationConfig
) -> None:
    from sglang.srt.mem_cache.kv_cache_dtype import draft_reads_packed_dsa_kv

    spec = get_spec()
    requested_dtype = get_model().kv_cache_dtype
    if model_config.is_draft_model:
        if spec.speculative_draft_kv_cache_dtype is not None:
            requested_dtype = spec.speculative_draft_kv_cache_dtype
        if requested_dtype == "int8" and not draft_reads_packed_dsa_kv(
            draft_model_config=model_config,
            draft_attention_backend=spec.speculative_draft_attention_backend,
        ):
            # The draft keeps its compute dtype (configure_kv_cache_dtype).
            requested_dtype = "auto"
    quant_config.configure_kv_cache_quantization(requested_dtype)


def _configure_fp8_experts(
    model_config: ModelConfig, quant_config: Fp8Config
) -> QuantizationConfig:
    quant_config.is_fp4_experts = model_config.is_fp4_experts
    quant_config.is_dsv4_fp4_experts = is_deepseek_v4(model_config.hf_config)
    quant_config.dequant_fp4_to_fp8 = envs.SGLANG_DSV4_FP4_DEQUANT.get()
    # Handle hybrid NVFP4 moe (nvidia/DeepSeek-V4-Pro-NVFP4)
    nvfp4_meta = model_config.nvfp4_moe_meta
    if nvfp4_meta is None:
        return quant_config

    nvfp4_config = ModelOptFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        group_size=int(nvfp4_meta["group_size"]),
        # Draft experts serialized under mtp.* remain source MXFP4.
        # NextN exposes them as model.decoder.*; DSpark as stages.*.
        exclude_modules=[
            *(nvfp4_meta.get("exclude_modules") or []),
            "model.decoder.*",
            "stages.*",
        ],
        packed_modules_mapping=quant_config.packed_modules_mapping,
    )
    return HybridFp8NvFp4Config(fp8_config=quant_config, nvfp4_config=nvfp4_config)


def _check_platform_support(
    model_config: ModelConfig, quant_config: QuantizationConfig
) -> None:
    if not _is_npu:
        major, minor = get_device_capability()

        if major is not None and minor is not None:
            assert 0 <= minor < 10
            capability = major * 10 + minor
            if capability < quant_config.get_min_capability():
                raise ValueError(
                    f"The quantization method {model_config.quantization} "
                    "is not supported for the current GPU. "
                    f"Minimum capability: {quant_config.get_min_capability()}. "
                    f"Current capability: {capability}."
                )
    supported_dtypes = quant_config.get_supported_act_dtypes()
    if model_config.dtype not in supported_dtypes:
        raise ValueError(
            f"{model_config.dtype} is not supported for quantization "
            f"method {model_config.quantization}. Supported dtypes: "
            f"{supported_dtypes}"
        )


def quant_config_from_checkpoint(
    model_config: ModelConfig,
    load_config: LoadConfig,
    packed_modules_mapping: dict[str, list[str]],
    remap_prefix: dict[str, str] | None = None,
) -> QuantizationConfig | None:
    """Construct the config of ``model_config.quantization`` from the metadata in
    the checkpoint, or its online form when the checkpoint declares none."""
    quant_config = _quant_config_from_checkpoint(
        model_config, load_config, packed_modules_mapping, remap_prefix
    )
    if getattr(quant_config, "is_nvfp4_online", False):
        quant_config.set_quantize_dense_linears(
            not _is_moe_model(model_config, model_config.hf_config.architectures)
        )
    return quant_config


def _quant_config_from_checkpoint(
    model_config: ModelConfig,
    load_config: LoadConfig,
    packed_modules_mapping: dict[str, list[str]],
    remap_prefix: dict[str, str] | None,
) -> QuantizationConfig | None:
    method = model_config.quantization
    quant_cls = config_type(method)

    # GGUF doesn't have config file
    if method == "gguf":
        return quant_cls.from_config({})

    spec = resolve_checkpoint_quant_spec(model_config.hf_config)
    inline = spec.config if spec is not None else None
    if inline is not None and _is_inline_config_complete(method, inline):
        inline["packed_modules_mapping"] = packed_modules_mapping
        inline["hf_config"] = model_config.hf_config
        # This is only used by quantization methods that support requantization (e.g. from nvfp4/fp8 to mxfp4).
        if method in REQUANTIZATION_METHODS:
            inline["requantization_method"] = method
        draft_online = _quark_draft_online_quant_config(model_config, inline)
        if draft_online is not None:
            return draft_online
        quant_config = _resolve_explicit_draft_quant_config(
            model_config, quant_cls.from_config(inline)
        )
        _maybe_attach_checkpoint_tensor_names(quant_config, model_config, load_config)
        return quant_config

    source_path = model_config.model_path
    if method == "bitsandbytes":
        # In case of bitsandbytes/QLoRA, get quant config from the adapter model.
        extra_config = load_config.model_loader_extra_config or {}
        if "qlora_adapter_name_or_path" not in extra_config:
            return quant_cls.from_config({"adapter_name_or_path": ""})
        source_path = extra_config["qlora_adapter_name_or_path"]

    folder = _config_folder(source_path, model_config, load_config)
    config_filenames = quant_cls.get_config_filenames()
    if not config_filenames:
        return _online_quant_config(
            quant_cls, model_config, packed_modules_mapping, folder
        )

    config_files = [
        path
        for path in glob.glob(os.path.join(glob.escape(folder), "*.json"))
        if path.endswith(tuple(config_filenames))
    ]
    if not config_files:
        if method == "modelopt_mixed" and inline and inline.get("quantized_layers"):
            # An inline-only export may leave the KV cache unquantized.
            inline["packed_modules_mapping"] = packed_modules_mapping
            return _resolve_explicit_draft_quant_config(
                model_config, quant_cls.from_config(inline)
            )
        if method == "modelopt_fp4":
            # Without serialized metadata, quantize MoE expert weights online;
            # leave dense layers in source precision.
            if not issubclass(quant_cls, ModelOptFp4Config):
                quant_cls = ModelOptFp4Config
            return quant_cls.for_online_weight_quantization(packed_modules_mapping)
        if method.startswith("modelopt"):
            raise ValueError(
                f"{model_config.model_path} has no ModelOpt quantization config for "
                f"--quantization {method}. Quantize and export the model first with "
                "examples/usage/modelopt_quantize_and_export.py, then serve the export."
            )
        raise ValueError(f"Cannot find the config file for {method}")
    if len(config_files) > 1:
        raise ValueError(f"Found multiple config files for {method}: {config_files}")

    with open(config_files[0]) as f:
        config = unwrap_modelopt_quant_config(json.load(f))
    if remap_prefix is not None:
        # hf_quant_config.json lists ``exclude_modules``, config.json ``ignore``.
        exclude_key = "exclude_modules" if "exclude_modules" in config else "ignore"
        if exclude_key in config:
            config[exclude_key] = [
                replace_prefix(key, remap_prefix) for key in config[exclude_key]
            ]
    config["packed_modules_mapping"] = packed_modules_mapping
    if getattr(quant_cls, "needs_hf_config_for_sidecar", False):
        config["hf_config"] = model_config.hf_config
    if method == "bitsandbytes":
        config["adapter_name_or_path"] = source_path

    producer = (config.get("producer") or {}).get("name", "")
    if method.startswith("modelopt") and producer.startswith("modelopt"):
        quant_algo = config.get("quant_algo")
        if quant_algo is None:
            # (yizhang2077) workaround for nvidia/Llama-4-Maverick-17B-128E-Eagle3
            architecture = model_config.hf_config.architectures[0]
            if architecture != "LlamaForCausalLMEagle3":
                raise ValueError(
                    f"Invalid quant_config, quantization method: {method},"
                    f"hf architectures: {architecture}. "
                )
            return None
        serialized_cls = quant_cls
        if quant_algo == "FP8" or method == "modelopt_fp8":
            serialized_cls = ModelOptFp8Config
        elif "FP4" in quant_algo:
            serialized_cls = ModelOptFp4Config
        if not issubclass(quant_cls, serialized_cls):
            quant_cls = serialized_cls

    quant_config = _resolve_explicit_draft_quant_config(
        model_config, quant_cls.from_config(config)
    )
    _maybe_attach_checkpoint_tensor_names(
        quant_config, model_config, load_config, local_folder=folder
    )
    return quant_config


def _is_inline_config_complete(method: str, config: dict) -> bool:
    """Whether config.json alone describes the checkpoint, without its sidecar."""
    if method == "modelopt_mixed":
        # ModelOpt can put the layer map or KV-cache settings in the sidecar.
        return "quantized_layers" in config and (
            "kv_cache_quant_algo" in config or "kv_cache_scheme" in config
        )
    if method == "modelslim":
        # Backend-only ModelSlim metadata has its per-layer descriptions in
        # quant_model_description.json rather than config.json.
        return bool(config.keys() - {"quant_method"})
    return True


def _config_folder(
    source_path: str, model_config: ModelConfig, load_config: LoadConfig
) -> str:
    """A local folder holding the JSON configs of ``source_path``."""
    if os.path.isdir(source_path):
        return source_path
    with get_lock(source_path, load_config.download_dir):
        return snapshot_download(
            source_path,
            revision=model_config.revision,
            allow_patterns="*.json",
            cache_dir=load_config.download_dir,
            local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
            tqdm_class=DisabledTqdm,
        )


def _online_quant_config(
    quant_cls: type[QuantizationConfig],
    model_config: ModelConfig,
    packed_modules_mapping: dict[str, list[str]],
    folder: str,
) -> QuantizationConfig:
    """The config of a method that quantizes this checkpoint while it loads."""
    method = model_config.quantization
    if method == "mxfp8":
        if not issubclass(quant_cls, Fp8Config):
            quant_cls = Fp8Config
        return quant_cls(use_mxfp8=True, is_checkpoint_fp8_serialized=False)
    if method == "nvfp4":
        return quant_cls(packed_modules_mapping=packed_modules_mapping)
    if method != "quark_mxfp4":
        return quant_cls()

    # Some ModelOpt NVFP4 checkpoints store quant metadata only in
    # hf_quant_config.json; others duplicate it in config.json. Read
    # hf_quant_config.json first when present and FP4-typed.
    sidecar = os.path.join(folder, "hf_quant_config.json")
    if os.path.isfile(sidecar):
        with open(sidecar) as f:
            config = unwrap_modelopt_quant_config(json.load(f))
        if "FP4" in (config.get("quant_algo") or "").upper():
            producer = config.pop("producer", None) or {}
            config["quant_method"] = producer.get("name") or "modelopt"
            config["requantization_method"] = method
            config["packed_modules_mapping"] = packed_modules_mapping
            config["hf_config"] = model_config.hf_config
            return quant_cls.from_config(config)
    return quant_cls(online_scheme=method, hf_config=model_config.hf_config)


def _resolve_explicit_draft_quant_config(
    model_config: ModelConfig, quant_config: QuantizationConfig
) -> QuantizationConfig:
    if not (
        model_config.is_draft_model and model_config.is_draft_quantization_explicit
    ):
        return quant_config

    if model_config.quantization == "modelopt_fp4" and (
        isinstance(quant_config, ModelOptFp4Config)
        and quant_config.is_checkpoint_nvfp4_serialized
        and quant_config.is_layer_excluded("mtp.layers.0.mlp.experts")
    ):
        return ModelOptFp4Config.for_online_weight_quantization(
            quant_config.packed_modules_mapping
        )

    # MIXED_PRECISION exports can ship block-FP8 MTP experts; they resolve to
    # modelopt_mixed, so read the requested draft quantization from the spec args.
    if (
        isinstance(quant_config, ModelOptMixedPrecisionConfig)
        and get_spec().speculative_draft_model_quantization == "modelopt_fp4"
    ):
        quant_config.convert_block_fp8_experts_to_nvfp4()

    return quant_config


def _quark_draft_online_quant_config(
    model_config: ModelConfig, hf_quant_config: dict
) -> QuantizationConfig | None:
    """Explicit ``--speculative-draft-model-quantization quark_mxfp4`` on a Quark
    checkpoint whose MTP/NextN draft experts were exported in bf16 (listed under
    ``exclude``): quantize the draft's routed experts online to MXFP4 instead of
    running them through the bf16 MoE path. Only the draft model is affected; the
    target model keeps its serialized Quark scheme."""
    if not (
        model_config.is_draft_model
        and model_config.is_draft_quantization_explicit
        and model_config.quantization == "quark_mxfp4"
        and hf_quant_config.get("quant_method") == "quark"
        # ROCm + Qwen3.5 MTP draft only (validated combination); anything else is
        # left exactly as before.
        and is_hip()
        and is_qwen3_5_mtp_draft(model_config.hf_config)
    ):
        return None
    excluded = hf_quant_config.get("exclude") or []
    if not any(str(name).startswith("mtp.layers.0.mlp.experts") for name in excluded):
        return None
    from sglang.srt.layers.quantization.quark.config import QuarkConfig

    logger.info(
        "Draft MTP experts are unquantized in the Quark checkpoint; "
        "quantizing them online to MXFP4 (quark_mxfp4) for the draft model."
    )
    return QuarkConfig(online_scheme="quark_mxfp4", hf_config=model_config.hf_config)


def _maybe_attach_checkpoint_tensor_names(
    quant_config: QuantizationConfig | None,
    model_config: ModelConfig,
    load_config: LoadConfig,
    local_folder: str | None = None,
) -> None:
    if (
        quant_config is None
        or not hasattr(quant_config, "set_checkpoint_tensor_names")
        or not getattr(quant_config, "uses_checkpoint_tensor_manifest", True)
    ):
        return
    local_files_only = (
        huggingface_hub.constants.HF_HUB_OFFLINE
        or load_config.load_format == LoadFormat.DUMMY
    )
    tensor_names = inspect_safetensors_tensor_names(
        model_config.model_path,
        revision=model_config.revision,
        cache_dir=load_config.download_dir,
        local_files_only=local_files_only,
        local_folder=local_folder,
    )
    if tensor_names is not None:
        quant_config.set_checkpoint_tensor_names(tensor_names)
