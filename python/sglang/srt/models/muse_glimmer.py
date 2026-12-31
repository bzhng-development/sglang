# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import logging
import math
from array import array
from typing import Iterable, List, Optional, Tuple

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.vision_utils import (
    get_vision_cu_seqlens,
    get_vision_position_ids,
    get_vision_window_index,
)

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.batch_invariant_ops.batch_invariant_ops import (
    _matmul_persistent_triton,
    mean_dim,
)
from sglang.srt.distributed import tensor_model_parallel_all_gather
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.attention.vision import (
    VisionAttention,
    VisionAttentionMetadata,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.qk_norm import apply_qk_norm
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.rotary_embedding.utils import (
    apply_rotary_emb,
    apply_rotary_pos_emb_native_eager,
)
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
    require_vision_tower,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.model_loader.auto_loader import STANDARD_STACKED_MAPPING, WeightsMapper
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from sglang.srt.models.utils import permute_inv
from sglang.srt.multimodal.mm_utils import run_dp_sharded_mrope_vision_model
from sglang.srt.runtime_context import (
    get_exec,
    get_lora,
    get_mm,
    get_parallel,
    publish_role,
    should_skip_vision_tower,
)
from sglang.srt.utils import is_cpu, is_cuda
from sglang.srt.utils.device import is_sm100_supported

_is_cuda = is_cuda()
_is_cpu = is_cpu()

if _is_cuda:
    from sglang.kernels.ops.activation.rounded_silu_and_mul import rounded_silu_and_mul
    from sglang.kernels.ops.attention.rotary_triton import (
        scaled_bf16_rope,
        vision_fp32_rope,
    )
    from sglang.kernels.ops.attention.scaled_short_softmax import scaled_short_softmax
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
elif _is_cpu:
    _fused_sigmoid_mul_cpu = torch.ops.sgl_kernel.fused_sigmoid_mul_cpu

    def fused_sigmoid_mul(x, gate, inplace=True):
        if not inplace:
            x = x.clone()
        _fused_sigmoid_mul_cpu(x, gate)
        return x


logger = logging.getLogger(__name__)

# The four per-layer norms whose checkpoint weight is an offset from 1.0.
_OFFSET_NORM_SUFFIXES = (
    "input_layernorm.weight",
    "post_attn_norm.weight",
    "post_attention_layernorm.weight",
    "post_ffn_norm.weight",
)

_VISION_WEIGHT_PREFIXES = (
    "vision_encoder.",
    "vision_tower.",
    "vision_adapter.",
    "vision_projection.",
    "perception_emb_norm.",
)

# Shared by _vendor_weight_name and hf_to_sglang_mapper;
# a rule missing from one silently breaks the other.
_VENDOR_TO_SGLANG = WeightsMapper(
    orig_to_new_prefix={
        "model.language_model.": "model.",
        # The vision modules hang off the entry class, not off ``model``.
        "model.vision_": "vision_",
    },
    # Only the first matching substring is applied; keep these non-overlapping.
    orig_to_new_substr={
        "post_attention_layernorm": "post_attn_norm",
        "pre_feedforward_layernorm": "post_attention_layernorm",
        "post_feedforward_layernorm": "post_ffn_norm",
        "self_attn.gate_proj": "self_attn.output_gate_proj",
    },
)


def _vendor_weight_name(name: str) -> str:
    return _VENDOR_TO_SGLANG.apply_list([name])[0]


def _use_glimmer_15_norms(config, quant_config: QuantizationConfig | None) -> bool:
    # Select the checkpoint offset convention at load time, before BI is enabled.
    return (
        config.is_glimmer_1_5
        and (quant_config is None or config.glimmer_precision is not None)
        and _is_cuda
        and torch.get_default_dtype() == torch.bfloat16
        and publish_role() is not None
        and get_exec().deterministic.rl_on_policy_target == "megatron"
    )


def _use_megatron_bf16_parity(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and is_batch_invariant_mode_enabled()
        and publish_role() is not None
        and get_exec().deterministic.rl_on_policy_target == "megatron"
    )


def _bi_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    add_one: bool,
    post_add: torch.Tensor | None = None,
    next_norm: nn.Module | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if (
        x.shape[-1] == 6656
        and x.numel() < 2**31
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and (
            post_add is None
            or (
                post_add.is_contiguous()
                and post_add.shape == x.shape
                and post_add.dtype == x.dtype
            )
        )
        and is_sm100_supported()
    ):
        from sglang.kernels.ops.layernorm.bi_rmsnorm import bi_rmsnorm

        if (
            isinstance(next_norm, _MuseGlimmerOffsetRMSNorm)
            and next_norm.weight.dtype == x.dtype
            and next_norm.weight.is_contiguous()
            and x.numel() <= 16384 * 6656
        ):
            return bi_rmsnorm(
                x,
                weight,
                eps,
                add_one=add_one,
                post_add=post_add,
                next_offset=(next_norm.weight.data, next_norm.variance_epsilon),
            )
        out = bi_rmsnorm(x, weight, eps, add_one=add_one, post_add=post_add)
        return out if next_norm is None else (out, next_norm(out))
    fp = x.float()
    squared = mean_dim(fp * fp, dim=-1, keepdim=True)
    scale = (1.0 + weight.float()) if add_one else weight.float()
    out = ((fp * torch.rsqrt(squared + eps)) * scale).to(x.dtype)
    if post_add is not None:
        out = post_add + out
    return out if next_norm is None else (out, next_norm(out))


def _defer_projection_gather(x: torch.Tensor) -> torch.Tensor:
    # Preserve gather_output for LoRA sharding. The decoder gathers the
    # local projection after the adapter delta, just before post-norm.
    return x


def _post_norm_add(
    norm: nn.Module,
    x: torch.Tensor,
    residual: torch.Tensor,
    next_norm: nn.Module | None = None,
    output_gather=None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if output_gather is not None:
        if (
            isinstance(norm, _MuseGlimmerOffsetRMSNorm)
            and isinstance(next_norm, _MuseGlimmerOffsetRMSNorm)
            and _use_megatron_bf16_parity(x)
        ):
            result = output_gather.try_gather_norm(
                x,
                norm.weight.data,
                residual,
                next_norm.weight.data,
                norm.variance_epsilon,
                next_norm.variance_epsilon,
            )
            if result is not None:
                return result
        # The final layer, prefill and non-multicast devices still need
        # the complete projection before the reduction.
        x = output_gather(x)
    if (
        isinstance(norm, _MuseGlimmerOffsetRMSNorm)
        and _use_megatron_bf16_parity(x)
        and x.numel()
    ):
        return _bi_rms_norm(
            x,
            norm.weight.data,
            norm.variance_epsilon,
            add_one=True,
            post_add=residual,
            next_norm=next_norm,
        )
    out = residual + norm(x)
    return out if next_norm is None else (out, next_norm(out))


class _MuseGlimmerOffsetRMSNorm(GemmaRMSNorm):
    """GemmaRMSNorm using FP32 batch-invariant mean_dim for Glimmer 1.5 Megatron BF16."""

    def forward_cuda(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        post_residual_addition: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None and _use_megatron_bf16_parity(x):
            if x.numel() == 0:
                return x
            return _bi_rms_norm(
                x, self.weight.data, self.variance_epsilon, add_one=True
            )
        return super().forward_cuda(x, residual, post_residual_addition)


class _MuseGlimmerRMSNorm(RMSNorm):
    """RMSNorm using FP32 batch-invariant mean_dim for Glimmer 1.5 Megatron BF16."""

    def forward_cuda(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        post_residual_addition: torch.Tensor | None = None,
        quant_linear: nn.Module | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if (
            residual is None
            and quant_linear is None
            and not self.cast_x_before_out_mul
            and self.variance_size_override is None
            and self.override_orig_dtype is None
            and _use_megatron_bf16_parity(x)
        ):
            if x.numel() == 0:
                return x
            return _bi_rms_norm(
                x, self.weight.data, self.variance_epsilon, add_one=False
            )
        return super().forward_cuda(x, residual, post_residual_addition, quant_linear)


class _MuseGlimmerUnweightedRMSNorm(RMSNorm):
    """Affine-free RMSNorm using ATen's native fused kernel in Megatron BF16 BI mode."""

    def forward_cuda(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        post_residual_addition: torch.Tensor | None = None,
        quant_linear: nn.Module | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if (
            residual is None
            and quant_linear is None
            and not self.has_weight
            and self.variance_size_override is None
            and _use_megatron_bf16_parity(x)
        ):
            if x.numel() == 0:
                return x
            if not x.is_contiguous():
                x = x.contiguous()
            return torch.ops.aten._fused_rms_norm.default(
                x, (x.shape[-1],), None, self.variance_epsilon
            )[0]
        return super().forward_cuda(x, residual, post_residual_addition, quant_linear)


def _megatron_rotary_factors(
    positions: torch.Tensor, head_dim: int, base: float
) -> tuple[torch.Tensor, torch.Tensor]:
    # Megatron builds inverse frequencies on device. CPU rounding changes BF16
    # rotations even before the first sliding window fills.
    dims = torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device)
    inv_freq = 1.0 / (base ** (dims / head_dim))
    freqs = torch.outer(positions.flatten().float(), inv_freq)
    return freqs.cos(), freqs.sin()


def get_attention_sliding_window_size(config) -> int:
    return config.sliding_window - 1


def _output_projection(input_size, output_size, *, full_k, quant_config, prefix):
    # Keep each dot product intact to avoid rounding BF16 partial sums at TP boundaries.
    if full_k:
        return ColumnParallelLinear(
            input_size,
            output_size,
            bias=False,
            gather_output=True,
            quant_config=quant_config,
            prefix=prefix,
        )
    return RowParallelLinear(
        input_size, output_size, bias=False, quant_config=quant_config, prefix=prefix
    )


class MuseGlimmerMLP(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.full_k = config.glimmer_full_k_tp and get_parallel().tp_size > 1
        self.gather_input = tensor_model_parallel_all_gather
        self.gather_silu = None
        self.down_proj = _output_projection(
            config.intermediate_size,
            config.hidden_size,
            full_k=self.full_k,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        if config.hidden_act != "silu":
            raise ValueError(
                f"Muse Glimmer expects hidden_act=silu, got {config.hidden_act}"
            )
        self.act_fn = SiluAndMul()
        self.use_rounded_silu = (
            _use_glimmer_15_norms(config, quant_config) and is_sm100_supported()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        if (
            self.use_rounded_silu
            and _use_megatron_bf16_parity(gate_up)
            and gate_up.ndim == 2
            and gate_up.is_contiguous()
            and gate_up.numel() < 2**31
        ):
            if self.gather_silu is not None:
                gathered = self.gather_silu(gate_up)
                if gathered is not None:
                    return self.down_proj(gathered)[0]
            x = rounded_silu_and_mul(gate_up)
        else:
            x = self.act_fn(gate_up)
        if self.full_k:
            x = self.gather_input(x)
        x, _ = self.down_proj(x)
        return x


class MuseGlimmerAttention(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        tp_size = get_parallel().tp_size
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim

        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size

        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)

        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.query_scale = None
        if config.is_glimmer_1_5:
            self.query_scale = config.qk_scale_factor / math.sqrt(self.head_dim)
            self.scaling = 1.0 / math.sqrt(self.head_dim)
        else:
            self.scaling = config.qk_scale_factor / self.head_dim

        self.use_rope = config.no_rope_layers[layer_id] == 1
        self.is_sliding = config.layer_types[layer_id] == "sliding_attention"
        self.use_qk_norm = config.use_qk_norm
        self.use_output_gate = config.use_attn_output_gate
        self.gate_stream = None
        self.gather_gated = None

        # Keep each quantized projection and its scales separate. With adapters
        # active, expose one logical QKV to the rank and slot manager.
        lora = config.is_glimmer_1_5 and get_lora().enable_lora
        self.unfused_qkv = quant_config is not None and not lora
        qkv_config = quant_config
        if quant_config is not None:
            from sglang.srt.layers.quantization.glimmer_qkv import (
                SplitQKVConfig,
                split_projections,
            )

            if self.unfused_qkv:
                self.q_proj, self.k_proj, self.v_proj = split_projections(
                    config.hidden_size,
                    self.total_num_heads * self.head_dim,
                    self.total_num_kv_heads * self.head_dim,
                    max(1, tp_size // self.total_num_kv_heads),
                    quant_config,
                    prefix,
                )
            else:
                qkv_config = SplitQKVConfig(quant_config)
        if not self.unfused_qkv:
            self.qkv_proj = QKVParallelLinear(
                config.hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                bias=False,
                quant_config=qkv_config,
                prefix=add_prefix("qkv_proj", prefix),
            )
        self.full_k = config.glimmer_full_k_tp and tp_size > 1
        self.gather_input = tensor_model_parallel_all_gather
        self.o_proj = _output_projection(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            full_k=self.full_k,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )
        if self.use_output_gate:
            # LoRA distinguishes self_attn.gate_proj from the packed MLP gate.
            self.use_lora_gate = lora
            gate = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("output_gate_proj", prefix),
            )
            if self.use_lora_gate:
                self.gate_proj = gate
            else:
                self.output_gate_proj = gate

        qk_norm_cls = (
            _MuseGlimmerUnweightedRMSNorm
            if _use_glimmer_15_norms(config, quant_config)
            else RMSNorm
        )
        self.qk_norm = (
            qk_norm_cls(
                hidden_size=self.head_dim,
                eps=config.rms_norm_eps,
                has_weight=False,
            )
            if self.use_qk_norm
            else None
        )

        # Glimmer 1.5 uses NeoX pairs. Earlier configs default to adjacent pairs.
        self.rotary_emb = (
            get_rope(
                self.head_dim,
                rotary_dim=self.head_dim,
                max_position=config.max_position_embeddings,
                base=config.rope_theta,
                is_neox_style=config.rope_is_neox_style,
            )
            if self.use_rope
            else None
        )

        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=(
                get_attention_sliding_window_size(config) if self.is_sliding else -1
            ),
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

        self.fuse_qk = (
            isinstance(self.qk_norm, _MuseGlimmerUnweightedRMSNorm)
            and self.head_dim == 128
            and self.query_scale is not None
            and (self.rotary_emb is None or self.rotary_emb.is_neox_style)
            and is_sm100_supported()
            and torch.__version__.startswith("2.15.")
        )

    def _normalize_and_rotate(self, q, k, positions, rotary_factors):
        if self.qk_norm is not None:
            q, k = apply_qk_norm(
                q,
                k,
                q_norm=self.qk_norm,
                k_norm=self.qk_norm,
                head_dim=self.head_dim,
            )

        if (
            rotary_factors is not None
            and self.rotary_emb is not None
            and self.head_dim == 128
            and self.query_scale is not None
            and _is_cuda
        ):
            q, k = scaled_bf16_rope(
                q,
                k,
                *rotary_factors,
                self.query_scale,
                is_neox_style=self.rotary_emb.is_neox_style,
            )
        else:
            # Glimmer 1.5 rounds the scaled query before applying RoPE.
            if self.query_scale is not None:
                q = q * self.query_scale

            if self.rotary_emb is not None:
                if rotary_factors is not None:
                    cos, sin = rotary_factors
                    neox = self.rotary_emb.is_neox_style
                    q = apply_rotary_emb(
                        q.view(-1, self.num_heads, self.head_dim), cos, sin, neox
                    ).view_as(q)
                    k = apply_rotary_emb(
                        k.view(-1, self.num_kv_heads, self.head_dim), cos, sin, neox
                    ).view_as(k)
                else:
                    q, k = self.rotary_emb(positions, q, k)

        return q, k

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        rotary_factors: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        qkv = None
        if self.unfused_qkv:
            q, _ = self.q_proj(hidden_states)
            k, _ = self.k_proj(hidden_states)
            v, _ = self.v_proj(hidden_states)
        else:
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # Gate and attention depend only on the same input. Fork *after* QKV
        # so the gate can use the LoRA routes and projection scratch safely.
        gate = None
        if (
            self.gate_stream is not None
            and hidden_states.shape[0] <= 16
            and get_is_capture_mode()
            and forward_batch.forward_mode.is_decode()
        ):
            caller = torch.cuda.current_stream()
            self.gate_stream.wait_stream(caller)
            with torch.cuda.stream(self.gate_stream):
                projection = (
                    self.gate_proj if self.use_lora_gate else self.output_gate_proj
                )
                gate, _ = projection(hidden_states)

        if (
            self.fuse_qk
            and rotary_factors is not None
            and qkv is not None
            and qkv.numel() > 0
            and qkv.is_contiguous()
            and qkv.data_ptr() % 16 == 0
        ):
            from sglang.kernels.ops.attention.qk_rms_rope import qk_rms_rope

            q, k = qk_rms_rope(
                qkv,
                self.q_size,
                self.kv_size,
                *rotary_factors,
                self.qk_norm.variance_epsilon,
                self.query_scale,
                self.rotary_emb is not None,
            )
        else:
            q, k = self._normalize_and_rotate(q, k, positions, rotary_factors)

        attn_out = self.attn(q, k, v, forward_batch)

        if self.use_output_gate:
            if gate is None:
                projection = (
                    self.gate_proj if self.use_lora_gate else self.output_gate_proj
                )
                gate, _ = projection(hidden_states)
            else:
                caller.wait_stream(self.gate_stream)
            if self.gather_gated is not None and attn_out.shape[0] <= 32:
                gathered = self.gather_gated(attn_out, gate)
                if gathered is not None:
                    return self.o_proj(gathered)[0]
            if _is_cuda or _is_cpu:
                attn_out = fused_sigmoid_mul(attn_out, gate, inplace=True)
            else:
                attn_out = torch.sigmoid(gate) * attn_out

        if self.full_k:
            attn_out = self.gather_input(attn_out)
        out, _ = self.o_proj(attn_out)
        return out


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        # Keep the offset in checkpoint precision. Add one in FP32 during normalization.
        norm_cls = (
            _MuseGlimmerOffsetRMSNorm
            if _use_glimmer_15_norms(config, quant_config)
            else RMSNorm
        )
        self.input_layernorm = norm_cls(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = MuseGlimmerAttention(
            config,
            layer_id,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.post_attn_norm = norm_cls(config.hidden_size, eps=config.post_norm_eps)
        self.post_attention_layernorm = norm_cls(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = MuseGlimmerMLP(
            config, quant_config=quant_config, prefix=add_prefix("mlp", prefix)
        )
        self.post_ffn_norm = norm_cls(config.hidden_size, eps=config.post_norm_eps)
        self.output_gather = None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        forward_batch: ForwardBatch,
        rotary_factors: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        next_input_norm: nn.Module | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if isinstance(hidden_states, tuple):
            residual, hidden_states = hidden_states
        else:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            positions, hidden_states, forward_batch, rotary_factors
        )
        residual, hidden_states = _post_norm_add(
            self.post_attn_norm,
            hidden_states,
            residual,
            self.post_attention_layernorm,
            self.output_gather,
        )
        hidden_states = self.mlp(hidden_states)
        return _post_norm_add(
            self.post_ffn_norm,
            hidden_states,
            residual,
            next_input_norm,
            self.output_gather,
        )


class _NormalizedTextEmbedding:
    def __init__(self, embedding: nn.Module, norm: nn.Module):
        self.embedding = embedding
        self.norm = norm
        self.num_embeddings = embedding.num_embeddings

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.norm(self.embedding(input_ids))


class MuseGlimmerModel(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.use_glimmer_15_norms = _use_glimmer_15_norms(config, quant_config)
        embed_norm_cls = (
            _MuseGlimmerUnweightedRMSNorm if self.use_glimmer_15_norms else RMSNorm
        )
        self.embed_norm = (
            embed_norm_cls(
                config.hidden_size, eps=config.rms_norm_eps, has_weight=False
            )
            if config.normalize_tok_embeddings
            else None
        )
        self.layers = nn.ModuleList(
            [
                MuseGlimmerDecoderLayer(
                    config,
                    i,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        if (
            self.use_glimmer_15_norms
            and config.use_attn_output_gate
            and is_sm100_supported()
        ):
            gate_stream = torch.cuda.Stream()
            for layer in self.layers:
                layer.self_attn.gate_stream = gate_stream

        if config.glimmer_full_k_tp and is_sm100_supported():
            self._init_projection_gathers()
        # Reference MuseGlimmerFinalRMSNorm: weight is the scale, not an offset.
        final_norm_cls = _MuseGlimmerRMSNorm if self.use_glimmer_15_norms else RMSNorm
        self.norm = final_norm_cls(config.hidden_size, eps=config.rms_norm_eps)

        self.layers_to_capture: List[int] = []
        self.normalize_before_scatter = (
            config.is_glimmer_1_5 and self.embed_norm is not None
        )

    def _init_projection_gathers(self):
        from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
            MultimemAllGatherer,
            recommended_max_tokens,
        )

        parallel = get_parallel()
        if parallel.tp_size == 1 or parallel.nnodes != 1:
            return

        # Each projection gathers its input, consumes that borrowed view, then
        # gathers its output. The next input gather always uses a separate
        # buffer. The intervening collective synchronizes all ranks before
        # any buffer is reused, including when a gather falls back to NCCL.
        limit = min(16384, recommended_max_tokens(include_prefill=True, floor=64))
        attn = MultimemAllGatherer(limit, skip_entry_sync=True, use_pair_epoch=True)
        mlp = MultimemAllGatherer(limit, skip_entry_sync=True, use_pair_epoch=True)
        output = MultimemAllGatherer(limit, skip_entry_sync=True, use_pair_epoch=True)
        for layer in self.layers:
            layer.self_attn.gather_input = attn
            layer.mlp.gather_input = mlp
            if parallel.tp_size == 2 and self.use_glimmer_15_norms:
                layer.self_attn.gather_gated = attn.try_gather_gated
                layer.mlp.gather_silu = mlp.try_gather_silu
                layer.output_gather = output
                gather_op = _defer_projection_gather
            else:
                gather_op = output
            layer.self_attn.o_proj.gather_output_op = gather_op
            layer.mlp.down_proj.gather_output_op = gather_op

    def get_input_embeddings(self) -> nn.Module | _NormalizedTextEmbedding:
        if self.normalize_before_scatter:
            return _NormalizedTextEmbedding(self.embed_tokens, self.embed_norm)
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        embeddings_normalized: bool = False,
    ) -> torch.Tensor:
        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        if self.embed_norm is not None and not embeddings_normalized:
            hidden_states = self.embed_norm(hidden_states)

        rotary_factors = None
        if self.use_glimmer_15_norms and _use_megatron_bf16_parity(hidden_states):
            rotary_factors = _megatron_rotary_factors(
                positions, self.config.head_dim, self.config.rope_theta
            )

        aux_hidden_states = []
        for i, layer in enumerate(self.layers):
            if i in self.layers_to_capture:
                # The auxiliary stream always observes the unnormalized residual.
                aux_hidden_states.append(
                    hidden_states[0]
                    if isinstance(hidden_states, tuple)
                    else hidden_states
                )
            next_input_norm = None
            if rotary_factors is not None and i + 1 < len(self.layers):
                next_input_norm = self.layers[i + 1].input_layernorm
            hidden_states = layer(
                positions,
                hidden_states,
                forward_batch,
                rotary_factors,
                next_input_norm=next_input_norm,
            )

        hidden_states = self.norm(hidden_states)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


def muse_glimmer_bilinear_pos_embed_lookup(
    grid_thw: torch.Tensor, num_grid_per_side: int, *, use_ij_pos_encoding: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilinear resample of the position-embedding grid; returns (indices, weights) to gather-and-sum."""
    side = num_grid_per_side
    device = grid_thw.device
    index_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]
    weight_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]

    for t, h, w in grid_thw.tolist():
        # Legacy xy indexing swaps the sampled axes.
        if not use_ij_pos_encoding:
            h, w = w, h
        h_grid = (torch.arange(h, device=device).float() + 0.5) * (side / h) - 0.5
        w_grid = (torch.arange(w, device=device).float() + 0.5) * (side / w) - 0.5

        h_floor = torch.floor(h_grid).long()
        w_floor = torch.floor(w_grid).long()
        h_ceil = h_floor + 1
        w_ceil = w_floor + 1
        h_frac = h_grid - h_floor.float()
        w_frac = w_grid - w_floor.float()

        h_floor_valid = (h_floor >= 0) & (h_floor <= side - 1)
        h_ceil_valid = (h_ceil >= 0) & (h_ceil <= side - 1)
        w_floor_valid = (w_floor >= 0) & (w_floor <= side - 1)
        w_ceil_valid = (w_ceil >= 0) & (w_ceil <= side - 1)
        h_floor = h_floor.clamp(0, side - 1)
        h_ceil = h_ceil.clamp(0, side - 1)
        w_floor = w_floor.clamp(0, side - 1)
        w_ceil = w_ceil.clamp(0, side - 1)

        h_floor_offset = h_floor * side
        h_ceil_offset = h_ceil * side
        corner_indices = [
            (h_floor_offset[:, None] + w_floor[None, :]).flatten(),
            (h_floor_offset[:, None] + w_ceil[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_floor[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_ceil[None, :]).flatten(),
        ]
        corner_weights = [
            (
                (1 - h_frac)[:, None]
                * (1 - w_frac)[None, :]
                * (h_floor_valid[:, None] & w_floor_valid[None, :])
            ).flatten(),
            (
                (1 - h_frac)[:, None]
                * w_frac[None, :]
                * (h_floor_valid[:, None] & w_ceil_valid[None, :])
            ).flatten(),
            (
                h_frac[:, None]
                * (1 - w_frac)[None, :]
                * (h_ceil_valid[:, None] & w_floor_valid[None, :])
            ).flatten(),
            (
                h_frac[:, None]
                * w_frac[None, :]
                * (h_ceil_valid[:, None] & w_ceil_valid[None, :])
            ).flatten(),
        ]
        for corner in range(4):
            index_parts[corner].append(corner_indices[corner].repeat(t))
            weight_parts[corner].append(corner_weights[corner].repeat(t))

    indices = torch.stack([torch.cat(part) for part in index_parts])
    weights = torch.stack([torch.cat(part) for part in weight_parts])
    return indices, weights


class MuseGlimmerVisionPatchEmbedder(nn.Module):
    """Linear patch projection plus a bilinearly resampled learned position grid."""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.num_grid_per_side = config.pos_emb_height
        self.use_ij_pos_encoding = config.use_ij_pos_encoding
        self.patch_embedding = ReplicatedLinear(
            config.patch_temporal * 3 * config.patch_size**2,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("patch_embedding", prefix),
        )
        self.position_embedding_table = nn.Embedding(
            config.pos_emb_height * config.pos_emb_width, config.hidden_size
        )

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        embeddings, _ = self.patch_embedding(pixel_values)
        indices, weights = muse_glimmer_bilinear_pos_embed_lookup(
            grid_thw,
            self.num_grid_per_side,
            use_ij_pos_encoding=self.use_ij_pos_encoding,
        )
        indices = indices.to(embeddings.device)
        weights = weights.to(device=embeddings.device, dtype=torch.float32)
        pos_embeds = (
            self.position_embedding_table(indices).float() * weights[:, :, None]
        ).sum(0)
        return embeddings + pos_embeds.to(embeddings.dtype)


class MuseGlimmerVisionRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, position_ids: torch.Tensor, *, megatron: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Megatron casts the frequency buffer with the model before computing FP32 angles.
        inv_freq = self.inv_freq.bfloat16() if megatron else self.inv_freq
        freqs = position_ids.float()[:, :, None] * inv_freq[None, None, :]
        freq = torch.cat([freqs[:, 0], freqs[:, 1]], dim=-1)
        return freq.cos(), freq.sin()


class MuseGlimmerVisionMLP(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        replicate: bool = False,
    ):
        super().__init__()
        self.fc1 = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            bias=True,
            quant_config=quant_config,
            parallel_group="replicated" if replicate else None,
            prefix=add_prefix("fc1", prefix),
        )
        self.fc2 = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=True,
            quant_config=quant_config,
            parallel_group="replicated" if replicate else None,
            prefix=add_prefix("fc2", prefix),
        )
        self.act = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.fc1(x)
        x = self.act(x)
        x, _ = self.fc2(x)
        return x


def _megatron_vision_norm(x: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:
    from sglang.srt.batch_invariant_ops.glimmer import vision_layer_norm

    return vision_layer_norm(x, norm.weight, norm.bias, norm.eps)[0]


def _packed_vision_linear(x: torch.Tensor, layer: nn.Module) -> torch.Tensor:
    return layer(x)[0]


def _megatron_vision_linear(x: torch.Tensor, layer: nn.Module) -> torch.Tensor:
    # Add bias to the FP32 accumulator before rounding to BF16.
    if is_sm100_supported():
        return _matmul_persistent_triton(
            x,
            layer.weight.t(),
            out_dtype=x.dtype,
            bias=layer.bias,
            bias_before_cast=True,
        )
    return _matmul_persistent_triton(
        x, layer.weight.t(), out_dtype=torch.float32, bias=layer.bias
    ).to(x.dtype)


def _megatron_vision_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Each call handles one image or window. Match Megatron's native BMM
    # reduction, including a partial final tile when patches % 8 == 4.
    # aten::bmm without out would run the worker-wide Triton override.
    out = a.new_empty((a.size(0), a.size(1), b.size(2)))
    return torch.ops.aten.bmm.out(a, b, out=out)


def _megatron_vision_softmax(scores: torch.Tensor, scale: float) -> torch.Tensor:
    # The warp reduction must follow the trainer's softmax implementation.
    if (
        _is_cuda
        and scores.is_cuda
        and is_sm100_supported()
        and torch.__version__.startswith("2.15.")
        and scores.dtype == torch.bfloat16
        and scores.is_contiguous()
        and 32 <= scores.size(-1) <= 2048
        and 0 < scores.numel() < 2**31
    ):
        return scaled_short_softmax(scores, scale)
    return (scores * scale).softmax(dim=-1, dtype=torch.float32).to(scores.dtype)


class MuseGlimmerVisionEncoderLayer(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        replicate: bool = False,
    ):
        super().__init__()
        self.packed_vision = (
            quant_config is not None and quant_config.get_name() == "glimmer_precision"
        )
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = VisionAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            projection_size=config.num_attention_heads * config.head_dim,
            use_qkv_parallel=True,
            use_data_parallel=replicate,
            qkv_bias=True,
            proj_bias=True,
            flatten_batch=True,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )
        self.mlp = MuseGlimmerVisionMLP(
            config,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
            replicate=replicate,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        forward_metadata: VisionAttentionMetadata,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            forward_metadata=forward_metadata,
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))

    def forward_megatron(
        self,
        x: torch.Tensor,
        lengths: list[int],
        cos: torch.Tensor,
        sin: torch.Tensor,
        linear=_megatron_vision_linear,
    ) -> torch.Tensor:
        if self.packed_vision:
            linear = _packed_vision_linear
        normed = _megatron_vision_norm(x, self.norm1)
        qkv = linear(normed, self.attn.qkv_proj)
        head_dim = self.attn.head_size
        q, k, v = qkv.view(len(x), 3, -1, head_dim).unbind(1)
        if is_sm100_supported() and q.shape[1:] == (16, 96) and q.is_cuda:
            q, k = vision_fp32_rope(q, k, cos, sin)
        else:
            q, k = apply_rotary_pos_emb_native_eager(q, k, cos, sin)

        # The trainer rounds attention scores before the FP32 softmax.
        outputs = []
        for qi, ki, vi in zip(q.split(lengths), k.split(lengths), v.split(lengths)):
            qi, ki, vi = (t.transpose(0, 1) for t in (qi, ki, vi))
            scores = _megatron_vision_bmm(qi, ki.transpose(1, 2))
            probs = _megatron_vision_softmax(scores, head_dim**-0.5)
            outputs.append(_megatron_vision_bmm(probs, vi).transpose(0, 1))
        context = torch.cat(outputs).reshape(len(x), -1)
        x = x + linear(context, self.attn.proj)
        normed = _megatron_vision_norm(x, self.norm2)
        up = linear(normed, self.mlp.fc1)
        return x + linear(nn.functional.gelu(up), self.mlp.fc2)


class MuseGlimmerVisionModel(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        use_megatron_vision: bool = False,
    ):
        super().__init__()
        self.config = config
        self.use_megatron_vision = use_megatron_vision
        self.merge_size = config.merge_size
        self.spatial_merge_size = config.merge_size
        self.out_hidden_size = config.hidden_size * config.merge_size**2
        self.use_data_parallel = get_mm().mm_enable_dp_encoder
        self.patch_size = config.patch_size
        # Square position grid; the window is the full extent of that grid.
        self.window_size = config.pos_emb_height * config.patch_size
        self.attention_types = config.attention_types

        self.patch_embedder = MuseGlimmerVisionPatchEmbedder(
            config,
            quant_config=quant_config,
            prefix=add_prefix("patch_embedder", prefix),
        )
        self.rotary_emb = MuseGlimmerVisionRotaryEmbedding(
            config.head_dim, config.rope_theta
        )
        self.ln_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layers = nn.ModuleList(
            [
                MuseGlimmerVisionEncoderLayer(
                    config,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                    replicate=use_megatron_vision or self.use_data_parallel,
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.ln_post = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    @property
    def dtype(self) -> torch.dtype:
        return self.ln_pre.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.ln_pre.weight.device

    def pixel_shuffle(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Fold each ``merge_size x merge_size`` patch block into one wider token."""
        factor = self.merge_size
        dim = hidden_states.shape[-1]
        outputs = []
        offset = 0

        for t, h, w in grid_thw.tolist():
            t, h, w = int(t), int(h), int(w)
            num_tokens = t * h * w
            chunk = hidden_states[offset : offset + num_tokens]
            offset += num_tokens

            num_out_per_frame = (h // factor) * (w // factor)
            block_perm = torch.arange(h * w, device=hidden_states.device)
            block_perm = (
                block_perm.view(h // factor, factor, w // factor, factor)
                .permute(0, 2, 1, 3)
                .reshape(-1)
            )
            if t > 1:
                frame_offsets = (
                    torch.arange(t, device=hidden_states.device) * h * w
                ).view(t, 1)
                block_perm = (block_perm.unsqueeze(0) + frame_offsets).reshape(-1)

            merged = chunk[block_perm].view(t * num_out_per_frame, factor * factor, dim)
            merged = (
                merged.permute(0, 2, 1)
                .contiguous()
                .view(t * num_out_per_frame, dim * factor * factor)
            )
            outputs.append(merged)

        return torch.cat(outputs, dim=0)

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
        hidden_states = self.patch_embedder(pixel_values, grid_thw)
        megatron = self.use_megatron_vision and _use_megatron_bf16_parity(hidden_states)
        hidden_states = (
            _megatron_vision_norm(hidden_states, self.ln_pre)
            if megatron
            else self.ln_pre(hidden_states)
        )

        cu_seqlens = get_vision_cu_seqlens(grid_thw).to(self.device)
        window_index, cu_window_seqlens = get_vision_window_index(
            grid_thw,
            spatial_merge_size=1,
            window_size=self.window_size,
            patch_size=self.patch_size,
        )
        window_index = window_index.to(self.device)
        cu_window_seqlens = cu_window_seqlens.to(self.device)

        # The reference offsets patch coordinates by 1 and orders them (w, h).
        position_ids = get_vision_position_ids(grid_thw, spatial_merge_size=1)
        position_ids = (position_ids.flip(-1) + 1).to(self.device)

        hidden_states = hidden_states[window_index]
        cos, sin = self.rotary_emb(position_ids[window_index], megatron=megatron)
        if megatron:
            lengths = {
                "full_attention": cu_seqlens.diff().tolist(),
                "window_attention": cu_window_seqlens.diff().tolist(),
            }
            cos, sin = cos.repeat(1, 2), sin.repeat(1, 2)
            from sglang.srt.batch_invariant_ops.glimmer import vision_blas

            with vision_blas(_megatron_vision_linear) as linear:
                for layer, kind in zip(self.layers, self.attention_types, strict=True):
                    hidden_states = layer.forward_megatron(
                        hidden_states, lengths[kind], cos, sin, linear
                    )
            hidden_states = _megatron_vision_norm(
                hidden_states[permute_inv(window_index)], self.ln_post
            )
            return self.pixel_shuffle(hidden_states, grid_thw)

        position_embeddings = (
            cos.to(self.dtype),
            sin.to(self.dtype),
        )

        metadata_by_type = {
            "full_attention": prepare_vision_attention_metadata(
                cu_seqlens, device=self.device
            ),
            "window_attention": prepare_vision_attention_metadata(
                cu_window_seqlens, device=self.device
            ),
        }
        cu_seqlens_by_type = {
            "full_attention": cu_seqlens,
            "window_attention": cu_window_seqlens,
        }

        hidden_states = hidden_states.unsqueeze(0)
        for i, layer in enumerate(self.layers):
            attention_type = self.attention_types[i]
            hidden_states = layer(
                hidden_states,
                cu_seqlens=cu_seqlens_by_type[attention_type],
                position_embeddings=position_embeddings,
                forward_metadata=metadata_by_type[attention_type],
            )
        hidden_states = hidden_states.squeeze(0)

        hidden_states = hidden_states[permute_inv(window_index)]
        hidden_states = self.ln_post(hidden_states)
        return self.pixel_shuffle(hidden_states, grid_thw)


class MuseGlimmerVisionAdapter(nn.Module):
    """Two-layer projector between the shuffled ViT output and the decoder width."""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        replicate: bool = False,
    ):
        super().__init__()
        sharded_size = config.padded_projector_hidden_size
        self.fc1 = ColumnParallelLinear(
            config.out_hidden_size,
            sharded_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="replicated" if replicate else None,
            prefix=add_prefix("fc1", prefix),
        )
        self.fc2 = RowParallelLinear(
            sharded_size,
            config.projector_hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="replicated" if replicate else None,
            prefix=add_prefix("fc2", prefix),
        )
        self.act = ACT2FN[config.projector_hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.fc1(x)
        x = self.act(x)
        x, _ = self.fc2(x)
        return self.act(x)


class MuseGlimmerLogitsProcessor(LogitsProcessor):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self._use_paired_gather = (
            config.glimmer_full_k_tp
            and self.rl_on_policy_target == "megatron"
            and self.do_tensor_parallel_all_gather
            and not self.use_attn_tp_group
            and not self.do_tensor_parallel_all_gather_dp_attn
            and self.final_logit_softcapping is not None
            and get_parallel().tp_size == 2
            and get_parallel().nnodes == 1
            and is_sm100_supported()
        )
        if self._use_paired_gather:
            from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
                MultimemAllGatherer,
            )

            # Bound the symmetric allocation even under large graph batch limits.
            self._logits_gatherer = MultimemAllGatherer(max_tokens=128)

    def prebuild_logits_gatherer(self, *, shard_width: int, dtype: torch.dtype) -> bool:
        if self._use_paired_gather:
            return self._logits_gatherer.prebuild(
                hidden_size=2 * shard_width, dtype=torch.bfloat16
            )
        return super().prebuild_logits_gatherer(shard_width=shard_width, dtype=dtype)

    def _gather_logit_shards(self, logits: torch.Tensor) -> torch.Tensor:
        if (
            self._use_paired_gather
            and logits.dtype == torch.float32
            and logits.is_contiguous()
            and 0 < logits.shape[0] <= 128
        ):
            # Transport both halves without rounding. The fused softcap consumes
            # this borrowed buffer and writes an independent FP32 result. Even
            # adjacent logprob chunks must wait for readers before reusing it.
            pairs = self._logits_gatherer.try_gather(
                logits.view(torch.bfloat16), require_entry_sync=True
            )
            if pairs is not None and pairs.is_contiguous():
                return pairs.view(torch.float32).unsqueeze(0)
        return super()._gather_logit_shards(logits)

    def _logits_dtype(self, dtype: torch.dtype) -> torch.dtype:
        return torch.float32

    def lm_head_scratch_bytes(
        self, hidden_states: torch.Tensor, lm_head: VocabParallelEmbedding
    ) -> tuple[int, int]:
        fixed, per_row = super().lm_head_scratch_bytes(hidden_states, lm_head)
        projection_dtype = super()._logits_dtype(hidden_states.dtype)
        if projection_dtype != torch.float32:
            width = (
                lm_head.num_embeddings_per_partition
                if isinstance(lm_head, VocabParallelEmbedding)
                else lm_head.weight.shape[0]
            )
            per_row += width * projection_dtype.itemsize
        return fixed, per_row

    def _compute_lm_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None = None,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Keep the projection in model precision and scale its result in FP32.
        logits = super()._compute_lm_head(
            hidden_states, lm_head, embedding_bias, out=out
        )
        return logits.float()


class MuseGlimmerForCausalLM(nn.Module):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    checkpoint_uses_vendor_names = False

    builds_vision_tower = False

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.glimmer_quant = None
        if config.glimmer_precision is not None:
            from sglang.srt.layers.quantization.glimmer_precision import (
                GlimmerPrecisionConfig,
            )

            if (
                not _use_glimmer_15_norms(config, quant_config)
                or not is_sm100_supported()
                or (get_parallel().tp_size > 1 and not config.glimmer_full_k_tp)
            ):
                raise ValueError(
                    "Glimmer precision requires 1.5 Megatron BF16 on SM100/103 with intact K reductions"
                )
            quant_config = self.glimmer_quant = GlimmerPrecisionConfig(
                config.glimmer_precision, quant_config
            )
        self.quant_config = quant_config
        if config.glimmer_full_k_tp and (
            not _use_glimmer_15_norms(config, quant_config)
            or get_parallel().attn_tp_size != get_parallel().tp_size
        ):
            raise ValueError(
                "glimmer_full_k_tp requires BF16 Glimmer 1.5 with Megatron on-policy "
                "inference and the same attention and model TP groups"
            )
        self.checkpoint_norms_are_absolute = (
            quant_config is not None and quant_config.get_name() == "gguf"
        )

        if config.output_soft_cap_temp is not None:
            config.final_logit_softcapping = config.output_soft_cap_temp

        self.model = MuseGlimmerModel(
            config, quant_config=quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            # Pad vocab to 128-align for the MXFP8 kernel.
            padding_size=128,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        processor = (
            MuseGlimmerLogitsProcessor if config.is_glimmer_1_5 else LogitsProcessor
        )
        self.logits_processor = processor(config, logit_scale=config.output_multiplier)
        self.capture_aux_hidden_states = False

    def should_apply_lora(self, module_name: str) -> bool:
        return module_name.startswith("model.layers.")

    def get_attention_sliding_window_size(self):
        return get_attention_sliding_window_size(self.config)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )

    def set_dflash_layers_to_capture(self, layer_ids: List[int]):
        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for aux hidden capture."
            )
        num_layers = len(self.model.layers)
        bad = [i for i in layer_ids if not 0 <= i < num_layers]
        if bad:
            raise ValueError(
                f"DFLASH target layer ids {bad} are out of range for a "
                f"{num_layers}-layer Muse Glimmer target."
            )
        self.capture_aux_hidden_states = True
        self.model.layers_to_capture = list(layer_ids)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = STANDARD_STACKED_MAPPING.mappings
        params_dict = dict(self.named_parameters())
        loaded = 0
        precision = getattr(self, "glimmer_quant", None)
        if precision is not None:
            precision.begin()

        for name, loaded_weight in weights:
            # SGLang derives RoPE itself; the checkpoint ships a cached freqs buffer.
            if "rotary_emb.freqs" in name or "rotary_emb.inv_freq" in name:
                continue
            if not self.builds_vision_tower and name.removeprefix("model.").startswith(
                _VISION_WEIGHT_PREFIXES
            ):
                continue

            if self.checkpoint_uses_vendor_names:
                name = _vendor_weight_name(name)
            if precision is not None:
                precision.observe(name, loaded_weight)
            if ".self_attn." in name and name not in params_dict:
                prefix, suffix = name.split(".self_attn.", 1)
                if suffix.startswith("output_gate_proj."):
                    name = name.replace(".output_gate_proj.", ".gate_proj.")
                elif suffix.startswith(("q_proj.", "k_proj.", "v_proj.")):
                    child = f"{prefix}.self_attn.qkv_proj.{suffix}"
                    if child in params_dict:
                        name = child

            if (
                not self.model.use_glimmer_15_norms
                and not self.checkpoint_norms_are_absolute
                and name.endswith(_OFFSET_NORM_SUFFIXES)
            ):
                loaded_weight = loaded_weight + 1.0

            # ModelOpt holds KV scales on self_attn, not self_attn.attn.
            if name.endswith((".k_scale", ".v_scale")):
                remapped = maybe_remap_kv_scale_name(name, params_dict)
                if remapped is None:
                    continue
                name = remapped

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "output_gate_proj" in name:
                    continue
                mapped = name.replace(weight_name, param_name)
                if mapped not in params_dict:
                    continue
                param = params_dict[mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded += 1
                break
            else:
                if name not in params_dict:
                    if precision is not None:
                        raise ValueError(f"Unexpected Glimmer checkpoint tensor {name}")
                    logger.warning(
                        "Muse Glimmer: unexpected checkpoint weight %s", name
                    )
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded += 1

        if precision is not None:
            precision.finish()
        logger.info("Muse Glimmer: loaded %d weight tensors", loaded)


class MuseGlimmerForConditionalGeneration(MuseGlimmerForCausalLM):
    """Vendor multimodal HF export: the MuseGlimmerForCausalLM decoder plus the image tower."""

    # Only this class reads vendor-named checkpoints, so only it needs the mapper.
    hf_to_sglang_mapper = _VENDOR_TO_SGLANG
    checkpoint_uses_vendor_names = True
    builds_vision_tower = True
    vision_weight_prefixes = _VISION_WEIGHT_PREFIXES

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        quant_config = self.quant_config
        self.language_model_only = bool(config.language_model_only)
        if should_skip_vision_tower(config):
            self.builds_vision_tower = False
            self.vision_tower = None
            self.vision_adapter = None
            self.vision_projection = None
            self.perception_emb_norm = None
            return
        if config.vision_config is None:
            raise ValueError(
                "MuseGlimmerForConditionalGeneration needs a vision_config; a checkpoint "
                "with no vision tower should declare MuseGlimmerForCausalLM instead."
            )
        # Megatron replicates the vision tower and adapter across decoder TP ranks.
        self.vision_tower = MuseGlimmerVisionModel(
            config.vision_config,
            quant_config=quant_config,
            prefix=add_prefix("vision_tower", prefix),
            use_megatron_vision=self.model.use_glimmer_15_norms,
        )
        self.vision_adapter = MuseGlimmerVisionAdapter(
            config,
            quant_config=quant_config,
            prefix=add_prefix("vision_adapter", prefix),
            replicate=self.model.use_glimmer_15_norms
            or self.vision_tower.use_data_parallel,
        )
        self.vision_projection = ReplicatedLinear(
            config.projector_hidden_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("vision_projection", prefix),
        )
        norm_cls = (
            _MuseGlimmerUnweightedRMSNorm
            if self.model.use_glimmer_15_norms
            else RMSNorm
        )
        self.perception_emb_norm = norm_cls(
            config.hidden_size, eps=config.rms_norm_eps, has_weight=False
        )

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        vision_tower = require_vision_tower(self.vision_tower, type(self).__name__)
        pixel_values = torch.cat([item.feature for item in items], dim=0)
        image_grid_thw = torch.cat([item.image_grid_thw for item in items], dim=0).cpu()
        assert pixel_values.dim() == 2, pixel_values.dim()
        assert image_grid_thw.dim() == 2, image_grid_thw.dim()

        if vision_tower.use_data_parallel:
            # Empty ranks allocate gather buffers from the input dtype and device.
            features = run_dp_sharded_mrope_vision_model(
                vision_tower,
                pixel_values.to(device=vision_tower.device, dtype=vision_tower.dtype),
                image_grid_thw.tolist(),
                rope_type="rope_3d",
            )
        else:
            features = vision_tower(pixel_values, image_grid_thw)
        features = self.vision_adapter(features)
        features, _ = self.vision_projection(features)
        return self.perception_emb_norm(features)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        if self.language_model_only:
            # Embed here: prefill BCG captures input_embeds.
            if input_embeds is None:
                input_embeds = self.get_input_embeddings()(input_ids)
                if forward_batch.input_embeds is not None:
                    forward_batch.input_embeds.copy_(input_embeds)
                    input_embeds = forward_batch.input_embeds
            hidden_states = self.model(None, positions, forward_batch, input_embeds)
        else:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model,
                multimodal_model=self,
                positions=positions,
                embeddings_normalized=self.model.normalize_before_scatter,
            )

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )


EntryClass = [MuseGlimmerForCausalLM, MuseGlimmerForConditionalGeneration]
