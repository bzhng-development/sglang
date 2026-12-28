# Copyright 2025 SGLang Team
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
"""
KV cache quantization strategy pattern.

Three-player design:
  quant_method (pure compute)  ►  Pool (buffer + batch dequant)  ►  Backend (view adaptation)

Why do we need attention access rules?
- Problem: torch.float4_e2m1fn_x2 only describes packed FP4 storage. It does
  not say whether the recipe is NVFP4 or fp4_mx_block16, nor how scales are
  interpreted.
- Problem: prefill and decode may use different KV views for the same recipe.
  For example, NVFP4 uses a FlashInfer dequant workspace for prefill, but TRTLLM
  MHA consumes native packed FP4 plus scales for decode.
- Problem: putting these recipe/backend combinations directly into each backend
  as dtype checks makes unsupported paths hard to spot and future recipes hard
  to add safely.
- Approach: the bottom registry declares KVCacheAttentionAccess entries for
  each recipe. A backend resolves one entry by (phase, backend_name, tags),
  then either uses the declared access pattern or fails fast if that
  combination is unsupported.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

import torch
from torch import Tensor


class KVCacheAttentionPhase(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"


class KVCacheAttentionAccessKind(str, Enum):
    # KV cache is already in the dtype/layout expected by the attention backend.
    PLAIN = "plain"
    # KV cache is stored quantized, then dequantized and decompressed into a
    # temporary workspace before attention.
    DEQUANT_WORKSPACE = "dequant_workspace"
    # Attention backend directly consumes FP4 KV cache storage and scales.
    NATIVE_FP4 = "native_fp4"


@dataclass(frozen=True)
class KVCacheBackendMatcher:
    exact: frozenset[str] = frozenset()
    tags: frozenset[str] = frozenset()
    any_backend: bool = False

    def matches(self, backend_name: str, backend_tags: Iterable[str]) -> bool:
        backend_tags = frozenset(backend_tags)
        return (
            self.any_backend
            or backend_name in self.exact
            or (bool(self.tags) and self.tags.issubset(backend_tags))
        )


@dataclass(frozen=True)
class KVCacheAttentionAccess:
    """Describes how one attention backend reads KV cache for one phase.

    Fields:
    - phase: prefill or decode stage where this rule applies.
    - kind: access mode, such as plain KV, dequant workspace, or native FP4.
    - backend_matcher: backend names/tags that select this rule, e.g.
      exact={"trtllm_mha"} or a FlashInfer dequant-workspace tag.
    - storage_dtype: dtype stored in the KV pool, e.g. torch.float4_e2m1fn_x2.
    - attention_kv_dtype: dtype consumed by attention after any conversion, e.g.
      FP8 workspace for FlashInfer prefill or packed FP4 for TRTLLM decode.
    - scale_recipe: scale semantics for this FP4 recipe, e.g. "nvfp4" or
      "fp4_mx_block16".
    - workspace_dtype: temporary workspace dtype for dequant/decompress paths;
      None means no temporary workspace is needed.
    """

    phase: KVCacheAttentionPhase
    kind: KVCacheAttentionAccessKind
    backend_matcher: KVCacheBackendMatcher
    storage_dtype: torch.dtype | None = None
    attention_kv_dtype: torch.dtype | None = None
    scale_recipe: str | None = None
    workspace_dtype: torch.dtype | None = None

    def matches(self, phase, backend_name: str, backend_tags: Iterable[str]) -> bool:
        return self.phase == KVCacheAttentionPhase(
            phase
        ) and self.backend_matcher.matches(backend_name, backend_tags)


class KVCacheQuantMethodBase(ABC):
    """Abstract base for KV cache quantization strategies.

    Owns the quantize/dequantize computation.  The Pool owns the buffers and
    orchestrates the batch dequant loop.  Backends only do view/reshape.
    """

    name: str
    SCALE_BLOCK_SIZE: int = 1

    def attention_accesses(self) -> tuple[KVCacheAttentionAccess, ...]:
        return KV_CACHE_ATTENTION_ACCESS_REGISTRY.get(self.name, ())

    def configure_attention_backends(
        self, prefill_backend: str, decode_backend: str
    ) -> None:
        """Select the accesses that this server will actually instantiate.

        Keeping this selection on the recipe object lets memory allocation
        omit compatibility workspaces/layouts that the chosen backend pair can
        never read. Directly-constructed methods retain the complete registry,
        which is useful for introspection and backwards-compatible unit tests.
        """
        selected = []
        for phase, backend in (
            (KVCacheAttentionPhase.PREFILL, prefill_backend),
            (KVCacheAttentionPhase.DECODE, decode_backend),
        ):
            access = self.resolve_attention_access(phase, backend)
            if access is not None:
                selected.append(access)
        self._active_attention_accesses = tuple(selected)

    def configure_attention_backends_from_server_args(self, server_args) -> None:
        """Select accesses from the resolved per-phase attention backends.

        Attention backend resolution is declaration based: model hooks can
        override a pristine ``ServerArgs`` without mutating its raw fields.
        Always use the public resolution projection here instead of depending
        on a private ``ServerArgs`` helper, and keep pool sizing/allocation on
        the same selection path.
        """
        from sglang.srt.arg_groups.model_override_base import (
            attention_backends_of,
            resolved_view,
        )

        self.configure_attention_backends(
            *attention_backends_of(resolved_view(server_args))
        )

    def active_attention_accesses(self) -> tuple[KVCacheAttentionAccess, ...]:
        return getattr(self, "_active_attention_accesses", self.attention_accesses())

    def resolve_attention_access(
        self, phase, backend_name: str, backend_tags: Iterable[str] = ()
    ) -> KVCacheAttentionAccess | None:
        for access in self.attention_accesses():
            if access.matches(phase, backend_name, backend_tags):
                return access
        return None

    def describe_attention_accesses(self, phase=None) -> str:
        accesses = self.attention_accesses()
        if phase is not None:
            phase = KVCacheAttentionPhase(phase)
            accesses = tuple(access for access in accesses if access.phase == phase)
        if not accesses:
            return "none"
        return "; ".join(
            f"{access.phase.value}:{access.kind.value}:"
            f"exact={sorted(access.backend_matcher.exact)}:"
            f"tags={sorted(access.backend_matcher.tags)}"
            for access in accesses
        )

    def needs_dequant_workspace(self) -> bool:
        """Whether the pool should allocate dq_k_buffer / dq_v_buffer."""
        return any(
            access.kind == KVCacheAttentionAccessKind.DEQUANT_WORKSPACE
            for access in self.active_attention_accesses()
        )

    def has_native_fp4_access(self) -> bool:
        """Whether a selected backend consumes native packed FP4 + scales."""
        return any(
            access.kind == KVCacheAttentionAccessKind.NATIVE_FP4
            for access in self.active_attention_accesses()
        )

    def needs_native_fp4_scales(self) -> bool:
        """Whether the pool needs a separate native FP4 scale layout."""
        return self.has_native_fp4_access()

    def needs_plain_kv_dequant_read(self) -> bool:
        """Whether plain attention reads require dequantizing packed KV first."""
        return any(
            access.kind == KVCacheAttentionAccessKind.PLAIN
            and access.storage_dtype is not None
            for access in self.attention_accesses()
        )

    def dequant_workspace_dtype(self) -> torch.dtype | None:
        """Workspace dtype required by DEQUANT_WORKSPACE access rules."""
        workspace_dtypes = set()
        for access in self.active_attention_accesses():
            if access.kind != KVCacheAttentionAccessKind.DEQUANT_WORKSPACE:
                continue
            if access.workspace_dtype is None:
                raise ValueError(
                    f"KV cache method {self.name!r} declares DEQUANT_WORKSPACE "
                    "without workspace_dtype."
                )
            workspace_dtypes.add(access.workspace_dtype)

        if not workspace_dtypes:
            return None
        if len(workspace_dtypes) != 1:
            raise ValueError(
                f"KV cache method {self.name!r} declares multiple dequant "
                f"workspace dtypes: {sorted(str(dtype) for dtype in workspace_dtypes)}."
            )
        return next(iter(workspace_dtypes))

    def kv_storage_dtype(self) -> torch.dtype:
        """Packed KV storage dtype declared by attention access rules."""
        storage_dtypes = {
            access.storage_dtype
            for access in self.attention_accesses()
            if access.storage_dtype is not None
        }
        if not storage_dtypes:
            return torch.uint8
        if len(storage_dtypes) != 1:
            raise ValueError(
                f"KV cache method {self.name!r} declares multiple storage "
                f"dtypes: {sorted(str(dtype) for dtype in storage_dtypes)}."
            )
        return next(iter(storage_dtypes))

    def plain_attention_kv_dtype(self) -> torch.dtype | None:
        """Dtype produced when packed KV is dequantized for PLAIN attention."""
        attention_dtypes = {
            access.attention_kv_dtype
            for access in self.attention_accesses()
            if access.kind == KVCacheAttentionAccessKind.PLAIN
            and access.storage_dtype is not None
            and access.attention_kv_dtype is not None
        }
        if not attention_dtypes:
            return None
        if len(attention_dtypes) != 1:
            raise ValueError(
                f"KV cache method {self.name!r} declares multiple plain attention "
                f"KV dtypes: {sorted(str(dtype) for dtype in attention_dtypes)}."
            )
        return next(iter(attention_dtypes))

    def needs_global_scale(self) -> bool:
        """Whether this method uses a per-layer global FP32 scale."""
        return False

    def scale_buffer_view_dtype(self) -> torch.dtype | None:
        """Optional dtype view for stored per-block scales."""
        return None

    @abstractmethod
    def create_buffers(
        self, size: int, head_num: int, head_dim: int, layer_num: int, device: str
    ) -> dict:
        """Allocate and return a buffer dict:
        {
            "k_buffer": list[Tensor],       # per-layer, shape (size, head_num, head_dim//2)
            "v_buffer": list[Tensor],
            "k_scale_buffer": list[Tensor] | None,
            "v_scale_buffer": list[Tensor] | None,
            "dq_k_buffer": Tensor | None,   # shared across layers (FP8 E4M3)
            "dq_v_buffer": Tensor | None,
            "store_dtype": torch.dtype,
        }
        """

    @abstractmethod
    def quantize_and_store(
        self,
        k_buffer: Tensor,
        v_buffer: Tensor,
        k_scale_buffer: Tensor | None,
        v_scale_buffer: Tensor | None,
        loc: Tensor,
        cache_k: Tensor,
        cache_v: Tensor,
        k_scale=None,
        v_scale=None,
        native_k_scale_buffer: Tensor | None = None,
        native_v_scale_buffer: Tensor | None = None,
    ) -> None:
        """Quantize cache_k / cache_v and write into buffers at loc."""

    @abstractmethod
    def dequantize_prev_kv(
        self,
        k_fp4: Tensor,
        k_scales: Tensor,
        v_fp4: Tensor,
        v_scales: Tensor,
        layer_id: int,
    ) -> tuple[Tensor, Tensor]:
        """Dequantize stored FP4 KV (selected token indices already applied).

        Returns:
            Dequantized K/V tensors with shape matching the input after unpacking.
        """

    def dequantize_kv_tensor(
        self,
        fp4_tensor: Tensor,
        scales: Tensor,
        layer_id: int,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Dequantize one packed FP4 KV tensor for plain attention reads."""
        raise NotImplementedError(
            f"KV cache method {self.name!r} does not support plain KV dequant reads."
        )

    @abstractmethod
    def compute_cell_size(
        self, head_num: int, head_dim: int, num_layers: int, kv_size: int
    ) -> int:
        """Per-token memory footprint in bytes (for capacity estimation)."""

    def load_scales_from_model(self, model_runner) -> None:
        """Load per-layer global scales from model weights (no-op by default)."""
        pass


class UnquantizedKVCacheMethod(KVCacheQuantMethodBase):
    """Identity method for BF16 / FP8 KV cache: no extra quantization."""

    name = "unquantized"
    SCALE_BLOCK_SIZE = 1

    def create_buffers(self, size, head_num, head_dim, layer_num, device) -> dict:
        pass

    def quantize_and_store(
        self,
        k_buffer,
        v_buffer,
        k_scale_buffer,
        v_scale_buffer,
        loc,
        cache_k,
        cache_v,
        k_scale=None,
        v_scale=None,
        native_k_scale_buffer=None,
        native_v_scale_buffer=None,
    ) -> None:
        raise RuntimeError(
            "Unquantized KV cache writes are handled by MHATokenToKVPool.set_kv_buffer."
        )

    def dequantize_prev_kv(
        self, k_fp4, k_scales, v_fp4, v_scales, layer_id
    ) -> tuple[Tensor, Tensor]:
        raise NotImplementedError(
            "Unquantized KV cache does not support FP4 KV dequantization."
        )

    def compute_cell_size(
        self, head_num: int, head_dim: int, num_layers: int, kv_size: int
    ) -> int:
        raise NotImplementedError(
            "Unquantized KV cache capacity is computed by the default pool configurator."
        )


class CPUFP8KVCacheMethod(KVCacheQuantMethodBase):
    name = "cpu_fp8_e4m3"
    SCALE_BLOCK_SIZE = 1

    def create_buffers(self, size, head_num, head_dim, layer_num, device) -> dict:
        buffer_shape = (size, head_num, head_dim)
        return {
            "k_buffer": [
                torch.zeros(buffer_shape, dtype=torch.float8_e4m3fn, device=device)
                for _ in range(layer_num)
            ],
            "v_buffer": [
                torch.zeros(buffer_shape, dtype=torch.float8_e4m3fn, device=device)
                for _ in range(layer_num)
            ],
            "k_scale_buffer": None,
            "v_scale_buffer": None,
            "dq_k_buffer": None,
            "dq_v_buffer": None,
            "store_dtype": torch.float8_e4m3fn,
        }

    def quantize_and_store(
        self,
        k_buffer,
        v_buffer,
        k_scale_buffer,
        v_scale_buffer,
        loc,
        cache_k,
        cache_v,
        k_scale=None,
        v_scale=None,
        native_k_scale_buffer=None,
        native_v_scale_buffer=None,
    ) -> None:
        k_scale = 1.0 if k_scale is None else k_scale
        v_scale = 1.0 if v_scale is None else v_scale
        k_buffer[loc] = (cache_k / k_scale).to(torch.float8_e4m3fn)
        v_buffer[loc] = (cache_v / v_scale).to(torch.float8_e4m3fn)

    def dequantize_prev_kv(
        self, k_fp8, k_scales, v_fp8, v_scales, layer_id
    ) -> tuple[Tensor, Tensor]:
        raise NotImplementedError(
            "CPU FP8 KV cache is consumed directly by the CPU attention kernels."
        )

    def compute_cell_size(
        self, head_num: int, head_dim: int, num_layers: int, kv_size: int
    ) -> int:
        return head_num * head_dim * num_layers * kv_size * 2


# Registry: method name -> attention access rules.
_PREFILL = KVCacheAttentionPhase.PREFILL
_DECODE = KVCacheAttentionPhase.DECODE
_PLAIN_KIND = KVCacheAttentionAccessKind.PLAIN
_DQ_WORKSPACE_KIND = KVCacheAttentionAccessKind.DEQUANT_WORKSPACE
_NATIVE_FP4_KIND = KVCacheAttentionAccessKind.NATIVE_FP4
_ANY_BACKEND = KVCacheBackendMatcher(any_backend=True)
_NVFP4_SCALE = "nvfp4"
_FP4_MX_SCALE = "fp4_mx_block16"
_FP4_E4M3_SCALE = "fp4_e4m3_block16"
_FP8_E4M3 = torch.float8_e4m3fn
_TORCH_FP4 = getattr(torch, "float4_e2m1fn_x2", None)
_BF16 = torch.bfloat16
_NVFP4_DQ_KV_PREFILL_BACKENDS = frozenset({"flashinfer"})
_NVFP4_KV_PREFILL_BACKENDS = frozenset({"trtllm_mha"})
_NVFP4_KV_DECODE_BACKENDS = frozenset({"trtllm_mha"})
_FP4_MX_MHA_BACKENDS = frozenset(
    {"triton", "torch_native", "flex_attention", "trtllm_mha"}
)
_FP4_MX_PREFILL_BACKENDS = _FP4_MX_MHA_BACKENDS | frozenset({"fa4"})
_CPU_FP8_BACKENDS = frozenset({"intel_amx"})


def _backend_matcher(backends) -> KVCacheBackendMatcher:
    if isinstance(backends, KVCacheBackendMatcher):
        return backends
    return KVCacheBackendMatcher(exact=backends)


def _plain(
    phase: KVCacheAttentionPhase,
    backends,
    scale: str | None = None,
    attention_dtype: torch.dtype | None = None,
) -> KVCacheAttentionAccess:
    return KVCacheAttentionAccess(
        phase,
        _PLAIN_KIND,
        _backend_matcher(backends),
        storage_dtype=torch.uint8 if scale is not None else None,
        attention_kv_dtype=attention_dtype,
        scale_recipe=scale,
    )


def _dq_workspace(
    phase: KVCacheAttentionPhase,
    backends,
    scale: str,
    attention_dtype: torch.dtype,
) -> KVCacheAttentionAccess:
    return KVCacheAttentionAccess(
        phase,
        _DQ_WORKSPACE_KIND,
        _backend_matcher(backends),
        storage_dtype=torch.uint8,
        attention_kv_dtype=attention_dtype,
        scale_recipe=scale,
        workspace_dtype=attention_dtype,
    )


def _native_fp4(
    phase: KVCacheAttentionPhase,
    backends,
    scale: str,
    attention_dtype: torch.dtype | None,
) -> KVCacheAttentionAccess:
    return KVCacheAttentionAccess(
        phase,
        _NATIVE_FP4_KIND,
        _backend_matcher(backends),
        storage_dtype=torch.uint8,
        attention_kv_dtype=attention_dtype,
        scale_recipe=scale,
    )


KV_CACHE_ATTENTION_ACCESS_REGISTRY: dict[str, tuple[KVCacheAttentionAccess, ...]] = {
    UnquantizedKVCacheMethod.name: (
        _plain(_PREFILL, _ANY_BACKEND),
        _plain(_DECODE, _ANY_BACKEND),
    ),
    CPUFP8KVCacheMethod.name: (
        _plain(_PREFILL, _CPU_FP8_BACKENDS),
        _plain(_DECODE, _CPU_FP8_BACKENDS),
    ),
    "nvfp4": (
        _dq_workspace(_PREFILL, _NVFP4_DQ_KV_PREFILL_BACKENDS, _NVFP4_SCALE, _FP8_E4M3),
        _native_fp4(_PREFILL, _NVFP4_KV_PREFILL_BACKENDS, _NVFP4_SCALE, _TORCH_FP4),
        _native_fp4(_DECODE, _NVFP4_KV_DECODE_BACKENDS, _NVFP4_SCALE, _TORCH_FP4),
    ),
    "fp4_mx_block16": (
        _plain(_PREFILL, _FP4_MX_PREFILL_BACKENDS, _FP4_MX_SCALE, _BF16),
        _plain(_DECODE, _FP4_MX_MHA_BACKENDS, _FP4_MX_SCALE, _BF16),
    ),
    "fp4_e4m3_block16": (
        _plain(_PREFILL, _ANY_BACKEND, _FP4_E4M3_SCALE, _BF16),
        _plain(_DECODE, _ANY_BACKEND, _FP4_E4M3_SCALE, _BF16),
    ),
}


# Explicit --kv-cache-dtype values that select a KV cache recipe.
KV_CACHE_QUANT_METHODS = (
    "cpu_fp8_e4m3",
    "nvfp4",
    "fp4_mx_block16",
    "fp4_e4m3_block16",
)


def resolve_kv_cache_quant(kv_cache_dtype) -> str | None:
    """Resolve the explicit FP4 KV cache recipe from ``--kv-cache-dtype``."""

    if not isinstance(kv_cache_dtype, str):
        if (
            hasattr(torch, "float4_e2m1fn_x2")
            and kv_cache_dtype == torch.float4_e2m1fn_x2
        ):
            raise ValueError(
                "FP4 KV cache storage dtype does not identify the recipe. "
                "Pass the explicit --kv-cache-dtype value: 'nvfp4', 'fp4_mx_block16' "
                "or 'fp4_e4m3_block16'."
            )
        return None

    if kv_cache_dtype == "mxfp4":
        raise ValueError(
            "--kv-cache-dtype=mxfp4 is reserved for true MXFP4 block-size-32 "
            "semantics. Use --kv-cache-dtype=fp4_mx_block16 for the current "
            "block-size-16 FP4 KV recipe."
        )
    if kv_cache_dtype in KV_CACHE_QUANT_METHODS:
        return kv_cache_dtype
    return None


def get_kv_cache_quant_method(name: str, **kwargs) -> KVCacheQuantMethodBase:
    """Instantiate a KVCacheQuantMethodBase by internal method name."""
    if name not in KV_CACHE_QUANT_METHODS:
        raise ValueError(
            f"Unknown KV cache quantization method: '{name}'. "
            f"Available: {list(KV_CACHE_QUANT_METHODS)}"
        )
    # Lazy: kv.fp4 subclasses KVCacheQuantMethodBase from this module.
    from sglang.srt.layers.quantization.kv.fp4 import (
        FP4E4M3Block16KVCacheMethod,
        FP4MXBlock16KVCacheMethod,
        NVFP4KVCacheMethod,
    )

    method_classes = {
        method_class.name: method_class
        for method_class in (
            CPUFP8KVCacheMethod,
            NVFP4KVCacheMethod,
            FP4MXBlock16KVCacheMethod,
            FP4E4M3Block16KVCacheMethod,
        )
    }
    return method_classes[name](**kwargs)
