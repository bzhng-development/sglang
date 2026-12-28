# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/mxfp4.py
"""MoE methods that quantize experts to MXFP4 while or after loading them."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.layers.quantization.base import FusedMoEMethodBase
from sglang.srt.layers.quantization.mxfp4.moe import Mxfp4MoEMethod
from sglang.srt.layers.quantization.mxfp4.weights import (
    _UE8M0_ONE,
    _moe_runner_config,
    quantize_to_mxfp4,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import is_gfx95_supported, is_hip

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

_is_shuffle_moe_mxfp4 = is_gfx95_supported()

if is_hip():
    try:
        from aiter.ops.shuffle import shuffle_weight
        from aiter.ops.triton.quant import dynamic_mxfp4_quant
        from aiter.utility.fp4_utils import e8m0_shuffle
    except ImportError as err:
        dynamic_mxfp4_quant = e8m0_shuffle = err


class Mxfp4OnlineMoEMethod(Mxfp4MoEMethod):
    def create_weights(self, layer, *args, **extra):
        h = args[1] if len(args) > 1 else extra["hidden_size"]
        inter = args[2] if len(args) > 2 else extra["intermediate_size_per_partition"]
        layer._online_mxfp4_dims = (getattr(layer, "hidden_size_unpadded", h), inter)
        super().create_weights(layer, *args, **extra)
        if (base := extra.get("weight_loader")) is not None:
            for pn in ("w13_weight", "w2_weight"):
                getattr(layer, pn).weight_loader = self._wrap_loader(layer, pn, base)

    def _wrap_loader(self, layer, pn: str, base):
        def _shard(w: torch.Tensor, dim: int, split: bool = False) -> torch.Tensor:
            if layer.use_presharded_weights or (tp := layer.moe_tp_size) <= 1:
                return w
            if split:
                return torch.cat([_shard(h, dim) for h in w.chunk(2, dim=dim)], dim=dim)
            if w.shape[dim] % tp:
                raise ValueError(f"Online MXFP4 {pn}: {w.shape[dim]} % {tp} != 0")
            sz = w.shape[dim] // tp
            return w.narrow(dim, sz * layer.moe_tp_rank, sz)

        def _loader(param, loaded_weight, weight_name, shard_id, expert_id=None):
            w, sid = loaded_weight, shard_id
            if w.dtype == torch.uint8:
                a = () if expert_id is None and sid in ("w13", "w2") else (expert_id,)
                return base(param, w, weight_name, sid, *a)
            if not w.is_floating_point():
                msg = f"Online MXFP4 expects float: {weight_name} ({w.dtype})"
                raise ValueError(msg)
            gated = getattr(_moe_runner_config(layer, self), "is_gated", True)
            split = sid == "w13" and gated
            if sid in ("w13", "w2") and w.ndim == 3:
                if w.shape[0] == layer.num_local_experts:
                    w = _shard(w, 1 if sid == "w13" else 2, split)
                    return self.load_online_slab(layer, pn, slice(0, w.shape[0]), w)
                for ge, ew in enumerate(w):
                    if les := list(layer._weight_loader_expert_ids(param, ge)):
                        sw = _shard(ew, 0 if sid == "w13" else 1, split)
                        for le in les:
                            self._quantize_expert_slice(layer, pn, le, sw, sid)
                return
            sw = _shard(w, 0 if sid != "w2" else 1, split)
            for le in layer._weight_loader_expert_ids(param, expert_id):
                self._quantize_expert_slice(layer, pn, le, sw, sid)

        return _loader

    def _quantize_expert_slice(self, layer, pn, eid, weight, sid=None) -> None:
        pk, sc = getattr(layer, pn).data, getattr(layer, f"{pn}_scale").data
        if pk.dtype != torch.uint8 or sc.dtype != torch.uint8:
            raise ValueError(f"Online MXFP4 {pn} needs uint8: {pk.dtype}/{sc.dtype}")
        gated = getattr(_moe_runner_config(layer, self), "is_gated", True)
        h, inter = getattr(layer, "_online_mxfp4_dims", None) or (
            getattr(layer, "hidden_size_unpadded", layer.hidden_size),
            layer.intermediate_size_per_partition,
        )
        r_exp = 2 * inter if gated and sid not in ("w1", "w3") else inter
        exp = (r_exp, h) if pn == "w13_weight" else (h, inter)
        if tuple(weight.shape) != exp or weight.shape[1] % 32 != 0:
            raise ValueError(f"Online MXFP4 {pn}: {tuple(weight.shape)} != {exp}")
        nr, k = weight.shape
        ep, es = quantize_to_mxfp4(weight.to(pk.device))
        for dst, src, cols, fill in (
            (pk, ep, k // 2, 0),
            (sc, es, k // 32, _UE8M0_ONE),
        ):
            if pn == "w13_weight" and gated:
                pr = dst.shape[1] // 2
                if sid in ("w1", "w3"):
                    off = 0 if sid == "w1" else pr
                    dst[eid, off : off + pr].fill_(fill)
                    dst[eid, off : off + nr, :cols] = src
                else:
                    r = nr // 2
                    dst[eid].fill_(fill)
                    dst[eid, :r, :cols], dst[eid, pr : pr + r, :cols] = src[:r], src[r:]
            else:
                if nr != dst.shape[1] or cols != dst.shape[2]:
                    dst[eid].fill_(fill)
                dst[eid, :nr, :cols] = src

    def load_online_slab(self, layer, pn: str, loc_sl: slice, slab: torch.Tensor):
        eids = range(*loc_sl.indices(getattr(layer, pn).shape[0]))
        if not slab.is_floating_point() or len(eids) != slab.shape[0]:
            raise ValueError(
                f"Online MXFP4 {pn}: {slab.dtype} {slab.shape[0]}/{len(eids)}"
            )
        for eid, w in zip(eids, slab):
            self._quantize_expert_slice(layer, pn, eid, w)

    def process_weights_after_loading(self, layer):
        rc = _moe_runner_config(layer, self)
        if rc is not None and getattr(rc, "is_gated", True):
            layer.moe_runner_config = self.moe_runner_config = replace(
                rc, gate_up_interleaved=False
            )
        super().process_weights_after_loading(layer)


class Mxfp4DynamicQuantMoEMethod(FusedMoEMethodBase):
    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )

        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        # Allocate 2 scales for w1 and w3 respectively.
        # They will be combined to a single scale after weight loading.
        w13_weight_scale = torch.nn.Parameter(
            torch.ones(num_experts, 2, dtype=torch.float32), requires_grad=False
        )
        w2_weight_scale = torch.nn.Parameter(
            torch.ones(num_experts, dtype=torch.float32), requires_grad=False
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        layer.w13_input_scale = None
        layer.w2_input_scale = None

    def mxfp4_quantize(self, w):
        w_shape = w.shape
        w_need_reshape = True if w.dim() != 2 else False

        if w_need_reshape:
            w_last_dim_size = w_shape[-1]
            w = w.view(-1, w_last_dim_size)

        w, mx_scales = dynamic_mxfp4_quant(w)

        if w_need_reshape:
            w_new_shape = w_shape[:-1] + (w.shape[-1],)
            w = w.view(w_new_shape)

        mx_scales = e8m0_shuffle(mx_scales)

        return w, mx_scales

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if get_moe_a2a_backend().is_mori() and hasattr(layer, "dispatcher"):
            # Resolve MORI dtype overrides and build the EPv2 op before KV cache
            # sizing. No weight_dtype keeps bf16 dispatch, the validated default here.
            layer.dispatcher.set_quant_config({})

        w13, w13_mx_scales = self.mxfp4_quantize(layer.w13_weight.data)
        w2, w2_mx_scales = self.mxfp4_quantize(layer.w2_weight.data)

        # Pre-shuffle weight
        is_shuffled = _is_shuffle_moe_mxfp4
        if is_shuffled:
            w13 = shuffle_weight(w13.contiguous(), (16, 16))
            w2 = shuffle_weight(w2.contiguous(), (16, 16))

        layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        layer.w13_weight.is_shuffled = is_shuffled
        layer.w13_weight_scale = torch.nn.Parameter(w13_mx_scales, requires_grad=False)

        layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        layer.w2_weight.is_shuffled = is_shuffled
        layer.w2_weight_scale = torch.nn.Parameter(w2_mx_scales, requires_grad=False)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        moe_runner_backend = get_moe_runner_backend()
        if moe_runner_backend.is_auto() and get_moe_a2a_backend().supports_aiter():
            moe_runner_backend = MoeRunnerBackend.AITER

        if moe_runner_backend.is_aiter():
            self.runner = MoeRunner(moe_runner_backend, moe_runner_config)
        else:
            raise ValueError(
                "Online MXFP4 MoE quantization runs only on the aiter MoE runner; "
                f"--moe-runner-backend {moe_runner_backend.value} with "
                f"--moe-a2a-backend {get_moe_a2a_backend().value} does not select it."
            )

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.aiter import (
            AiterMoeQuantInfo,
            AiterQuantType,
        )

        if hasattr(torch, "float4_e2m1fn_x2"):
            w13_weight = layer.w13_weight.view(torch.float4_e2m1fn_x2)
            w2_weight = layer.w2_weight.view(torch.float4_e2m1fn_x2)
        else:
            w13_weight = layer.w13_weight
            w2_weight = layer.w2_weight

        if hasattr(layer.w13_weight, "is_shuffled"):
            w13_weight.is_shuffled = True
            w2_weight.is_shuffled = True

        quant_info = AiterMoeQuantInfo(
            w13_weight=w13_weight,
            w2_weight=w2_weight,
            quant_type=AiterQuantType.PER_1X32,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            expert_mask=layer.dispatcher.expert_mask_gpu,
        )
        return self.runner.run(dispatch_output, quant_info)
