# SPDX-License-Identifier: Apache-2.0
"""Load-time weight conversion for ``QuarkW4A4MXFp4MoE``: rank padding for AITER, and
NVFP4, block-FP8 or BF16 checkpoint experts quantized to MXFP4 as they arrive."""

from __future__ import annotations

import threading

import torch

from sglang.srt.layers.moe.utils import get_moe_weight_sizes
from sglang.srt.layers.quantization.base import CopyNumelCounter
from sglang.srt.layers.quantization.ops.dequantize import (
    copy_missing_attrs,
    dequantize_fp8,
    dequantize_nvfp4,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import is_gfx95_supported, is_gfx1250_supported, is_hip
from sglang.srt.utils.aiter import use_aiter

NVFP4_BLOCK_SIZE = 16

_is_hip = is_hip()
# This scheme runs only on the AITER runner, so on the arches AITER has an MXFP4
# MoE layout for, that layout is bound whatever SGLANG_USE_AITER says.
_use_aiter_moe_layout = use_aiter() or (
    _is_hip and (is_gfx95_supported() or is_gfx1250_supported())
)

if _is_hip:
    from aiter.ops.triton.quant import dynamic_mxfp4_quant
else:
    dynamic_mxfp4_quant = None


def _pad_tp_chunks(
    loaded_weight: torch.Tensor, *, dim: int, tp_size: int, padded: int
) -> torch.Tensor:
    """Zero-pad each of the tp_size equal chunks of loaded_weight along dim to padded."""
    real = loaded_weight.shape[dim] // tp_size
    if real == padded:
        return loaded_weight
    assert real * tp_size == loaded_weight.shape[dim] and real < padded
    chunks = loaded_weight.unflatten(dim, (tp_size, real))
    pad_shape = list(chunks.shape)
    pad_shape[dim + 1] = padded - real
    return torch.cat([chunks, chunks.new_zeros(pad_shape)], dim=dim + 1).flatten(
        dim, dim + 1
    )


def _rank_chunk_padding_loader(weight_loader, *, tp_size: int):
    """FusedMoE's padded loader slices rank r at r * padded_width, but aiter treats
    the last intermediate_pad channels of each rank as padding; pad every rank's
    checkpoint chunk to match aiter's assumption."""

    def loader(param, loaded_weight, weight_name, shard_id, expert_id, *args, **kw):
        if shard_id in ("w1", "w2", "w3") and loaded_weight.dim() == 2:
            # Intermediate axis: rows of w1/w3 (into half of w13), cols of w2.
            dim = 1 if shard_id == "w2" else 0
            padded = param.shape[dim + 1] // (1 if shard_id == "w2" else 2)
            loaded_weight = _pad_tp_chunks(
                loaded_weight, dim=dim, tp_size=tp_size, padded=padded
            )
        return weight_loader(
            param, loaded_weight, weight_name, shard_id, expert_id, *args, **kw
        )

    return loader


def create_weights_from_nvfp4_moe(
    *,
    layer,
    num_experts,
    hidden_size,
    intermediate_size_per_partition,
    original_weight_loader,
    extra_weight_attrs,
):
    layer._nvfp4_loaded_numel = 0
    layer._load_device = torch.device(f"cuda:{torch.cuda.current_device()}")
    layer._nvfp4_loading_lock = threading.Lock()

    nvfp4_loader = get_online_nvfp4_to_mxfp4_weight_loader(
        layer, original_weight_loader
    )
    extra_weight_attrs["weight_loader"] = nvfp4_loader

    def _param(shape, dtype):
        return torch.nn.Parameter(
            torch.empty(*shape, dtype=dtype, device=layer._load_device),
            requires_grad=False,
        )

    params = {
        "w13_weight": _param(
            (num_experts, 2 * intermediate_size_per_partition, hidden_size // 2),
            torch.uint8,
        ),
        "w2_weight": _param(
            (num_experts, hidden_size, intermediate_size_per_partition // 2),
            torch.uint8,
        ),
        "w13_weight_scale": _param(
            (
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // NVFP4_BLOCK_SIZE,
            ),
            torch.float8_e4m3fn,
        ),
        "w2_weight_scale": _param(
            (
                num_experts,
                hidden_size,
                intermediate_size_per_partition // NVFP4_BLOCK_SIZE,
            ),
            torch.float8_e4m3fn,
        ),
    }
    # w13 fuses gate(w1)+up(w3): FusedMoE stores a per-tensor scale for
    # each at param[expert][0|1], so shape is [E, 2]. w2 (down) is single.
    params["w13_weight_scale_2"] = _param((num_experts, 2), torch.float32)
    params["w2_weight_scale_2"] = _param((num_experts,), torch.float32)

    from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

    # FusedMoE's scale loader dispatches on param.quant_method. NVFP4
    # per-block weight_scale -> GROUP; per-tensor weight_scale_2 -> TENSOR.
    # (The packed weight tensors skip that branch, name has no "scale".)
    for name, param in params.items():
        layer.register_parameter(name, param)
        attrs = dict(extra_weight_attrs)
        if name.endswith("weight_scale_2"):
            attrs["quant_method"] = FusedMoeWeightScaleSupported.TENSOR.value
        elif name.endswith("weight_scale"):
            attrs["quant_method"] = FusedMoeWeightScaleSupported.GROUP.value
        set_weight_attrs(param, attrs)

    # NVFP4 checkpoints carry per-expert `input_scale` (activation scale)
    # per projection. MXFP4 uses dynamic activation quant; discard them but
    # register slots so upstream MoE loaders that route w1/w3.input_scale ->
    # w13_input_scale find a target. No-op loader absorbs any call shape.
    def _discard_loader(param, loaded_weight, weight_name, shard_id, expert_id):
        pass

    w13_input_scale = torch.nn.Parameter(
        torch.empty(num_experts, dtype=torch.float32, device=layer._load_device),
        requires_grad=False,
    )
    w2_input_scale = torch.nn.Parameter(
        torch.empty(num_experts, dtype=torch.float32, device=layer._load_device),
        requires_grad=False,
    )
    layer.register_parameter("w13_input_scale", w13_input_scale)
    layer.register_parameter("w2_input_scale", w2_input_scale)
    set_weight_attrs(
        w13_input_scale, {**extra_weight_attrs, "weight_loader": _discard_loader}
    )
    set_weight_attrs(
        w2_input_scale, {**extra_weight_attrs, "weight_loader": _discard_loader}
    )


def get_online_nvfp4_to_mxfp4_weight_loader(layer, original_weight_loader):
    """NVFP4 MoE loader: expert-wise dequant+requant once all source bytes
    are in place."""
    bulk_names = ["w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"]
    scale2_names = ["w13_weight_scale_2", "w2_weight_scale_2"]

    def loader(param, loaded_weight, weight_name, shard_id, expert_id):
        is_scale_2 = "weight_scale_2" in weight_name
        is_scale = ("weight_scale" in weight_name) and not is_scale_2
        is_w13 = "w13" in weight_name
        assert torch.cuda.current_device() == layer._load_device.index

        with layer._nvfp4_loading_lock:
            if is_scale_2:
                name = "w13_weight_scale_2" if is_w13 else "w2_weight_scale_2"
            elif is_scale:
                name = "w13_weight_scale" if is_w13 else "w2_weight_scale"
            else:
                name = "w13_weight" if is_w13 else "w2_weight"
            param = getattr(layer, name)

        counter = CopyNumelCounter()
        with counter:
            original_weight_loader(
                param, loaded_weight, weight_name, shard_id, expert_id
            )

        with layer._nvfp4_loading_lock:
            layer._nvfp4_loaded_numel += counter.copied_numel
            total = sum(
                getattr(layer, name).numel() for name in bulk_names + scale2_names
            )
            if layer._nvfp4_loaded_numel == total:
                _requantize_nvfp4_to_mxfp4(layer, "w13")
                _requantize_nvfp4_to_mxfp4(layer, "w2")
                for name in scale2_names:
                    delattr(layer, name)
                del layer._load_device

    return loader


def _requantize_nvfp4_to_mxfp4(layer, prefix):
    # dynamic_mxfp4_quant is 2-D only; loop over experts.
    packed_weight = getattr(layer, f"{prefix}_weight")
    weight_scale = getattr(layer, f"{prefix}_weight_scale")
    weight_scale_2 = getattr(layer, f"{prefix}_weight_scale_2")

    # Zero-pad the intermediate dim up to the AITER MoE alignment before the
    # MXFP4 requant. (process_weights_after_loading's e8m0_shuffle pads column
    # count up to a multiple of 8 which could cause weight K-blocks to be
    # miscalculated, leading to scale misalignment and garbage output
    inter_pad = 0
    if _use_aiter_moe_layout:
        if prefix == "w2":  # [E, hidden, inter // 2]
            real_inter = packed_weight.shape[-1] * 2
        else:  # w13
            real_inter = packed_weight.shape[1] // 2
        _, w2_down_dim, _ = get_moe_weight_sizes(
            real_inter, is_concat=True, is_packed=True, is_aiter_moe=True
        )
        inter_pad = max(0, w2_down_dim * 2 - real_inter)

    num_experts = packed_weight.shape[0]
    # Write each expert's MXFP4 result into a preallocated destination
    mxfp4_weight = None
    mxfp4_scale = None
    for expert_idx in range(num_experts):
        if prefix == "w13":
            # weight_scale_2[expert_idx] = [gate_scale, up_scale]; the fused
            # weight is [gate_rows; up_rows] so expand each scalar over its
            # half as a per-row [2I, 1] multiplier.
            half = packed_weight[expert_idx].shape[0] // 2
            expert_scale_2 = torch.cat(
                [
                    weight_scale_2[expert_idx, 0].repeat(half),
                    weight_scale_2[expert_idx, 1].repeat(half),
                ]
            ).view(-1, 1)
        else:  # w2: single per-expert per-tensor scalar
            expert_scale_2 = weight_scale_2[expert_idx]
        dequantized_weight = dequantize_nvfp4(
            packed_weight[expert_idx],
            weight_scale[expert_idx],
            expert_scale_2,
            out_dtype=torch.float32,
        )
        if inter_pad:
            if prefix == "w2":
                # Pad the trailing K dim with zeros.
                dequantized_weight = torch.nn.functional.pad(
                    dequantized_weight, (0, inter_pad)
                )
            else:
                # w13: pad each of the gate/up halves' rows so the [gate; up]
                # split properly
                half_rows = dequantized_weight.shape[0] // 2
                gate = torch.nn.functional.pad(
                    dequantized_weight[:half_rows], (0, 0, 0, inter_pad)
                )
                up = torch.nn.functional.pad(
                    dequantized_weight[half_rows:], (0, 0, 0, inter_pad)
                )
                dequantized_weight = torch.cat([gate, up], dim=0)
        requantized_weight, requantized_scale = dynamic_mxfp4_quant(dequantized_weight)
        if mxfp4_weight is None:
            mxfp4_weight = torch.empty(
                (num_experts, *requantized_weight.shape),
                dtype=requantized_weight.dtype,
                device=requantized_weight.device,
            )
            mxfp4_scale = torch.empty(
                (num_experts, *requantized_scale.shape),
                dtype=requantized_scale.dtype,
                device=requantized_scale.device,
            )
        mxfp4_weight[expert_idx] = requantized_weight
        mxfp4_scale[expert_idx] = requantized_scale
    setattr(
        layer,
        f"{prefix}_weight",
        torch.nn.Parameter(mxfp4_weight, requires_grad=False),
    )
    setattr(
        layer,
        f"{prefix}_weight_scale",
        torch.nn.Parameter(mxfp4_scale, requires_grad=False),
    )


def get_online_weight_loader(layer, original_weight_loader):
    """
    Wrap the original weight loader to perform online MXFP4 quantization for MoE layers.
    """

    def online_mxfp4_moe_weight_loader(
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
    ):
        if dynamic_mxfp4_quant is None:
            raise NotImplementedError(
                "Online MXFP4 quantization for MoE is only supported on AMD GPUs."
            )

        # Determine which weight parameter we're loading (w13 or w2)
        is_w13 = "w13" in weight_name
        is_w2 = "w2" in weight_name

        # Initialize weight on device if first load
        if is_w13 and layer._w13_loaded_numel == 0:
            layer.w13_weight = torch.nn.Parameter(
                torch.empty_like(param.data, device=layer._load_device),
                requires_grad=False,
            )
            param = layer.w13_weight
        elif is_w2 and layer._w2_loaded_numel == 0:
            layer.w2_weight = torch.nn.Parameter(
                torch.empty_like(param.data, device=layer._load_device),
                requires_grad=False,
            )
            param = layer.w2_weight

        # Move to device for faster quantization
        loaded_weight = loaded_weight.to(layer._load_device)

        if is_w13:
            param = layer.w13_weight
        elif is_w2:
            param = layer.w2_weight

        # In case TP>1, the weight loader logic uses narrow so we cannot directly rely on `param.shape` or `loaded_weight.shape`.
        copy_numel_counter = CopyNumelCounter()
        with copy_numel_counter:
            original_weight_loader(
                param, loaded_weight, weight_name, shard_id, expert_id
            )

        if is_w13:
            layer._w13_loaded_numel += copy_numel_counter.copied_numel
            target_loaded_numel = layer.w13_weight.numel()
            current_loaded = layer._w13_loaded_numel
        elif is_w2:
            layer._w2_loaded_numel += copy_numel_counter.copied_numel
            target_loaded_numel = layer.w2_weight.numel()
            current_loaded = layer._w2_loaded_numel
        else:
            raise ValueError("Expected w13 or w2.")

        if copy_numel_counter.copied_numel == 0:
            return

        assert current_loaded <= target_loaded_numel, (
            f"target_loaded_numel={target_loaded_numel}, current_loaded={current_loaded}"
        )

        # Delay online quantization until all tensor shards (e.g. w1 and w3) are loaded, to avoid having to re-quantize later on.
        if is_w13 and layer._w13_loaded_numel == target_loaded_numel:
            _quantize_w13_online(layer)
        elif is_w2 and layer._w2_loaded_numel == target_loaded_numel:
            _quantize_w2_online(layer)

    return online_mxfp4_moe_weight_loader


def quantize_shared_expert(
    loaded_weight: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize an unquantized shared-expert projection to MXFP4.

    The whole tensor is quantized and the caller shards the packed result,
    so every rank produces the bytes an offline-quantized checkpoint would
    carry for its own shard.  `device` is the load device create_weights
    recorded: the loader's `with torch.device(...)` only wraps model
    construction, so torch's default device is back to CPU by the time
    weights arrive, and it is thread-local besides.
    """
    if dynamic_mxfp4_quant is None:
        raise NotImplementedError(
            "Fusing an unquantized shared expert into MXFP4 routed experts "
            "needs aiter's dynamic_mxfp4_quant, which is AMD ROCm only."
        )
    return dynamic_mxfp4_quant(loaded_weight.to(device))


def get_online_fp8_to_mxfp4_weight_loader(
    layer, original_weight_loader, weight_block_size: list[int]
):
    """
    Wrap the original weight loader to perform FP8 to MXFP4 requantization for MoE layers.

    This loader handles:
    1. Loading FP8 weights (w13_weight, w2_weight) and weight_scale_inv parameters
    2. Waiting for all experts to be loaded
    3. Dequantizing FP8 -> BF16 using weight_scale_inv
    4. Requantizing BF16 -> MXFP4
    """

    def online_fp8_to_mxfp4_moe_weight_loader(
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
    ):
        is_w13_weight = "w13_weight" in weight_name and "scale" not in weight_name
        is_w2_weight = "w2_weight" in weight_name and "scale" not in weight_name
        is_w13_scale = "w13_weight_scale_inv" in weight_name
        is_w2_scale = "w2_weight_scale_inv" in weight_name

        # Sanity multi-threaded load check.
        assert torch.cuda.current_device() == layer._load_device.index

        # Materialize FP8 parameters on first load from meta device. Adds a small but manageable overhead compared to materializing one by one - but weights are loaded in order layer by layer so it is fine.
        with layer._fp8_loading_lock:
            if not layer._fp8_materialized:
                # w13_weight
                assert layer.w13_weight.device.type == "meta"
                materialized = torch.nn.Parameter(
                    torch.empty_like(layer.w13_weight.data, device=layer._load_device),
                    requires_grad=False,
                )
                copy_missing_attrs(layer.w13_weight, materialized)
                layer.w13_weight = materialized

                # w13_weight_scale_inv
                materialized = torch.nn.Parameter(
                    torch.empty_like(
                        layer.w13_weight_scale_inv.data, device=layer._load_device
                    ),
                    requires_grad=False,
                )
                copy_missing_attrs(layer.w13_weight_scale_inv, materialized)
                layer.w13_weight_scale_inv = materialized

                # w2_weight
                assert layer.w2_weight.device.type == "meta"
                materialized = torch.nn.Parameter(
                    torch.empty_like(layer.w2_weight.data, device=layer._load_device),
                    requires_grad=False,
                )
                copy_missing_attrs(layer.w2_weight, materialized)
                layer.w2_weight = materialized

                # w2_weight_scale_inv
                assert layer.w2_weight_scale_inv.device.type == "meta"
                materialized = torch.nn.Parameter(
                    torch.empty_like(
                        layer.w2_weight_scale_inv.data, device=layer._load_device
                    ),
                    requires_grad=False,
                )
                copy_missing_attrs(layer.w2_weight_scale_inv, materialized)
                layer.w2_weight_scale_inv = materialized

                # Mark as materialized to prevent other threads from doing it again.
                layer._fp8_materialized = True

            if is_w13_weight:
                param = layer.w13_weight
            elif is_w2_weight:
                param = layer.w2_weight
            elif is_w13_scale:
                param = layer.w13_weight_scale_inv
            elif is_w2_scale:
                param = layer.w2_weight_scale_inv

        # Track how much data we are actually loading (`narrow` used in weight loader)
        copy_numel_counter = CopyNumelCounter()
        with copy_numel_counter:
            original_weight_loader(
                param, loaded_weight, weight_name, shard_id, expert_id
            )

        with layer._fp8_loading_lock:
            layer._fp8_loaded_numel += copy_numel_counter.copied_numel

            total_target_numel = (
                layer.w13_weight.numel()
                + layer.w2_weight.numel()
                + layer.w13_weight_scale_inv.numel()
                + layer.w2_weight_scale_inv.numel()
            )

            # Sanity check
            assert layer._fp8_loaded_numel <= total_target_numel

            # Perform dequantization and requantization only when all data is loaded AND no other threads are still loading.
            if layer._fp8_loaded_numel == total_target_numel:
                if dynamic_mxfp4_quant is None:
                    raise NotImplementedError(
                        "MXFP4 quantization for MoE is only supported on AMD GPUs."
                    )

                assert layer.w13_weight.device.type == "cuda"
                assert layer.w13_weight_scale_inv.device.type == "cuda"
                assert layer.w13_weight.dtype != torch.uint8

                # Dequantize and requantize w13
                w13_bf16 = dequantize_fp8(
                    layer.w13_weight,
                    layer.w13_weight_scale_inv,
                    block_size=weight_block_size,
                )

                qw13_weight_list = []
                w13_weight_scale_list = []
                for expert_idx in range(w13_bf16.shape[0]):
                    # NOTE: dynamic_mxfp4_quant does not accept 3D inputs.
                    qweight, weight_scale = dynamic_mxfp4_quant(w13_bf16[expert_idx])
                    qw13_weight_list.append(qweight)
                    w13_weight_scale_list.append(weight_scale)

                qw13_weight = torch.stack(qw13_weight_list)
                w13_weight_scale = torch.stack(w13_weight_scale_list)

                # Dequantize and requantize w2
                w2_bf16 = dequantize_fp8(
                    layer.w2_weight,
                    layer.w2_weight_scale_inv,
                    block_size=weight_block_size,
                )

                qw2_weight_list = []
                w2_weight_scale_list = []
                for expert_idx in range(w2_bf16.shape[0]):
                    # NOTE: dynamic_mxfp4_quant does not accept 3D inputs.
                    qweight, weight_scale = dynamic_mxfp4_quant(w2_bf16[expert_idx])
                    qw2_weight_list.append(qweight)
                    w2_weight_scale_list.append(weight_scale)

                qw2_weight = torch.stack(qw2_weight_list)
                w2_weight_scale = torch.stack(w2_weight_scale_list)

                # Replace FP8 parameters with MXFP4 parameters
                layer.w13_weight = torch.nn.Parameter(qw13_weight, requires_grad=False)
                layer.w13_weight_scale = torch.nn.Parameter(
                    w13_weight_scale, requires_grad=False
                )
                layer.w2_weight = torch.nn.Parameter(qw2_weight, requires_grad=False)
                layer.w2_weight_scale = torch.nn.Parameter(
                    w2_weight_scale, requires_grad=False
                )

                # Clean up FP8 parameters and tracking attributes
                del layer.w13_weight_scale_inv
                del layer.w2_weight_scale_inv
                del layer._fp8_materialized
                del layer._load_device
                del layer._fp8_loading_lock

    return online_fp8_to_mxfp4_moe_weight_loader


def _quantize_w13_online(layer):
    qw13_weight = torch.empty(
        layer.w13_weight.shape[0],
        layer.w13_weight.shape[1],
        layer.w13_weight.shape[2] // 2,
        dtype=torch.uint8,
        device=layer._load_device,
    )

    for expert in range(layer.w13_weight.shape[0]):
        qweight, weight_scale = dynamic_mxfp4_quant(layer.w13_weight.data[expert])
        assert qw13_weight[expert].shape == qweight.shape
        assert qw13_weight[expert].dtype == qweight.dtype
        qw13_weight[expert] = qweight

        assert layer.w13_weight_scale[expert].shape == weight_scale.shape
        assert layer.w13_weight_scale[expert].dtype == weight_scale.dtype
        layer.w13_weight_scale[expert] = weight_scale

    layer.w13_weight = torch.nn.Parameter(qw13_weight, requires_grad=False)


def _quantize_w2_online(layer):
    qw2_weight = torch.empty(
        layer.w2_weight.shape[0],
        layer.w2_weight.shape[1],
        layer.w2_weight.shape[2] // 2,
        dtype=torch.uint8,
        device=layer._load_device,
    )

    for expert in range(layer.w2_weight.shape[0]):
        qweight, weight_scale = dynamic_mxfp4_quant(layer.w2_weight.data[expert])
        qw2_weight[expert] = qweight
        layer.w2_weight_scale[expert] = weight_scale

    layer.w2_weight = torch.nn.Parameter(qw2_weight, requires_grad=False)
