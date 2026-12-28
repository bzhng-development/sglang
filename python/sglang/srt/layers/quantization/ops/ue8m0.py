# SPDX-License-Identifier: Apache-2.0
"""UE8M0 block scales for DeepGEMM: requantize, pack, unpack and swap for reloads."""

from __future__ import annotations

import torch

from sglang.srt.layers import offloader
from sglang.srt.layers.quantization.ops.fp8_cast import block_quant_dequant
from sglang.srt.utils import ceil_align, ceil_div


def requant_weight_ue8m0_inplace(weight, weight_scale_inv, weight_block_size):
    assert isinstance(weight, torch.nn.Parameter)
    assert isinstance(weight_scale_inv, torch.nn.Parameter)

    same_device = weight.device == weight_scale_inv.device
    src_w = weight.data if same_device else weight.to(weight_scale_inv.device)
    src_s = weight_scale_inv.data if same_device else weight_scale_inv.data.clone()
    new_weight, new_weight_scale_inv = requant_weight_ue8m0(
        src_w, src_s, weight_block_size, inplace=True
    )

    if not same_device or new_weight.data_ptr() != weight.data.data_ptr():
        offloader.update_param(weight, new_weight)
    weight_scale_inv.data = new_weight_scale_inv


def requant_block_scale_ue8m0_for_deepgemm(
    weight: torch.nn.Parameter,
    weight_scale: torch.nn.Parameter,
    weight_block_size: list[int] | None,
    use_deepgemm_runner: bool,
    output_dtype: torch.dtype | None = None,
    weight_shape=None,
    *,
    grouped_moe: bool = False,
) -> bool:
    """Requantize block-FP8 weight scales to UE8M0 in place for DeepGEMM.

    No-op (returns False) unless the caller selected the DeepGEMM runner, the
    block size is 128x128 (or a refined MoE block, see below), the scales are not
    already UE8M0, and DeepGEMM can run the layer (bf16 output, aligned shape).
    Returns True when it requantizes.
    """
    from sglang.srt.model_loader.utils import should_deepgemm_weight_requant_ue8m0

    # Fp8MoEMethod refines the dimension a TP shard splits to a block dividing
    # 128 (32 along K, DeepGEMM's other UE8M0 granularity); dense layers keep 128x128.
    supported = weight_block_size == [128, 128] or (
        grouped_moe
        and weight_block_size is not None
        and 128 % weight_block_size[0] == 0
        and weight_block_size[1] in (32, 128)
    )
    if (
        not use_deepgemm_runner
        or not supported
        or getattr(weight_scale, "format_ue8m0", False)
        or not should_deepgemm_weight_requant_ue8m0(
            weight_block_size=weight_block_size,
            output_dtype=output_dtype,
            weight_shape=weight_shape,
            grouped_moe=grouped_moe,
        )
    ):
        return False

    requant_weight_ue8m0_inplace(weight, weight_scale, weight_block_size)
    weight_scale.format_ue8m0 = True
    return True


def requant_weight_ue8m0(
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    weight_block_size: list[int],
    inplace: bool = False,
):
    if weight.dim() > 2:
        return _requant_weight_ue8m0_grouped(
            weight, weight_scale_inv, weight_block_size, inplace=inplace
        )

    *_, n, k = weight.shape

    weight_dequant = block_quant_dequant(
        weight,
        weight_scale_inv,
        weight_block_size,
        torch.bfloat16,
    )

    out_w, out_s = quant_weight_ue8m0(
        weight_dequant=weight_dequant,
        weight_block_size=weight_block_size,
    )

    out_s = transform_scale_ue8m0(
        out_s, mn=out_w.shape[-2], block_mn=weight_block_size[0]
    )

    return out_w, out_s


def _requant_weight_ue8m0_grouped(
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    weight_block_size: list[int],
    inplace: bool = False,
):
    *group_dims, n, k = weight.shape
    w_groups = weight.reshape(-1, n, k)
    s_groups = weight_scale_inv.reshape(-1, *weight_scale_inv.shape[-2:])
    num_groups = w_groups.shape[0]

    step = (
        1
        if n % weight_block_size[0]
        else max(1, min(32, (64 << 20) // max(n * k * 14, 1)))
    )
    out_w = w_groups if inplace else None
    out_s = s_groups if inplace else None
    for start in range(0, num_groups, step):
        stop = min(start + step, num_groups)
        weight_dequant = block_quant_dequant(
            w_groups[start:stop],
            s_groups[start:stop],
            weight_block_size,
            torch.bfloat16,
        )
        w_g, s_g = quant_weight_ue8m0(
            weight_dequant=weight_dequant,
            weight_block_size=weight_block_size,
        )
        if out_w is None:
            out_w = torch.empty(
                (num_groups, *w_g.shape[1:]), dtype=w_g.dtype, device=w_g.device
            )
            out_s = torch.empty(
                (num_groups, *s_g.shape[1:]), dtype=s_g.dtype, device=s_g.device
            )
        out_w[start:stop].copy_(w_g)
        out_s[start:stop].copy_(s_g)

    out_w = out_w.view(*group_dims, n, k)
    out_s = out_s.view(*group_dims, *out_s.shape[-2:])

    out_s = transform_scale_ue8m0(out_s, mn=n, block_mn=weight_block_size[0])

    return out_w, out_s


def quant_weight_ue8m0(
    weight_dequant: torch.Tensor,
    weight_block_size: list[int],
):
    # Rows go to per-row UE8M0 scales; K granularity is 32 or 128 for DeepGEMM.
    assert 128 % weight_block_size[0] == 0 and weight_block_size[1] in (32, 128)
    assert weight_dequant.dtype == torch.bfloat16, (
        f"{weight_dequant.dtype=} {weight_dequant.shape=}"
    )

    *batch_dims, n, k = weight_dequant.shape

    weight_dequant_flat = weight_dequant.view((-1, k))
    out_w_flat, out_s_flat = per_block_cast_to_fp8(
        weight_dequant_flat, block_size=weight_block_size
    )

    out_w = out_w_flat.view((*batch_dims, n, k))
    out_s = out_s_flat.view(
        (
            *batch_dims,
            ceil_div(n, weight_block_size[0]),
            ceil_div(k, weight_block_size[1]),
        )
    )

    return out_w, out_s


# NOTE copy and modified from DeepGEMM
def transform_scale_ue8m0(sf, mn, use_torch_impl: bool = False, *, block_mn: int = 128):
    import deep_gemm.utils.layout

    get_mn_major_tma_aligned_packed_ue8m0_tensor = (
        _get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl
        if use_torch_impl
        else deep_gemm.utils.layout.get_mn_major_tma_aligned_packed_ue8m0_tensor
    )

    sf = sf.index_select(-2, torch.arange(mn, device=sf.device) // block_mn)
    sf = get_mn_major_tma_aligned_packed_ue8m0_tensor(sf)

    # In sgl-deep-gemm, the C++ deepgemm path returns through DLPack which collapses the stride
    # of size-1 trailing dims to 1 (happens when packed_sf_k == 1, i.e.
    # K <= block_k * 4). Restore the TMA-aligned stride so the deepgemm
    # assertion sf.stride(-1) == get_tma_aligned_size(mn, element_size) holds.
    if not use_torch_impl and sf.shape[-1] == 1:
        from deep_gemm.utils import get_tma_aligned_size

        aligned_mn = get_tma_aligned_size(sf.shape[-2], sf.element_size())
        if sf.stride(-1) != aligned_mn:
            new_stride = list(sf.stride())
            new_stride[-1] = aligned_mn
            sf = sf.as_strided(sf.shape, tuple(new_stride))
    return sf


# Copied from DeepGEMM tests
def _get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl(
    x: torch.Tensor,
) -> torch.Tensor:
    from deep_gemm.utils import align, get_tma_aligned_size

    assert x.dtype == torch.float and x.dim() in (2, 3)

    # First, convert into UE8M0 `uint8_t`
    ue8m0_tensor = (x.view(torch.int) >> 23).to(torch.uint8)

    # Second, make padded packed tensors
    mn, k = x.shape[-2], x.shape[-1]
    remove_dim = False
    if x.dim() == 2:
        x, remove_dim = x.unsqueeze(0), True
    b = x.shape[0]
    aligned_mn = get_tma_aligned_size(mn, 4)
    aligned_k = align(k, 4)
    padded = torch.zeros((b, aligned_mn, aligned_k), device=x.device, dtype=torch.uint8)
    padded[:, :mn, :k] = ue8m0_tensor
    padded = padded.view(-1).view(dtype=torch.int).view(b, aligned_mn, aligned_k // 4)

    # Finally, transpose
    transposed = torch.zeros(
        (b, aligned_k // 4, aligned_mn), device=x.device, dtype=torch.int
    ).mT
    transposed[:, :, :] = padded
    aligned_x = transposed[:, :mn, :]
    return aligned_x.squeeze(0) if remove_dim else aligned_x


def pack_mxfp8_weight_scale_for_deepgemm(
    scale_u8: torch.Tensor, n: int, k: int
) -> torch.Tensor:
    """UE8M0 bytes [N, K // 32] -> DeepGEMM's MN-major TMA-aligned packed scale."""
    import deep_gemm.utils.layout

    scale_fp32 = (
        (scale_u8.contiguous().view(-1).to(torch.int32) << 23)
        .view(torch.float32)
        .view(n, k // 32)
    )
    return deep_gemm.utils.layout.get_mn_major_tma_aligned_packed_ue8m0_tensor(
        scale_fp32
    )


def unpack_deepgemm_ue8m0_scale(packed: torch.Tensor, k_groups: int) -> torch.Tensor:
    flat = packed.reshape(-1).contiguous()
    if packed.dtype == torch.int32:
        raw = flat.view(torch.uint8).view(*packed.shape[:-1], packed.shape[-1] * 4)
        return raw[..., :k_groups].clone()
    if packed.dtype == torch.float32:
        raw = flat.view(torch.int32).view(packed.shape)
        return (raw >> 23).to(torch.uint8)[..., :k_groups].clone()
    raise ValueError(f"Unsupported DeepGEMM UE8M0 scale dtype: {packed.dtype}")


def stage_deepgemm_ue8m0_scale(layer, scale_name, orig_shape):
    scale, attr = getattr(layer, scale_name), f"_packed_{scale_name}_buf"
    if scale.data.dtype != torch.uint8 or tuple(scale.data.shape) != orig_shape:
        if (packed := getattr(layer, attr, None)) is None:
            packed = scale.data
            setattr(layer, attr, packed)
        scale.data = unpack_deepgemm_ue8m0_scale(packed, orig_shape[-1])


def revert_deepgemm_ue8m0_scales(layer) -> None:
    for p in ("w13", "w2"):
        for suf in ("scale", "scale_inv"):
            sn = f"{p}_weight_{suf}"
            if (packed := getattr(layer, f"_packed_{sn}_buf", None)) is not None:
                getattr(layer, sn).data = packed
                setattr(layer, f"_packed_{sn}_buf", None)
                w = getattr(layer, f"{p}_weight", None) if suf == "scale" else None
                if w is not None and w.data.dtype == torch.uint8:
                    w.data = w.data.view(torch.int8)


def repack_deepgemm_ue8m0_scale(layer, scale_name: str, transform_fn) -> torch.Tensor:
    scale, attr = getattr(layer, scale_name), f"_packed_{scale_name}_buf"
    packed = getattr(layer, attr, None)
    if scale.data.dtype != torch.uint8:
        res = scale.data
    elif packed is not None and torch.equal(
        scale.data, unpack_deepgemm_ue8m0_scale(packed, scale.data.shape[-1])
    ):
        res = packed
    else:
        t = transform_fn(scale.data)
        p, meta = packed, (t.shape, t.dtype, t.device)
        same = p is not None and (p.shape, p.dtype, p.device) == meta
        res = p.copy_(t) if same else t
    scale.data = res
    if packed is not None:
        setattr(layer, attr, None)
    return res


def inverse_transform_scale_ue8m0(sf_packed, mn):
    sf_fp32 = _inverse_transform_scale_ue8m0_impl(sf_packed)
    # Can call consistency check every time since this is only called on startup
    sf_packed_recreated = transform_scale_ue8m0(sf_fp32, mn=mn, use_torch_impl=True)
    assert torch.all(sf_packed == sf_packed_recreated), (
        f"{sf_packed=} {sf_packed_recreated=} {sf_fp32=}"
    )
    return sf_fp32


# Inverse impl can refer to DeepGEMM's torch impl in get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl
def _inverse_transform_scale_ue8m0_impl(sf_packed):
    """
    NOTE: We assume k is aligned
    :param sf_packed: (scale_mn, scale_k/4) int32
    :return: (scale_mn, scale_k), float32
    """
    if len(sf_packed.shape) == 3:
        return torch.stack(
            [_inverse_transform_scale_ue8m0_impl(x) for x in sf_packed], dim=0
        )

    block_size = 128
    assert len(sf_packed.shape) == 2, f"{sf_packed.shape=}"
    assert sf_packed.dtype == torch.int32

    mn_repeat_128, k_div_4 = sf_packed.shape
    mn = mn_repeat_128 // block_size
    k = k_div_4 * 4

    # packed u8 -> fp32
    sf_u8 = sf_packed.contiguous().flatten().view(torch.uint8).view(mn_repeat_128, k)
    sf_fp32 = (sf_u8.to(torch.int32) << 23).view(torch.float32)

    # remove repeat
    sf_reshaped = sf_fp32.view(mn, block_size, k)
    sf_unrepeated = sf_reshaped[:, 0:1, :]
    if not torch.all(sf_unrepeated == sf_reshaped):
        from sglang.srt.debug_utils.dumper import get_tensor_info

        raise AssertionError(
            f"sf_unrepeated != sf_reshaped ({get_tensor_info(sf_unrepeated)=} {get_tensor_info(sf_reshaped)=})"
        )
    sf_unrepeated = sf_unrepeated.squeeze(1).contiguous()

    assert sf_unrepeated.shape == (mn, k)
    return sf_unrepeated


# COPIED FROM DeepGEMM
def per_block_cast_to_fp8(
    x: torch.Tensor, block_size: tuple[int, int] = (128, 128)
) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape
    block_m, block_n = block_size
    if m % block_m == 0 and n % block_n == 0 and x.is_contiguous():
        x_view = x.view(-1, block_m, n // block_n, block_n)
        x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
        sf = ceil_to_ue8m0(x_amax / 448.0)
        return (
            (x_view * (1.0 / sf)).to(torch.float8_e4m3fn).view(m, n),
            sf.view(x_view.size(0), x_view.size(2)),
        )
    x_padded = torch.zeros(
        (ceil_align(m, block_m), ceil_align(n, block_n)),
        dtype=x.dtype,
        device=x.device,
    )
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, block_m, x_padded.size(1) // block_n, block_n)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    sf = ceil_to_ue8m0(x_amax / 448.0)
    x_scaled = (x_view * (1.0 / sf)).to(torch.float8_e4m3fn)
    return x_scaled.view_as(x_padded)[:m, :n].contiguous(), sf.view(
        x_view.size(0), x_view.size(2)
    )


# COPIED FROM DeepGEMM
def ceil_to_ue8m0(x: torch.Tensor):
    bits = x.abs().float().view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    exp = exp + (mantissa != 0).to(torch.int32)
    exp = exp.clamp(1, 254)
    return (exp << 23).view(torch.float32)
