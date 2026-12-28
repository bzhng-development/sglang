# SPDX-License-Identifier: Apache-2.0
"""FP8 tensor conversions: E4M3 FN/FNUZ, block/channel/tensor scales, MXFP8 and MXFP4."""

from __future__ import annotations

import torch

from sglang.kernels.ops.quantization.fp8_kernel import (
    fp8_dtype,
    fp8_max,
    is_fp8_fnuz,
    scaled_fp8_quant,
)
from sglang.srt.layers.quantization.ops.mxfp4 import MXFP4QuantizeUtil
from sglang.srt.utils import (
    ceil_div,
    is_cuda,
    is_gfx95_supported,
    is_hip,
    is_xpu,
)

_is_hip = is_hip()
_is_cuda = is_cuda()
_is_xpu = is_xpu()
_is_fp8_fnuz = is_fp8_fnuz()
_is_gfx95_supported = is_gfx95_supported()


def normalize_e4m3fn_to_e4m3fnuz(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    assert weight.dtype == torch.float8_e4m3fn
    # The bits pattern 10000000(-128) represents zero in e4m3fn
    # but NaN in e4m3fnuz. So here we set it to 0.
    # https://onnx.ai/onnx/technical/float8.html
    weight_as_int8 = weight.view(torch.int8)
    ROCM_FP8_NAN_AS_INT = -128
    weight_as_int8[weight_as_int8 == ROCM_FP8_NAN_AS_INT] = 0
    weight = weight_as_int8.view(torch.float8_e4m3fnuz)

    # For the same bits representation, e4m3fnuz value is half of
    # the e4m3fn value, so we should double the scaling factor to
    # get the same dequantized value.
    # https://onnx.ai/onnx/technical/float8.html
    weight_scale = weight_scale * 2.0
    if input_scale is not None:
        input_scale = input_scale * 2.0
    return weight, weight_scale, input_scale


def block_fp8_scale_to_e8m0_128(scale: torch.Tensor) -> torch.Tensor | None:
    """fp32 128x128 block scales [N/128, K/128] -> e8m0 bytes of the same shape,
    or None if any scale is not a positive normal power of two (not lossless)."""
    s = scale.detach().float().contiguous()
    bits = s.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    ok = (s > 0) & ((bits & 0x7FFFFF) == 0) & (exp > 0) & (exp < 0xFF)
    if not bool(ok.all()):
        return None
    return exp.to(torch.uint8).view(torch.float8_e8m0fnu).contiguous()


def block_fp8_scale_to_mxfp8_e8m0(
    weight_scale: torch.Tensor,
    weight_shape: tuple[int, int],
    weight_block_size: list[int],
) -> torch.Tensor:
    """Expand fp32 power-of-two block scales [ceil(N / bn), K // 32] into the MXFP8
    per-row e8m0 layout [N, K // 32] (uint8 exponent bytes), bit-exact."""
    n, k = weight_shape
    block_n, block_k = weight_block_size
    if block_k != 32 or k % 32 != 0:
        raise ValueError(
            f"MXFP8 needs a 32-wide K block and K % 32 == 0, got {block_k=} {k=}"
        )
    scale = weight_scale.detach().float().contiguous()
    if tuple(scale.shape) != (ceil_div(n, block_n), k // 32):
        raise ValueError(
            f"unexpected block scale shape {tuple(scale.shape)} for weight {weight_shape}"
        )
    bits = scale.view(torch.int32)
    # A positive normal power of two has a zero mantissa; its exponent field is the e8m0 code.
    if not bool(torch.all((bits & 0x7FFFFF) == 0)) or not bool(torch.all(scale > 0)):
        raise ValueError(
            "block scales are not positive powers of two; cannot encode as e8m0"
        )
    e8m0 = (bits >> 23).to(torch.uint8)
    return e8m0.repeat_interleave(block_n, dim=0)[:n].contiguous()


def _mxfp8_group_quantize_torch(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager MXFP8 quantization with the same ROUND_UP E8M0 scale as the JIT kernel."""
    m, k = x.shape
    blocks = x.to(torch.float32).view(m, k // 32, 32)
    dequant = blocks.abs().amax(dim=-1, keepdim=True) / 448.0
    # Adding 0x007FFFFF carries into the exponent unless the mantissa is zero.
    scale_bits = (dequant.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    dequant_rounded = scale_bits.view(torch.float32)
    quant_scale = torch.where(
        dequant_rounded == 0,
        torch.zeros_like(dequant_rounded),
        1.0 / dequant_rounded,
    )
    q = (blocks * quant_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    scale_u8 = (scale_bits >> 23).to(torch.uint8)
    return q.view(m, k), scale_u8.view(m, k // 32)


def mxfp8_group_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D contiguous tensor to MXFP8 with UE8M0 scales per group (32)."""
    assert x.dim() == 2, f"Expected 2D input, got {x.dim()}D"
    assert x.is_contiguous(), "MXFP8 quantization requires a contiguous 2D tensor."
    _, k = x.shape
    assert k % 32 == 0, f"{k=} must be divisible by 32"
    if x.device.type == "cpu":
        return torch.ops.sgl_kernel.mxfp8_group_quantize_cpu(x)
    if _is_hip and _is_gfx95_supported:
        from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import (
            mxfp8_e4m3_quantize,
        )

        return mxfp8_e4m3_quantize(x)
    if _is_xpu:
        from sgl_kernel import sgl_per_token_group_quant_8bit

        fp8_info = torch.finfo(torch.float8_e4m3fn)
        q_input = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        scale_u8 = torch.empty(
            (x.shape[0], k // 32), device=x.device, dtype=torch.uint8
        )
        if x.shape[0] > 0:
            sgl_per_token_group_quant_8bit(
                input=x,
                output_q=q_input,
                output_s=scale_u8,
                group_size=32,
                eps=1e-10,
                fp8_min=fp8_info.min,
                fp8_max=fp8_info.max,
                scale_ue8m0=True,
            )
        return q_input, scale_u8
    if _is_cuda:
        from sglang.kernels.ops.quantization.mxfp8_group_quant import (
            mxfp8_group_quant,
        )

        return mxfp8_group_quant(x)
    return _mxfp8_group_quantize_torch(x)


def dequant_mxfp4(
    w_block: torch.Tensor,
    w_scale: torch.Tensor,
    out_dtype,
) -> torch.Tensor:
    """
    :param w_block: (batch, n, k, 16), uint8, pack two mxfp4 into one byte
    :param w_scale: (batch, n, k), uint8
    :return: (batch, n, k * 32), float32
    """

    assert w_block.dtype == torch.uint8
    assert w_scale.dtype == torch.uint8

    batch, n, k, pack_dim = w_block.shape
    batch_, n_, k_ = w_scale.shape
    assert pack_dim == 16
    assert batch == batch_
    assert n == n_
    assert k == k_

    out_raw = MXFP4QuantizeUtil.dequantize(
        quantized_data=w_block, scale=w_scale, dtype=out_dtype, block_sizes=[32]
    )
    return out_raw.reshape(batch, n, k * 32)


def input_to_float8(
    x: torch.Tensor,
    dtype: torch.dtype = fp8_dtype,
    *,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """This function quantizes input values to float8 values with tensor-wise quantization."""
    min_val, max_val = x.aminmax()
    amax = torch.maximum(min_val.abs(), max_val.abs()).float().clamp(min=1e-12)

    if _is_fp8_fnuz:
        dtype = fp8_dtype
        fp_max = fp8_max
    else:
        finfo = torch.finfo(dtype)
        fp_max = finfo.max

    scale = fp_max / amax
    if out is not None:
        assert out.shape == x.shape and out.dtype == dtype
        assert x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        # FP32 broadcast avoids a full input copy; absmax bounds the FP8 range.
        torch.mul(x, scale.reshape((1,) * x.ndim), out=out)
        return out, scale.float().reciprocal()
    x_scl_sat = (x.float() * scale).clamp(min=-fp_max, max=fp_max)
    return x_scl_sat.to(dtype).contiguous(), scale.float().reciprocal()


def block_quant_to_tensor_quant(
    x_q_block: torch.Tensor,
    x_s: torch.Tensor,
    block_size: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """This function converts block-wise quantization to tensor-wise quantization.
    The inputs are block-wise quantization tensor `x_q_block`, block-wise quantization scale
    and the block size.
    The outputs are tensor-wise quantization tensor and tensor-wise quantization scale.
    Note only float8 is supported for now.
    """
    block_n, block_k = block_size[0], block_size[1]
    n, k = x_q_block.shape
    n_tiles = (n + block_n - 1) // block_n
    k_tiles = (k + block_k - 1) // block_k
    assert n_tiles == x_s.shape[0]
    assert k_tiles == x_s.shape[1]

    x_dq_block = x_q_block.to(torch.float32)

    x_dq_block_tiles = [
        [
            x_dq_block[
                j * block_n : min((j + 1) * block_n, n),
                i * block_k : min((i + 1) * block_k, k),
            ]
            for i in range(k_tiles)
        ]
        for j in range(n_tiles)
    ]

    for i in range(k_tiles):
        for j in range(n_tiles):
            x_dq_block_tiles[j][i][:, :] = x_dq_block_tiles[j][i] * x_s[j][i]

    x_q_tensor, scale = (
        scaled_fp8_quant(x_dq_block)
        if _is_cuda
        else input_to_float8(x_dq_block, dtype=x_q_block.dtype)
    )
    return x_q_tensor, scale


def channel_quant_to_tensor_quant(
    x_q_channel: torch.Tensor,
    x_s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Reshape per-output-channel scale [N] -> [N, 1, ...] to broadcast over K dims.
    while x_s.dim() < x_q_channel.dim():
        x_s = x_s.unsqueeze(-1)
    x_dq_channel = x_q_channel.to(torch.float32) * x_s
    x_q_tensor, scale = (
        scaled_fp8_quant(x_dq_channel)
        if _is_cuda
        else input_to_float8(x_dq_channel, dtype=x_q_channel.dtype)
    )
    return x_q_tensor, scale


def block_quant_dequant(
    x_q_block: torch.Tensor,
    x_s: torch.Tensor,
    block_size: list[int],
    dtype: torch.dtype,
) -> torch.Tensor:
    """This function converts block-wise quantization to unquantized.
    The inputs are block-wise quantization tensor `x_q_block`, block-wise quantization scale
    and the block size.
    The output is an unquantized tensor with dtype.
    """
    block_n, block_k = block_size[0], block_size[1]
    *_, n, k = x_q_block.shape

    # NOTE: This is very memory inefficient, results in *16384 memory requirement for scales
    # with block_size = [128, 128].
    # ... n_scale k_scale -> ... (n_scale block_n) (k_scale block_k)
    x_scale_repeat = x_s.repeat_interleave(block_n, dim=-2).repeat_interleave(
        block_k, dim=-1
    )
    x_scale_repeat = x_scale_repeat[..., :n, :k]

    return (x_q_block.to(torch.float32) * x_scale_repeat).to(dtype)


def quantize_block_fp8_weight_to_mxfp4(
    fp8_weight: torch.Tensor,
    fp8_scale: torch.Tensor,
    weight_block_size: list[int],
    mxfp4_block_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _is_hip:
        return _quantize_block_fp8_weight_to_mxfp4_rne(
            fp8_weight, fp8_scale, weight_block_size, mxfp4_block_size
        )
    fp8_weight_dequant = block_quant_dequant(
        fp8_weight,
        fp8_scale.to(torch.float32),
        weight_block_size,
        torch.bfloat16,
    )
    fp4_weight, fp4_scale = MXFP4QuantizeUtil.quantize(
        fp8_weight_dequant, block_size=mxfp4_block_size
    )
    fp4_weight = fp4_weight.contiguous().view(torch.int8)
    fp4_scale = fp4_scale.view(
        *fp8_weight_dequant.shape[:-1],
        fp8_weight_dequant.shape[-1] // mxfp4_block_size,
    )
    return fp4_weight, fp4_scale.contiguous().view(torch.float8_e8m0fnu)


def _quantize_block_fp8_weight_to_mxfp4_rne(
    fp8_weight: torch.Tensor,
    fp8_scale: torch.Tensor,
    weight_block_size: list[int],
    mxfp4_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_weight_dequant = block_quant_dequant(
        fp8_weight,
        fp8_scale.to(torch.float32),
        weight_block_size,
        torch.float32,
    )
    *lead, k = fp8_weight_dequant.shape
    x = fp8_weight_dequant.reshape(-1, mxfp4_block_size)

    # Scale as in aiter dynamic_mxfp4_quant: round amax's mantissa at 1.75, then
    # floor(log2) - 2 (e2m1 emax), saturating the few elements above 6 * scale.
    amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    amax = ((amax.view(torch.int32) + 0x200000) & 0x7F800000).view(torch.float32)
    exp = (torch.floor(torch.log2(amax)) - 2).clamp(-127, 127)
    y = (x.abs() / torch.exp2(exp)).clamp(max=6.0)

    # Round to nearest, ties to even mantissa. The FP8 source puts many elements
    # exactly on e2m1 midpoints; ties toward zero shrink each matrix by ~5%.
    mag = torch.where(
        y < 2.0,
        torch.round(y * 2.0),
        torch.where(y < 4.0, torch.round(y) + 2.0, torch.round(y * 0.5) + 4.0),
    ).to(torch.uint8)
    codes = mag | ((x < 0) & (mag != 0)).to(torch.uint8) << 3
    codes = codes.reshape(*lead, k)
    fp4_weight = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    fp4_scale = (exp + 127).to(torch.uint8).reshape(*lead, k // mxfp4_block_size)
    return fp4_weight.view(torch.int8), fp4_scale.contiguous().view(
        torch.float8_e8m0fnu
    )
