from importlib.util import find_spec
from typing import Optional

import torch


def int8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
    return torch.ops.sgl_kernel.int8_scaled_mm.default(
        mat_a,
        mat_b,
        scales_a,
        scales_b,
        out_dtype,
        bias,
    )


def fp8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
    return torch.ops.sgl_kernel.fp8_scaled_mm.default(
        mat_a,
        mat_b,
        scales_a,
        scales_b,
        out_dtype,
        bias,
    )


def sgl_per_token_group_quant_8bit(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    group_size: int,
    eps: float,
    fp8_min: float,
    fp8_max: float,
    scale_ue8m0: bool = False,
    fuse_silu_and_mul: bool = False,
    masked_m: Optional[torch.Tensor] = None,
    enable_v2: Optional[bool] = None,
) -> None:
    _V2_KERNEL_SUPPORTED_GROUP_SIZES = [16, 32, 64, 128]
    if enable_v2 is None:
        enable_v2 = group_size in _V2_KERNEL_SUPPORTED_GROUP_SIZES

    if enable_v2:
        return torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit_v2.default(
            input,
            output_q,
            output_s,
            group_size,
            eps,
            fp8_min,
            fp8_max,
            scale_ue8m0,
            fuse_silu_and_mul,
            masked_m,
        )

    assert not fuse_silu_and_mul, "only v2 support fuse_silu_and_mul"
    assert masked_m is None, "only v2 support masked_m"
    torch.ops.sgl_kernel.sgl_per_token_group_quant_8bit.default(
        input, output_q, output_s, group_size, eps, fp8_min, fp8_max, scale_ue8m0
    )


# For legacy usage
sgl_per_token_group_quant_fp8 = sgl_per_token_group_quant_8bit
sgl_per_token_group_quant_int8 = sgl_per_token_group_quant_8bit


def _per_token_quant_fp8_torch(input, output_q, output_s):
    # The standalone kernel wheel depends only on PyTorch.
    rows = input.size(0)
    x = input.float()
    limit = torch.full((), 448.0, device=input.device, dtype=torch.float32)
    zero = torch.zeros_like(limit)
    amax = x.abs().fmax(zero).amax(dim=1, keepdim=True)
    # The SM90 build uses fast math and nvcc folds division by 448 into a multiply.
    if torch.cuda.get_device_capability(input.device) == (9, 0):
        scale = amax * (1.0 / 448.0)
    else:
        scale = amax / limit
    inv_scale = scale.reciprocal()
    # Match the legacy warp kernel's zero-row handling.
    if (
        rows
        >= 16 * torch.cuda.get_device_properties(input.device).multi_processor_count
    ):
        inv_scale = torch.where(scale == 0, zero, inv_scale)
    output_s.copy_(scale.reshape_as(output_s))
    output_q.copy_((x * inv_scale).fmin(limit).fmax(-limit))


def _per_token_quant_fp8_cuda(input, output_q, output_s):
    rows, cols = input.shape
    if input.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("expected float16, bfloat16 or float32 input")
    if output_s.dtype != torch.float32 or output_q.dtype not in (
        torch.float8_e4m3fn,
        torch.uint8,
    ):
        raise ValueError("expected E4M3 output and float32 scales")
    if not (input.device == output_q.device == output_s.device):
        raise ValueError("input and output buffers must share a device")
    if cols == 0 or cols % 4:
        raise ValueError("hidden dimension must be positive and divisible by four")
    q = output_q.view(torch.float8_e4m3fn).view(-1, cols)[:rows]
    scales = output_s.view(-1, 1)[:rows]
    if find_spec("sglang") is None:
        _per_token_quant_fp8_torch(input, q, scales)
    else:
        from sglang.kernels.ops.quantization.per_token_quant_fp8 import (
            per_token_quant_fp8,
        )

        per_token_quant_fp8(input, q, scales)


# The NVIDIA extension retains the legacy schema. Other builds own their kernel.
if (
    torch.version.cuda is not None
    and hasattr(torch.ops.sgl_kernel, "sgl_per_token_quant_fp8")
    and not torch._C._dispatch_has_kernel_for_dispatch_key(
        "sgl_kernel::sgl_per_token_quant_fp8", "CUDA"
    )
):
    torch.library.impl("sgl_kernel::sgl_per_token_quant_fp8", "CUDA")(
        _per_token_quant_fp8_cuda
    )


def sgl_per_token_quant_fp8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
) -> None:
    torch.ops.sgl_kernel.sgl_per_token_quant_fp8.default(input, output_q, output_s)


def shuffle_rows(input_tensor, dst2src_map, output_tensor_shape):
    output_tensor = torch.empty(
        output_tensor_shape,
        device=input_tensor.device,
        dtype=input_tensor.dtype,
    )
    torch.ops.sgl_kernel.shuffle_rows.default(input_tensor, dst2src_map, output_tensor)
    return output_tensor
