from typing import Optional

import torch
import torch.nn.functional as F


def sgemm_lora_a_embedding_graph_fwd(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    weight_indices: torch.Tensor,
    seg_len_tensor: torch.Tensor,
    scaling_tensor: Optional[torch.Tensor],
    vocab_size: int,
) -> torch.Tensor:
    total_seq_len = inputs.shape[0]
    if weights.numel() == 0:
        return torch.zeros(total_seq_len, 0, dtype=weights.dtype, device=weights.device)

    num_loras, max_rank, _ = weights.shape

    output = torch.zeros(
        total_seq_len, max_rank, dtype=weights.dtype, device=weights.device
    )

    for lora_idx in range(num_loras):
        batch_token_mask = weight_indices[:total_seq_len] == lora_idx

        x_seq = torch.where(batch_token_mask, inputs, 0)
        w_seq = weights[lora_idx]

        result = torch.where(
            batch_token_mask.unsqueeze(1), F.embedding(x_seq, w_seq.t()), 0
        )
        output.add_(
            result if scaling_tensor is None else scaling_tensor[lora_idx] * result
        )

    return output


def sgemm_lora_a_graph_fwd(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    weight_indices: torch.Tensor,
    seg_len_tensor: torch.Tensor,
    scaling_tensor: Optional[torch.Tensor],
    num_slices: int = 1,
) -> torch.Tensor:
    total_seq_len, input_dim = inputs.shape
    if weights.numel() == 0:
        return torch.zeros(total_seq_len, 0, dtype=inputs.dtype, device=inputs.device)

    num_loras, weight_out_dim, _ = weights.shape
    max_rank = weight_out_dim // num_slices

    output = torch.zeros(
        total_seq_len, num_slices * max_rank, dtype=inputs.dtype, device=inputs.device
    )

    for lora_idx in range(num_loras):
        batch_token_mask = (weight_indices[:total_seq_len] == lora_idx).unsqueeze(1)

        x_seq = torch.where(batch_token_mask, inputs, 0)
        w_seq = weights[lora_idx]

        result = torch.mm(x_seq, w_seq.t())
        output.add_(
            result if scaling_tensor is None else scaling_tensor[lora_idx] * result
        )

    return output


def sgemm_lora_b_graph_fwd(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    weight_indices: torch.Tensor,
    seg_len_tensor: torch.Tensor,
    slice_offsets: torch.Tensor,
    base_output: Optional[torch.Tensor] = None,
    scaling_tensor: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    total_seq_len, input_dim = inputs.shape
    num_loras, weight_out_dim, _ = weights.shape
    total_output_dim = slice_offsets[-1].item() if len(slice_offsets) > 0 else 0

    if weights.numel() == 0:
        return torch.zeros(
            total_seq_len, total_output_dim, dtype=inputs.dtype, device=inputs.device
        )

    num_slices = len(slice_offsets) - 1
    max_rank = input_dim // num_slices

    if base_output is not None:
        output = base_output
    else:
        output = torch.zeros(
            total_seq_len, total_output_dim, dtype=inputs.dtype, device=inputs.device
        )

    for lora_idx in range(num_loras):
        batch_token_mask = (weight_indices[:total_seq_len] == lora_idx).unsqueeze(1)
        inputs_masked = torch.where(batch_token_mask, inputs, 0)

        for slice_idx in range(num_slices):
            slice_start_input = slice_idx * max_rank
            slice_end_input = (slice_idx + 1) * max_rank

            slice_start_output = slice_offsets[slice_idx]
            slice_end_output = slice_offsets[slice_idx + 1]

            x_slice = inputs_masked[..., slice_start_input:slice_end_input]
            w_slice = weights[
                lora_idx, slice_start_output:slice_end_output
            ]  # (slice_dim, max_rank)
            dst = output[..., slice_start_output:slice_end_output]
            if scaling_tensor is None:
                dst.add_(torch.mm(x_slice, w_slice.t()))
            else:
                delta = torch.mm(x_slice, w_slice.t(), out_dtype=torch.float32)
                delta.mul_(scaling_tensor[lora_idx])
                dst.add_(delta.to(dst.dtype))

    return output
