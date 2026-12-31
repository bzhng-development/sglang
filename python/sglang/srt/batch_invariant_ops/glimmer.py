"""Numerical contracts for the Glimmer 1.5 BF16 Megatron worker."""

import warnings
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache

import torch


def uses_glimmer_bf16(model_config, on_policy_target):
    if (
        on_policy_target != "megatron"
        or model_config is None
        or model_config.dtype != torch.bfloat16
    ):
        return False

    from sglang.srt.configs.muse_glimmer import MuseGlimmerConfig

    config = model_config.hf_config
    return (
        isinstance(config, MuseGlimmerConfig)
        and config.is_glimmer_1_5
        and (
            model_config.quantization is None
            or config.glimmer_precision in ("released", "qat")
        )
    )


def vision_layer_norm(x, weight, bias, eps):
    try:
        from transformer_engine.common import load_framework_extension

        load_framework_extension("torch")
        import transformer_engine_torch as tex
    except ImportError as exc:
        raise ImportError(
            "Glimmer 1.5 BF16 Megatron image rollouts require the trainer's "
            "Transformer Engine PyTorch extension (tested with 2.22.0)."
        ) from exc

    return tex.layernorm_fwd(
        x.contiguous(), weight, bias, eps, None, None, tex.DType.kBFloat16, 0, False
    )


def _vision_linear(x, layer):
    # The cuBLASLt bias epilogue runs in FP32 before the BF16 store. The
    # standard addmm is overridden by the batch-invariant Triton worker.
    out = x.new_empty((x.size(0), layer.weight.size(0)))
    return torch.ops.aten.addmm.out(layer.bias, x, layer.weight.t(), out=out)


@contextmanager
def vision_blas(fallback):
    """Match the trainer's unsplit reductions in the scoped projection."""
    from sglang.srt.utils.device import is_sm100_supported

    if not is_sm100_supported() or torch.__version__ < "2.14":
        yield fallback
        return

    # As in Megatron, disqualify workspace-using split-K algorithms. Keep
    # settings local to this operation and restore them on failure.
    cuda = torch.backends.cuda
    workspace = cuda.cublaslt_workspace_size()
    library = cuda.preferred_blas_library()
    reduction = (
        cuda.matmul.allow_bf16_reduced_precision_reduction,
        cuda.matmul.allow_bf16_reduced_precision_reduction_split_k,
    )
    try:
        cuda.cublaslt_workspace_size(0)
        cuda.preferred_blas_library("cublaslt")
        cuda.matmul.allow_bf16_reduced_precision_reduction = False
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="bgemm_internal_cublaslt error")
            yield _vision_linear
    finally:
        cuda.matmul.allow_bf16_reduced_precision_reduction = reduction
        cuda.preferred_blas_library(library)
        cuda.cublaslt_workspace_size(workspace)


# K and N for QKV, attention output, gate-up and down at TP1 and
# gate-up at TP2. Narrower shards run faster on the invariant kernel.
_DECODE_PROJECTIONS = {
    (6656, 4608),
    (4096, 6656),
    (6656, 39936),
    (19968, 6656),
    (6656, 19968),
}


@lru_cache(maxsize=16)
def _down_projection_plan(device, rows):
    # The measured FlashInfer build enumerates clusters of up to four
    # columns. The eight-column launch shares the same single K fold.
    import flashinfer

    if getattr(flashinfer, "__version__", None) != "0.7.7":
        return None
    from flashinfer.gemm.batch_invariant import api

    sm, family = api.part_of(device)
    if (sm, family) != (148, "sm_103") or api.chunks_for(3328, 19968) != 1:
        return None
    base = api.default_config(rows, 3328, 19968, 1, "k", sm, family)
    if (
        base.mma_tiler_mn != (64, 32)
        or base.cluster_shape_mn != (1, 4)
        or base.use_2cta_instrs
        or base.swizzle_size != 1
    ):
        return None
    plan = replace(base, cluster_shape_mn=(1, 8))
    return plan if plan.well_formed("bf16") else None


def decode_projection(a, b):
    """Select the measured unsplit launch for short BF16 projections."""
    if (
        a.shape[0] in (1, 2)
        and b.shape == (19968, 3328)
        and a.is_cuda
        and b.stride() == (1, 19968)
        and a.is_contiguous()
        and a.data_ptr() % 16 == 0
    ):
        # Run in eager mode too so warmup builds the same specialization
        # and queries cluster occupancy before CUDA graph capture.
        plan = _down_projection_plan(a.device, a.shape[0])
        if plan is not None:
            from flashinfer.gemm.batch_invariant.api import mm_bf16_batch_invariant

            return mm_bf16_batch_invariant(a, b, config=plan)

    if (
        a.shape[0] not in (1, 2, 4, 8, 16)
        or tuple(b.shape) not in _DECODE_PROJECTIONS
        or b.stride() != (1, b.shape[0])
        or not a.is_contiguous()
        or torch.__version__ < "2.14"
    ):
        return None

    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    if not get_is_capture_mode() or torch.cuda.get_device_capability(a.device) != (
        10,
        3,
    ):
        return None

    # As in the vision encoder, avoid split-K and restore library settings
    # immediately. This scope is paid once per capture, never on graph replay.
    with vision_blas(None) as active:
        if active is not None:
            out = a.new_empty((a.shape[0], b.shape[1]))
            return torch.ops.aten.addmm.out(out, a, b, beta=0, out=out)
    return None


def is_fp32_projection(a, b, out_dtype):
    return (
        out_dtype == torch.float32
        and a.dtype == b.dtype == torch.bfloat16
        and a.device == b.device
        and a.ndim == b.ndim == 2
        and a.shape[0] > 0
        and a.shape[1] == b.shape[0] > 0
        and b.shape[1] > 0
        and a.layout == b.layout == torch.strided
    )


def register_kernels(lib, matmul):
    original_mm = torch.library.get_kernel("aten::mm.dtype_out", "CUDA")
    original_ln = torch.library.get_kernel("aten::native_layer_norm", "CUDA")

    def mm_out(keys, a, b, out_dtype, *, out):
        if (
            is_fp32_projection(a, b, out_dtype)
            and out.dtype == out_dtype
            and out.device == a.device
            and out.layout == torch.strided
        ):
            shape = (a.shape[0], b.shape[1])
            if out.numel() == 0:
                out.resize_(shape)
            if out.shape == shape:
                # The persistent kernel handles padded rows directly.
                if out.stride(1) == 1 and out.stride(0) >= shape[1]:
                    return matmul(a, b, out_dtype, out=out)
                return out.copy_(matmul(a, b, out_dtype))
        return original_mm.call_boxed(keys, a, b, out_dtype, out=out)

    def layer_norm(keys, x, normalized_shape, weight, bias, eps):
        if (
            x.dtype == torch.bfloat16
            and x.ndim == 2
            and x.shape[0] > 0
            and x.shape[1] == 1536
            and tuple(normalized_shape) == (1536,)
            and weight is not None
            and bias is not None
            and weight.shape == bias.shape == (1536,)
            and weight.dtype == bias.dtype == x.dtype
            and weight.device == bias.device == x.device
            and weight.is_contiguous()
            and bias.is_contiguous()
        ):
            y, mean, rstd = vision_layer_norm(x, weight, bias, eps)
            return y, mean.view(-1, 1), rstd.view(-1, 1)
        return original_ln.call_boxed(keys, x, normalized_shape, weight, bias, eps)

    lib.impl("aten::mm.dtype_out", mm_out, "CUDA", with_keyset=True)
    lib.impl("aten::native_layer_norm", layer_norm, "CUDA", with_keyset=True)
