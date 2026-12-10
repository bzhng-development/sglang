# Native CUTLASS MoE cleanup on SM10x

This branch retires the native CUTLASS block-FP8 MoE runner on SM100, SM103 and SM107. On those GPUs, use `--moe-runner-backend auto` for block FP8. An explicit `cutlass` request now fails at model setup. Direct callers of `sgl_kernel.fp8_blockwise_scaled_grouped_mm` also lose the SM10x implementation. Hopper retains the ordinary native grouped GEMM. [Runtime guard](../srt/layers/quantization/fp8.py) · [Native grouped GEMM](aot/csrc/moe/fp8_blockwise_moe_kernel.cu)

## Why the code was removed

| Removal | Rationale and migration |
| --- | --- |
| Expert-specialization (ES) grouped GEMMs and grouped quantization | The production FP8 caller enabled ES only for MXFP8. Ordinary Hopper block FP8 already used the non-ES grouped GEMM. Retiring the native MXFP8 runner also removes its private SM100 quantizer, scale layout, bindings, tests and benchmark. On NVIDIA, MXFP8 uses the supported runners selected during argument resolution, normally FlashInfer TRT-LLM, or MegaMoE with its A2A backend. [Previous caller](https://github.com/sgl-project/sglang/blob/eb0cca77ce/python/sglang/srt/layers/quantization/fp8.py#L3834) · [MXFP8 selection](../srt/arg_groups/overrides.py) |
| Ordinary SM10x block-FP8 grouped GEMM | This was a working opt-in. The FP8 automatic selector already chooses other runners, including DeepGEMM or Triton depending on the configuration. Dropping the opt-in removes a second Blackwell implementation and its dispatch surface. The native replay and AOT tests now target SM90. [FP8 runner selection](../srt/layers/quantization/fp8.py) |
| Legacy CUDA routing operators and JIT `blockscale_offsets` output | The CUDA path already has kernels to build route maps, gather values with scales, and combine routed outputs. Only ES needed the extra offsets for padded scale rows. W4A8 still needs transposed problem sizes, and SAIL still builds its legacy routing operators. The routing tests retain inactive-route and graph-replay coverage. [Routing op](ops/moe/cutlass_prepare_moe_input.py) · [W4A8 caller](../srt/layers/moe/cutlass_w4a8_moe.py) · [SAIL registrations](aot/csrc/common_extension_sail.cc) |
| CUDA 12 build branches and old FlashInfer workarounds | The kernel build now requires CUDA 13. The family target `sm_100f` covers SM100, SM103 and SM107, replacing the old CUDA 12 target-selection branches. The pinned FlashInfer version also supersedes the SM107 MoE version gate and the batch-invariance import fallback. [CMake targets](aot/CMakeLists.txt) · [Dependency pin](../../pyproject.toml) |
| Muse Spark Helion RMSNorm + NVFP4 quantization | Its eligibility check required FlashInfer 0.6.17 exactly. The branch pins 0.7.6.post1 and already prioritizes the JIT implementation. Removing the unreachable provider leaves the fused operation available. [Dispatcher](ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py) |

## What still uses CUTLASS on SM10x

### C++ and CUDA

A search of tracked C++ and CUDA sources at `fc815f35b9` found two GEMM implementations explicitly instantiating `cutlass::arch::Sm100`.

| Implementation | What still calls it |
| --- | --- |
| Dense FP8 scaled MM, compiled into `sgl_kernel` | `gemm.fp8_scaled_mm` exposes the AOT implementation. It supports a scalar or per-row activation scale, per-column weight scales and optional bias. The SM10x dispatch calls `sm100_fp8_dispatch_shape`. This is the first file to audit before changing dense FP8 support. [CUDA dispatch](aot/csrc/gemm/fp8_gemm_kernel.cu) · [Operator](ops/gemm/__init__.py) |
| ConvRot INT8 scaled GEMM, compiled by JIT | The diffusion ConvRot path has its own SM100 tensor-core implementation with per-row activation and per-column weight dequantization to BF16. The generic AOT `int8_scaled_mm` dispatch ends at SM90. [ConvRot kernel](jit/csrc/gemm/convrot_int8/convrot_int8_entry.cuh) · [Diffusion caller](../multimodal_gen/runtime/layers/quantization/convrot_int8_jit.py) · [AOT INT8 dispatch](aot/csrc/gemm/int8_gemm_kernel.cu) |

There are also in-tree users of individual CUTLASS and CuTe C++ primitives. DeepSelect's top-k kernels use launch, barrier and copy helpers, and its dispatcher lists all three SM10x capabilities. The vendored TRT-LLM LoRA overlay uses CUTLASS numeric conversion in its fused MoE code. [DeepSelect dispatcher](ops/attention/deep_select.py) · [Top-k implementation](jit/csrc/deep_select/vendor/cuda_kernels/v3_cluster/topk_select.cuh) · [LoRA overlay](ops/lora/moe/trtllm_lora_temp/data/csrc/fused_moe/trtllm_backend/trtllm_fused_moe_dev_kernel.cu)

### CuTe DSL implementations shipped in the repository

| Family | Examples with local kernel bodies |
| --- | --- |
| Dense projections and fusion | [BF16 split-K with fused epilogue](ops/gemm/dense_bf16_gemm_sm100_splitk_epilogue.py), [dual GEMM + SwiGLU](ops/gemm/cutedsl_dual_gemm.py), [NVFP4 GEMM + SwiGLU + quantization](ops/gemm/nvfp4_gemm_swiglu_nvfp4_quant.py) |
| Grouped experts and LoRA | [Inkling2 grouped NVFP4](ops/gemm/inkling2_cute_grouped_nvfp4.py), [SM100 BF16, FP8 and block-scaled MoE LoRA](ops/lora/moe/cutedsl/) |
| Attention | [FA4 SM100 forward](ops/attention/flash_attn/cute/flash_fwd_sm100.py), [MLA forward](ops/attention/flash_attn/cute/flash_fwd_mla_sm100.py), [FP8 paged MQA logits](ops/attention/dsa/cutedsl_fp8_paged_mqa_logits.py), [Blackwell GDN](ops/attention/linear/gdn_blackwell/), [Blackwell KDA](ops/attention/linear/kda_blackwell/) |
| Communication fused with GEMM | [All-gather + GEMM](ops/communication/cutlass_all_gather_gemm.py) and [GEMM + reduce-scatter](ops/communication/cutlass_gemm_reduce_scatter.py) for [Blackwell sequence parallelism](ops/communication/sp_collective_gemm.py) |

These are source and dispatch findings. The CuTe DSL table gives representative kernel families. Wheel build flags, tensor shapes and runtime selection determine which implementation actually runs.
