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

## Remaining in-tree C++/CUDA CUTLASS kernels on SM10x

Two first-party GEMMs explicitly instantiate an SM100 CUTLASS architecture. Their callers have different hardware coverage.

| Kernel | Production use |
| --- | --- |
| Dense FP8 scaled MM | The CUDA AOT operator still serves row/column-scaled dense FP8 on SM100, SM103 and SM107 through the family target. Dense linear layers and diffusion can reach it independently of the grouped MoE runner. [Native dispatch](aot/csrc/gemm/fp8_gemm_kernel.cu) · [Backend selection](ops/gemm/__init__.py) |
| ConvRot INT8 scaled GEMM | Within SM10x, only SM100 (B200/GB200) selects this JIT kernel. It serves opt-in W8A8 diffusion transformer linears. They quantize rotated activations per row and accumulate INT8 products before dequantization to BF16. The eligibility check excludes B300/GB300 (SM103) because of Blackwell Ultra's lower INT8 throughput. The existing GB200 Qwen-Image benchmark reports 1.19× BF16 speed and 56 → 37 GB peak memory on one GPU. The separate generic AOT INT8 scaled MM has no SM10x dispatch. [JIT eligibility](ops/gemm/convrot_int8.py) · [ConvRot C++](jit/csrc/gemm/convrot_int8/convrot_int8_entry.cuh) · [Diffusion results](../../../docs/docs/sglang-diffusion/quantization.mdx) · [Generic INT8 dispatch](aot/csrc/gemm/int8_gemm_kernel.cu) |

Other C++ sources use individual CUTLASS or CuTe primitives. DeepSelect uses launch, barrier and copy helpers in its top-k implementation. The vendored TRT-LLM LoRA overlay uses CUTLASS numeric conversion. Neither use instantiates another dense GEMM. [DeepSelect kernel](jit/csrc/deep_select/vendor/cuda_kernels/v3_cluster/topk_select.cuh) · [LoRA overlay](ops/lora/moe/trtllm_lora_temp/data/csrc/fused_moe/trtllm_backend/trtllm_fused_moe_dev_kernel.cu)

## Can one library replace dense FP8 scaled MM?

**PyTorch 2.14.1 is the strongest candidate for retiring the entire SGLang implementation.** Its CUDA code accepts FP16 and BF16 output with optional bias, and dispatches rowwise GEMMs for Ada SM89, Hopper SM90, SM10x and SM12x. SGLang already calls it for selected SM90 and SM120 shapes. The branch's direct operator also accepts contiguous FP32 scales by element count, including one activation scale shared across M rows on SM90 and later. It accepts K divisible by 16 and checks output width in bytes, so FP16/BF16 N can be divisible by 8. [SGLang entry point](aot/csrc/gemm/fp8_gemm_kernel.cu#L1125) · [SGLang selector](ops/gemm/__init__.py#L219) · [PyTorch CUDA dispatch](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/cuda/ScaledBlas.cpp#L587) · [Per-architecture implementation](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/cuda/RowwiseScaledMM.cu#L958)

A compatibility wrapper could keep the public entry point and use Torch for the multiply.

1. Reshape scales to contiguous FP32 `[M,1]` and `[1,N]`, materializing M values only for a shared activation scale with M > 1. Flatten a supplied contiguous N-element bias. Preserve the current SM89 scalar-scale guard.
2. When N is 8 modulo 16, pad the weight's output channels, their scales and optional bias to the next 16. Preserve B's column-major layout. Slice the result to N columns and return a contiguous tensor. Padding fixed weights at load time avoids copying them at every decode step when the caller owns the weights.
3. Preserve the existing fast-accumulation choice on SM120 and check numerical parity on each target before retiring AOT. TokenSpeed's checkout explicitly disables FP16 output on its SM100 Torch path after observing incorrect values. Torch 2.14.1 has an FP16 specialization, but the TokenSpeed report and source inspection do not establish the numerical behavior of a particular wheel. [Torch shape checks](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/cuda/ScaledBlas.cpp#L505) · [Torch bias/output dispatch](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/cuda/RowwiseScaledMM.cu#L1030) · [TokenSpeed restriction](https://github.com/lightseekorg/tokenspeed/blob/568458e469db5fd76ac663f3833cfb7c160b5932/tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/native.py#L54)

**Verification.** On the B300 unit-testing image (`torch==2.14.1+cu130`), FakeTensor reproduced both direct-call failures at M=3 and K=48. They were N=24 with row scales and N=32 with a single activation scale. After scale expansion and padding, all 32 combinations of M ∈ {1,3}, N ∈ {24,32}, shared/per-row scale, bias on/off and FP16/BF16 produced the expected contiguous output metadata. GPU numerics, graph replay and performance remain unverified. The decision-sensitive comparisons are FP16 with and without bias on SM100/103, small-M decode with scale expansion, and N=8 modulo 16 with padding.

| Other provider inspected | What determines coverage |
| --- | --- |
| vLLM CUTLASS | Closest external operator signature. It accepts bias and both output dtypes. Its wrapper uses Triton when N is 8 modulo 16. Its Triton path expects column-shaped scale vectors or flattened scales. Adopting it adds a vLLM dependency and still needs input normalization. [vLLM dispatch](https://github.com/vllm-project/vllm/blob/bc6b89ad68217d7efa9e9a59631aebc1a04464a5/vllm/_custom_ops.py#L824) |
| FlashInfer 0.7.6.post1 | The dense `mm_fp8` and batch-one `bmm_fp8` paths use per-tensor scaling. BMM bias selects cuBLAS. The PrimsTS GEMM covers SM10x but its output formats omit FP16. The rowwise GEMM/all-reduce is a collective. [Dense and batched API](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/flashinfer/gemm/gemm_base.py#L6789) · [PrimsTS formats](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/flashinfer/prims_ts/gemm/api.py) |
| TensorRT-LLM | The C++ rowwise operator accepts FP16/BF16 and both scale vectors. Its signature has no bias. Adding bias after the low-precision output has rounded changes the epilogue. [C++ interface](https://github.com/NVIDIA/TensorRT-LLM/blob/90cb078b9d9cd0978e117f52a7c6bdb998e3e5e2/cpp/tensorrt_llm/thop/fp8RowwiseGemm.cpp#L110) |
| DeepGEMM, Humming and HPC-Ops | DeepGEMM's quantized dense API transforms K-block scale layouts. Humming takes a configured layer and repacks weights. HPC-Ops' FP8 group GEMMs target SM90 group/block or tensor scaling. Each would require changes to how the caller supplies weights or scales. [DeepGEMM](https://github.com/sgl-project/DeepGEMM/blob/5121415eeeb65355717570f3a1bb457e8097a771/csrc/apis/gemm.hpp) · [HPC-Ops](https://github.com/Tencent/hpc-ops/tree/e254dd4/src/group_gemm/sm90) |
| cuBLASLt, cuDNN, FBGEMM | The cuBLASLt 13.2 support table lists SM90 for FP8 outer-vector scaling. The cuDNN C++ example builds a graph with scalar descales; a vector-scale and bias graph would need engine coverage verified. FBGEMM's CUDA rowwise operator returns BF16. [cuBLAS scale-mode table](https://docs.nvidia.com/cuda/archive/13.2.0/cublas/index.html#outer-vector-scaling-for-fp8-data-types) · [cuDNN graph](https://github.com/NVIDIA/cudnn-frontend/blob/30c99961860072269913fa5992d69f21749be6df/samples/cpp/matmul/fp8_matmul.cpp) · [FBGEMM CUDA](https://github.com/pytorch/FBGEMM/blob/main/fbgemm_gpu/experimental/gen_ai/src/quantize/cutlass_extensions/f8f8bf16_rowwise.cu) |
| Quack and SGLang Triton | Quack's rowwise scaled epilogue has no bias argument. SGLang's Triton kernel already handles shared scales and masked N tails, but adds bias **after** casting to the output dtype. For example, a scaled accumulator of 2049 and FP16 bias of −2048 yield 1 when added before casting and 0 with an intermediate FP16 cast. [Quack epilogue](https://github.com/Dao-AILab/quack/blob/779164ad54070db7a36d074369dc2e3386a8e71a/quack/epilogue/library.py#L75) · [SGLang Triton epilogue](ops/gemm/fp8_kernel.py#L843) |

## Further C++ routing cleanup

| Candidate | Caller evidence and scope |
| --- | --- |
| Other live kernels | CUDA GGUF uses `moe_sum`, Marlin uses `moe_sum_reduce`, and the selectable DSA backend still calls native fast-top-k transforms. These need a caller migration before removal. [DSA selection](../srt/layers/attention/dsa/dsa_topk_backend.py) |

## NVIDIA AOT kernels retired in favor of existing CUDA JIT paths

These NVIDIA build removals apply to both common-ops variants.

- DeepSeek-V4 indexer Q RoPE, Hadamard transform and FP8 quantization use [the CUDA JIT path](ops/attention/dsv4/norm_rope.py). ROCm still builds its native port.
- CUDA and SAIL use [JIT per-token FP8 quantization](ops/quantization/per_token_quant_fp8.py). The kernel wheel no longer exposes the legacy per-token FP8 API. MUSA calls its native kernel directly.
- Qwen3-MoE and Mellum use the [JIT fused QK RMSNorm and RoPE kernel](ops/attention/fused_qknorm_rope.py). The public NVIDIA AOT operator was removed. SAIL retains its native implementation.

| Additional NVIDIA build removal | Serving path and reason |
| --- | --- |
| Grammar token bitmask | CUDA grammar masking uses Triton. The native source still feeds the ROCm, MUSA and SAIL builds. [XGrammar dispatch](../srt/constrained/xgrammar_backend.py) |
| MLA K and absorb-Q concatenation | CUDA uses the JIT kernels for both operations, including strided tensors. MUSA and SAIL still compile the shared source. [MLA concatenation](ops/attention/concat_mla.py) |
| Top-k and top-p renormalization | CUDA calls FlashInfer's sampling module directly. Compiling its renormalization source into SGLang duplicated that implementation. [Sampling dispatch](ops/sampling/renorm.py) |
| MoE top-k sigmoid and softmax | CUDA routes both through Triton. Tests check selected experts, unbiased returned weights and optional renormalization against PyTorch. [Router](ops/moe/moe_fused_gate.py) |
| Per-token group quantization v1 and v2 | CUDA uses JIT, including v2 for supported FP32 power-of-two scale layouts. The PyTorch comparison also caught that the native and JIT v2 launchers both ignored dense SiLU fusion for FP32 scales. The JIT launcher now honors it. MUSA and SAIL keep their native sources. [Quantization dispatch](ops/quantization/fp8_kernel.py) |
| MoE block alignment | CUDA uses JIT for the general path. It preserves the caller's choice to keep the inactive bucket or drop negative routes before counting, padding and scattering. The tiny Triton path retains its original eligibility. [Serving wrapper](../srt/layers/moe/moe_runner/triton_utils/moe_align_block_size.py) |
| GGUF MoE route weighting | CUDA applies the route weights with Triton and then calls native `moe_sum`. Only MUSA needs the native weighting kernel from the shared reduction source. [GGUF execution](../srt/layers/quantization/gguf.py) |

The W4A8 regular CUDA path retains transposed problem sizes. Normal DeepEP now uses the segment offsets its stable reorder already computes. Adjacent offsets give the counts for the existing W4A8 problem-size kernel. This removes a second scan of the route IDs, two unused permutation buffers, the native metadata source and the forwarding translation unit. The dispatcher calls the Hopper GEMM implementation directly. [W4A8 routing](../srt/layers/moe/cutlass_w4a8_moe.py) · [Problem-size kernel](ops/moe/ep_moe_kernels.py)

MiniCPM sparse attention still calls native InfLLMv2 max pooling through its Python wrapper. [MiniCPM sparse attention](../srt/layers/attention/minicpm/sparse_utils.py)
