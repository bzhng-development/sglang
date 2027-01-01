# Muse Glimmer 1.5 on SGLang: BF16, NVFP4 and MXFP8

Batch-invariant serving of `meta-models/Muse-Glimmer-1.5-30B` on B300 with zero KL against the Megatron trainer. `bf16` serves the checkpoint as is. `nvfp4` and `mxfp8` quantize the BF16 weights at load, so RL can keep syncing BF16 weights. There is no PR or issue for this work yet.

**Status, 1 January 2027:** the serve, check, benchmark and trainer scoring commands ran as written on the 31 December nightly with the commits pinned below. The setup ran as written on an earlier commit of this branch. For these commits the checkouts were updated and FlashInfer was reinstalled.

**Pipeline:** BF16 weights → NVFP4 or MXFP8 packing at load → batch-invariant FlashInfer GEMMs, FlashInfer attention on the 13 global layers and FlashAttention-4 on the 39 sliding-window layers → FlashInfer FP32 log-softmax → replay in Miles.

| Repository | Branch | Role |
| --- | --- | --- |
| SGLang | [`glimmer/zero-kl-work`](https://github.com/bzhng-development/sglang/tree/glimmer/zero-kl-work) | This file and the serving code |
| FlashInfer | [`glimmer/zero-kl-work`](https://github.com/bzhng-development/flashinfer/tree/glimmer/zero-kl-work) | Per-token `alpha` for batch-invariant `mm_fp4`, FP32 output for `mm_mxfp8` and a fused offset RMSNorm |
| Miles | [`glimmer/zero-kl-work`](https://github.com/bzhng-development/miles/tree/glimmer/zero-kl-work) | Trainer, including the matching NVFP4 and MXFP8 forward |
| Megatron-Bridge | [`glimmer/zero-kl-work`](https://github.com/bzhng-development/Megatron-Bridge/tree/glimmer/zero-kl-work) | Checkpoint conversion and decoder used by the trainer |
| Megatron-LM | [`glimmer/zero-kl-work`](https://github.com/bzhng-development/Megatron-LM/tree/glimmer/zero-kl-work) | The same model fixes for the copy that moved into Megatron-LM |
| SGLang experiment | [`glimmer/tma-experiment`](https://github.com/bzhng-development/sglang/tree/glimmer/tma-experiment) | One unused kernel, kept for reference |

## Recipes

W4A16 means NVFP4 weights with BF16 activations.

| Recipe | Text MLP | Text attention | Embedding, LM head | Vision MLP `fc1` | Vision attention, `fc2` | KV cache |
| --- | --- | --- | --- | --- | --- | --- |
| `bf16` | BF16 | BF16 | BF16 | BF16 | BF16 | BF16 |
| `nvfp4` | NVFP4 (W4A4) | W4A16 | W4A16 | W4A16 | MXFP8 | BF16 |
| `mxfp8` | MXFP8 | MXFP8 | BF16 | MXFP8 | MXFP8 | BF16 |

- **NVFP4 scaling:** E2M1 elements, one E4M3 block scale per 16 elements, and an FP32 global scale. The global scale is per tensor for weights and per token for activations. A per-tensor activation scale would make the rounding of one request depend on the rest of the batch.
- **MXFP8 scaling:** E4M3 elements with one E8M0 scale per 32 elements. There is no global scale.
- **W4A16 execution:** the weights are rounded to NVFP4 and held in BF16, so these layers run the BF16 GEMM and save no memory.
- **Where `nvfp4` comes from:** it follows the layer formats of [`Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4). Meta trained the text weights of that release with quantization-aware distillation from the BF16 model and applied PTQ to the vision encoder. This recipe quantizes the BF16 weights directly, without that training. The release also defines an NVFP4 KV cache for the 13 global attention layers. `KV=fp4_e4m3_block16` serves that format.
- **NVFP4 KV cache:** the 13 global layers store packed E2M1 K and V with one E4M3 scale per 16 elements and a global scale of 1.0. FlashInfer's batch-invariant paged attention reads the packed cache in place. Q and the output stay in BF16, and nothing is converted back to BF16 first. The 39 sliding-window layers keep BF16 KV.
- **FP8 KV cache:** the same 13 global layers store K and V as E4M3 without a scale, and FlashInfer reads them in place. The sliding-window layers stay in BF16. On B300, FlashAttention-4 would also cast Q to FP8, which the trainer does not do.
- **Attention kernels:** in batch-invariant mode the global layers run on FlashInfer for every KV format. FlashAttention-4 cannot split the KV range there, so its decode slows down with context. With `BI=0` every layer runs on FlashAttention-4.

## Results

One host with B300 SXM6 GPUs. Batch invariance, trainer KL, speed and the reworded OSWorld-G set were measured on the image in section 1. ScreenSpot-V2 and the original OSWorld-G set were measured on the 15 December nightly with FlashInfer 0.7.7.

### Batch invariance and KL

Every check compares FP32 log-probabilities over the full 202,048-token vocabulary, bit for bit. Identical bits give a KL divergence of exactly 0. Requests run alone, in a mixed batch and in reverse order. The mix has the base model and five BF16 LoRA adapters (rank 8 to 128) with text and image prompts, using decode CUDA graphs.

| Check | `bf16` | `nvfp4` | `mxfp8` |
| --- | --- | --- | --- |
| Batch invariance: alone vs batched vs reversed | KL 0, 144 positions | KL 0, 144 positions | KL 0, 144 positions |
| Batch invariance with `KV=fp8_e4m3` | KL 0, 144 positions | KL 0, 144 positions | KL 0, 144 positions |
| Batch invariance with `KV=fp4_e4m3_block16` | KL 0, 144 positions | KL 0, 144 positions | |
| SGLang rollout vs Miles trainer, same recipe | KL 0, 36 positions | KL 0, 36 positions | KL 0, 36 positions |
| SGLang rollout vs Miles trainer, both with FP8 KV | KL 0, 36 positions | KL 0, 36 positions | KL 0, 36 positions |
| SGLang rollout vs Miles trainer, both with NVFP4 KV | KL 0, 36 positions | KL 0, 36 positions | |
| Replay of 132 sampled actions, 64 tokens each, on four real screenshots | 0 of 8,448 differ | 0 of 8,448 differ, also with NVFP4 KV | 0 of 8,448 differ, with FP8 KV |
| SGLang rollout vs BF16 trainer (control) | | Max KL 0.0997 | Max KL 0.0039 |

The action replay compares the FP32 log-probability of each sampled token. The control shows what the KL would be if the trainer ignored the rollout's quantization. Every multi-GPU setup tested is batch invariant and gives the same bits as TP 1. Full-vocabulary log-probabilities were compared for `bf16` at TP 2 and 4, `nvfp4` at TP 4, and at TP 8 `mxfp8` with FP8 KV and `nvfp4` with NVFP4 KV. `nvfp4` at TP 2 was compared on the sampled and top-20 log-probabilities.

### Speed and memory

One GPU, 1,024 output tokens, commands from section 6. End-to-end latency in seconds, median over three requests per concurrent slot. Every input token is prefilled.

| Input tokens | Concurrency | `bf16` | `nvfp4` | `mxfp8` | `nvfp4` speedup | `mxfp8` speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 11.25 | 7.38 | 8.17 | 1.52x | 1.38x |
| 2,048 | 8 | 11.82 | 7.81 | 8.93 | 1.51x | 1.32x |
| 8,192 | 1 | 11.60 | 7.55 | 8.35 | 1.54x | 1.39x |
| 8,192 | 8 | 14.18 | 9.01 | 10.16 | 1.57x | 1.40x |

Median time to first token (TTFT) and time per output token (TPOT), in milliseconds:

| Input tokens | Concurrency | `bf16` TTFT / TPOT | `nvfp4` TTFT / TPOT | `mxfp8` TTFT / TPOT |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 86 / 10.92 | 45 / 7.17 | 53 / 7.93 |
| 2,048 | 8 | 704 / 10.91 | 337 / 7.27 | 431 / 8.06 |
| 8,192 | 1 | 344 / 11.00 | 181 / 7.20 | 217 / 7.95 |
| 8,192 | 8 | 1805 / 12.07 | 934 / 7.90 | 1113 / 8.86 |

Cost of batch invariance and effect of a quantized KV cache, as end-to-end latency in seconds:

| Input tokens | Concurrency | `bf16`, batch invariant | `bf16`, `BI=0` | `nvfp4`, FP8 KV | `nvfp4`, NVFP4 KV | `mxfp8`, FP8 KV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 11.25 | 9.54 | 7.45 | 7.42 | 8.28 |
| 2,048 | 8 | 11.82 | 10.83 | 7.81 | 7.83 | 8.84 |
| 8,192 | 1 | 11.60 | 9.80 | 7.64 | 7.58 | 8.48 |
| 8,192 | 8 | 14.18 | 12.96 | 9.01 | 9.06 | 10.34 |

- Batch invariance adds 9% to 18% to `bf16` latency on these workloads. The cost is highest at concurrency 1.
- FP8 and NVFP4 KV save memory. They change latency by 2% or less here.
- At 2,048 input tokens FlashInfer's kernel on the global layers is 3% to 4% slower than FlashAttention-4 was at concurrency 1. The two are level at 8,192, and FlashInfer is much faster beyond that, as the next section shows.
- GPU memory after startup with a 131,072-token KV pool: 63.8 GiB for `bf16`, 34.9 GiB for `nvfp4` and 39.3 GiB for `mxfp8`. With FP8 KV it is 34.0 GiB for `nvfp4` and 38.5 GiB for `mxfp8`, and with NVFP4 KV it is 33.6 GiB for `nvfp4`.

### Tensor-parallel gathers

`glimmer_full_k_tp` gathers each projection before the next dot product, so a decoder layer runs several all-gathers per step. Decode time for 1,024 tokens with `bf16` at TP 2, median of three runs. The output tokens are identical in every column.

| Input tokens | Concurrency | NCCL | Symmetric memory | Symmetric memory, TP 2 kernels |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 10.37 s | 9.69 s | 8.55 s |
| 2,048 | 8 | 13.93 s | 9.42 s | 8.39 s |
| 2,048 | 16 | 17.92 s | 9.35 s | 8.51 s |
| 8,192 | 1 | 10.09 s | 9.42 s | 8.79 s |

The TP 2 kernels combine the gather with the SiLU, the output gate or the RMSNorm next to it. They are used at TP 2 only. TP 4 and 8 use the plain symmetric-memory gather.

### Long context

One GPU, 1,024 output tokens, batch invariant, every input token prefilled. Each cell is prefill time plus decode time in seconds, median of three runs. FP8 and NVFP4 KV apply to the 13 global layers.

| Input tokens | Concurrency | `bf16`, BF16 KV | `bf16`, FP8 KV | `bf16`, NVFP4 KV | `nvfp4`, BF16 KV | `nvfp4`, FP8 KV | `nvfp4`, NVFP4 KV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 1 | 0.35 + 11.32 | 0.35 + 11.44 | 0.35 + 12.03 | 0.17 + 7.57 | 0.18 + 7.98 | 0.18 + 7.99 |
| 65,536 | 1 | 3.16 + 11.38 | 3.40 + 11.35 | 3.37 + 11.87 | 1.78 + 7.76 | 1.91 + 7.75 | 1.95 + 7.76 |
| 131,072 | 1 | 7.19 + 11.64 | 7.93 + 11.59 | 8.01 + 12.26 | 4.38 + 7.98 | 4.84 + 7.98 | 5.09 + 8.05 |
| 65,536 | 4 | 12.85 + 11.76 | 13.64 + 11.92 | 13.56 + 12.19 | 7.13 + 8.16 | 7.61 + 8.21 | 7.80 + 8.51 |

- BF16 KV is the fastest format. FP8 and NVFP4 KV save memory and do not add speed.
- The global layers run on FlashInfer's kernel. With FlashAttention-4 on every layer, 128K input with BF16 KV took 6.82 + 22.02 s with `bf16` weights and 4.05 + 18.11 s with `nvfp4`. The kernel change makes that workload 1.53 and 1.79 times as fast end to end.

### Accuracy

Screen grounding with greedy decoding, one answer per question. Differences are paired against `bf16`. The ± is an approximate 95% interval clustered by screenshot.

| Benchmark | Questions | `bf16` | `nvfp4` | `mxfp8` | `nvfp4` − `bf16` | `mxfp8` − `bf16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ScreenSpot-V2 | 1,272 | 96.78% | 97.09% | 96.78% | +0.31 ± 0.82 | 0.00 ± 0.79 |
| OSWorld-G | 564 | 80.67% | 78.90% | 82.27% | −1.77 ± 2.53 | +1.60 ± 2.10 |
| OSWorld-G, reworded instructions | 564 | 83.69% | 80.85% | 83.33% | −2.84 ± 2.23 | −0.35 ± 2.03 |
| OSWorld-G, both wordings | 1,128 | | | | −2.30 ± 1.78 | +0.62 ± 1.44 |

The `nvfp4` drop on OSWorld-G is real but small. Both wordings use the same screenshots and targets, and together `nvfp4` is 2.3 points below `bf16`. `mxfp8` shows no drop. An FP8 KV cache on every layer makes no measurable difference: on the reworded set it scores 81.03% with `nvfp4` (+0.18 ± 2.39 against BF16 KV) and 83.51% with `mxfp8` (+0.18 ± 2.06). NVFP4 KV has not been run on this benchmark. All of these runs used FlashAttention-4 on the global layers, before this branch moved them to FlashInfer.

### Weight and KV cache formats

Next-token loss on 98,280 tokens of long English technical text (24 chunks of 4,096 tokens) on one GPU, paired against `bf16`. The ± is a 95% interval over chunks. Lower is better.

| Weights and activations | KV cache | Loss change | Perplexity change |
| --- | --- | ---: | ---: |
| `bf16` | FP8 E4M3, all layers | +0.0013 ± 0.0011 | +0.13% |
| `bf16` | NVFP4, global scale 1.0 | +0.0017 ± 0.0010 | +0.17% |
| `bf16` | NVFP4, global scale per token | +0.0018 ± 0.0014 | +0.18% |
| `bf16` | NVFP4, global scale per token, 4-over-6 | +0.0019 ± 0.0010 | +0.19% |
| `mxfp8` | BF16 | +0.0027 ± 0.0018 | +0.27% |
| `nvfp4` | BF16 | +0.0231 ± 0.0051 | +2.34% |
| `nvfp4`, 4-over-6 on the text MLP | BF16 | +0.0213 ± 0.0050 | +2.16% |
| `nvfp4` | FP8 E4M3, all layers | +0.0248 ± 0.0053 | +2.51% |

- These rows used FlashAttention-4 on every layer. FP8 KV is a native cache on all 52 layers. NVFP4 KV is simulated here by quantizing and dequantizing K and V on the 13 global attention layers. The other layers stay BF16.
- 4-over-6 picks the better of two block scales per 16 elements by squared error. It does not help the KV cache. On the text MLP it lowers the `nvfp4` loss by 0.0018 ± 0.0012. It is an experiment and not an option of this branch.
- In this 4,096-token test the four KV formats do not differ measurably from each other.

The same comparison on 262,140 tokens in four chunks of 65,536. Each chunk joins several documents, so it tests ordinary text at depth and not long-range retrieval. The ± is a 95% interval over 4,096-token blocks.

| Weights and activations | KV cache | Compared with | Loss change | Perplexity change |
| --- | --- | --- | ---: | ---: |
| `bf16` | FP8 (`KV=fp8_e4m3`) | `bf16`, BF16 KV | +0.0004 ± 0.0005 | +0.04% |
| `bf16` | NVFP4 (`KV=fp4_e4m3_block16`) | `bf16`, BF16 KV | +0.0020 ± 0.0007 | +0.20% |
| `nvfp4` | BF16 | `bf16`, BF16 KV | +0.0194 ± 0.0030 | +1.96% |
| `nvfp4` | FP8 (`KV=fp8_e4m3`) | `nvfp4`, BF16 KV | −0.0007 ± 0.0007 | −0.07% |
| `nvfp4` | NVFP4 (`KV=fp4_e4m3_block16`) | `nvfp4`, BF16 KV | +0.0018 ± 0.0008 | +0.18% |

- Every row uses the native cache on the global layers, BF16 on the sliding-window layers and the attention kernels of this branch. Moving the global layers from FlashAttention-4 to FlashInfer changed the BF16 KV loss by −0.0003 ± 0.0003 with `bf16` weights and +0.0006 ± 0.0009 with `nvfp4`.
- Perplexity misses part of the cost at long context. The retrieval test below shows it. No agentic evaluation has been run with a quantized KV cache.

**Two-step retrieval at 128K.** Each prompt mixes documentation, source code and 192 one-line records. A question names an item, one record gives its courier and a second record gives the courier's seven-digit badge number. The model answers directly, without reasoning. A question counts as solved when every digit token is the top-1 choice. There are 384 questions on 48 prompts, on one GPU, and both records lie outside the 2,048-token sliding window. The brackets are 95% intervals over prompts.

| Weights and activations | KV cache | Solved | Change from BF16 KV, same weights | Change from `bf16`, BF16 KV |
| --- | --- | ---: | ---: | ---: |
| `bf16` | BF16 | 76.8% | | |
| `bf16` | FP8 | 78.1% | +1.3 [−1.3, +3.9] | +1.3 [−1.3, +3.9] |
| `bf16` | NVFP4 | 69.0% | −7.8 [−12.5, −3.4] | −7.8 [−12.5, −3.4] |
| `mxfp8` | BF16 | 75.8% | | −1.0 [−3.9, +2.1] |
| `mxfp8` | FP8 | 74.5% | −1.3 [−3.9, +1.6] | −2.3 [−5.5, +0.8] |
| `nvfp4` | BF16 | 53.6% | | −23.2 [−27.9, −18.8] |
| `nvfp4` | FP8 | 54.7% | +1.0 [−2.3, +4.4] | −22.1 [−26.8, −17.4] |
| `nvfp4` | NVFP4 | 49.2% | −4.4 [−8.3, −0.8] | −27.6 [−32.6, −22.9] |

- FP8 KV has no measurable cost with any weight format. NVFP4 KV costs 4 to 8 points, and `nvfp4` weights cost about 23.
- In a smaller run with 128 single-record questions per length, `bf16` and `nvfp4` solved at least 127 at 32K and at 128K with every KV format. `mxfp8` was not in that run. The loss appears when the model must combine two distant records.
- The retrieval script is not part of this branch.

KV size for one sequence, calculated from the layer layout. The sliding-window layers hold 2,048 tokens of BF16 KV in every column.

| Context | BF16 | FP8 global layers | NVFP4 global layers |
| --- | ---: | ---: | ---: |
| 64K | 0.89 GiB | 0.48 GiB | 0.30 GiB |
| 128K | 1.70 GiB | 0.89 GiB | 0.53 GiB |
| 1M | 13.08 GiB | 6.58 GiB | 3.73 GiB |

## 1. Environment

| Component | Version |
| --- | --- |
| Docker image | `lmsysorg/sglang-nightly:nightly-dev-20261231-53c6433b` |
| Image digest | `sha256:2ff0c969ca34577928e75e619ce97f2401ce2e5afe9620e487d8989375a6d785` |
| SGLang | `b1a8e260b7e60b2b2f2341b133f61b9d7e9fb4fb` |
| FlashInfer | `012a6d6145c2f8a7403769801854f2a92c8751f1`, based on v0.7.8.post1 |
| Transformer Engine | 2.22.0, for the vision LayerNorm |
| Runtime | Python 3.12.16, Torch 2.15.0+cu134, CUDA 13.4, Triton 3.9.0, CuTe DSL 4.8.0, Transformers 5.19.0 |
| cuBLAS / NCCL / driver | 13.8.1.7 / 2.31.2 / 620.70.06 |
| Checkpoint revision | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |

Run on the host:

```bash
export REPRO_HOST="$PWD/glimmer-repro"
mkdir -p "$REPRO_HOST"
export IMAGE='lmsysorg/sglang-nightly@sha256:2ff0c969ca34577928e75e619ce97f2401ce2e5afe9620e487d8989375a6d785'
docker run --name glimmer-serve --gpus all --ipc=host --network host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$REPRO_HOST:/repro" -w /repro -it --entrypoint bash "$IMAGE"
```

## 2. Sources

Run the remaining commands in Bash inside the container. Use fresh directories.

```bash setup
set -euo pipefail
export REPRO=/repro
export P=/opt/sglang/bin/python3
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/sglang.git "$REPRO/sglang"
git -C "$REPRO/sglang" checkout --detach b1a8e260b7e60b2b2f2341b133f61b9d7e9fb4fb
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/flashinfer.git "$REPRO/flashinfer"
git -C "$REPRO/flashinfer" checkout --detach 012a6d6145c2f8a7403769801854f2a92c8751f1
git -C "$REPRO/flashinfer" submodule update --init --depth 1 3rdparty/cutlass 3rdparty/spdlog 3rdparty/cccl

# NO_PIP stops the build from calling uv inside uv, which waits on its own lock.
(cd "$REPRO/flashinfer" && FLASHINFER_BUILD_NO_PIP=1 \
  uv pip install --python "$P" --no-deps --no-build-isolation .)
# The image ships FlashInfer 0.7.8. Its precompiled kernels must match the fork's version to be used.
uv pip uninstall --python "$P" flashinfer-cubin flashinfer-jit-cache flashinfer-jit-cache-sm{80,89,90a,100a,103a,107a,120f}
uv pip install --python "$P" --no-deps --index-url https://flashinfer.ai/whl flashinfer-cubin==0.7.8.post1
uv pip install --python "$P" --no-deps --index-url https://flashinfer.ai/whl/cu134 \
  flashinfer-jit-cache==0.7.8.post1+cu134 flashinfer-jit-cache-sm103a==0.7.8.post1+cu134

# Build only the B300 architecture.
export CUDNN_PATH=/opt/sglang/lib/python3.12/site-packages/nvidia/cudnn
export CPLUS_INCLUDE_PATH="$CUDNN_PATH/include:/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/include"
NVTE_FRAMEWORK=pytorch NVTE_CUDA_ARCHS=103 CUDA_HOME=/usr/local/cuda MAX_JOBS=8 NVTE_BUILD_MAX_JOBS=8 \
  uv pip install --python "$P" --target "$REPRO/te" --no-deps --no-build-isolation \
  transformer-engine==2.22.0 transformer-engine-cu13==2.22.0 transformer-engine-torch==2.22.0

# Build the Rust radix tree for this checkout. The image disables building at launch.
SGLANG_RUST_BUILD_MODE=auto PYTHONPATH="$REPRO/te:$REPRO/sglang/python" \
  "$P" -c "from sglang.srt.mem_cache.rust_tree_core.extension import bindings"
```

## 3. Checkpoint

```bash model
export MODEL="$REPRO/model"
hf download meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa --local-dir "$MODEL"
```

## 4. Serve

| Variable | Values | Meaning |
| --- | --- | --- |
| `RECIPE` | `bf16`, `nvfp4`, `mxfp8` | Weight and activation format |
| `KV` | `auto`, `fp8_e4m3`, `fp4_e4m3_block16` | KV cache dtype. `auto` is BF16. `fp8_e4m3` is a plain E4M3 cast without a scale. `fp4_e4m3_block16` is NVFP4. Both apply to the global layers and keep the sliding-window layers in BF16. `fp8_e4m3` needs `BI=1` |
| `TP` | 1, 2, 4, 8 | Tensor parallel size |
| `BI` | 1, 0 | Batch-invariant kernels and the trainer-matching forward. 0 is only the speed baseline for `bf16` |

The first launch compiles kernels and takes several minutes.

```bash serve
export RECIPE=${RECIPE:-nvfp4} KV=${KV:-auto} TP=${TP:-1} BI=${BI:-1}
export PYTHONPATH="$REPRO/te:$REPRO/sglang/python"
FLAGS=()
if [ "$BI" = 1 ]; then
  export SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS=1
  FLAGS+=(--rl-on-policy-target megatron --rl-on-policy-fp32-logprobs)
fi
if [ "$KV" != auto ]; then FLAGS+=(--kv-cache-dtype-skip-layers sliding_window); fi

OVERRIDE=$("$P" - <<'PY'
import json, os
args = {"glimmer_full_k_tp": int(os.environ["TP"]) > 1}
if os.environ["RECIPE"] != "bf16":
    args["glimmer_precision"] = os.environ["RECIPE"]
print(json.dumps(args))
PY
)
"$P" -m sglang.launch_server --model-path "$MODEL" --dtype bfloat16 --tp-size "$TP" \
  "${FLAGS[@]}" --json-model-override-args "$OVERRIDE" \
  --attention-backend fa4 --kv-cache-dtype "$KV" \
  --disable-prefill-cuda-graph --cuda-graph-bs-decode 1 2 4 6 8 12 16 \
  --max-running-requests 16 --max-total-tokens 131072 --context-length 16384 \
  --mem-fraction-static 0.64 --port 30000
```

`glimmer_full_k_tp` keeps each dot product whole across GPUs, so the result does not depend on `TP`. Leave it off when that is not needed.

## 5. Check batch invariance

Run this in a second shell in the same container, with `REPRO`, `P`, `RECIPE` and `KV` set as above. It compares token IDs, sampled log-probabilities and the top 20 log-probabilities.

```bash check
"$P" - "http://127.0.0.1:30000" "$REPRO/rollout-$RECIPE-$KV.json" <<'PY'
import hashlib, json, random, sys
import requests

url, out = sys.argv[1:]
rng = random.Random(0)
prompts = [[rng.randrange(1000, 150000) for _ in range(n)] for n in (17, 64, 129, 256, 511, 777, 1024, 2048)]

def generate(order):
    requests.post(url + "/flush_cache", timeout=60).raise_for_status()
    reply = requests.post(url + "/generate", timeout=600, json=dict(
        input_ids=[prompts[i] for i in order],
        sampling_params=dict(temperature=0, max_new_tokens=32, ignore_eos=True),
        return_logprob=True, top_logprobs_num=20,
    ))
    reply.raise_for_status()
    # JSON keeps FP32 values exactly, so == is a bitwise comparison.
    return {i: [r["output_ids"], r["meta_info"]["output_token_logprobs"], r["meta_info"]["output_top_logprobs"]]
            for i, r in zip(order, reply.json())}

order = list(range(len(prompts)))
alone = {i: generate([i])[i] for i in order}
for name, rows in (("batched", generate(order)), ("reversed", generate(order[::-1]))):
    bad = [i for i in order if rows[i] != alone[i]]
    print(name, f"DIFFERENT {bad}" if bad else "identical")
    if bad:
        raise SystemExit(1)
json.dump([dict(prompt=prompts[i], output=alone[i][0], logprobs=[x[0] for x in alone[i][1]]) for i in order], open(out, "w"))
print("sha256", hashlib.sha256(json.dumps([alone[i] for i in order]).encode()).hexdigest())
PY
```

Expected output is `batched identical`, `reversed identical` and a hash. The hash depends on `RECIPE` and `KV` and is the same for every `TP`.

Reference hashes on the image in section 1:

| `RECIPE` | `KV` | `TP` | SHA-256 |
| --- | --- | --- | --- |
| `bf16` | `auto` | 1 | `5a9fa93470f5cb9eb850cbf816b08cd0f25737946baede94f3e62da888d55b5c` |
| `nvfp4` | `auto` | 1, 2 | `2dc10e31b4fd22f457eb795107feaf7201898eeb6a7da8fbc1b5aaf63d15b815` |
| `mxfp8` | `auto` | 1 | `685dcb7265de5e150b8ce7351a24e27b84e7c2ef969470801f81b2f09f9079b6` |
| `bf16` | `fp8_e4m3` | 1 | `4038782a29a20aefe02cf7b1dc4b7378120340ae1463f4dd464197376348265b` |
| `nvfp4` | `fp8_e4m3` | 1 | `3a04da8813a32a514f48dca2f213e2b2200794d2794ea408d2c8af9c79d17cff` |
| `mxfp8` | `fp8_e4m3` | 1 | `77b86fd496af204b0ae0c8f173c804e29cbf0a7d9fa78a32d6a74636c2b5bf88` |
| `bf16` | `fp4_e4m3_block16` | 1 | `9b44be4cc1c377c435e8ca491a949df2eac4f246c1afaa67ec69ca2b75d79c8e` |
| `nvfp4` | `fp4_e4m3_block16` | 1 | `d0a6b9a330d47cc8b78e603639ee961999b309cc8a490a05d914bffc720e9054` |

The saved `rollout-*.json` files are the input to the trainer check in the [Miles branch](https://github.com/bzhng-development/miles/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md).

## 6. Benchmark

2,048 and 8,192 input tokens, 1,024 output tokens, 1 and 8 concurrent requests. Prompts are random token IDs and the prefix cache is flushed before each run, so every input token is prefilled.

```bash bench
for ISL in 2048 8192; do
  for C in 1 8; do
    PYTHONPATH="$REPRO/sglang/python" "$P" -m sglang.benchmark.serving --backend sglang --port 30000 --model "$MODEL" \
      --dataset-name random-ids --random-input-len "$ISL" --random-output-len 1024 --random-range-ratio 1 --tokenize-prompt \
      --num-prompts $((C * 3)) --max-concurrency "$C" --warmup-requests "$C" --flush-cache \
      --output-file "$REPRO/bench-$RECIPE-$ISL-$C.jsonl"
  done
done
```

The speed table under Results comes from these commands.

## Limits

- One host only. Transfers between hosts are untested.
- The two-GPU BF16 path uses a small direct exchange between GPUs that needs B300 peer atomics. Other GPU counts use NCCL.
- A weight update for `nvfp4` or `mxfp8` must send every tensor. The packed layers do not keep their BF16 weights.
- LoRA adapters stay in BF16 in every recipe.
- The recipes use a BF16 KV cache by default. FP8 and NVFP4 KV are tested at TP 1. At TP 8, FP8 KV is tested with `mxfp8` and NVFP4 KV with `nvfp4`.
- Batch-invariant serving needs `--disable-prefill-cuda-graph`. NVFP4 KV does not support speculative decoding.
- The grounding harness is not part of this branch. OSWorld-G and ScreenSpot-V2 are public datasets.
- `nvfp4` here quantizes the BF16 checkpoint. The pre-quantized NVFP4 release uses the normal ModelOpt loader and is outside these results.
