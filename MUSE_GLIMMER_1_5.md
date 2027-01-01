# Muse Glimmer 1.5 on SGLang with BF16, NVFP4 and MXFP8

These recipes serve `meta-models/Muse-Glimmer-1.5-30B` on a single B300 host. NVFP4 and MXFP8 quantize the BF16 checkpoint at load time. The trainer can send BF16 weights at each update.

**Correction of 1 January 2027.** The commands below pin the earlier, pre-fused-RoPE build used by jobs 10502–10511. I checked the saved logs, requests, scores, benchmark records and return codes for each job. All eight batch-invariant single-GPU replays matched 256 sampled log-probabilities each. The BF16 control on the NVFP4 rollout disagreed on 256/256. The original wrapper could return success after a trainer failure. Its exit status alone is unreliable. The old records lack per-score token IDs, so alignment can only be checked as far as those records allow.

The later shared QK kernel passed the short serving and replay comparisons below. It failed the forward comparison against the PyTorch factors at position 131,071 in job 10522. Two of 16,384 elements exceeded 0.03125 absolute error, with a maximum of 0.044832. A test ending at position 8,191 left that failure unresolved. Treat long-position gradients, padded packs and activation blocks near NVFP4 underflow as open issues on that build.

**Execution order** BF16 weights → NVFP4 or MXFP8 packing at load → batch-invariant FlashInfer GEMMs, FlashInfer attention on the 13 global layers and FlashAttention-4 on the 39 sliding-window layers → FlashInfer FP32 log-softmax → replay in Miles.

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

### What matched on the shared QK kernel

These measurements used the code in SGLang `363ce135ec` and Miles `0109519a7b`. The runs used one B300 except for the TP 2 comparison. The model revision was `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. KV formats apply to the 13 global layers. The other 39 layers kept BF16 KV.

| Test | Weight and KV pairs | Result per pair | Jobs |
| --- | --- | --- | --- |
| Solo vs mixed and reversed batches, base model and five BF16 LoRA adapters | BF16/BF16, NVFP4/NVFP4, MXFP8/FP8 | 0 differences in 29,094,912 FP32 logits, 144 positions including repeated comparisons | 10524–10526 |
| Same serving test at TP 2 vs TP 1 | BF16/BF16 | Same logits, tokens and sampled scores | 10530 vs 10524 |
| Full vocabulary, rollout vs trainer | BF16/BF16, NVFP4/NVFP4, MXFP8/FP8 | 0 differences in 7,273,728 logits, max KL 0. The backward pass reported no missing or nonfinite gradients | 10544–10546 |
| Sampled actions, four screenshots | BF16/BF16, NVFP4/BF16, MXFP8/FP8 | 132 actions × 64 sampled log-probabilities, 0 of 8,448 differ | 10527–10529 and 10541–10543 |
| One dense optimizer update and sync | MXFP8/FP8 | 48 × 64 sampled log-probabilities. 0 of 3,072 differ after the sync and 3,070 differ with stale weights | 10547 |

The full-vocabulary comparison used one text and one image prompt, six positions each, alone and in two packed orders. The 36 positions include repeats. KL was computed from the 202,048 raw logits per position with FP64 normalization. The BF16 trainer controls on six text positions gave max KL 0.11550 against NVFP4/NVFP4 and 0.00417 against MXFP8/FP8. Sampled log-probabilities test only the chosen tokens. Exact agreement between two callers of a shared kernel provides no independent evidence about the kernel's arithmetic or derivative.

### Earlier coverage

These are historical results from different builds. They do not extend the matrix above to an untested combination.

- The earlier full-vocabulary replays matched all 36 positions with BF16 KV for all three weight formats (10345–10347), with NVFP4 KV for BF16 and NVFP4 weights (10293 and 10350), and with FP8 KV for all three (10385–10387). Using FP8 KV on every layer had failed on 36/36 positions with both NVFP4 and MXFP8 weights (10348–10349). Keep the sliding-window layers in BF16.
- Full-vocabulary serving matched TP 1 for BF16 at TP 2 and 4, NVFP4 at TP 4, and MXFP8/FP8 and NVFP4/NVFP4 at TP 8 (10337 and 10409–10412). Job 10511 compared sampled and top-20 log-probabilities for NVFP4/BF16 at TP 2.
- Job 10382 matched 8,448 sampled log-probabilities for NVFP4/NVFP4. Jobs 10495–10497 matched 8,448 each for BF16/BF16, NVFP4/BF16 and MXFP8/FP8.
- BF16/BF16 and NVFP4/BF16 matched 3,072 sampled log-probabilities each after a weight sync. The stale weights differed on 3,069 in job 10405 and 3,070 in 10499. The older NVFP4 run 10402 had 3,072 stale differences. The counts come from distinct runs. The historical action and update files lack explicit token IDs alongside each log-probability.

### Speed and memory on the pinned build before fused QK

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
- FP8 and NVFP4 KV save memory. The largest measured latency increase with quantized KV was 2.33% across the tested cells.
- GPU memory after startup with a 131,072-token KV pool: 63.8 GiB for `bf16`, 34.9 GiB for `nvfp4` and 39.3 GiB for `mxfp8`. With FP8 KV it is 34.0 GiB for `nvfp4` and 38.5 GiB for `mxfp8`, and with NVFP4 KV it is 33.6 GiB for `nvfp4`.

### Two-GPU gathers on an earlier build

Jobs 10512–10514 used BF16 at TP 2 on `b4993fd543`. The middle columns give the median latency of three cached requests for 1,024 output tokens. A separate one-token call primed the cache each time. The recorded 64-bit prefixes of the output-token hashes agreed across methods.

| Input tokens | Concurrency | NCCL | Symmetric memory | TP 2 kernels |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 10.37 s | 9.69 s | 8.55 s |
| 2,048 | 8 | 13.93 s | 9.42 s | 8.39 s |
| 2,048 | 16 | 17.92 s | 9.35 s | 8.51 s |
| 8,192 | 1 | 10.09 s | 9.42 s | 8.79 s |

At TP 2, selected projections combine a gather with SiLU, the output gate or RMSNorm. TP 4 and 8 can use the general symmetric-memory path. NCCL is the fallback when the required multicast support is unavailable.

### Long context on earlier builds

Each cell gives **two separate request latencies** in seconds on one B300. The first call used an uncached prompt and a single output token. The second reused the prompt cache and requested 1,024 output tokens. Each number is the median of three calls after warm-up. Adding these medians cannot establish end-to-end speedup. The earlier 1.53× and 1.79× end-to-end claims are withdrawn.

| Input | Concurrency | BF16/BF16 | BF16/FP8 | BF16/NVFP4 | NVFP4/BF16 | NVFP4/FP8 | NVFP4/NVFP4 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 1 | 0.35 / 11.32 | 0.35 / 11.44 | 0.35 / 12.03 | 0.17 / 7.57 | 0.18 / 7.98 | 0.18 / 7.99 |
| 65,536 | 1 | 3.16 / 11.38 | 3.40 / 11.35 | 3.37 / 11.87 | 1.78 / 7.76 | 1.91 / 7.75 | 1.95 / 7.76 |
| 131,072 | 1 | 7.19 / 11.64 | 7.93 / 11.59 | 8.01 / 12.26 | 4.38 / 7.98 | 4.84 / 7.98 | 5.09 / 8.05 |
| 65,536 | 4 | 12.85 / 11.76 | 13.64 / 11.92 | 13.56 / 12.19 | 7.13 / 8.16 | 7.61 / 8.21 | 7.80 / 8.51 |

Columns list weights/global KV. Jobs 10338, 10378, 10290, 10339, 10379 and 10291 supplied the six columns respectively. For comparison, with FlashAttention-4 on every layer, jobs 10290 and 10291 reported 6.82 / 22.02 s for BF16/BF16 and 4.05 / 18.11 s for NVFP4/BF16 at 128K. The jobs used different builds.

### Greedy screen grounding on earlier builds

These are single answers to static screenshots. The cases include invalid outputs as misses. Each count gives hits followed by invalid responses in parentheses. Changes are paired percentage points against BF16 with approximate 95% intervals clustered by screenshot.

| Dataset | Questions | BF16 | NVFP4 | MXFP8 | NVFP4 change | MXFP8 change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ScreenSpot-V2 | 1,272 | 1,231 (3) | 1,235 (2) | 1,231 (6) | +0.31 ± 0.82 | 0.00 ± 0.79 |
| OSWorld-G | 564 | 455 (22) | 445 (15) | 464 (17) | −1.77 ± 2.54 | +1.60 ± 2.10 |
| OSWorld-G reworded | 564 | 472 (17) | 456 (19) | 470 (18) | −2.84 ± 2.23 | −0.35 ± 2.03 |

ScreenSpot-V2 and the original OSWorld-G used `18e354b0d5` on the 15 December image (10035–10046). The reworded run used `99d5fd6976` on the 31 December image (10211–10215). All used FlashAttention-4 on the global layers. The OSWorld-G wordings reuse the same 251 screenshots and targets. Across both, NVFP4 gained 37 and lost 63 relative to BF16 (−2.30 ± 1.78 points). MXFP8 gained 42 and lost 35 (+0.62 ± 1.44). These pooled results combine builds. A comparison across the two wordings also changes the build.

On reworded OSWorld-G, FP8 KV on **all** layers gave 457/564 for NVFP4 and 471/564 for MXFP8. The respective differences from BF16 KV were +0.18 ± 2.39 and +0.18 ± 2.06 points. This test leaves the effect of the current global-only KV formats open.

### Next-token loss on earlier builds

Paired changes use 24 chunks of 4,096 tokens (98,280 predictions) or four chunks of 65,536 tokens (262,140 predictions). The intervals use a two-sided 95% Student t multiplier over whole paired chunks. Adjacent blocks from the same 64K context stay together. The four-chunk estimate is particularly uncertain. Lower loss is better.

| Context | Weights / KV | Reference | Change in mean loss | Perplexity change | Jobs |
| --- | --- | --- | ---: | ---: | --- |
| 4K | NVFP4 with MLP 4-over-6 / BF16 | BF16 / BF16 | +0.02134 ± 0.00527 | +2.16% | 10222 vs 10224 |
| 4K | MXFP8 / BF16 | BF16 / BF16 | +0.00268 ± 0.00185 | +0.27% | 10222 vs 10224 |
| 4K | NVFP4 / FP8 | BF16 / BF16 | +0.02480 ± 0.00557 | +2.51% | 10222 vs 10224 |
| 4K | BF16 / simulated NVFP4 per token | BF16 / BF16 | +0.00184 ± 0.00149 | +0.18% | 10223 vs 10224 |
| 4K | BF16 / simulated NVFP4 per token with 4-over-6 | BF16 / BF16 | +0.00190 ± 0.00102 | +0.19% | 10223 vs 10224 |
| 4K | NVFP4 / BF16 | BF16 / BF16 | +0.02310 ± 0.00541 | +2.34% | 10223 vs 10224 |
| 4K | BF16 / FP8 | BF16 / BF16 | +0.00128 ± 0.00120 | +0.13% | 10224 vs 10224 |
| 4K | BF16 / simulated NVFP4 unit scale | BF16 / BF16 | +0.00170 ± 0.00104 | +0.17% | 10224 vs 10224 |
| 4K | NVFP4 with MLP 4-over-6 / BF16 | NVFP4 / BF16 | −0.00176 ± 0.00125 | −0.18% | 10222 vs 10223 |
| 64K | BF16 / FP8 | BF16 / BF16 | +0.00039 ± 0.00092 | +0.04% | 10376 vs 10360 |
| 64K | BF16 / NVFP4 | BF16 / BF16 | +0.00202 ± 0.00244 | +0.20% | 10289 vs 10360 |
| 64K | NVFP4 / BF16 | BF16 / BF16 | +0.01942 ± 0.00930 | +1.96% | 10361 vs 10360 |
| 64K | NVFP4 / FP8 | NVFP4 / BF16 | −0.00072 ± 0.00072 | −0.07% | 10377 vs 10361 |
| 64K | NVFP4 / NVFP4 | NVFP4 / BF16 | +0.00184 ± 0.00241 | +0.18% | 10289 vs 10361 |

The 4K runs used FlashAttention-4. FP8 KV covered all 52 layers. The simulated NVFP4 variants quantized and dequantized K and V in the 13 global layers. The experimental 4-over-6 rule selects the scale with lower squared error per 16 values. The 64K runs used the native global cache and BF16 sliding-window KV. The runs span different commits.

On the same four 64K chunks, job 10540 vs 10360 and 10361 gave loss changes of +0.000050 ± 0.000289 for BF16 and −0.000431 ± 0.000689 for NVFP4 with BF16 KV. RMSNorm and log-softmax code also changed between builds. Those intervals cannot isolate RoPE or establish an equivalence margin.

### Teacher-forced two-step retrieval at 128K

Jobs 10468–10475 on `d67ff3aa97` used 48 document stacks with eight questions each. Two linked records give a seven-digit badge number. The harness supplied the answer scaffold and preceding correct tokens, then recorded whether every digit token was top-1. The files retain pass flags and scores, without a complete per-token trace. The counts below reproduce those flags. No answer was freely generated. This test measures neither tool use nor completion of an interactive task.

Paired changes are percentage points with 95% percentile bootstrap intervals. The calculation enumerates the bootstrap distribution over 48 whole stacks. Intervals spanning zero leave both gains and losses plausible.

| Weights | Global KV | Top-1 on all target tokens | Change vs BF16 KV, same weights | Change vs BF16 weights and KV |
| --- | --- | ---: | ---: | ---: |
| BF16 | BF16 | 295/384 (76.8%) | — | — |
| BF16 | FP8 | 300/384 (78.1%) | +1.3 [−1.3, +4.2] | +1.3 [−1.3, +4.2] |
| BF16 | NVFP4 | 265/384 (69.0%) | −7.8 [−12.2, −3.4] | −7.8 [−12.2, −3.4] |
| MXFP8 | BF16 | 291/384 (75.8%) | — | −1.0 [−3.9, +1.8] |
| MXFP8 | FP8 | 286/384 (74.5%) | −1.3 [−3.9, +1.3] | −2.3 [−5.5, +0.8] |
| NVFP4 | BF16 | 206/384 (53.6%) | — | −23.2 [−27.9, −18.8] |
| NVFP4 | FP8 | 210/384 (54.7%) | +1.0 [−2.3, +4.4] | −22.1 [−26.8, −17.7] |
| NVFP4 | NVFP4 | 189/384 (49.2%) | −4.4 [−8.1, −0.8] | −27.6 [−32.3, −22.9] |

The earlier single-record probe (10466–10467) scored at least 127/128 for BF16 and NVFP4 weights at both 32K and 128K with each KV format. It used different inputs. That contrast alone cannot identify the cause of the two-step gap. The historical benchmark harnesses are separate from this branch.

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

## 5. Compare sampled and top-20 scores

The earlier script could accept incomplete responses. Its original form is preserved in [the pre-correction recipe](https://github.com/bzhng-development/sglang/blob/363ce135ecabd4a8a144ee3ad9567056f30f110b/MUSE_GLIMMER_1_5.md). The reference hashes below are historical. The check used eight fixed prompts × 32 output tokens each in solo, mixed and reversed orders. It compared token IDs, sampled scores and the top 20 candidates. Only the NVFP4/BF16 KV setup compared TP 1 and TP 2 here.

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

The trainer [results and limitations](https://github.com/bzhng-development/miles/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md) distinguish these samples from full-vocabulary checks.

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
- The specialized TP 2 exchanges require B300 peer atomics.
- A weight update for `nvfp4` or `mxfp8` must send every tensor. The packed layers do not keep their BF16 weights.
- LoRA adapters stay in BF16 in every recipe.
- The recipes use a BF16 KV cache by default. FP8 and NVFP4 KV are tested at TP 1. At TP 8, FP8 KV is tested with `mxfp8` and NVFP4 KV with `nvfp4`.
- Batch-invariant serving needs `--disable-prefill-cuda-graph`. NVFP4 KV does not support speculative decoding.
- The grounding harness is not part of this branch. OSWorld-G and ScreenSpot-V2 are public datasets.
- `nvfp4` here quantizes the BF16 checkpoint. The pre-quantized NVFP4 release uses the normal ModelOpt loader and is outside these results.
