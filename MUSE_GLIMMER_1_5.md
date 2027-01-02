# Muse Glimmer 1.5 on SGLang with BF16, NVFP4 and MXFP8

These recipes serve `meta-models/Muse-Glimmer-1.5-30B` on a single B300 host. NVFP4 and MXFP8 quantize the BF16 checkpoint at load time. The trainer can send BF16 weights at each update.

**Verification scope** The commands below pin the source trees. Results identify individual runs, hardware and precision settings. A successful process exit alone is insufficient to establish replay agreement.

**Batch-invariant execution** The server packs weights at load time for the lower-precision recipes. FlashInfer handles the matrix multiplications and 13 global attention layers. FlashAttention-4 handles the 39 sliding-window layers. The rollout and Miles replay use the same FlashInfer FP32 log-softmax.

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

- **NVFP4 scaling.** Each group of 16 E2M1 values has an E4M3 block scale. An FP32 global scale sets the range. Weight scales use tensor maxima, with a shared maximum across Q, K, V and the attention gate. The text MLP uses one activation scale per token. Tiny dynamic blocks can round to a zero block scale. Static activations and unit-scale KV use a minimum positive E4M3 block scale of 2⁻⁹. A per-tensor activation scale would make the rounding of one request depend on the rest of the batch.
- **MXFP8 scaling.** Each group of 32 E4M3 values has an E8M0 scale. There is no global scale.
- **W4A16 execution.** The weights are rounded to NVFP4 and held in BF16, so these layers run the BF16 GEMM and save no memory.
- **Checkpoint source.** The `nvfp4` path uses the layer formats of [Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) and quantizes the BF16 release at load time. The pre-quantized model has different weights. Its quality cannot be inferred from these measurements. Select `KV=fp4_e4m3_block16` to store the 13 global layers in NVFP4.
- **NVFP4 KV cache.** The 13 global layers store packed E2M1 K and V with one E4M3 scale per 16 elements and a global scale of 1.0. FlashInfer's batch-invariant paged attention reads the packed cache in place. Q and the output stay in BF16. Attention unpacks values inside the kernel, avoiding a second full-size BF16 cache. The 39 sliding-window layers keep BF16 KV.
- **FP8 KV cache.** The same 13 global layers store K and V as E4M3 without a scale, and FlashInfer reads them in place. The sliding-window layers stay in BF16. On B300, FlashAttention-4 would also cast Q to FP8, which the trainer does not do.
- **Attention kernels.** In batch-invariant mode the global layers run on FlashInfer for every KV format. FlashAttention-4 cannot split the KV range there, so its decode slows down with context. With `BI=0` every layer runs on FlashAttention-4.
- **QK RMSNorm and RoPE.** With the Glimmer 1.5 batch-invariant Megatron target, serving and replay both call `fused_qk_norm_rope`. Each microbatch computes the NeoX phases in FP64 and passes FP32 sine and cosine to the rotary layers. Output rounds once to BF16. The query scale is folded into the attention softmax scale because 3.87 cannot be represented exactly in BF16. The BF16 control with batch invariance off follows the standard path.

## Results

One host with B300 SXM6 GPUs. The speed table and output digests refer to the specific releases and jobs given there. Older measurements below retain their original code, kernels, prompts and images.

### Independent numerical checks

A shared serving and training kernel can produce the same wrong answer twice. Job 10522 exposed two forward errors among 16,384 elements at position 131,071. Maximum absolute error was 0.044832 with an allowed 0.03125. The shorter 8,191 case missed this failure.

- **Text RoPE.** Job 10561 compared the rotation applied to basis vectors against FP64, then checked dQ and dK against the actual rotation. The old CUDA phases differed from FP64 by up to 0.011805 radians. The previous backward missed 361 query and 21 key elements over the four sparse rows. The new implementation forms angles in FP64, supplies FP32 factors to the fused kernel and saves those factors for backward. Error at 131,071 fell to 3.83469 × 10⁻⁸ radians. Across all sampled positions the maximum was 4.02028 × 10⁻⁸ at 65,535. All 13 tests passed at unchanged tolerances, including 8,191, 131,071, 1,048,575, packed resets and layers without rotation. Sparse high positions do not exercise an entire million-token training sequence.
- **Attention.** Job 10564 compared the FlashInfer forward and FA4 backward to an independent dense FP64 calculation. Worst relative L2 across the two layouts and three cache formats was 0.001707 forward, 0.005432 for dQ, 0.005516 for dK and 0.002210 for dV. The comparison uses a straight-through derivative for rounded K and V. Job 10566 checked paged cache writes, graph replay, isolation and rejected plans for all three formats. Worst relative L2 was 0.00175425.
- **Reusing a packed batch.** On the previous trainer revision, CPU writes through NumPy could change a split from [0, 2, 5] to [0, 3, 5] while the cached plan retained the old boundary. Going from inference mode to backward could also reuse inference-only tensors. Miles now compares CPU offset values directly and separates inference workspaces, indices and angles from those used for training. Five regression cases failed on the previous tree and passed on CPU here. CUDA metadata uses PyTorch version counters. Refill those buffers with tracked tensor writes.
- **Packing.** Job 10568 compared the two implementations over a range of input lengths and widths with output width 128. It covered tiny blocks and bias handling. Independent CPU references checked 12,071,092 NVFP4 bytes and 5,245,632 MXFP8 codes with 163,926 E8M0 scales, including all 65,280 finite BF16 peak bit patterns. They caught 18 of 18 deliberately altered MXFP8 fixtures. Job 10568 retained summary counts only.
- **Projection shapes.** Job 10616 checked 17 combinations of format and checkpoint shape, including the 39,936-wide gate and up projection. On SGLang `dd7f528` and Miles `b93150f`, the dense checks compared 144,879,616 serving outputs across batch shapes and 24,536,064 trainer outputs against serving. A separate signed-basis test checked 21,531,648 outputs and 30,077,440 gradient entries against a reference, including selected rows of the weight gradient. Unsupported NVFP4 bias was rejected at both zero and one input row.
- **Small weight blocks.** Job 10634 used the seed and call order of 10117. One of 84,078,592 block scales differed between the two scale floors. That changed 14 rounded weights and 11 outputs, reproducing the counts below. The two matrix multiplies agreed on all 75,589,888 outputs with identical rounded weights. These are new operands generated from the seed. The original arrays were unavailable. For the unmodified BF16 release, no unpadded block among 168,103,936 embedding and output-head blocks had a zero maximum or a scale that would round to zero under the tensor's TP1 scale.
- **Replicated KV heads.** Job 10632 used one B300 to simulate all 15 logical rank layouts for TP1, TP2, TP4 and TP8. Stored bytes matched for BF16, FP8 and NVFP4 KV. Against a global FP64 attention reference, maximum relative L2 was below 0.0021 across 768 head comparisons per format. A deliberate head mismatch gave errors above 1.74. The test excluded communication between devices.
- **Patch order.** On four grids with 6,332 patches, the SGLang and Bridge rotation code matched an independent CPU calculation on all 1,215,744 cosine and sine entries. Deliberately swapping height and width changed 1,185,408 entries. This checks how a given grid is indexed. Image preprocessing and screen grounding need separate tests.
- **Vision rotation.** On five layouts in job 10603, the stock Triton rotation differed from the trainer expression in 634 of 32,759,808 elements with FP fusion enabled and none with it disabled. The two FA4 attention forward paths agreed. Worst relative L2 against dense FP64 was 0.00233 for output and 0.00270 across dQ, dK and dV. The comparison used isolated tensors. The branch retains its original vision path.
- **Earlier W4A16 comparison.** Job 10117 compared the old weight packer with FlashInfer using synthetic data. At K=6,656 and N=202,112, 14 rounded weights differed. Eleven outputs differed at M=300. The other 19 output cases matched. The program logged the counts and exited successfully. A claim of equal bits at every shape was incorrect. These comparisons used the older kernels and a padded width. They provide no measure of task accuracy.
- **Adapter inputs.** The adapter uses the BF16 input x. MXFP8 rounds x to xq for the base projection. Given the rounded weight Wq and the adapter update Δ, a dense reference computes xq(Wq + Δ)ᵀ + (x − xq)Δᵀ. Omitting the last term changed 3,600 of 4,800 MXFP8 samples on text layer 3. In NVFP4 W4A16 attention xq = x. The CPU checks covered LoRA ranks 8 through 128 and all logical TP1, TP2, TP4 and TP8 partitions, with all 150 deliberate layout errors caught per recipe. They test factor routing and FP64 algebra. Requantizing a merged checkpoint introduces a different rounding operation.
- **Adapter lifecycle.** In jobs 10579, 10580 and 10590 the BF16, NVFP4 with FP4 KV, and MXFP8 with FP8 KV paths each matched a control on 130,927,104 scores. Per path there were eight loads, 13 adapter evictions, one base-slot removal and 15 expected errors. These are serving checks. The quantized trainer rejects LoRA.

### Agreement after correcting the rotation

The following runs used SGLang `33c49ac61af` and Miles `d3d3b721cef` on a single B300. Identifiers refer to the test worktrees. The corresponding organization trees are SGLang `55ba778635` and Miles `535e8c86a3`. Later input guards and the commands below have their own verification. In the table, global KV format follows the slash. The remaining 39 layers use BF16 KV.

| Comparison | Weights / global KV | Observations per setup | Jobs |
| --- | --- | --- | --- |
| Solo vs mixed and reversed batches | BF16/BF16, NVFP4/NVFP4, MXFP8/FP8 | Base plus five LoRA ranks. 29,094,912 FP32 scores matched | 10569–10571 |
| Trainer vs serving, whole vocabulary | BF16/BF16, NVFP4/NVFP4, MXFP8/FP8 | 7,273,728 logits matched, KL 0. All 1,228 trainable parameter tensors had finite gradients | 10573–10575 |
| Sampled actions, four screenshots | BF16/BF16, NVFP4/BF16, MXFP8/FP8, NVFP4/NVFP4 | 132 × 64 = 8,448 selected scores matched. Changing the cache to BF16 caused 7,542 differences for MXFP8/FP8 and 8,080 for NVFP4/NVFP4 | 10572, 10576–10578, 10583–10584, 10589, 10591 |
| Dense update with live sync | BF16/BF16, NVFP4/BF16, MXFP8/FP8 | 48 × 64 = 3,072 selected scores matched before and after the sync. Old weights disagreed at 3,068, 3,070 and 3,071 updated positions respectively | 10585, 10587, 10588 |

The full-vocabulary test covers 36 position comparisons, with repeats of six text and six image-conditioned positions. It normalizes 202,048 logits per position in FP64. A finite gradient may be zero. The smaller selected-token checks cannot establish distributional equality. The original trainer runs retained summaries. Later jobs preserved the corresponding raw trainer arrays and used an independent NumPy reader.

| Recheck using saved serving inputs | Result | Jobs |
| --- | --- | --- |
| Whole vocabulary | All 7,273,728 logits per setting matched. FP64 KL was zero for BF16, NVFP4 with NVFP4 KV and MXFP8 with FP8 KV. | 10615, 10611, 10664, 10703 |
| Sampled actions | All 8,448 selected scores per setting matched in the four configurations above. The wrong-weight BF16 control changed 8,130 and the two wrong-cache controls changed 7,542 and 8,080. | 10661, 10612, 10662, 10663 |
| Pre- and post-sync replay | Reloaded the three archived updates. All 3,072 selected scores per setting matched on each side of the sync. Using stale weights reproduced the three mismatch counts above. | 10666, 10613, 10667 |

Jobs 10611–10613 used Miles `7b6e7aa`, 10615 used `b93150f` and 10661–10664, 10666–10667 and 10703 used `d60c00e`. Job 10611 saved the logits without per-parameter gradient norms. Jobs 10615 (BF16), 10664 (MXFP8 with FP8 KV) and 10703 (NVFP4 with NVFP4 KV) recorded nonzero gradient norms for all 1,228 trainable parameter tensors. Each checked eight packed layouts. Changing one example changed its 12 designated positions in total and left the other 84 unchanged. No gradient leaked into padding. The earlier saved optimizer steps lack per-parameter norm traces.

### Forward replay at 8K and 128K

Job 10619 failed before scoring because the base server received a list containing a null adapter. After the harness omitted that argument, SGLang `dd7f528` and Miles `d60c00e` were compared on the final six predictors at positions 8,186–8,191 and 131,066–131,071. Cold prefill, warm prefix reuse and the trainer all agreed on 2,424,576 logits and 12 selected log-probabilities **per setting**. KL was zero at each tested position. All 20 decode steps per setting used CUDA graphs.

| Weights / global KV | Serving | Trainer |
| --- | ---: | ---: |
| BF16 / BF16 | 10660 | 10680 |
| NVFP4 / NVFP4 | 10691 | 10693 |
| MXFP8 / FP8 | 10692 | 10694 |

The trainer evaluated the full text prefix with gradients disabled and applied its output head to the final 128 hidden rows. The comparison covers forward replay at the stated positions. It leaves long-context backward accuracy, image inputs at those lengths and training memory unmeasured.

### Previous shared-kernel measurements

These jobs established agreement on the earlier rotation. Both sides shared the phase error above. Use the independent checks for arithmetic and derivative accuracy.

These measurements used the code in SGLang `363ce135ec` and Miles `0109519a7b`. The runs used one B300 except for the TP 2 comparison. The model revision was `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. KV formats apply to the 13 global layers. The other 39 layers kept BF16 KV.

| Test | Weight and KV pairs | Result per pair | Jobs |
| --- | --- | --- | --- |
| Solo vs mixed and reversed batches, base model and five BF16 LoRA adapters | BF16/BF16, NVFP4/NVFP4, MXFP8/FP8 | 0 differences in 29,094,912 FP32 logits, 144 positions including repeated comparisons | 10524–10526 |
| Same serving test at TP 2 vs TP 1 | BF16/BF16 | Same logits, tokens and sampled scores | 10530 vs 10524 |
| Full vocabulary, rollout vs trainer | BF16/BF16, NVFP4/NVFP4, MXFP8/FP8 | 0 differences in 7,273,728 logits, max KL 0. The original scorer logged missing gradients without failing on them | 10544–10546 |
| Sampled actions, four screenshots | BF16/BF16, NVFP4/BF16, MXFP8/FP8 | 132 actions × 64 sampled log-probabilities, 0 of 8,448 differ | 10527–10529 and 10541–10543 |
| One dense optimizer update and sync | MXFP8/FP8 | 48 × 64 sampled log-probabilities. 0 of 3,072 differ after the sync and 3,070 differ with stale weights | 10547 |

The full-vocabulary comparison used one text and one image prompt, six positions each, alone and in two packed orders. The 36 positions include repeats. KL was computed from the 202,048 raw logits per position with FP64 normalization. The BF16 trainer controls on six text positions gave max KL 0.11550 against NVFP4/NVFP4 and 0.00417 against MXFP8/FP8. Sampled log-probabilities test only the chosen tokens. Exact agreement between two callers of a shared kernel provides no independent evidence about the kernel's arithmetic or derivative.

### Earlier coverage

These are historical results from different builds. They do not extend the matrix above to an untested combination.

- The earlier full-vocabulary replays matched all 36 positions with BF16 KV for all three weight formats (10345–10347), with NVFP4 KV for BF16 and NVFP4 weights (10293 and 10350), and with FP8 KV for all three (10385–10387). Using FP8 KV on every layer had failed on 36/36 positions with both NVFP4 and MXFP8 weights (10348–10349). Keep the sliding-window layers in BF16.
- Full-vocabulary serving matched TP 1 for BF16 at TP 2 and 4, NVFP4 at TP 4, and MXFP8/FP8 and NVFP4/NVFP4 at TP 8 (10337 and 10409–10412). Job 10511 compared sampled and top-20 log-probabilities for NVFP4/BF16 at TP 2.
- Job 10382 matched 8,448 sampled log-probabilities for NVFP4/NVFP4. Jobs 10495–10497 matched 8,448 each for BF16/BF16, NVFP4/BF16 and MXFP8/FP8.
- BF16/BF16 and NVFP4/BF16 matched 3,072 sampled log-probabilities each after a weight sync. The stale weights differed on 3,069 in job 10405 and 3,070 in 10499. The older NVFP4 run 10402 had 3,072 stale differences. The counts come from distinct runs. The historical action and update files lack explicit token IDs alongside each log-probability.

### Speed and memory

One B300 generated 1,024 tokens per request. Section 6 measures end-to-end latency over three requests per concurrent slot. Each cell shows the median in seconds. All three recipes use BF16 KV here.

| Input tokens | Concurrency | `bf16` | `nvfp4` | `mxfp8` | `nvfp4` speedup | `mxfp8` speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 11.18 | 7.46 | 8.25 | 1.50× | 1.35× |
| 2,048 | 8 | 12.02 | 7.98 | 8.89 | 1.51× | 1.35× |
| 8,192 | 1 | 11.47 | 7.94 | 8.42 | 1.44× | 1.36× |
| 8,192 | 8 | 14.31 | 9.20 | 10.30 | 1.56× | 1.39× |

Median time to first token (TTFT) and time per output token (TPOT) in milliseconds

| Input tokens | Concurrency | `bf16` TTFT / TPOT | `nvfp4` TTFT / TPOT | `mxfp8` TTFT / TPOT |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 86 / 10.84 | 47 / 7.24 | 54 / 7.99 |
| 2,048 | 8 | 701 / 11.03 | 352 / 7.46 | 421 / 8.28 |
| 8,192 | 1 | 353 / 10.87 | 180 / 7.58 | 218 / 8.01 |
| 8,192 | 8 | 1857 / 12.17 | 939 / 8.07 | 1137 / 8.96 |

End-to-end latency in seconds with batch invariance off for BF16 or a smaller KV cache on the 13 global layers. The 39 sliding-window layers keep BF16 KV.

| Input tokens | Concurrency | `bf16`, BI off | `bf16`, FP8 KV | `bf16`, NVFP4 KV | `nvfp4`, FP8 KV | `nvfp4`, NVFP4 KV | `mxfp8`, FP8 KV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 9.47 | 11.22 | 11.32 | 7.57 | 7.62 | 8.27 |
| 2,048 | 8 | 10.80 | 12.08 | 12.06 | 7.98 | 8.13 | 8.76 |
| 8,192 | 1 | 9.74 | 11.61 | 11.60 | 7.69 | 7.76 | 8.44 |
| 8,192 | 8 | 12.91 | 14.31 | 14.40 | 9.14 | 9.36 | 10.36 |

With batch invariance enabled, BF16 latency changed by +10.9% to +18.0%. Changing just the global KV format changed latency by -3.2% to +2.2% across these cases.

GPU memory in GiB after startup with a 131,072-token global KV pool

| Recipe | BF16 KV | FP8 KV | NVFP4 KV |
| --- | ---: | ---: | ---: |
| `bf16` | 63.8 | 63.0 | 62.6 |
| `nvfp4` | 34.9 | 34.0 | 33.6 |
| `mxfp8` | 39.3 | 38.5 | Untested |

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

### Additional checks with frozen inputs

SGLang `33c49ac` with FlashInfer `9fef5b2130` used BF16 sliding-window KV throughout. The table varies weights and global KV. The later SGLang change adds a bias guard. All results in this section belong to the measured build.

**128K two-hop retrieval.** Each of 48 synthetic documents had eight questions. To answer, the model had to look up a courier and then the courier’s seven-digit badge number. Greedy generation started at the assistant boundary. A free answer counted only if it ended before the 48-token limit and contained exactly one seven-digit number, the correct one. A second request supplied the sentence prefix and compared all four generated answer tokens. Neither request supplied any target digits.

| Weights / global KV | Free /384 | Continuation /384 | Free change vs BF16/BF16, points [95%] | 64K PPL | Explicit /128 | Rule /128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 / BF16 | 297 | 295 | — | 1.95518 | 121 | 0 |
| BF16 / FP8 | 289 | 289 | −2.1 [−4.4, 0.0] | 1.95624 | 121 | 0 |
| BF16 / NVFP4 | 268 | 267 | −7.6 [−10.9, −4.2] | 1.95916 | 121 | 2 |
| NVFP4 / BF16 | 208 | 207 | −23.2 [−27.6, −18.8] | 1.99173 | 121 | 0 |
| NVFP4 / FP8 | 217 | 216 | −20.8 [−25.5, −16.4] | 1.99313 | 121 | 0 |
| NVFP4 / NVFP4 | 192 | 191 | −27.3 [−32.0, −22.4] | 1.99662 | 120 | 2 |
| MXFP8 / BF16 | 296 | 295 | −0.3 [−3.1, 2.6] | 1.96072 | 121 | 0 |
| MXFP8 / FP8 | 287 | 286 | −2.6 [−5.5, 0.5] | 1.96164 | 121 | 1 |

With BF16 KV, NVFP4 weights gave 89 fewer correct answers than BF16 weights, with 93 losses and four gains. Changing NVFP4 from BF16 to NVFP4 KV cost another 16 answers (−4.2 [−7.6, −0.8] points). Intervals resample whole documents in pairs using the exact percentile bootstrap distribution. They describe this fixed synthetic task. Missing or ambiguous numbers and capped answers count as failures.

**64K perplexity.** The model scored 262,140 teacher-forced token positions from four adjacent chunks. Switching from BF16/BF16 to NVFP4/NVFP4 raised perplexity by 2.12%. This aggregate hides the size of the two-hop gap.

**Offline form tasks.** A separate evaluation gave a screenshot and requested a button number. It paired explicit instructions and rule-based instructions for the same form. Scores count successful final saves. The small number of rule successes in every setting limits precision comparisons. These runs do not establish open-ended computer-use ability.

Jobs 10604, 10657, 10659, 10669, 10671, 10673, 10675, 10677 and 10679 generated the answers. Jobs 10608 and 10656 measured loss. Jobs 10607, 10655, 10658, 10668, 10670, 10672, 10674, 10676 and 10678 ran the form tasks.

**Matched questions in separate documents.** Jobs 10695–10702 reused the inputs from 10466–10467. At each length we asked eight single-record and four two-hop questions in each of 16 documents. The numbers below count free answers. The last column subtracts the BF16/BF16 difference between two-hop and single-record success rates from each setting’s difference at 128K. Negative values mean the gap widened. Intervals resample those 16 whole documents. No question from this table enters the 384-question result.

| Weights / global KV | 32K single /128 | 32K two-hop /64 | 128K single /128 | 128K two-hop /64 | Change in gap at 128K, points [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 / BF16 | 128 | 57 | 127 | 46 | — |
| BF16 / FP8 | 128 | 54 | 127 | 44 | −3.1 [−9.4, 3.1] |
| BF16 / NVFP4 | 128 | 53 | 128 | 43 | −5.5 [−17.2, 5.5] |
| NVFP4 / BF16 | 128 | 55 | 127 | 32 | −21.9 [−34.4, −10.9] |
| NVFP4 / FP8 | 128 | 53 | 127 | 29 | −26.6 [−37.5, −15.6] |
| NVFP4 / NVFP4 | 128 | 52 | 128 | 32 | −22.7 [−35.2, −10.9] |
| MXFP8 / BF16 | 128 | 56 | 127 | 42 | −6.2 [−17.2, 3.1] |
| MXFP8 / FP8 | 128 | 52 | 127 | 43 | −4.7 [−12.5, 3.1] |

With BF16 KV, switching from BF16 to NVFP4 weights left every single-record outcome unchanged at both lengths. On two-hop questions NVFP4 lost 16 and gained two answers at 128K (−21.9 points, paired 95% interval −34.4 to −10.9). At 32K it lost four and gained two (−3.1 points, −10.9 to +6.2). These intervals are descriptive and have no correction for multiple comparisons.

Free-answer failures across all eight settings included 8 with no seven-digit number, 2 with multiple candidates and 1 that hit the cap on the 48-document test. On the matched test across both lengths there were 0 with no seven-digit number, 19 with multiple candidates and 0 that hit the cap. The remaining misses returned a wrong number. The question types share documents but differ in wording and targets. These observations cannot isolate a single failure mechanism.

### Historical teacher-forced two-step retrieval at 128K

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

The earlier single-record probe (10466–10467) scored at least 127/128 for BF16 and NVFP4 weights at both 32K and 128K with each KV format. It used the mixed documents above, which differ from the 48 documents in this table. That contrast alone cannot identify the cause of the two-step gap. The historical benchmark harnesses are separate from this branch.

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
| SGLang | `0bd77d49f258a459e62dbd979e24a4743b59cd4b` |
| FlashInfer | `220e7eb0f7d0028c137c200906c494b9736fff24`, based on v0.7.8.post1 |
| Transformer Engine | 2.22.0, for the vision LayerNorm |
| Runtime | Python 3.12.16, Torch 2.15.0+cu134, CUDA 13.4, Triton 3.9.0, CuTe DSL 4.8.0, Transformers 5.19.0 |
| cuBLAS / NCCL / driver | 13.8.1.7 / 2.31.2 / 620.70.06 |
| Checkpoint revision | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |

These container examples assume a dedicated host. On a shared cluster, launch both server and client inside the same GPU allocation using the local scheduler. Keep the setup directory for the trainer.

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
git -C "$REPRO/sglang" checkout --detach 0bd77d49f258a459e62dbd979e24a4743b59cd4b
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/flashinfer.git "$REPRO/flashinfer"
git -C "$REPRO/flashinfer" checkout --detach 220e7eb0f7d0028c137c200906c494b9736fff24
git -C "$REPRO/flashinfer" submodule update --init --depth 1 3rdparty/cutlass 3rdparty/spdlog 3rdparty/cccl

# NO_PIP stops the build from calling uv inside uv, which waits on its own lock.
(cd "$REPRO/flashinfer" && FLASHINFER_BUILD_NO_PIP=1 \
  uv pip install --python "$P" --target "$REPRO/flashinfer-site" --no-deps --no-build-isolation .)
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
SGLANG_RUST_BUILD_MODE=auto PYTHONPATH="$REPRO/flashinfer-site:$REPRO/te:$REPRO/sglang/python" \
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

The first launch can take several minutes to compile kernels. Use one fresh output directory per configuration, especially when comparing TP sizes. The default example is NVFP4, BF16 KV and TP 1. Start the server in one shell, then perform the checks from another shell in the same container. Set `P`, `MODEL`, `REPRO`, `RECIPE`, `KV` and `TP` in both shells. Keep `BI=1` for the comparisons. The non-invariant BF16 timing baseline skips section 5.

```bash serve
set -euo pipefail
export RECIPE=${RECIPE:-nvfp4} KV=${KV:-auto} TP=${TP:-1} BI=${BI:-1}
export PYTHONPATH="$REPRO/flashinfer-site:$REPRO/te:$REPRO/sglang/python"
"$P" - <<'PYTHON'
import os
from pathlib import Path
from importlib.util import find_spec
from runpy import run_path
root = Path(os.environ["REPRO"]) / "flashinfer-site" / "flashinfer"
if Path(find_spec("flashinfer").origin).resolve() != (root / "__init__.py").resolve():
    raise RuntimeError("wrong FlashInfer package")
build = run_path(str(root / "_build_meta.py"))
if build["__version__"] != "0.7.8.post1" or build["__git_commit__"] != "220e7eb0f7d0028c137c200906c494b9736fff24":
    raise RuntimeError("wrong FlashInfer build")
print("FLASHINFER", build["__git_commit__"])
PYTHON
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

Use a new output file for each run. Run this in a second shell in the same container, with `REPRO`, `MODEL`, `P`, `RECIPE`, `KV` and `TP` set as above. It compares token IDs, sampled log-probabilities and the top 20 log-probabilities.

```bash check
set -euo pipefail
"$P" - "http://127.0.0.1:30000" "$REPRO/rollout-$RECIPE-$KV.json" <<'PY'
import hashlib, json, math, os, random, struct, sys
import requests

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def unique(items):
    require(len(dict(items)) == len(items), "duplicate JSON key")
    return dict(items)


def fingerprint(model):
    from pathlib import Path
    root = Path(model)
    files = ["config.json", "model.safetensors.index.json"]
    index = json.loads((root / files[1]).read_text(), object_pairs_hook=unique)
    shards = sorted(set(index["weight_map"].values()))
    require(len(index["weight_map"]) == 1436 and len(shards) == 12
            and shards == sorted(f.name for f in root.glob("*.safetensors")), "checkpoint layout")
    hashes = {}
    for name in files + shards:
        with (root / name).open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    value = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    require(value == "899a1f90ce97baecc05b8dfc050fae8a8722447f31bbaf12bbc777128b520737", "wrong checkpoint contents")
    return value

def check_pair(pair):
    require(type(pair) is list and len(pair) in (2, 3), "invalid logprob record")
    require(len(pair) == 2 or pair[2] is None or type(pair[2]) is str, "invalid token text")
    lp, token = pair[:2]
    require(type(token) is int and 0 <= token < 202048, "invalid logprob token ID")
    require(type(lp) in (float, int) and math.isfinite(lp) and lp <= 0
            and struct.unpack("f", struct.pack("f", lp))[0] == lp, "invalid FP32 logprob")
    return token

def validate(r, rid, length):
    m, ids = r["meta_info"], r["output_ids"]
    require(m["id"] == rid and type(m["prompt_tokens"]) is int and m["prompt_tokens"] == length, "request mismatch")
    pairs, tops = m["output_token_logprobs"], m["output_top_logprobs"]
    require(all(type(group) is list for group in (ids, pairs, tops)) and len(ids) == len(pairs) == len(tops) == 32, "wrong sample length")
    for t, pair, top in zip(ids, pairs, tops, strict=True):
        require(type(t) is int and t == check_pair(pair), "misaligned token")
        require(type(top) is list and len(top) == len({check_pair(p) for p in top}) == 20, "bad top-20")
        by_id = {p[1]:p[0] for p in top}
        require(t in by_id and pair[0] == max(by_id.values())
                and struct.pack("<f", by_id[t]) == struct.pack("<f", pair[0]), "greedy reply disagrees with top-20")
    return [ids, pairs, tops]

def generate(order, phase):
    requests.post(url + "/flush_cache", timeout=60).raise_for_status()
    rids = [f"{phase}-{i}" for i in order]
    reply = requests.post(url + "/generate", timeout=600, json=dict(
        input_ids=[prompts[i] for i in order], rid=rids,
        sampling_params=dict(temperature=0, max_new_tokens=32, ignore_eos=True),
        return_logprob=True, top_logprobs_num=20,
    ))
    reply.raise_for_status()
    scores = {}
    observed[phase] = []
    for i, rid, r in zip(order, rids, reply.json(object_pairs_hook=unique), strict=True):
        scores[i] = validate(r, rid, len(prompts[i]))
        observed[phase].append(dict(rid=r["meta_info"]["id"], length=r["meta_info"]["prompt_tokens"], result=scores[i]))
    return scores

url, out = sys.argv[1:]
recipe, kv, tp = os.environ["RECIPE"], os.environ["KV"], int(os.environ.get("TP", "1"))
info = requests.get(url + "/server_info", timeout=60)
info.raise_for_status()
args = info.json(object_pairs_hook=unique)
override = json.loads(args["json_model_override_args"], object_pairs_hook=unique)
wanted = {"glimmer_full_k_tp": tp > 1}
if recipe != "bf16":
    wanted["glimmer_precision"] = recipe
require(recipe in ("bf16","nvfp4","mxfp8") and kv in ("auto","fp8_e4m3","fp4_e4m3_block16")
        and tp in (1, 2, 4, 8) and override == wanted and args["kv_cache_dtype"] == kv
        and args["kv_cache_dtype_skip_layers"] == (None if kv == "auto" else ["sliding_window"])
        and type(args["tp_size"]) is int and args["tp_size"] == tp
        and override["glimmer_full_k_tp"] is (tp > 1)
        and args["dtype"] == "bfloat16" and args["attention_backend"] == "fa4"
        and args["disable_prefill_cuda_graph"] is True and args["disable_decode_cuda_graph"] is False
        and all(type(n) is int for n in args["cuda_graph_bs_decode"])
        and args["cuda_graph_bs_decode"] == [1, 2, 4, 6, 8, 12, 16]
        and args["model_path"] == os.environ.get("MODEL", os.path.join(os.environ["REPRO"], "model"))
        and args["rl_on_policy_fp32_logprobs"] is True and args["rl_on_policy_target"] == "megatron",
        "unexpected server configuration")
checkpoint = fingerprint(args["model_path"])
rng = random.Random(0)
prompts = [[rng.randrange(1000, 150000) for _ in range(n)] for n in (17, 64, 129, 256, 511, 777, 1024, 2048)]
order = list(range(len(prompts)))
observed, alone, solos = {}, {}, []
for i in order:
    alone[i] = generate([i], "solo")[i]
    solos.extend(observed["solo"])
observed["solo"] = solos
for name, indices in (("batched", order), ("reversed", order[::-1])):
    rows = generate(indices, name)
    bad = [i for i in order if json.dumps(rows[i]) != json.dumps(alone[i])]
    require(not bad, f"{name} DIFFERENT {bad}")
    print(name, "identical")
data = dict(recipe=recipe, kv=kv, tp=tp, checkpoint=checkpoint,
            attention_backend=args["attention_backend"], dtype=args["dtype"],
            target=args["rl_on_policy_target"], fp32=args["rl_on_policy_fp32_logprobs"],
            prefill_graph_disabled=args["disable_prefill_cuda_graph"], decode_graph_disabled=args["disable_decode_cuda_graph"],
            decode_sizes=args["cuda_graph_bs_decode"], skip_layers=args["kv_cache_dtype_skip_layers"], rows=[
    dict(rid=f"solo-{i}", prompt=prompts[i], output=alone[i][0],
         lp_ids=[x[1] for x in alone[i][1]], logprobs=[x[0] for x in alone[i][1]]) for i in order])
digest = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
with open(out, "x") as f:
    json.dump(dict(data=data, sha256=digest), f, allow_nan=False)
with open(out + ".serving.json", "x") as f:
    json.dump(dict(rollout_sha256=digest, observations=observed), f, allow_nan=False)
print("rollout", digest)
print("sha256", hashlib.sha256(json.dumps([alone[i] for i in order]).encode()).hexdigest())
PY
```

Expect `batched identical`, `reversed identical`, a rollout digest, and a digest over the solo outputs. The eight seeded prompts produce 32 greedy tokens each. The check reads the server configuration and hashes the model config, the index with 1,436 entries and all 12 shards. It records the rollout and all three sets of responses separately. The rollout digest includes the TP size. Only the output digest is expected to agree across TP sizes.

Section 5 checks generated tokens, their log-probabilities and the top 20 scores including the greedy token. These hashes cover all three outputs for the eight prompts.

| `RECIPE` | `KV` | `TP` | Job IDs | SHA-256 |
| --- | --- | --- | --- | --- |
| `bf16` | `auto` | 1 | 10682 | `f496e6e90129f8b0633b2c11a9a9b965240e03c7966314f12f0688bc2f3fb8e3` |
| `nvfp4` | `auto` | 1, 2 | 10617, 10690 | `aaa9944809ccc20135ace031eade9aea721825243c304d933d0865b46bf5f764` |
| `mxfp8` | `auto` | 1 | 10683 | `d6a583c7a0a11cad98425adb0ee84e9c15ae7d5a4c88bb8e311e1c98d18b7c01` |
| `bf16` | `fp8_e4m3` | 1 | 10688 | `62dc96980b101e3fbc817e4fca5b5364611e5b5e912f1e5a6329a0be9d67b663` |
| `nvfp4` | `fp8_e4m3` | 1 | 10685 | `306a450692ff1b8014d04ed11e5d0c4b0f8426e07297942c42759de59066b156` |
| `mxfp8` | `fp8_e4m3` | 1 | 10686 | `fb975931cd539081b4bce2398bda091e382b908044f09a2fb613e9b39fcebf10` |
| `bf16` | `fp4_e4m3_block16` | 1 | 10689 | `3c40be4fdd8a694c25e4528a6f6b2c6dc7136f66647dddd0f37015cd9b4a367e` |
| `nvfp4` | `fp4_e4m3_block16` | 1 | 10687 | `189b662031e886f5e9eb25f7ae2c586cb644b1a63dd274db38a6b9e121163f32` |

The primary `rollout-$RECIPE-$KV.json` from TP 1 is the input to the trainer check in the [Miles branch](https://github.com/bzhng-development/miles/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md).

## 6. Benchmark

2,048 and 8,192 input tokens, 1,024 output tokens, 1 and 8 concurrent requests. Prompts are random token IDs and the prefix cache is flushed before each run, so every input token is prefilled.

```bash bench
set -euo pipefail
for ISL in 2048 8192; do
  for C in 1 8; do
    PYTHONPATH="$REPRO/flashinfer-site:$REPRO/sglang/python" "$P" -m sglang.benchmark.serving --backend sglang --port 30000 --model "$MODEL" \
      --dataset-name random-ids --random-input-len "$ISL" --random-output-len 1024 --random-range-ratio 1 --tokenize-prompt \
      --num-prompts $((C * 3)) --max-concurrency "$C" --warmup-requests "$C" --flush-cache \
      --output-file "$REPRO/bench-$RECIPE-$ISL-$C.jsonl"
  done
done
```

Run once per output path. Keep the four single-line JSONL files with the server configuration, logs and device allocation. When comparing precision settings, keep the prompt length, concurrency, decode length, graph settings and benchmark version fixed.

## Limits

- One host only. Transfers between hosts are untested.
- The specialized TP 2 exchanges require B300 peer atomics.
- A weight update for `nvfp4` or `mxfp8` must send every tensor. The packed layers do not keep their BF16 weights.
- LoRA adapters stay in BF16 in every recipe.
- The default cache is BF16. Compressed cache results concern the 13 global layers unless the specific historical experiment says otherwise. Their coverage varies by TP size and model revision.
- Batch-invariant serving requires `--disable-prefill-cuda-graph`. The NVFP4 KV path excludes speculative decoding.
- The grounding harness is not part of this branch. OSWorld-G and ScreenSpot-V2 are public datasets.
- `nvfp4` here quantizes the BF16 checkpoint. The pre-quantized NVFP4 release uses the normal ModelOpt loader and is outside these results.
