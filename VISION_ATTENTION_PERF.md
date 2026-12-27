# SGLang Vision Tower, Encoder Server & EPD Pipeline

> **Temporary review doc — delete before merging upstream.**
>
> Written for a first-time reader of `rebased/vision-encoder-pipeline-20261222` (last updated **2026-12-27**, base commit `4dd74082f3`).
>
> **Important on benchmark freshness:** All GPU numbers below were measured on the **pre-rebase** version of this branch (early Dec 2026, before the Dec 22 rebase and before upstream merged fused NeoX ViT RoPE `#59854`, Kimi-K3 shared vision attention `#59812`, and PD decode tower-skipping `#59333`). Re-run the GPU benchmarks and tests listed in [Before opening upstream PRs](#before-opening-upstream-prs) before citing them on a PR.

---

## TL;DR

This branch speeds up SGLang's multimodal vision stack across three layers — the **ViT forward**, the **standalone encoder server**, and **Encoder-Prefill-Decode (EPD) disaggregation** — and adds multi-model role splitting so each server only downloads and loads the half of a VLM it actually runs.

On B300 (pre-rebase measurements):
- **DeepSeek-V4.1 ViT tower:** **2.5×–3.3× faster** (6.58 → 2.42 ms for 1 image, 32.17 → 9.88–10.73 ms for 4 images).
- **DeepSeek-V4.1 encoder server (1 GPU):** **4.0× faster** on MMMU-Pro PNG (53.8 → 211.8 img/s; 233.6 with GPU resize on all formats), **2.5× faster** on 1080p JPEG (23.0 → 57.0 img/s), and **linear 2-GPU scaling** (429–481 img/s MMMU-Pro PNG, 114 img/s 1080p).
- **Qwen3.8-27B encoder server (1 GPU):** **+50%** MMMU-Pro PNG (121.5 → 181.7 img/s) and **+32%** 1080p (39.6 → 52.3 img/s), bitwise identical embeddings.
- **Cold `--encoder-only` startup:** reads only the vision shards (e.g., **2 of 48** for DeepSeek-V4.1, **1 of 18** for Qwen3.8-27B, **1 of 62** for GLM-5.3-Flash, **2 of 96** for Kimi K3).

---

## What this branch contains

The three `rebased/vision-*-20261222` branches are **one linear chain**, cut at three points so the work can be opened as smaller PRs:

```
rebased/vision-attention-refactor-20261222   ( 6 commits, 13 files)  ─┐
  ⊂ rebased/vision-encoder-stack-20261222    (15 commits, 36 files)   ├─ this branch
  ⊂ rebased/vision-encoder-pipeline-20261222 (35 commits, 57 files)  ─┘
```

In plain English, the 35 commits break into **5 PR-sized groups**:

1. **DeepSeek-V4.1 ViT & vision attention (6 commits)**
   - Fixes a correctness bug where `VisionAttention` passed `cu_seqlens=None` when given only `forward_metadata`, causing packed images to attend across each other on SDPA, AMX, and XPU backends.
   - Calls FlashAttention-4's `_flash_attn_fwd` directly to skip `flash_attn_varlen_func` autograd/plumbing overhead (**25.9 → 13.4 µs** host time per call, bit-exact).
   - Moves DeepSeek-V4.1's ViT onto SGLang's shared fused NeoX RoPE kernel (from `#59854`) and packs multiple images into a single ViT call with per-image `cu_seqlens` (disabled under deterministic inference / on-policy RL).
   - Runs the unfused ViT's RMSNorms and SwiGLU through CUDA kernels (`rmsnorm`/`fused_add_rmsnorm` with BF16 checkpoint weights and `SiluAndMul`).
   - Optional SM10x DeepGEMM fused BF16 linears (attention proj+bias+residual+norm, gate/up+SwiGLU, down+residual+next norm) when `deep_gemm.experimental` is present — inactive on the pinned wheel.
   - Packs the aligner into one call per batch and removes per-image host syncs from span assembly.

2. **Qwen3.5 PD decode paging fix (1 commit, standalone)**
   - Fixes a `Page size mismatch` failure in PD disaggregation on SM100 with non-default mamba/overlap flags (where prefill resolved page size 1 and decode resolved 64).

3. **DeepSeek-V4.1 EPD + encoder reliability (8 commits)**
   - Enables `--encoder-only` / `--language-only` EPD disaggregation for DeepSeek-V4.1 (plus fixes a shard-loading bug where `main` overwrote its file list per pattern).
   - Adds `encoder/load_balancer.py` for balancing media across encoder replicas with dead-encoder failover.
   - Dispatches encoder DP workers by **in-flight pixel count** instead of round-robin.
   - Caches encoder embeddings **per image** instead of per full request part (so hits survive batching).
   - Fixes encoder health-check responsiveness while encoding and DP-rank consensus on waiting requests.
   - Matches encoder image preprocessing placement to colocated serving.

4. **GPU image decode, OpenCV PNG & async encoder batch overlap (16 commits)**
   - Installs `nvImageCodec` (CUDA dependency) for hardware nvJPEG decoding with EXIF orientation support and safe output copying before buffer release.
   - Uses SGLang's bit-exact Pillow-matching GPU resize for DeepSeek-V4.1, Qwen-VL, and GLM-V.
   - Decodes 8-bit PNGs straight to RGB with OpenCV (releases the GIL; PIL PNG decode previously took 37% of encoder samples).
   - Uses pinned non-blocking H2D copies and a dedicated forward thread with **3 batches in flight** (works on TP=1, TP>1, and the global embedding cache path).
   - Replaces the event-loop device-wide sync on Mooncake staged embeddings with a per-batch CUDA event wait on a worker thread.
   - Replicates GLM-5.3's vision tower under TP by default so colocated and EPD outputs agree (sharded ViT matmuls rounded differently; MMMU-Pro 72.5% vs. 69.5%).
   - Honors `--mm-process-config` on encoders, refuses encoders whose preprocessing config disagrees with the language server, moves Qwen video preprocessing to match colocated serving, and prevents a transient stall from evicting every encoder at once.

5. **Unified VLM role split (`encoder_split`, 2 commits)**
   - Each model declares its vision checkpoint/module prefixes once in `encoder_split` (DeepSeek-V4.1, Qwen3-VL / Qwen3.5 / Qwen4, GLM-5.3, Kimi K3 / K3.1).
   - `--encoder-only` skips downloading/reading language weights; `--language-only` and PD decode servers skip downloading/reading vision weights; a post-build check rejects accidental loading of the wrong half.
   - Fails image requests cleanly when sent to a language-only server with no encoder.

*(2 commits were NOT carried onto this branch and still live only on older Dec 5–6 branches: `epd-deepinfer-align` has `[Feat] qwen4: Support EPD disaggregation` (`2895e697`) + a 1-line modelslim test stub; `v41-epd-fixes` has an older GLM-OCR / GLM-5.3 fused qk-norm + `VisionAttention` commit (`3199dd3e`) dropped pending re-measurement against `#59854`.)*

### Notable fix from the Dec 22 rebase

The older pushed `bzhng/vision-encoder-pipeline` branch (`a4e90c1f4d`) silently **applied the attention projection twice** on the DeepGEMM fused path because upstream `#55564` added `VisionAttention._forward_fast`, which ignored `apply_proj=False`. That is fixed in `652410b669` with a CPU unit test.

---

## Performance results (B300, pre-rebase)

### 1. Vision tower GPU time

Single-tower forward latency (CUPTI, CUDA graph, cold L2) in ms on the first 1 / 4 / 16 MMMU-Pro images. `pinned` = released `sgl-deep-gemm` wheel; `fork` = local build with `deep_gemm.experimental`.

| Model | Wheel | 1 image | 4 images | 16 images |
|---|---|---:|---:|---:|
| DeepSeek-V4.1-Flash | pinned | 6.58 → **2.42** (2.7×) | 32.17 → **10.73** (3.0×) | 163.9 → **64.95** (2.5×) |
| DeepSeek-V4.1-Flash | fork | 6.58 → **2.45** (2.7×) | 32.17 → **9.88** (3.3×) | 163.9 → **60.59** (2.7×) |
| Qwen3.8-27B | either | 1.61 → **1.44** (-10%) | 8.51 → **7.13** (-16%) | 104.5 → **94.3** (-10%) |
| GLM-5.3-Flash | either | 1.48 → **1.23** (-17%) | 10.51 → **9.51** (-10%) | 130.6 → **122.6** (-6%) |
| Kimi K3 / K3.1-Pro | either | 1.55 → **1.35** (-13%) | 8.39 → **8.05** (-4%) | 77.2 → **75.2** (-3%) |

- Launches between QKV GEMM and attention per layer: DeepSeek-V4.1 `21 → 1`, Qwen `3 → 1`, GLM `5 → 1`, Kimi `1 → 1`.
- Host syncs in DeepSeek-V4.1 `get_image_feature` (16 images): `80 → 0`.
- Only DeepSeek-V4.1 uses the DeepGEMM fused linears; the other three models are unaffected by the wheel.

### 2. DeepSeek-V4.1 encoder server throughput (`--encoder-only`, pinned wheel)

Closed-loop `POST /encode` over `zmq_to_scheduler` with 1 image per request. `default` = nvJPEG + GPU resize for JPEG (CPU for PNG on the earlier pre-OpenCV runs); `GPU all` = `SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1`.

**1 GPU (TP1):** Peak img/s (GPU SM% at peak)

| Workload | `main` (default) | `main` (`GPU all`) | `stack` (default) | `pipeline` (default) | `pipeline` (`GPU all`) |
|---|---:|---:|---:|---:|---:|
| MMMU-Pro PNG | 53.8 (60%) | 59.2 (61%) | 110.9 (30%) | **211.8** (63%) | **233.6** (79%) |
| MMMU-Pro JPEG q95 | — | — | 140.8 (50%) | **264.4** (93%) | same as default |
| 1080p JPEG q95 | 23.0 (73%) | 25.8 (82%) | 35.9 (58%) | **57.0** (92%) | same as default |

*(On a quieter host with the role-split commits added, the same pipeline hit **223.9** PNG / **268.2** JPEG / **58.8** 1080p img/s at 70% / 95% / 99% SM busy. Adding OpenCV PNG decoding later brought MMMU-Pro PNG to **233–241 img/s**.)*

**2 GPUs (`--dp-size 2`):** Peak total img/s (per GPU, GPU SM% at peak)

| Workload | `main` (default) | `stack` (default) | `pipeline` (default) | `pipeline` (`GPU all`) |
|---|---:|---:|---:|---:|
| MMMU-Pro PNG | 109.6 (54.8) | 220.8 (110.4, 32%) | **429.0** (214.5, 70%) | **481.5** (240.8, 81%) |
| 1080p JPEG q95 | — | 69.4 (34.7, 57%) | **114.1** (57.1, 100%) | — |

Scaling is linear (per-GPU throughput matches TP1), and DP2 embeddings are bitwise equal to TP1 (16/16 across arms).

**Where the speedup came from (1 GPU):**
- `main → stack` (MMMU-Pro PNG): tower kernels gave **+117%** (59.2 → 128.4 img/s), GPU preprocessing added **+18%** over CPU, and packing/aligner added **+1.7%** end-to-end (larger in-process: +5–6% packing, +7% fused linears).
- `stack → pipeline`: **batch pipelining (depth 3)** provided most of the server throughput jump (because `stack` left the GPU idle 52–70% of the time between batches). On top of pipelining, GPU JPEG decode + resize cut latency sharply (MMMU JPEG p50/p99 `116 / 235 ms → 57 / 107 ms`) and pushed GPU SM busy from `80% → 93%`.
- **Per-image cache hits** (`--enable-prefix-mm-cache`, measured on `stack`): **187.9 img/s** (`GPU all`) / **136.7** (`default`) at 0% GPU busy, vs. `main` falling to **55 img/s** once requests batch (since `main` keys cache entries by the whole request part).

### 3. Qwen3.8-27B encoder server (1 GPU)

| Workload | `stack` img/s (SM%) | `pipeline` img/s (SM%) | Speedup |
|---|---:|---:|---:|
| MMMU-Pro PNG | 121.5 (41%) | **181.7** (61%) | **+50%** |
| 1080p JPEG | 39.6 (72%) | **52.3** (92%) | **+32%** |

Embeddings are bitwise identical to `stack` (16/16). Later TP>1 overlap added **+26%** at `--tp 2` (and global embedding cache overlap added **+40%**).

### 4. Cold encoder-only shard loading

| Model | Shards read by `--encoder-only` | Language-only builds no tower? | E + language-only parity vs. colocated |
|---|---:|---|---|
| DeepSeek-V4.1-Flash | **2 of 48** | yes | Within colocated restart noise (15/24, 1/8) |
| Qwen3.8-27B (Qwen3.5/3.6/3.8) | **1 of 18** | yes | **Bitwise identical** (24/24 1-img, 8/8 5-img, 4/4 video) |
| GLM-5.3-Flash | **1 of 62** | yes | MMMU-Pro equal (72.5% vs 69.5% sharded); not bitwise |
| Kimi K3 / K3.1-Pro | **2 of 96** (`main` needs all 96) | unit tests only | Vision shards only on box (not run E2E) |

---

## Accuracy, parity & the RMSNorm KL finding

### Tower & preprocessing parity (pre-rebase)
- **Qwen3.8-27B tower:** bitwise identical to `main`.
- **DeepSeek-V4.1 / GLM-5.3 / Kimi K3 towers:** relative L2 vs. an FP32 oracle matches `main` closely (e.g., DeepSeek-V4.1 `0.0245` pinned / `0.0236` fork vs. `main` `0.0251`; GLM-5.3 `0.082–0.160` vs. `main` `0.085–0.161`).
- **GPU image resize:** uses `main`'s Pillow-exact `resize_rgb` kernel — **bitwise equal to CPU on 256/256 MMMU-Pro PNGs**. JPEGs differ only in nvJPEG's decode (max 1 pixel level on 0.017% of pixels).
- **MMMU-Pro 200 (sampled, pre-rebase):** all arms within run-to-run noise (~2.8 pts std dev) — Qwen3.8 `79.75 → 77.5`, GLM-5.3 `82.0 → 80.25`, DeepSeek-V4.1 `77.5 → 78.25`; DeepSeek-V4.1 preprocessing modes (TP2/EP2, temp 0): CPU PNG `67.75%`, CPU JPEG `69.00%`, nvJPEG+GPU `69.50%`, GPU PNG `68.00%`.

### Important finding on DeepSeek-V4.1 ViT RMSNorm & `#49099` (checked 2026-12-27)

Separate B300 checks (`~/work/vit-0e60af/serving/SERVING_RESULTS.md`, `~/work/dsv41-vit-polish/results-step4-gate/kl_gate_mm.txt`) and vLLM's implementation (`vllm/models/deepseek_v4/common/ops/vision.py`) highlight a real numerical nuance on the **DeepSeek-V4.1 tower** specifically:

- **Fused BF16 `rmsnorm` / `fused_add_rmsnorm` can fail strict multimodal KL gates.** Switching DeepSeek-V4.1 ViT norms from `weight_dtype=torch.float32, force_native=True` to BF16 CUDA kernels changed only **62 of 8,620,032** values at block 0 on 1080p, but that amplified through 32 residual blocks to **4.64% relative L2** — failing the 8-prompt multimodal KL gate (`0.00923` prefill vs. limit `0.00667`, noise floor `0.00167`). An earlier `dsv41-vit-polish` run (Flash-1017-NVFP4, TP2) also failed that gate (`0.02568` prefill vs. limit `0.01177`) while still scoring `72.00%` on MMMU-Pro 200.
- **vLLM avoids standard fused RMSNorm for the exact same reason:** its `vision_rms_norm` keeps FP32 norm weights and splits the op into 3 steps (`_square_kernel` Triton → PyTorch `squared.mean(-1, keepdim=True)` → `_norm_scale_kernel` with `enable_fp_fusion=False`), commenting: *"Preserve the reference reduction order: even small rounding differences can accumulate across the vision tower's BF16 residual blocks."*
- **Packed aligner projection matters for KL too:** upstream `#49099` failed the same KL gate (`0.01014` prefill / `0.01138` decode) until keeping the per-image aligner projection restored it (`0.00159` / `0.00125`, **PASS**). `#49099` + per-image aligner + rounded `SiluAndMul` (`stack_rounded.patch`, `9bc100238d`) passed KL and cut `4×512² c4` median TTFT from **387.5 → 265.6 ms (-31.5%)**.

Before opening the DeepSeek-V4.1 tower PR from this branch, run the KL gate + MMMU-Pro on the BF16 CUDA norms, DeepGEMM fused linears, and packed aligner so you decide explicitly whether to keep them as-is or preserve FP32 reduction order / per-image projection.

---

## Upstream PR overlap (checked 2026-12-27)

None of the overlapping open PRs in `sgl-project/sglang` have a human `APPROVED` review or `auto_merge` enabled:

| Feature on this branch | Open upstream PR(s) | Status (2026-12-27) |
|---|---|---|
| DeepSeek-V4.1 EPD (+ DSV4.1 shard filter) | [#61439](https://github.com/sgl-project/sglang/pull/61439) (2026-12-25), [#61213](https://github.com/sgl-project/sglang/pull/61213) (2026-12-24), [#51492](https://github.com/sgl-project/sglang/pull/51492) (2026-11-19), [#43856](https://github.com/sgl-project/sglang/pull/43856) (2026-10-12) | `#61439`: `BBuf` ran `/tag-and-rerun-ci` Dec 27 (no review yet). The other three are `dirty` (`#51492` has `CHANGES_REQUESTED`). |
| DeepSeek-V4.1 ViT packing & RoPE | [#49099](https://github.com/sgl-project/sglang/pull/49099) (2026-11-07), [#60137](https://github.com/sgl-project/sglang/pull/60137) (2026-12-21), [#49351](https://github.com/sgl-project/sglang/pull/49351) (2026-11-09), [#44451](https://github.com/sgl-project/sglang/pull/44451) (2026-10-15) | Zero human code reviews (`#49099` and `#60137` are `dirty`). |
| Deferred / exact GPU image resize | [#61927](https://github.com/sgl-project/sglang/pull/61927) (2026-12-26) | Zero human reviews yet (does not include nvImageCodec EXIF/copy/dep or OpenCV PNG decode). |
| TP=1 encoder batch overlap | [#59040](https://github.com/sgl-project/sglang/pull/59040) (2026-12-17), [#59041](https://github.com/sgl-project/sglang/pull/59041) (2026-12-17) | `#59040` has 1 inline review comment (`wutaosang`, Dec 17); **TP=1 only** (does not cover TP>1 overlap). |
| DeepSeek-V4.1 span packing (processor side) | [#61359](https://github.com/sgl-project/sglang/pull/61359) (2026-12-25) | `BBuf` ran `/tag-and-rerun-ci` Dec 27 (no review yet). |
| Qwen3.5 `--language-model-only` | [#59609](https://github.com/sgl-project/sglang/pull/59609) (2026-12-19) | Partial overlap with `encoder_split`; zero human reviews. |
| **Unique to this branch** | — | `encoder/load_balancer.py` balancing/failover, DP in-flight-pixel dispatch, per-image receiver cache, unified `encoder_split` (7 VLMs), direct FA4 `flash_attn_varlen_fwd`, `VisionAttention` `cu_seqlens` fix, DeepGEMM fused ViT linears, nvImageCodec EXIF/copy/dep, OpenCV RGB PNG decode, Mooncake per-batch event wait, `--mm-process-config` parity/check, GLM-5.3 TP vision replication, Qwen3.5 PD decode paging. |

Already merged on `main` (and dropped during the Dec 22 rebase): `#59812` (Kimi-K3 shared vision attention), `#59854` (fused NeoX ViT RoPE in Triton), `#59333` (PD decode skips vision tower), `#55746`, `#59791`, `#58838`.

---

## Known caveats & test status

- **CPU unit tests passed after the Dec 22 rebase** (GPUs hidden): attention `163 passed`; stack `409 passed` (2 skipped) + `501 passed` (server args / overrides); pipeline `324 passed` (1 skipped) + `928 passed` (same 5 failures / 2 missing-Rust errors as `main`) + `865 passed` (model loader / server args / overrides). `pre-commit` clean.
- **DeepGEMM fused linears need an unpublished wheel.** The pinned `sgl-deep-gemm` wheel has no `deep_gemm.experimental`, so those kernels are inactive unless you bump the wheel. Leave that commit out of the PR unless bumping the wheel.
- **Kimi K3 / K3.1** were only validated with vision shards (tower parity, unit tests, cold `--encoder-only` shard load), not full E2E serving.
- **Host load varied** across the pre-rebase runs (load 50–300 on 240 cores for some serving jobs vs. 8–16 for others); GPU 3 was excluded (stuck at 1095 MHz base clock).
- **One upstream P/D bug remains unfixed:** Qwen3.8 P/D decode reads stale data in its first full-attention layer for the 2nd+ request (history-dependent; separate from EPD).

## Before opening upstream PRs

1. Run the GPU unit tests on `rebased/vision-encoder-pipeline-20261222`:
   - `test_flash_attention_4.py -k varlen_fwd`
   - `test_deepseek_v41_vit_fused.py`
   - `test_deepseek_v41_gpu_preprocess.py`
   - `test_deepgemm_fused_linear.py` (only if testing with a fork DeepGEMM wheel)
2. Re-benchmark the DeepSeek-V4.1 tower against current `main` (post-`#59854`) and run the multimodal KL gate + MMMU-Pro on the CUDA norms / packed aligner.
3. Run one E2E EPD parity + failover smoke check (DeepSeek-V4.1 and Qwen3.8).
4. Decide whether to carry `qwen4` EPD (`2895e697` on `epd-deepinfer-align`) or GLM-5.3 fused qk-norm (`3199dd3e` on `v41-epd-fixes`).

## Suggested PR split order

1. **DeepSeek-V4.1 tower + `VisionAttention` fixes** (`cu_seqlens` bug, direct FA4 call, packing/aligner/norms — minus DeepGEMM fused linears unless bumping the wheel)
2. **Qwen3.5 PD decode paging fix** (tiny, standalone)
3. **EPD stack** (DeepSeek-V4.1 EPD, load balancer/failover, DP in-flight-pixel dispatch, per-image cache, health/consensus fixes)
4. **GPU preprocessing & async encoder overlap** (nvImageCodec + EXIF, bit-exact GPU resize, OpenCV PNG, TP>1/global-cache overlap, Mooncake event wait, GLM-5.3 TP tower replication, `--mm-process-config` checks)
5. **Unified `encoder_split` role loading** (7 VLMs + language-only image rejection)
