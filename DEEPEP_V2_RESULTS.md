# DeepEP 2.6 `EPBuffer` integration (`deepep_v2`): validation results

Temporary file for review. Delete before merging.

## 1. Branch summary

- **Branch:** `bzhng-development/sglang` @ `brayden/deepep26-epbuffer`
- **Base commit:** `494ac2d62ddb934f11500c64f131c825eb02d127`
- **Code head:** `6f83cdae8fcdc0b247769935b43eab7869f7474d` (7 commits, 22 files changed, `+440 / -1149`)
- **Hardware:** SM10X only (8× B300)

| # | SHA | Commit |
|---|---|---|
| 1 | `8778b1a07a` | Use upstream DeepEP 2.6 EPBuffer and contiguous prefix-sum DeepGEMM for deepep_v2 |
| 2 | `83882875b2` | Dispatch native Flash FP4 experts with checkpoint activation granularity and use NVLink-only direct mode |
| 3 | `dbfd1ff12e` | Validate FP4 activation groups and cover both supported wire formats |
| 4 | `d439ac8e28` | Preserve symbolic token count checks in compiled biased routers |
| 5 | `42672a0507` | Apply Flash vision routing bias before DeepEP v2 dispatch |
| 6 | `aff81e2141` | Allow CUDA DeepEP v2 when initializing vision-capable V4.1 checkpoints |
| 7 | `6f83cdae8f` | Clean up DeepEP v2 style and test churn |

GPU smoke, eval, and KL runs were executed on `aff81e2141`. Commit `6f83cdae8f` is a style- and test-only cleanup verified with the CPU unit suite (`94 passed, 28 subtests passed`) and diff audit.

## 2. Environment and launch commands

- **Container:** `sglang-brayden-side-development`
- **Versions:** PyTorch `2.15.0+cu134`, `deep_ep` `2.6.0`, `sgl-eval` `0.1.3` (`ns_commit_sha` `645cf567ff08c0ae9cc3fc8e1edbb975b3067816`)
- **Model:** `DeepSeek-V4.1-Flash-1017` (`1bae0e1088993b9b82de08f59de5be5a34e42170`)
- **Common env:** `NCCL_CUMEM_ENABLE=1`, `SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024`, `SGLANG_RUST_BUILD_MODE=never`, `HF_HUB_OFFLINE=1`

**TP8 baseline (`494ac2d62d`):**
```bash
python -m sglang.launch_server \
  --model-path "$MODEL" --trust-remote-code \
  --host 127.0.0.1 --port 31786 --tp-size 8 \
  --chunked-prefill-size 1024 \
  --decode-log-interval 10 --max-prefill-tokens 1024 \
  --max-running-requests 64 --context-length 16384 \
  --cuda-graph-max-bs-decode 8 --mem-fraction-static 0.75
```

**DP8/EP8 MegaMoE baseline (`494ac2d62d`):**
```bash
python -m sglang.launch_server \
  --model-path "$MODEL" --trust-remote-code \
  --host 127.0.0.1 --port 31788 --tp-size 8 \
  --attn-dp-size 8 --ep-size 8 --moe-a2a-backend megamoe \
  --disable-shared-experts-fusion --chunked-prefill-size 8192 \
  --decode-log-interval 10 --max-prefill-tokens 1024 \
  --max-running-requests 64 --context-length 16384 \
  --cuda-graph-max-bs-decode 8 --mem-fraction-static 0.75
```

**DP8/EP8 DeepEP v2 direct + DeepGEMM (`aff81e2141`):**
```bash
python -m sglang.launch_server \
  --model-path "$MODEL" --trust-remote-code \
  --host 127.0.0.1 --port 31787 --tp-size 8 \
  --attn-dp-size 8 --ep-size 8 --moe-a2a-backend deepep_v2 \
  --deepep-v2-mode direct --moe-runner-backend deep_gemm \
  --disable-shared-experts-fusion --chunked-prefill-size 8192 \
  --decode-log-interval 10 --max-prefill-tokens 1024 \
  --max-running-requests 64 --context-length 16384 \
  --cuda-graph-max-bs-decode 8 --mem-fraction-static 0.75
```
(The 8-GPU arithmetic smoke in `flash-1797206980` used `--context-length 8192` and `--port 31786`.)

## 3. Unit, kernel, and smoke checks

| Check | Scope | Result | Source |
|---|---|---|---|
| CPU unit suite (`6f83cdae8f`) | DeepEP v2 lifecycle, expanded layout, wire dtype, runner guard, topk routing, V4 shared-expert fusion | PASS (`94 passed, 28 subtests passed`) | `/home/brayden/relay-plans/1797049810.110389-style.md` |
| DeepEP 2.6 `EPBuffer` 2-GPU check | 2 ranks, 2/16 experts, 64 tokens, hidden 7168, `use_fp8_dispatch=1` | PASS | `/sgl-workspace/deepep-2.6/check.log` |
| Contiguous prefix-sum MXFP4 DeepGEMM | 1 GPU, 3 experts, `H=5120`, `I=2304`, `activation_scale_block_size=32` | PASS | `/sgl-workspace/deepep-2.6/expert.log` |
| 2-GPU MXFP8/MXFP4 roundtrip | 2 GPUs, `E=8`, `H=5120`, `I=2304`, NVLink-only direct mode | PASS (`0 PASS`, `1 PASS`) | `/sgl-workspace/deepep-2.6/roundtrip.log` |
| 8-GPU Flash-1017 DEP8 serve smoke (job `6473`) | `EPBuffer` init (`world_size=8`, `hidden_size=5120`, `num_topk=6`, `use_fp8_dispatch=True`, `allow_hybrid_mode=False`, `65011712` bytes), CUDA graph capture `bs=[1, 2, 4, 8]` (~7.2 s), 16 arithmetic prompts | PASS (`16/16` correct) | `/sgl-workspace/deepep-2.6/flash-1797206980/run.log` |

## 4. Accuracy evaluations (GSM8K and MMMU-Pro)

Evaluated with `sgl-eval` (`temperature=0`, `max_tokens=8192`, `num_threads=32`, `--no-thinking`, `seed=7`). One-sided eval gate fails only when a drop exceeds both `1.50pp` and `1 SE`.

| Benchmark | Split | TP8 base (`494ac2d62d`) | DEP8 `deepep_v2` (`aff81e2141`) | Diff | SE | Fail bar | Err / Trunc (base / dep8) | Verdict | Source |
|---|---|---|---|---|---|---|---|---|---|
| GSM8K | Initial 200q (job `6475`) | 197/200 (98.50%) | 192/200 (96.00%) | -2.50pp | 1.63pp | 1.63pp | 0.0% / 0.0%, 0.0% / 0.0% | FAIL (200q sample) | `gates-1797212870` |
| GSM8K | Extra 1,119q (job `6478`) | 1078/1119 (96.34%) | 1077/1119 (96.25%) | -0.09pp | 0.80pp | 1.50pp | 0.0% / 0.0%, 0.0% / 0.0% | PASS | `extend-1797223470` |
| **GSM8K** | **Full 1,319q (combined)** | **1275/1319 (96.66%)** | **1269/1319 (96.21%)** | **-0.45pp** | **0.72pp** | **1.50pp** | **0.0% / 0.0%, 0.0% / 0.0%** | **PASS** | `gates-1797212870` + `extend-1797223470` |
| **MMMU-Pro** | **200q (job `6475`)** | **140/200 (70.00%)** | **147/200 (73.50%)** | **+3.50pp** | **4.50pp** | **4.50pp** | **0.0% / 0.0%, 2.0% / 2.5%** | **PASS** | `gates-1797212870` |

## 5. Logit / KL parity gates (`llm-parity-kl`)

Text uses 16 short prompts (`win=512`, 8,192 prefill positions, `topk=50`); image uses 8 short prompts (`win=512`, 4,096 prefill positions, `topk=50`). Both runs failed all 7 text metrics and all 7 image metrics against the noise-floor gate.

### 5.1 DEP8 `deepep_v2` vs TP8 baseline (`gates-1797212870`, job `6475`)

| Suite | Phase | Metric | Noise floor | DEP8 `deepep_v2` | Limit | Gate |
|---|---|---|---:|---:|---:|---|
| Text (16p) | Prefill | `fwd_mean` | 0.00350 | 0.01433 | 0.00850 | FAIL |
| Text (16p) | Prefill | `jsd_mean` | 0.00086 | 0.00341 | 0.00286 | FAIL |
| Text (16p) | Prefill | `top1_diff` | 1.82% | 3.58% | 3.32% | FAIL |
| Text (16p) | Decode TF | `fwd_mean` | 0.00481 | 0.02692 | 0.00981 | FAIL |
| Text (16p) | Decode TF | `fwd_p99` | 0.06523 | 0.34736 | 0.08806 | FAIL |
| Text (16p) | Decode TF | `jsd_mean` | 0.00119 | 0.00661 | 0.00319 | FAIL |
| Text (16p) | Decode TF | `top1_diff` | 2.44% | 5.96% | 3.94% | FAIL |
| Image (8p) | Prefill | `fwd_mean` | 0.00336 | 0.04860 | 0.00836 | FAIL |
| Image (8p) | Prefill | `jsd_mean` | 0.00082 | 0.00841 | 0.00282 | FAIL |
| Image (8p) | Prefill | `top1_diff` | 1.37% | 4.41% | 2.87% | FAIL |
| Image (8p) | Decode TF | `fwd_mean` | 0.00200 | 0.01461 | 0.00700 | FAIL |
| Image (8p) | Decode TF | `fwd_p99` | 0.03183 | 0.18698 | 0.05183 | FAIL |
| Image (8p) | Decode TF | `jsd_mean` | 0.00050 | 0.00353 | 0.00250 | FAIL |
| Image (8p) | Decode TF | `top1_diff` | 1.76% | 4.30% | 3.26% | FAIL |

### 5.2 Matched DP8/EP8 `deepep_v2` vs DP8/EP8 MegaMoE (`mega-kl-1797235051`, job `6488`)

| Suite | Phase | Metric | Noise floor | DEP8 `deepep_v2` | Limit | Gate |
|---|---|---|---:|---:|---:|---|
| Text (16p) | Prefill | `fwd_mean` | 0.00409 | 0.01408 | 0.00909 | FAIL |
| Text (16p) | Prefill | `jsd_mean` | 0.00101 | 0.00340 | 0.00301 | FAIL |
| Text (16p) | Prefill | `top1_diff` | 2.10% | 3.67% | 3.60% | FAIL |
| Text (16p) | Decode TF | `fwd_mean` | 0.00622 | 0.02485 | 0.01122 | FAIL |
| Text (16p) | Decode TF | `fwd_p99` | 0.09539 | 0.39901 | 0.12878 | FAIL |
| Text (16p) | Decode TF | `jsd_mean` | 0.00154 | 0.00614 | 0.00354 | FAIL |
| Text (16p) | Decode TF | `top1_diff` | 3.03% | 5.37% | 4.53% | FAIL |
| Image (8p) | Prefill | `fwd_mean` | 0.00429 | 0.02461 | 0.00929 | FAIL |
| Image (8p) | Prefill | `jsd_mean` | 0.00105 | 0.00498 | 0.00305 | FAIL |
| Image (8p) | Prefill | `top1_diff` | 1.42% | 3.24% | 2.92% | FAIL |
| Image (8p) | Decode TF | `fwd_mean` | 0.00280 | 0.02333 | 0.00780 | FAIL |
| Image (8p) | Decode TF | `fwd_p99` | 0.03894 | 0.26518 | 0.05894 | FAIL |
| Image (8p) | Decode TF | `jsd_mean` | 0.00068 | 0.00550 | 0.00268 | FAIL |
| Image (8p) | Decode TF | `top1_diff` | 0.78% | 4.49% | 2.28% | FAIL |

**Waiver status:** Accepted for this fork branch on 2026-12-14 (with full 1,319-question GSM8K and 200-question MMMU-Pro passing).

## 6. Open / not yet run

- **Serving performance:** No AgentX replay A/B benchmark (E2E-normalized interactivity p90 and tokens/GPU-s) has been run yet on `brayden/deepep26-epbuffer`.
- **Style-only review record:** `style-only: 10/11 applied + 1 comment restored @ /home/brayden/relay-plans/1797049810.110389-style.md` (`6f83cdae8f`).
