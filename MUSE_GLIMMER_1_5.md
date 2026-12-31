# Muse Glimmer 1.5 rollouts on SGLang: BF16, online NVFP4 and online MXFP8

Serve the BF16 checkpoint `meta-models/Muse-Glimmer-1.5-30B` on one B300 host, with scores that do not depend on batching, GPU count or decode graphs, and that match the Megatron trainer bit for bit. The low-precision recipes quantize the BF16 weights while loading. No pre-quantized checkpoint is involved. There is no PR or issue for this work yet.

**Status, 31 December 2026:** the installation steps below were run from scratch in a clean container. The GPU commands are written from the verified test setup, and a run of the exact text is queued.

**Pipeline:** BF16 weights → optional NVFP4 or MXFP8 packing at load → batch-invariant FlashInfer matrix multiplies → FP32 log probabilities → replay in Miles.

| Repository | Branch | Role |
| --- | --- | --- |
| SGLang | [`glimmer/zero-kl-work`](https://github.com/bzhng-development/sglang/tree/glimmer/zero-kl-work) | This file and the serving code |
| FlashInfer | [`glimmer/zero-kl-work`](https://github.com/bzhng-development/flashinfer/tree/glimmer/zero-kl-work) | Per-token `alpha` for batch-invariant `mm_fp4` and FP32 output for `mm_mxfp8` |
| Miles | [`glimmer/zero-kl-work`](https://github.com/bzhng-development/miles/tree/glimmer/zero-kl-work) | Trainer, including the matching NVFP4 and MXFP8 forward |
| Megatron-Bridge | [`glimmer/zero-kl-work`](https://github.com/bzhng-development/Megatron-Bridge/tree/glimmer/zero-kl-work) | Checkpoint conversion and decoder used by the trainer |
| Megatron-LM | [`glimmer/zero-kl-work`](https://github.com/bzhng-development/Megatron-LM/tree/glimmer/zero-kl-work) | The same model fixes for the copy that moved into Megatron-LM |
| SGLang experiment | [`glimmer/tma-experiment`](https://github.com/bzhng-development/sglang/tree/glimmer/tma-experiment) | One unused kernel, kept for reference |

## Recipes

| Recipe | Text MLP | Text attention, embedding, LM head | Vision | KV cache |
| --- | --- | --- | --- | --- |
| `bf16` | BF16 | BF16 | BF16 | BF16 |
| `online` | NVFP4 weights and activations | NVFP4 weights, BF16 activations | First MLP projection: NVFP4 weights, BF16 activations. Others: MXFP8 | BF16 |
| `mxfp8` | MXFP8 weights and activations | Attention: MXFP8. Embedding and LM head: BF16 | MXFP8 | BF16 |

NVFP4 activations use one global scale per token and one block scale per 16 elements. A scale per tensor would let one request change another request's rounding. Layers with NVFP4 weights and BF16 activations hold the rounded weights in BF16 and run the ordinary BF16 kernels.

## Results

All runs used B300 SXM6 GPUs in one host.

### Bit exactness

A check passes only when every FP32 score over the 202,048-token vocabulary has identical bits. Each run sends requests alone, in a mixed batch and in reverse order. The mix has the base model and five BF16 LoRA adapters of rank 8 to 128, with text and image prompts.

| Comparison | BF16 | `online` | `mxfp8` |
| --- | --- | --- | --- |
| Alone, batched and reversed | 0 differences | 0 differences | 0 differences |
| Decode CUDA graphs and eager | 0 differences | 0 differences | 0 differences |
| 1, 2, 4 and 8 GPUs | 0 differences | 0 differences on 1 and 2. On 4 and 8, 0 differences with the previous kernels and a rerun on this commit is queued | 0 differences on 1 and 2. On 4 and 8, 0 differences with the previous kernels and a rerun on this commit is queued |
| Scores compared per GPU count | 43,642,368 | 29,094,912 | 29,094,912 |
| Miles trainer on 1 GPU | 0 differences | 0 differences with the previous kernels, rerun on this commit queued | 0 differences |
| Miles trainer on 2, 4 and 8 GPUs | 0 differences | Not supported yet | Not supported yet |

BF16 also replayed 132 sampled training actions with zero differences in 53,340,672 scores at each of 1, 2, 4 and 8 GPUs.

### Speed and memory on one GPU

Median of seven timed runs on identical inputs, after three warmups. The BF16 column is the bit-exact path. Caches are cold.

| Workload | Input / output tokens | Requests | BF16, s | `online`, s | `mxfp8`, s | `online` vs BF16 | `mxfp8` vs BF16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode | 512 / 96 | 1 | 1.024 | 0.699 | 0.762 | 146% | 134% |
| Mixed adapters | 512 / 96 | 8 | 1.361 | 0.964 | 1.085 | 141% | 125% |
| Prefill | 2,048 / 8 | 8 | 0.919 | 0.507 | 0.617 | 181% | 149% |
| Screenshots | 2,048 / 8 | 8 | 1.199 | 0.816 | 0.958 | 147% | 125% |
| Agent | 2,048 / 64 | 8 | 1.886 | 1.306 | 1.499 | 144% | 126% |
| GPU memory with the same cache size, GiB | | | 67.0 | 38.1 | 42.7 | | |

### Cost of bit-exact BF16

Throughput of the bit-exact BF16 path relative to ordinary BF16 SGLang on the same workloads, measured on an earlier commit of this branch:

| Workload | 1 GPU, cold | 1 GPU, warm | 2 GPUs, cold | 2 GPUs, warm |
| --- | ---: | ---: | ---: | ---: |
| Decode, one request | 94.9% | 92.3% | 85.3% | 84.5% |
| Mixed adapters | 114.4% | 111.7% | 113.9% | 114.5% |
| Prefill | 97.3% | 105.0% | 93.2% | 100.6% |
| Screenshots | 86.9% | 97.0% | 86.1% | 103.0% |
| Agent | 96.5% | 108.8% | 94.2% | 101.7% |
| All five | 98.5% | 104.1% | 95.8% | 101.5% |

### Accuracy

Screen grounding, one greedy answer per question, the same questions in every column. Differences are paired. The half-width is an approximate 95% interval clustered by screenshot.

| Benchmark | Questions | BF16 | `online` | `mxfp8` | `online` − BF16 | `mxfp8` − BF16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ScreenSpot-V2 | 1,272 | 96.78% | 97.09% | 96.78% | +0.31 ± 0.82 | 0.00 ± 0.79 |
| OSWorld-G | 564 | 80.67% | 78.90% | 82.27% | −1.77 ± 2.53 | +1.60 ± 2.10 |

The `online` drop on OSWorld-G is inside its interval. 22 answers became correct and 32 became wrong. A second set of 564 questions with other wording is queued to check it.

## 1. Environment

| Component | Version |
| --- | --- |
| Docker image | `lmsysorg/sglang:nightly-dev-cu13-20261215-2e64d25d` |
| Image digest | `sha256:04b1f2ec123df7d081be35d6bc333cc01bf75668b47d7fd5029cd20c7b9dd2d1` |
| SGLang | `2693dc4bbd1241500262e2c0b9ec01db7d413ae9` |
| FlashInfer | `76d873c2f2f6e528a11679c5a1914b0a655d8a86`, based on v0.7.7 |
| Transformer Engine | 2.22.0, for the vision LayerNorm |
| Runtime | Python 3.12.16, Torch 2.15.0+cu134, CUDA 13.4, Triton 3.9.0, CuTe DSL 4.8.0, Transformers 5.19.0 |
| cuBLAS / NCCL / driver | 13.8.1.7 / 2.31.2 / 620.70.06 |
| Checkpoint revision | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` |

Run on the host:

```bash
export REPRO_HOST="$PWD/glimmer-repro"
mkdir -p "$REPRO_HOST"
export IMAGE='lmsysorg/sglang@sha256:04b1f2ec123df7d081be35d6bc333cc01bf75668b47d7fd5029cd20c7b9dd2d1'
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
git -C "$REPRO/sglang" checkout --detach 2693dc4bbd1241500262e2c0b9ec01db7d413ae9
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/flashinfer.git "$REPRO/flashinfer"
git -C "$REPRO/flashinfer" checkout --detach 76d873c2f2f6e528a11679c5a1914b0a655d8a86
git -C "$REPRO/flashinfer" submodule update --init --depth 1 3rdparty/cutlass 3rdparty/spdlog 3rdparty/cccl

# NO_PIP stops the build from calling uv inside uv, which waits on its own lock.
(cd "$REPRO/flashinfer" && FLASHINFER_BUILD_NO_PIP=1 FLASHINFER_BUILD_VERSION=0.7.7 \
  uv pip install --python "$P" --no-deps --no-build-isolation .)

# Build only the B300 architecture.
export CUDNN_PATH=/opt/sglang/lib/python3.12/site-packages/nvidia/cudnn
export CPLUS_INCLUDE_PATH="$CUDNN_PATH/include:/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/include"
NVTE_FRAMEWORK=pytorch NVTE_CUDA_ARCHS=103 CUDA_HOME=/usr/local/cuda MAX_JOBS=8 NVTE_BUILD_MAX_JOBS=8 \
  uv pip install --python "$P" --target "$REPRO/te" --no-deps --no-build-isolation \
  transformer-engine==2.22.0 transformer-engine-cu13==2.22.0 transformer-engine-torch==2.22.0
```

## 3. Checkpoint

```bash model
export MODEL="$REPRO/model"
hf download meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa --local-dir "$MODEL"
```

## 4. Serve

Set `RECIPE` to `bf16`, `online` or `mxfp8` and `TP` to 1, 2, 4 or 8. The first launch compiles kernels and takes several minutes.

```bash serve
export RECIPE=${RECIPE:-online} TP=${TP:-1}
export PYTHONPATH="$REPRO/te:$REPRO/sglang/python"
export SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS=1

OVERRIDE=$("$P" - <<'PY'
import json, os
args = {"glimmer_full_k_tp": int(os.environ["TP"]) > 1}
if os.environ["RECIPE"] != "bf16":
    args["glimmer_precision"] = os.environ["RECIPE"]
print(json.dumps(args))
PY
)
"$P" -m sglang.launch_server --model-path "$MODEL" --dtype bfloat16 --tp-size "$TP" \
  --rl-on-policy-target megatron --rl-on-policy-fp32-logprobs \
  --json-model-override-args "$OVERRIDE" \
  --attention-backend fa4 \
  --disable-prefill-cuda-graph --cuda-graph-bs-decode 1 2 4 6 8 12 16 \
  --max-running-requests 16 --max-total-tokens 32768 --context-length 8192 \
  --mem-fraction-static 0.64 --port 30000
```

`glimmer_full_k_tp` keeps the summation order of a multi-GPU run equal to one GPU. Leave it off for ordinary serving. The memory and token limits are the ones used for the measurements above and can be raised.

## 5. Check that batching does not change scores

Run this in a second shell in the same container, with `REPRO`, `P` and `RECIPE` set as above.

```bash check
"$P" - "http://127.0.0.1:30000" "$REPRO/rollout-$RECIPE.json" <<'PY'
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

Expected output is `batched identical`, `reversed identical` and a hash. The hash depends on the recipe and is the same for every `TP`.

The saved `rollout-*.json` files are the input to the trainer check in the [Miles branch](https://github.com/bzhng-development/miles/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md).

## 6. Benchmark

```bash bench
for C in 1 8; do
  "$P" -m sglang.benchmark.serving --backend sglang --port 30000 --model "$MODEL" \
    --dataset-name random-ids --random-input-len 1024 --random-output-len 256 --random-range-ratio 1 \
    --num-prompts $((C * 8)) --max-concurrency "$C" --warmup-requests "$C" --flush-cache \
    --output-file "$REPRO/bench-$RECIPE-$C.jsonl"
done
```

Reference numbers from these commands are pending. The speed table above uses a different, fixed set of requests.

## Limits

- One host only. Transfers between hosts are untested.
- The two-GPU BF16 path uses a small direct exchange between GPUs that needs B300 peer atomics. Other GPU counts use NCCL.
- A weight update for `online` or `mxfp8` must send every tensor. The packed layers do not keep their BF16 weights.
- LoRA adapters stay in BF16 in every recipe.
- The KV cache stays in BF16 in every recipe.
- The grounding harness is not part of this branch. OSWorld-G and ScreenSpot-V2 are public datasets.
- Checkpoints that ship already quantized use the normal ModelOpt loader and are outside these results.
