# Muse Glimmer 1.5 on SGLang: BF16, NVFP4 and MXFP8

Batch-invariant serving of `meta-models/Muse-Glimmer-1.5-30B` on B300 with zero KL against the Megatron trainer. `bf16` serves the checkpoint as is. `nvfp4` and `mxfp8` quantize the BF16 weights at load, so RL can keep syncing BF16 weights. There is no PR or issue for this work yet.

**Status, 31 December 2026:** the setup, serve, check, benchmark and trainer scoring commands ran as written on the 31 December nightly. The setup ran on the previous commit of this branch. The commits since then change no compiled code.

**Pipeline:** BF16 weights → NVFP4 or MXFP8 packing at load → batch-invariant FlashInfer GEMMs, FlashAttention-4 and, for an NVFP4 KV cache, FlashInfer attention on the global layers → FP32 log-softmax → replay in Miles.

| Repository | Branch | Role |
| --- | --- | --- |
| SGLang | [`glimmer/zero-kl-work`](https://github.com/bzhng-development/sglang/tree/glimmer/zero-kl-work) | This file and the serving code |
| FlashInfer | [`glimmer/zero-kl-work`](https://github.com/bzhng-development/flashinfer/tree/glimmer/zero-kl-work) | Per-token `alpha` for batch-invariant `mm_fp4` and FP32 output for `mm_mxfp8` |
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
- **NVFP4 KV cache:** the 13 global layers store packed E2M1 K and V with one E4M3 scale per 16 elements and a global scale of 1.0. FlashInfer's batch-invariant paged attention reads the packed cache in place. Q and the output stay in BF16, and nothing is converted back to BF16 first. The 39 sliding-window layers keep BF16 KV and FlashAttention-4.

## Results

One host with B300 SXM6 GPUs. Batch invariance, trainer KL, speed and the reworded OSWorld-G set were measured on the image in section 1. ScreenSpot-V2, the original OSWorld-G set and the 264-position BF16 replay were measured on the 15 December nightly with FlashInfer 0.7.7. In the batch-invariance check, both images give bit-identical log-probabilities for all three recipes.

### Batch invariance and KL

Every check compares FP32 log-probabilities over the full 202,048-token vocabulary, bit for bit. Identical bits give a KL divergence of exactly 0. Requests run alone, in a mixed batch and in reverse order. The mix has the base model and five BF16 LoRA adapters (rank 8 to 128) with text and image prompts, using decode CUDA graphs.

| Check | `bf16` | `nvfp4` | `mxfp8` |
| --- | --- | --- | --- |
| Batch invariance: alone vs batched vs reversed | KL 0, 144 positions | KL 0, 144 positions | KL 0, 144 positions |
| Batch invariance with `KV=fp8_e4m3` | | KL 0, 144 positions | KL 0, 144 positions |
| Batch invariance with `KV=fp4_e4m3_block16` | KL 0, 144 positions | KL 0, 144 positions | |
| SGLang rollout vs Miles trainer, same recipe | KL 0, 264 sampled positions | KL 0, 36 positions | KL 0, 36 positions |
| SGLang rollout vs Miles trainer, both with NVFP4 KV | KL 0, 36 positions | KL 0, 36 positions | |
| SGLang rollout vs BF16 trainer (control) | | Max KL 0.0946 | Max KL 0.0086 |

The control shows what the KL would be if the trainer ignored the rollout's quantization. TP 2 gives the same bits as TP 1 on this image. TP 4 and 8 matched on earlier commits.

### Speed and memory

One GPU, 1,024 output tokens, commands from section 6. End-to-end latency in seconds, median over three requests per concurrent slot. Every input token is prefilled.

| Input tokens | Concurrency | `bf16` | `nvfp4` | `mxfp8` | `nvfp4` speedup | `mxfp8` speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 10.90 | 7.08 | 7.84 | 1.54x | 1.39x |
| 2,048 | 8 | 11.35 | 7.36 | 8.34 | 1.54x | 1.36x |
| 8,192 | 1 | 11.69 | 7.75 | 8.56 | 1.51x | 1.36x |
| 8,192 | 8 | 13.98 | 8.95 | 10.16 | 1.56x | 1.38x |

Median time to first token (TTFT) and time per output token (TPOT), in milliseconds:

| Input tokens | Concurrency | `bf16` TTFT / TPOT | `nvfp4` TTFT / TPOT | `mxfp8` TTFT / TPOT |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 81 / 10.57 | 42 / 6.88 | 50 / 7.62 |
| 2,048 | 8 | 686 / 10.42 | 328 / 6.86 | 407 / 7.74 |
| 8,192 | 1 | 342 / 11.09 | 172 / 7.40 | 213 / 8.14 |
| 8,192 | 8 | 1742 / 11.97 | 870 / 7.90 | 1066 / 8.89 |

Cost of batch invariance and effect of a quantized KV cache, as end-to-end latency in seconds:

| Input tokens | Concurrency | `bf16`, batch invariant | `bf16`, `BI=0` | `nvfp4`, FP8 KV | `nvfp4`, NVFP4 KV | `mxfp8`, FP8 KV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1 | 10.90 | 9.48 | 7.20 | 7.55 | 7.81 |
| 2,048 | 8 | 11.35 | 10.81 | 7.50 | 7.91 | 8.23 |
| 8,192 | 1 | 11.69 | 9.76 | 7.84 | 7.71 | 8.48 |
| 8,192 | 8 | 13.98 | 12.96 | 9.04 | 9.15 | 10.05 |

- Batch invariance adds 5% to 20% to `bf16` latency on these workloads. The cost is highest at concurrency 1.
- FP8 KV saves memory and changes latency by less than 2.5%.
- At these short lengths NVFP4 KV is between 1% faster and 8% slower than BF16 KV with `nvfp4` weights. The gain comes at long context, shown in the next section.
- GPU memory after startup with a 131,072-token KV pool: 63.6 GiB for `bf16`, 34.7 GiB for `nvfp4` and 39.1 GiB for `mxfp8`. With FP8 KV it is 31.8 GiB and 36.3 GiB.

### Long context

One GPU, 1,024 output tokens, batch invariant, every input token prefilled. Each cell is prefill time plus decode time in seconds, median of three runs.

| Input tokens | Concurrency | `bf16`, BF16 KV | `bf16`, FP8 KV | `bf16`, NVFP4 KV | `nvfp4`, BF16 KV | `nvfp4`, NVFP4 KV |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 1 | 0.33 + 11.39 | 0.33 + 11.56 | 0.35 + 12.03 | 0.17 + 7.62 | 0.18 + 7.99 |
| 65,536 | 1 | 3.07 + 16.35 | 2.97 + 16.32 | 3.37 + 11.87 | 1.68 + 12.45 | 1.95 + 7.76 |
| 131,072 | 1 | 6.82 + 22.02 | 6.40 + 21.79 | 8.01 + 12.26 | 4.05 + 18.11 | 5.09 + 8.05 |
| 65,536 | 4 | 12.34 + 16.23 | 11.91 + 16.19 | 13.56 + 12.19 | 6.78 + 12.42 | 7.80 + 8.51 |

- At 128K input, NVFP4 KV lowers prefill plus decode time by a factor of 1.42 with `bf16` weights and 1.69 with `nvfp4` weights. At 8K it is about 5% slower in this test.
- The decode gain comes with a different attention kernel. FlashAttention-4 does not split the KV range across blocks in batch-invariant mode, and FP8 KV on FlashAttention-4 is as slow as BF16 KV. FlashInfer's kernel is faster at decode and slower at prefill.

### Accuracy

Screen grounding with greedy decoding, one answer per question. Differences are paired against `bf16`. The ± is an approximate 95% interval clustered by screenshot.

| Benchmark | Questions | `bf16` | `nvfp4` | `mxfp8` | `nvfp4` − `bf16` | `mxfp8` − `bf16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ScreenSpot-V2 | 1,272 | 96.78% | 97.09% | 96.78% | +0.31 ± 0.82 | 0.00 ± 0.79 |
| OSWorld-G | 564 | 80.67% | 78.90% | 82.27% | −1.77 ± 2.53 | +1.60 ± 2.10 |
| OSWorld-G, reworded instructions | 564 | 83.69% | 80.85% | 83.33% | −2.84 ± 2.23 | −0.35 ± 2.03 |
| OSWorld-G, both wordings | 1,128 | | | | −2.30 ± 1.78 | +0.62 ± 1.44 |

The `nvfp4` drop on OSWorld-G is real but small. Both wordings use the same screenshots and targets, and together `nvfp4` is 2.3 points below `bf16`. `mxfp8` shows no drop. An FP8 KV cache makes no measurable difference: on the reworded set it scores 81.03% with `nvfp4` (+0.18 ± 2.39 against BF16 KV) and 83.51% with `mxfp8` (+0.18 ± 2.06). NVFP4 KV has not been run on this benchmark.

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

- FP8 KV is the native cache (`KV=fp8_e4m3`). NVFP4 KV is simulated here by quantizing and dequantizing K and V on the 13 global attention layers. The other layers stay BF16.
- 4-over-6 picks the better of two block scales per 16 elements by squared error. It does not help the KV cache. On the text MLP it lowers the `nvfp4` loss by 0.0018 ± 0.0012. It is an experiment and not an option of this branch.
- In this 4,096-token test the four KV formats do not differ measurably from each other.

The same comparison on 262,140 tokens in four chunks of 65,536. Each chunk joins several documents, so it tests ordinary text at depth and not long-range retrieval. The ± is a 95% interval over 4,096-token blocks.

| Weights and activations | KV cache | Compared with | Loss change | Perplexity change |
| --- | --- | --- | ---: | ---: |
| `bf16` | FP8 E4M3, all layers | `bf16`, BF16 KV | +0.0003 ± 0.0008 | +0.03% |
| `bf16` | NVFP4 (`KV=fp4_e4m3_block16`) | `bf16`, BF16 KV | +0.0018 ± 0.0007 | +0.18% |
| `nvfp4` | BF16 | `bf16`, BF16 KV | +0.0186 ± 0.0032 | +1.88% |
| `nvfp4` | NVFP4 (`KV=fp4_e4m3_block16`) | `nvfp4`, BF16 KV | +0.0024 ± 0.0011 | +0.24% |

- These NVFP4 KV rows use the packed cache. A simulated cache read by FlashAttention-4 gave +0.15% and +0.21%, with no growth at depth (+0.17% for tokens 32K to 64K with `bf16` weights).
- Perplexity can miss a loss in long agentic tasks. No agentic evaluation has been run with a quantized KV cache.
- KV size for one sequence, calculated from the layer layout. NVFP4 on the global layers with BF16 sliding-window layers is smaller than FP8 on every layer above about 14K tokens.

| Context | BF16 | FP8, all layers | NVFP4 global, BF16 sliding window |
| --- | ---: | ---: | ---: |
| 64K | 0.89 GiB | 0.44 GiB | 0.30 GiB |
| 128K | 1.70 GiB | 0.85 GiB | 0.53 GiB |
| 1M | 13.08 GiB | 6.54 GiB | 3.73 GiB |

## 1. Environment

| Component | Version |
| --- | --- |
| Docker image | `lmsysorg/sglang-nightly:nightly-dev-20261231-53c6433b` |
| Image digest | `sha256:2ff0c969ca34577928e75e619ce97f2401ce2e5afe9620e487d8989375a6d785` |
| SGLang | `293225fdb51d53a1a654620c3695f6d5bb8319a1` |
| FlashInfer | `733c30240b630fc63d6d0beaca2eb9250a14863b`, based on v0.7.8.post1 |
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
git -C "$REPRO/sglang" checkout --detach 293225fdb51d53a1a654620c3695f6d5bb8319a1
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/flashinfer.git "$REPRO/flashinfer"
git -C "$REPRO/flashinfer" checkout --detach 733c30240b630fc63d6d0beaca2eb9250a14863b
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
| `KV` | `auto`, `fp8_e4m3`, `fp4_e4m3_block16` | KV cache dtype. `auto` is BF16. `fp8_e4m3` is a plain E4M3 cast without a scale. `fp4_e4m3_block16` is NVFP4 on the global layers and BF16 on the sliding-window layers, and needs `BI=1` for trainer KL |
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
if [ "$KV" = fp4_e4m3_block16 ]; then FLAGS+=(--kv-cache-dtype-skip-layers sliding_window); fi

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
| `bf16` | `auto` | 1 | `cac692956b892678a8e4313d92eb5a939b9234a6178f092012aaa852d078f05c` |
| `nvfp4` | `auto` | 1, 2 | `97d7f7f9d6dad62b7b077c1b51e8103ab85be96f3b72df8990e0b1e1cf19850a` |
| `mxfp8` | `auto` | 1 | `be8960865ef14e66b67d4457e9f5e6a2b18cb1512e71f3de7690e9e7c40bb28a` |
| `nvfp4` | `fp8_e4m3` | 1 | `a5163eee26767ccab56feaa99a058bcda53cc765148e4a4a6a820780e30db64f` |
| `bf16` | `fp4_e4m3_block16` | 1 | `1203248de3523b3cc46b535c0acd174945f30860de2d41e323996908637f5ffe` |
| `nvfp4` | `fp4_e4m3_block16` | 1 | `fcd581326c370c2be5acff36a8e7fe66d0d0e4ff554c5f7b6078d3555c0733aa` |
| `mxfp8` | `fp8_e4m3` | 1 | `90dcc6d5fc482ee0330938a64962a5c7b76907aa72ec724780cc2b32de444f44` |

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
- The recipes use a BF16 KV cache by default. FP8 and NVFP4 KV are tested on one GPU. The trainer matches BF16 and NVFP4 KV and has no FP8 KV forward.
- The NVFP4 KV cache needs `--disable-prefill-cuda-graph` and does not support speculative decoding.
- The grounding harness is not part of this branch. OSWorld-G and ScreenSpot-V2 are public datasets.
- `nvfp4` here quantizes the BF16 checkpoint. The pre-quantized NVFP4 release uses the normal ModelOpt loader and is outside these results.
