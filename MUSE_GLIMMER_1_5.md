# SGLang experiment: TMA-based batch-invariant BF16 GEMM for TP 2 decode

One standalone SM103 kernel, `ordered_bf16_gemm`, on a snapshot of the Glimmer BF16 work. Serving does not call it. Current code, recipes and results are on [`glimmer/zero-kl-work`](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md). There is no PR for this branch.

## Kernel

| Property | Value |
| --- | --- |
| Target | MLP down projection at TP 2, small decode batches |
| Shapes | M = 1 to 8 rows, N = 3,328, K = 19,968 |
| Dtype | BF16 inputs and output, FP32 accumulation |
| Accumulation | Same order over K as FlashInfer `mm_bf16(batch_invariant=True)`, one K fold per CTA |
| K loads | TMA, 13 adjacent tiles |
| Architecture | SM103 (B300) only |

The goal was a faster drop-in replacement for the FlashInfer kernel at these shapes, with the same output bits.

## Result

On B300 the output is bit-identical to FlashInfer for every M from 1 to 8, on random inputs. Median time per call:

| M | FlashInfer `mm_bf16`, µs | `ordered_bf16_gemm`, µs |
| ---: | ---: | ---: |
| 1 | 29.1 | 24.9 |
| 4 | 28.1 | 24.9 |
| 8 | 28.2 | 25.1 |

That is about 11% to 14% less time per call. The kernel has not been tried inside serving, so there is no end-to-end number.

## Check against FlashInfer

Use the image and sections 1 and 2 of the recipe on `glimmer/zero-kl-work`, then check out this branch:

```bash
git -C "$REPRO/sglang" fetch origin glimmer/tma-experiment
git -C "$REPRO/sglang" checkout --detach e04534ba28c79da314bae063bbeed97be2a20722
PYTHONPATH="$REPRO/sglang/python" "$P" - <<'PY'
import torch
from flashinfer import mm_bf16
from sglang.kernels.ops.gemm.ordered_bf16_gemm import ordered_bf16_gemm

torch.manual_seed(0)
w = torch.randn(3328, 19968, dtype=torch.bfloat16, device="cuda")
for rows in range(1, 9):
    x = torch.randn(rows, 19968, dtype=torch.bfloat16, device="cuda")
    want = mm_bf16(x, w.t(), backend="auto", batch_invariant=True)
    print(rows, "identical" if torch.equal(ordered_bf16_gemm(x, w), want) else "DIFFERENT")
PY
```
