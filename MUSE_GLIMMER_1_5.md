# Unused BF16 kernel experiment for Muse Glimmer 1.5

This branch is a snapshot of the BF16 work with one extra kernel, `ordered_bf16_gemm`. Serving does not use it. Use [`glimmer/zero-kl-work`](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md) for the current code, recipes and results. There is no PR for this branch.

## What it is

The kernel multiplies 1 to 8 BF16 rows of width 19,968 by the 3,328 × 19,968 down projection that each GPU holds in a two-GPU run. It sums over K in the same order as the FlashInfer kernel that serving uses, one fold per thread block, and loads K through TMA in 13 adjacent tiles. It supports SM103 (B300) only.

## Result

Its correctness and speed have not been measured on a GPU yet. A first run is queued.

## Run it

Use the image and Sections 1 and 2 of the recipe on `glimmer/zero-kl-work`, with this branch checked out instead:

```bash
git -C "$REPRO/sglang" fetch origin glimmer/tma-experiment
git -C "$REPRO/sglang" checkout --detach e04534ba28c79da314bae063bbeed97be2a20722
PYTHONPATH="$REPRO/sglang/python" "$P" - <<'PY'
import torch
from flashinfer import mm_bf16
from sglang.kernels.ops.gemm import ordered_bf16_gemm

torch.manual_seed(0)
w = torch.randn(3328, 19968, dtype=torch.bfloat16, device="cuda")
for rows in range(1, 9):
    x = torch.randn(rows, 19968, dtype=torch.bfloat16, device="cuda")
    want = mm_bf16(x, w.t(), backend="auto", batch_invariant=True)
    print(rows, "identical" if torch.equal(ordered_bf16_gemm(x, w), want) else "DIFFERENT")
PY
```
