# SGLang TMA experiment for a two-way sharded BF16 projection

One standalone SM103 kernel, `ordered_bf16_gemm`, on a snapshot of the Glimmer BF16 work. Serving does not call it. Current code, recipes and results are on [`glimmer/zero-kl-work`](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md).

## Kernel

| Property | Value |
| --- | --- |
| Target | MLP down projection at TP 2, small decode batches |
| Shapes | M = 1 to 8 rows, N = 3,328, K = 19,968 |
| Dtype | BF16 inputs and output, FP32 accumulation |
| Accumulation | One K reduction per thread block, compared with FlashInfer `mm_bf16(batch_invariant=True)` |
| K loads | TMA, 13 adjacent tiles |
| Architecture | SM103 (B300) only |

The goal was a faster drop-in replacement for the FlashInfer kernel at these shapes, with the same output bits.

## Result

This times a single GPU projection with the local shape for two-way tensor parallelism. It excludes communication and the rest of the model. The first attempt (10244) failed on import despite the scheduler reporting success. The earlier measurement (10255) checked eight random shapes. The stricter command below also checks reordered inputs, repeatability, nonfinite output and exact basis vectors across K tile boundaries.

Job 10620 used FlashInfer `220e7eb0f7`. All eight row counts passed the output, ordering, repeat and basis checks. The table shows median times in microseconds on one B300.

| Rows | FlashInfer | Ordered |
| ---: | ---: | ---: |
| 1 | 28.99 | 24.84 |
| 2 | 28.55 | 24.95 |
| 3 | 28.58 | 24.94 |
| 4 | 28.07 | 24.82 |
| 5 | 28.14 | 25.08 |
| 6 | 28.15 | 24.92 |
| 7 | 28.17 | 24.97 |
| 8 | 28.15 | 25.04 |

## Reproduce the comparison

Use one B300 with the serving environment and FlashInfer setup in sections 1–2 of the [SGLang recipe](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md). Keep the serving checkout intact. This experiment uses a separate directory and creates a new check script. CUDA event times are medians over five repeats of 300 calls per kernel.

```bash setup
set -euo pipefail
export REPRO=${REPRO:-/repro}
export P=/opt/sglang/bin/python3
mkdir -p "$REPRO"
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/sglang.git "$REPRO/tma"
git -C "$REPRO/tma" checkout --detach e04534ba28c79da314bae063bbeed97be2a20722
( set -o noclobber
cat > "$REPRO/check.py" <<'PY'
"""Small TP2 projection check. Only the timing section uses CUDA events."""
import math
import statistics

import torch


def check(got, expected, rows):
    for value in (expected, got):
        if (value.shape != (rows, 3328) or value.dtype != torch.bfloat16
                or value.device != expected.device or not torch.isfinite(value).all()):
            raise ValueError(f"invalid projection for M={rows}")
    different = (got.view(torch.int16) != expected.view(torch.int16)).count_nonzero().item()
    if different:
        raise ValueError(f"M={rows} differs in {different} outputs")


def time_us(fn, count=300):
    samples = []
    for _ in range(5):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(count):
            fn()
        stop.record()
        stop.synchronize()
        elapsed = start.elapsed_time(stop) * 1000 / count
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("invalid CUDA event time")
        samples.append(elapsed)
    return statistics.median(samples)


def main():
    from flashinfer import mm_bf16
    from sglang.kernels.ops.gemm.ordered_bf16_gemm import ordered_bf16_gemm

    torch.manual_seed(0)
    w = torch.randn(3328, 19968, dtype=torch.bfloat16, device="cuda")
    for rows in range(1, 9):
        x = torch.randn(rows, 19968, dtype=torch.bfloat16, device="cuda")

        def reference():
            return mm_bf16(x, w.t(), backend="auto", batch_invariant=True)

        def ordered():
            return ordered_bf16_gemm(x, w)

        want = reference()
        check(ordered(), want, rows)
        check(ordered_bf16_gemm(x.flip(0), w), want.flip(0), rows)
        time_us(ordered, 50)
        time_us(reference, 50)
        baseline, candidate = time_us(reference), time_us(ordered)
        check(ordered(), want, rows)
        print(rows, "identical", f"flashinfer {baseline:.2f} us, ordered {candidate:.2f} us", flush=True)

    # Exact basis vectors probe tile, group and final column boundaries.
    columns = [0, 63, 64, 831, 832, 1663, 19136, 19967]
    basis = torch.zeros_like(x)
    basis[range(8), columns] = 1
    check(ordered_bf16_gemm(basis, w), w[:, columns].T.contiguous(), 8)
    print("PASSED 8 shapes, permutations, repeat and basis", flush=True)


if __name__ == "__main__":
    main()
PY
)
```

```bash test
set -euo pipefail
export PYTHONPATH="$REPRO/flashinfer-site:$REPRO/tma/python"
"$P" "$REPRO/check.py"
```
