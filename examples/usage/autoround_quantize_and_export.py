#!/usr/bin/env python3
"""
Example: Quantize a model to INT8 with AutoRound and export it for SGLang

The model is exported in the compressed-tensors format, which SGLang detects
from the checkpoint:

  python autoround_quantize_and_export.py \
    --model-path meta-llama/Llama-3.2-1B-Instruct \
    --export-dir ./quantized_model

AutoRound writes the checkpoint to a subfolder of --export-dir named after the
model and scheme. The script prints the path to serve.

Requires AutoRound: pip install auto-round
"""

from __future__ import annotations

import argparse


def quantize_and_export_model(
    model_path: str,
    export_dir: str,
    scheme: str = "INT8",
    iters: int = 0,
) -> str:
    """
    Quantize a model with AutoRound and export it as compressed-tensors.

    Args:
        model_path: Path to the original model
        export_dir: Directory to export the quantized model
        scheme: AutoRound quantization scheme
        iters: Tuning iterations; 0 rounds to nearest without tuning

    Returns:
        The directory of the exported checkpoint
    """
    from auto_round import AutoRound

    autoround = AutoRound(
        model_path, scheme=scheme, iters=iters, low_cpu_mem_usage=False
    )
    _, checkpoint_dir = autoround.quantize_and_save(
        output_dir=export_dir, format="llm_compressor"
    )

    print(f"Quantized model exported to: {checkpoint_dir}")
    print(f"Serve it with: sglang serve --model-path {checkpoint_dir}")
    return checkpoint_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantize a model with AutoRound and export it for SGLang"
    )
    parser.add_argument(
        "--model-path", required=True, help="Path to the model to quantize"
    )
    parser.add_argument(
        "--export-dir", required=True, help="Directory to export the quantized model"
    )
    parser.add_argument("--scheme", default="INT8", help="AutoRound scheme")
    parser.add_argument(
        "--iters", type=int, default=0, help="Tuning iterations; 0 disables tuning"
    )
    args = parser.parse_args()
    quantize_and_export_model(
        model_path=args.model_path,
        export_dir=args.export_dir,
        scheme=args.scheme,
        iters=args.iters,
    )


if __name__ == "__main__":
    main()
