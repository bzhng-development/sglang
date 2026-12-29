#!/usr/bin/env python3
"""
Example: Quantize a model with NVIDIA ModelOpt and serve it with SGLang

`quantize` calibrates a Hugging Face model with ModelOpt and exports it.
`deploy` runs the exported model in an SGLang engine, which reads the
quantization method from the checkpoint.

Requires ModelOpt: pip install "nvidia-modelopt[hf]"
"""

from __future__ import annotations

import argparse

QUANT_CFGS = {
    "modelopt_fp8": "FP8_DEFAULT_CFG",
    "modelopt_fp4": "NVFP4_DEFAULT_CFG",
}


def quantize_and_export_model(
    model_path: str,
    export_dir: str,
    quantization_method: str = "modelopt_fp8",
    checkpoint_save_path: str | None = None,
    checkpoint_restore_path: str | None = None,
    device: str = "auto",
    calib_samples: int = 512,
    calib_batch_size: int = 36,
    trust_remote_code: bool = False,
) -> None:
    """
    Quantize a model with ModelOpt and export it in the Hugging Face format.

    Args:
        model_path: Path to the original model
        export_dir: Directory to export the quantized model
        quantization_method: Quantization method ("modelopt_fp8" or "modelopt_fp4")
        checkpoint_save_path: Optional path to save the calibrated ModelOpt model
        checkpoint_restore_path: Optional path of a saved ModelOpt model to export
            instead of calibrating
        device: Device map used to load the model for calibration
        calib_samples: Number of calibration samples
        calib_batch_size: Calibration batch size
        trust_remote_code: Whether to run the model repository's Python code
    """
    import modelopt.torch.opt as mto
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint
    from modelopt.torch.utils.dataset_utils import (
        create_forward_loop,
        get_dataset_dataloader,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype="auto",
        device_map=device,
        trust_remote_code=trust_remote_code,
    )

    if checkpoint_restore_path:
        model = mto.restore(model, checkpoint_restore_path)
    else:
        # Decoder-only models calibrate better with left padding.
        padding_side, tokenizer.padding_side = tokenizer.padding_side, "left"
        dataloader = get_dataset_dataloader(
            dataset_name="cnn_dailymail",
            tokenizer=tokenizer,
            batch_size=calib_batch_size,
            num_samples=calib_samples,
            device=model.device,
        )
        tokenizer.padding_side = padding_side
        model = mtq.quantize(
            model,
            getattr(mtq, QUANT_CFGS[quantization_method]),
            forward_loop=create_forward_loop(dataloader=dataloader),
        )
        mtq.print_quant_summary(model)
        if checkpoint_save_path:
            mto.save(model, checkpoint_save_path)

    export_hf_checkpoint(model, export_dir=export_dir)
    tokenizer.save_pretrained(export_dir)

    print(f"Quantized model exported to: {export_dir}")
    print(f"Serve it with: sglang serve --model-path {export_dir}")


def deploy_exported_model(export_dir: str) -> None:
    """
    Run an exported ModelOpt model in an SGLang engine.

    Args:
        export_dir: Directory containing the exported model
    """
    import sglang as sgl

    llm = sgl.Engine(model_path=export_dir)
    try:
        prompts = ["Hello, how are you?", "What is the capital of France?"]
        sampling_params = {"temperature": 0.8, "top_p": 0.95, "max_new_tokens": 100}
        for prompt, output in zip(prompts, llm.generate(prompts, sampling_params)):
            print(f"Prompt: {prompt}")
            print(f"Output: {output['text']}\n")
    finally:
        llm.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantize a model with ModelOpt and serve it with SGLang",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quantize and export a model
  python modelopt_quantize_and_export.py quantize \\
    --model-path TinyLlama/TinyLlama-1.1B-Chat-v1.0 \\
    --export-dir ./quantized_model \\
    --quantization-method modelopt_fp8

  # Run the exported model
  python modelopt_quantize_and_export.py deploy \\
    --export-dir ./quantized_model
        """,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    quantize_parser = subparsers.add_parser(
        "quantize", help="Quantize and export a model"
    )
    quantize_parser.add_argument(
        "--model-path", required=True, help="Path to the model to quantize"
    )
    quantize_parser.add_argument(
        "--export-dir", required=True, help="Directory to export the quantized model"
    )
    quantize_parser.add_argument(
        "--quantization-method",
        choices=list(QUANT_CFGS),
        default="modelopt_fp8",
        help="Quantization method to use",
    )
    quantize_parser.add_argument(
        "--checkpoint-save-path", help="Path to save the calibrated ModelOpt model"
    )
    quantize_parser.add_argument(
        "--checkpoint-restore-path",
        help="Path of a saved ModelOpt model to export instead of calibrating",
    )
    quantize_parser.add_argument(
        "--device", default="auto", help="Device map for calibration"
    )
    quantize_parser.add_argument(
        "--calib-samples", type=int, default=512, help="Number of calibration samples"
    )
    quantize_parser.add_argument(
        "--calib-batch-size", type=int, default=36, help="Calibration batch size"
    )
    quantize_parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Run the model repository's Python code",
    )

    deploy_parser = subparsers.add_parser("deploy", help="Run an exported model")
    deploy_parser.add_argument(
        "--export-dir", required=True, help="Directory containing the exported model"
    )

    args = parser.parse_args()
    if args.command == "quantize":
        quantize_and_export_model(
            model_path=args.model_path,
            export_dir=args.export_dir,
            quantization_method=args.quantization_method,
            checkpoint_save_path=args.checkpoint_save_path,
            checkpoint_restore_path=args.checkpoint_restore_path,
            device=args.device,
            calib_samples=args.calib_samples,
            calib_batch_size=args.calib_batch_size,
            trust_remote_code=args.trust_remote_code,
        )
    else:
        deploy_exported_model(args.export_dir)


if __name__ == "__main__":
    main()
