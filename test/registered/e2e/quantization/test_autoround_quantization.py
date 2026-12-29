import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=194, stage="nightly", runner_config="1-gpu-large")

EXPORT_SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "examples/usage/autoround_quantize_and_export.py"
)
MMLU_NUM_EXAMPLES = 256
MMLU_NUM_THREADS = 32
# The unquantized model scores 0.68-0.70 over 256 questions; int8 gives up a
# point or two, then the 0.05 margin the other eval thresholds use.
MMLU_SCORE_THRESHOLD = 0.63


class TestAutoRoundQuantization(CustomTestCase):
    def test_serve_int8_export(self):
        """An AutoRound INT8 export serves without a --quantization flag."""
        model = DEFAULT_MODEL_NAME_FOR_TEST
        with tempfile.TemporaryDirectory() as export_dir:
            subprocess.run(
                [
                    sys.executable,
                    str(EXPORT_SCRIPT),
                    "--model-path",
                    model,
                    "--export-dir",
                    export_dir,
                ],
                check=True,
            )
            # AutoRound names the checkpoint folder after the model and scheme.
            configs = list(Path(export_dir).rglob("config.json"))
            self.assertEqual(len(configs), 1, f"found {configs} in {export_dir}")
            checkpoint = str(configs[0].parent)

            process = popen_launch_server(
                checkpoint,
                DEFAULT_URL_FOR_TEST,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=["--trust-remote-code"],
            )
            try:
                metrics = run_sgl_eval(
                    SimpleNamespace(
                        base_url=DEFAULT_URL_FOR_TEST,
                        model=checkpoint,
                        eval_name="mmlu",
                        num_examples=MMLU_NUM_EXAMPLES,
                        num_threads=MMLU_NUM_THREADS,
                        device="auto",
                    )
                )
                self.assertGreaterEqual(metrics["score"], MMLU_SCORE_THRESHOLD)
            finally:
                kill_process_tree(process.pid)


if __name__ == "__main__":
    unittest.main()
