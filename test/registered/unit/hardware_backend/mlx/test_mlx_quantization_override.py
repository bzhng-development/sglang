"""An mlx-community ``{"group_size", "bits"}`` block picks its MLX preset.

Pure logic over a dict, with no mlx / Apple Silicon dependency. Runs on every CI
platform and guards #25119 from regression.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from sglang.srt.configs.checkpoint_quantization import (
    detect_mlx_preset,
    resolve_checkpoint_method,
)
from sglang.test.ci.ci_register import register_mlx_ci

register_mlx_ci(est_time=1, suite="extra-unit-test-mlx")


class TestMlxQuantizationOverride(unittest.TestCase):
    def test_mlx_q4_dict_config_autodetect(self):
        """Bare {group_size, bits=4} dict maps to mlx_q4."""
        config = {"group_size": 64, "bits": 4}
        self.assertEqual(detect_mlx_preset(config), "mlx_q4")
        with patch("sglang.srt.utils.is_mps", return_value=True):
            self.assertEqual(resolve_checkpoint_method(config, None), "mlx_q4")
        with patch("sglang.srt.utils.is_mps", return_value=False):
            self.assertIsNone(resolve_checkpoint_method(config, None))

    def test_non_mlx_dict_not_matched(self):
        """Dicts with an explicit quant_method belong to that method, not ours."""
        self.assertIsNone(
            detect_mlx_preset({"quant_method": "modelopt", "bits": 4, "group_size": 64})
        )
        self.assertIsNone(
            detect_mlx_preset({"quant_method": "gptq", "bits": 4, "group_size": 128})
        )

    def test_user_quant_explicit_defers_to_user(self):
        """When the user passes --quantization explicitly, defer to that choice."""
        with patch("sglang.srt.utils.is_mps", return_value=True):
            for requested in ("mlx_q8", "mlx_q4", "fp8"):
                with self.subTest(requested=requested):
                    self.assertIsNone(
                        resolve_checkpoint_method(
                            {"group_size": 64, "bits": 4}, requested
                        )
                    )


if __name__ == "__main__":
    unittest.main()
