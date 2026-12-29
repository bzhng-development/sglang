# SPDX-License-Identifier: Apache-2.0

import unittest

from transformers import PretrainedConfig

from sglang.srt.configs.checkpoint_quantization import (
    canonicalize_modelopt_quant_algo,
    resolve_checkpoint_method,
    resolve_checkpoint_quant_spec,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestResolveCheckpointQuantSpec(CustomTestCase):
    def test_modelopt_quant_algo_canonicalization(self):
        cases = {
            "FP8": "modelopt_fp8",
            "mxfp8": "mxfp8",
            "NVFP4": "modelopt_fp4",
            "NVFP4_AWQ": "modelopt_fp4",
            "W4A16_NVFP4": "modelopt_fp4",
            "FP8_FAKE": None,
            "MIXED_PRECISION": None,
            None: None,
        }
        for quant_algo, expected in cases.items():
            with self.subTest(quant_algo=quant_algo):
                self.assertEqual(canonicalize_modelopt_quant_algo(quant_algo), expected)

    def test_modelopt_envelope_is_flattened(self):
        spec = resolve_checkpoint_quant_spec(
            {
                "quantization_config": {
                    "producer": {"name": "modelopt"},
                    "quant_algo": None,
                    "quantization": {"quant_algo": "NVFP4", "exclude_modules": []},
                }
            }
        )
        self.assertEqual(
            spec.config,
            {
                "producer": {"name": "modelopt"},
                "quant_algo": "NVFP4",
                "exclude_modules": [],
            },
        )

    def test_checkpoint_method_against_the_request(self):
        gptq = {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": True}
        cases = (
            # The declared ModelOpt method wins, except over an online conversion.
            ({"quant_method": "modelopt_fp4"}, None, "modelopt_fp4"),
            ({"quant_method": "modelopt_fp8"}, "modelopt_fp4", "modelopt_fp8"),
            ({"quant_method": "modelopt_fp8"}, "nvfp4", None),
            ({"quant_method": "modelopt_mixed"}, "w4afp8", "modelopt_mixed"),
            ({"quant_method": "w4afp8"}, "w4afp8", None),
            ({"quant_method": "mxfp8"}, None, None),
            ({"quant_method": "mxfp4"}, "humming", None),
            (gptq, "humming", "humming"),
            (gptq, "gptq", None),
            ({"quant_method": "fp8"}, None, None),
        )
        for config, requested, expected in cases:
            with self.subTest(config=config, requested=requested):
                self.assertEqual(
                    resolve_checkpoint_method(dict(config), requested), expected
                )

    def test_compression_config_fallback(self):
        config = PretrainedConfig(
            compression_config={"quant_method": "compressed-tensors"}
        )

        spec = resolve_checkpoint_quant_spec(config)

        self.assertIsNotNone(spec)
        self.assertEqual(spec.declared_method, "compressed-tensors")
        self.assertEqual(spec.source, "compression_config")

    def test_modelopt_quant_algo_does_not_infer_declared_method(self):
        config = {
            "quantization_config": {
                "quant_algo": "FP8",
                "exclude_modules": ["lm_head"],
            }
        }

        spec = resolve_checkpoint_quant_spec(config)

        self.assertIsNotNone(spec)
        self.assertIsNone(spec.declared_method)
        self.assertEqual(spec.config["quant_algo"], "FP8")

    def test_lookup_priority_matches_srt_loader(self):
        config = {
            "quantization_config": {},
            "text_config": {"quantization_config": {"quant_method": "gptq"}},
            "compression_config": {"quant_method": "compressed-tensors"},
        }

        spec = resolve_checkpoint_quant_spec(config)

        self.assertIsNotNone(spec)
        self.assertEqual(spec.config, {})
        self.assertEqual(spec.source, "quantization_config")

    def test_metadata_is_deep_copied(self):
        metadata = {"quant_method": "fp8", "modules_to_not_convert": ["lm_head"]}
        spec = resolve_checkpoint_quant_spec({"quantization_config": metadata})

        self.assertIsNotNone(spec)
        spec.config["modules_to_not_convert"].append("embed_tokens")

        self.assertEqual(metadata["modules_to_not_convert"], ["lm_head"])


if __name__ == "__main__":
    unittest.main()
