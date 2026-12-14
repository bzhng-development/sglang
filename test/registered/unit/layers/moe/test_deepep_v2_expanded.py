"""DeepEP expanded route ownership and weighting tests."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.deep_gemm import (
    DeepGemmRunnerOutput,
    post_permute_deep_gemm_to_deepep_v2,
    pre_permute_deepep_v2_to_deep_gemm,
)
from sglang.srt.layers.moe.token_dispatcher.base import (
    CombineInputChecker,
    RoutewiseLayout,
)
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import (
    DeepEPv2CombineInput,
    DeepEPv2DispatchOutput,
    _DeepEPv2Impl,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDeepEPv2Expanded(CustomTestCase):
    def test_pre_permute_passes_psum_and_rows_without_masking(self):
        ends = torch.tensor([2, 4], dtype=torch.int32)
        rows = torch.empty(4, 16, dtype=torch.bfloat16)
        batch = DeepEPv2DispatchOutput(rows, None, torch.ones(4), ends)
        result = pre_permute_deepep_v2_to_deep_gemm(batch, None, None, {})
        self.assertIs(result.m_indices, ends)
        self.assertIs(result.hidden_states, rows)
        self.assertFalse(result.use_masked_gemm)

    def test_runner_expanded_route_weighting(self):
        rows = torch.tensor([[2.0], [4.0], [8.0]])
        weights = torch.tensor([0.25, 0.5, 0.75])
        # (no_combine, prefused) -> (expected rows, expected weights, layout)
        cases = [
            (True, False, rows, weights, RoutewiseLayout.EXPANDED),
            (False, True, rows, None, None),
            (False, False, rows * weights.unsqueeze(-1), None, None),
        ]
        for no_combine, prefused, want_rows, want_w, want_layout in cases:
            with self.subTest(no_combine=no_combine, prefused=prefused):
                state = {
                    "topk_weights": weights,
                    "deepep_v2_weight_prefused": prefused,
                }
                output = post_permute_deep_gemm_to_deepep_v2(
                    DeepGemmRunnerOutput(rows.clone()),
                    None,
                    MoeRunnerConfig(no_combine=no_combine),
                    state,
                )
                self.assertTrue(torch.equal(output.hidden_states, want_rows))
                self.assertEqual(output.routewise_layout, want_layout)
                if want_w is None:
                    self.assertIsNone(output.topk_weights)
                else:
                    self.assertTrue(torch.equal(output.topk_weights, want_w))

    def test_runner_expanded_weighting_rounds_bf16_rows_once(self):
        # Production rows are bf16 and DeepEP's expanded weights are fp32. The
        # weighting must round once; casting the weights to bf16 first rounds
        # twice and costs accuracy.
        generator = torch.Generator().manual_seed(0)
        rows = torch.randn((64, 128), dtype=torch.bfloat16, generator=generator)
        weights = torch.rand(64, generator=generator)
        want = (rows.float() * weights.unsqueeze(-1)).to(torch.bfloat16)
        weights_cast_first = rows * weights.to(torch.bfloat16).unsqueeze(-1)
        # Otherwise the check below could not tell the two roundings apart.
        self.assertFalse(torch.equal(want, weights_cast_first))

        output = post_permute_deep_gemm_to_deepep_v2(
            DeepGemmRunnerOutput(rows.clone()),
            None,
            MoeRunnerConfig(no_combine=False),
            {
                "topk_weights": weights,
                "deepep_v2_weight_prefused": False,
            },
        )
        self.assertEqual(output.hidden_states.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(output.hidden_states, want))


class TestDeepEPv2HandleLifecycle(CustomTestCase):
    """CPU-only dispatch/combine handle guards."""

    @staticmethod
    def _bare_impl():
        impl = object.__new__(_DeepEPv2Impl)
        impl._handle = None
        impl._pad_empty_combine = False
        return impl

    def test_combine_without_dispatch_raises(self):
        impl = self._bare_impl()
        with self.assertRaisesRegex(RuntimeError, "without a valid dispatch handle"):
            impl.combine(None)

    def test_dispatch_with_unconsumed_handle_raises(self):
        impl = self._bare_impl()
        impl._handle = object()
        with self.assertRaisesRegex(RuntimeError, "unconsumed"):
            impl.dispatch(None, None)

    def test_handle_cleared_when_combine_fails(self):
        impl = self._bare_impl()
        impl._handle = object()
        impl._pad_empty_combine = True

        def _boom():
            raise RuntimeError("boom")

        impl._get_buffer = _boom
        with self.assertRaisesRegex(RuntimeError, "boom"):
            impl.combine(SimpleNamespace(routewise_layout=None))
        self.assertIsNone(impl._handle)
        self.assertFalse(impl._pad_empty_combine)

    def test_unfinalized_routes_are_rejected_and_release_handle(self):
        impl = self._bare_impl()
        impl._handle = object()
        output = DeepEPv2CombineInput(
            torch.empty(2, 8), torch.ones(2), RoutewiseLayout.EXPANDED
        )
        self.assertTrue(CombineInputChecker.needs_model_route_finalization(output))
        with self.assertRaisesRegex(ValueError, "model route finalization"):
            impl.combine(output)
        self.assertIsNone(impl._handle)
        self.assertFalse(
            CombineInputChecker.needs_model_route_finalization(
                DeepEPv2CombineInput(torch.empty(2, 8), None)
            )
        )


if __name__ == "__main__":
    unittest.main()
