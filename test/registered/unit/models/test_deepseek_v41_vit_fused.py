"""DeepSeek-V4.1 ViT: the 2D RoPE table against the checkpoint's reference."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="4-gpu-b200")


class TestDeepseekV41VisionRope(CustomTestCase):
    def test_rope_table_matches_checkpoint_reference(self):
        """Each head's first half rotates by the patch row, the second by the column."""
        from sglang.srt.models.deepseek_v41_vit import get_vision_rope

        dim, theta, grids = 32, 10000.0, [(3, 5), (7, 2)]
        rope = get_vision_rope(grids, dim, theta, torch.device("cpu"))
        # The checkpoint's inference/vision.py get_vision_cos_sin, one image at a time.
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        expected = []
        for n_h, n_w in grids:
            hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
            wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
            freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float()
            freqs = (freqs * inv_freq).flatten(1)
            expected.append(torch.cat([freqs.cos(), freqs.sin()], dim=-1))
        self.assertTrue(torch.equal(torch.cat(rope, dim=-1), torch.cat(expected)))


if __name__ == "__main__":
    unittest.main()
