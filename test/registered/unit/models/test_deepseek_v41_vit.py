"""DeepSeek-V4.1 ViT: the 2D RoPE of packed images."""

import pytest
import torch

from sglang.srt.models.deepseek_v41_vit import get_vision_rope
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def test_rope_matches_checkpoint_reference():
    """Each head's first half rotates by the patch row, the second by the column."""
    dim, theta, grids = 32, 10000.0, [(3, 5), (7, 2)]
    cos, sin = get_vision_rope(grids, dim, theta, torch.device("cpu"))
    # The checkpoint's inference/vision.py get_vision_cos_sin, one image at a time.
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    expected = []
    for n_h, n_w in grids:
        hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
        wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
        freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
        expected.append(freqs.flatten(1))
    expected = torch.cat(expected)

    torch.testing.assert_close(cos, expected.cos(), rtol=0, atol=0)
    torch.testing.assert_close(sin, expected.sin(), rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
