"""Regression coverage for cold diffusion imports and quantization dispatch."""

import os
import subprocess
import sys

import pytest

from sglang.multimodal_gen.runtime.layers.quantization import registry
from sglang.multimodal_gen.runtime.layers.quantization.base import QuantizationConfig


@pytest.mark.parametrize(
    "module",
    [
        "runtime.layers.linear",
        "runtime.loader.weights.hub",
        "test.single_test_file.test_ar_models",
        "runtime.layers.quantization.convrot.config",
    ],
)
def test_cold_import(module):
    # A new interpreter is necessary: pytest's conftest imports the registry first.
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import importlib; importlib.import_module('sglang.multimodal_gen.{module}')",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize("method", registry.cli_choices())
def test_builtin_config(method):
    config = registry.config_type(method)
    assert issubclass(config, QuantizationConfig)
    assert registry.config_type(method) is config


def test_invalid_method():
    for name in ("unknown", "kitchen_int8", "modelopt"):
        with pytest.raises(ValueError, match="Invalid quantization method"):
            registry.config_type(name)


def test_lookup_loads_only_requested_backend():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from sglang.multimodal_gen.runtime.layers.quantization import registry; "
                "prefix = registry.__package__ + '.'; "
                "loaded = lambda: {n.removeprefix(prefix).split('.')[0] "
                "for n in sys.modules if n.startswith(prefix)}; "
                "registry.cli_choices(); "
                "assert loaded() == {'registry'}, loaded(); "
                "registry.config_type('convrot_int8'); "
                "assert not loaded() & {'modelopt', 'mx', 'npu', 'weight_only'}, loaded()"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
