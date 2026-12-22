"""Real networks have to give the same numbers as PyTorch.

"fake" runs the CUDA code on the CPU, "cuda" needs an NVIDIA GPU and its compiler.
"""
import shutil
from pathlib import Path

import numpy as np
import pytest

import compiler as c
from models.llm import LanguageModel
from models.onnx_import import load

HERE = Path(__file__).resolve().parent
TARGETS = ["cpu", "fake", pytest.param("cuda", marks=pytest.mark.skipif(
    not (shutil.which("nvcc") and shutil.which("nvidia-smi")), reason="needs an NVIDIA GPU"))]
PLAIN = c.Options(fuse=False, layout=False, jam=1, pack=False, reuse_memory=False, one_launch=False)


@pytest.mark.parametrize("options", [c.Options(), PLAIN], ids=["optimised", "plain"])
@pytest.mark.parametrize("target", TARGETS)
def test_language_model(target, options):
    """A tiny Llama model with random weights, from the cuda-llm-engine project."""
    expected = np.load(HERE / "llm" / "expected.npz")
    tokens = expected["tokens"].tolist()
    model = LanguageModel(HERE / "llm", target, options, max_tokens=64, max_new=16)
    for chunk in (1, 5, len(tokens)):           # the KV cache must not change the result
        model.reset()
        for i in range(0, len(tokens), chunk):
            scores = model.forward(tokens[i:i + chunk])
            last = min(i + chunk, len(tokens)) - 1
            np.testing.assert_allclose(scores, expected["logits"][last], atol=1e-4)


@pytest.mark.parametrize("target", TARGETS)
def test_language_model_in_8_bits(target):
    """Rounding changes the scores a little. All versions have to agree on the new ones."""
    tokens = np.load(HERE / "llm" / "expected.npz")["tokens"].tolist()
    expected = LanguageModel(HERE / "llm", "cpu", PLAIN, 64, 16, int8=True).forward(tokens[:16])
    model = LanguageModel(HERE / "llm", target, max_tokens=64, max_new=16, int8=True)
    for token in tokens[:16]:
        scores = model.forward([token])
    np.testing.assert_allclose(scores, expected, atol=1e-4)
    model.reset()
    np.testing.assert_allclose(model.forward(tokens[:16]), expected, atol=1e-4)


@pytest.mark.parametrize("options", [c.Options(), PLAIN], ids=["optimised", "plain"])
@pytest.mark.parametrize("target", TARGETS)
def test_flow_network(target, options):
    """The U-Net from the gpu-fluid-sim project, with its trained weights."""
    data = np.load(HERE / "flow.npz")
    program = c.compile(load(HERE.parent / "models" / "flow_unet.onnx"), target, options)
    result, = program(x=data["x"]).values()
    np.testing.assert_allclose(result, data["y"], atol=2e-4)


@pytest.mark.parametrize("target", TARGETS)
def test_small_image_network(target):
    """Convolutions with groups and strides, pooling, batch normalisation, a classifier."""
    data = np.load(HERE / "small_cnn.npz")
    result, = c.compile(load(HERE / "small_cnn.onnx"), target)(x=data["x"]).values()
    np.testing.assert_allclose(result, data["y"], atol=1e-5)


def test_fusion_makes_fewer_kernels():
    outputs = load(HERE.parent / "models" / "flow_unet.onnx")
    fused, plain = (len(c.compile(outputs, "cpu", o).kernels) for o in (c.Options(), PLAIN))
    assert fused == 39 and plain > 3 * fused
