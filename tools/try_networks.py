"""Compiles well-known image networks and compares them with ONNX Runtime.

    pip install onnxruntime             (or onnxruntime-gpu)
    python tools/try_networks.py [--target cuda] [name ...]

The files come from the ONNX model zoo, about 260 MB for all of them.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import compiler as c
from benchmark import median_ms
from models.onnx_import import load

NETWORKS = {
    "ResNet-18": "resnet18-v1-7", "ResNet-50": "resnet50-v1-12", "MobileNetV2": "mobilenetv2-12",
    "ShuffleNetV2": "shufflenet-v2-12", "SqueezeNet": "squeezenet1.1-7", "DenseNet-121": "densenet-12",
    "EfficientNet-Lite4": "efficientnet-lite4-11",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", default=list(NETWORKS), metavar="name", help=", ".join(NETWORKS))
    parser.add_argument("--target", choices=["cpu", "cuda", "fake"], default="cpu")
    args = parser.parse_args()
    if args.target == "cuda":
        onnxruntime.preload_dlls()              # finds the CUDA libraries that come with PyTorch
    provider = "CUDAExecutionProvider" if args.target == "cuda" else "CPUExecutionProvider"
    repeats = 1 if args.target == "fake" else 20

    print(f"{'':20}{'operations':>11}{'kernels':>9}{'this compiler':>15}{'ONNX Runtime':>14}   largest difference")
    for name in args.names:
        file = hf_hub_download(f"onnxmodelzoo/{NETWORKS[name]}", f"{NETWORKS[name]}.onnx")
        program = c.compile(load(file, N=1, batch_size=1), args.target)
        other = onnxruntime.InferenceSession(file, providers=[provider])
        if other.get_providers()[0] != provider:
            sys.exit(f"ONNX Runtime cannot use the {provider}")
        image = program.inputs[0]
        x = np.random.default_rng(0).normal(size=[s.value for s in image.shape]).astype(np.float32)
        result, = program(**{image.name: x}).values()
        expected = other.run(None, {image.name: x})[0]
        ours, theirs = (median_ms(run, repeats) for run in (
            lambda: program(**{image.name: x}), lambda: other.run(None, {image.name: x})))
        operations = len(c.compile(load(file, N=1, batch_size=1), "cpu", c.Options(fuse=False)).kernels)
        print(f"{name:20}{operations:11}{len(program.kernels):9}{ours:12.2f} ms{theirs:11.2f} ms"
              f"   {np.abs(result - expected).max():.1e} of {np.abs(expected).max():.1f}", flush=True)


if __name__ == "__main__":
    main()
