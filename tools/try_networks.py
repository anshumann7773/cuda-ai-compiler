"""Compiles well-known image networks and compares them with ONNX Runtime.

    pip install onnxruntime             (or onnxruntime-gpu)
    python tools/try_networks.py [--target cuda] [name ...]

The files come from the ONNX model zoo, about 260 MB for all of them. With all networks, the
numbers are also saved in results/networks_<target>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import compiler as c
from benchmark import device_name, median_ms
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

    table = {}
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
        difference, largest = float(np.abs(result - expected).max()), float(np.abs(expected).max())
        print(f"{name:20}{operations:11}{len(program.kernels):9}{ours:12.2f} ms{theirs:11.2f} ms"
              f"   {difference:.1e} of {largest:.2g}", flush=True)
        table[name] = {"operations": operations, "kernels": len(program.kernels), "ms": round(ours, 2),
                       "onnx_runtime_ms": round(theirs, 2), "largest_difference": difference,
                       "largest_result": largest}
    if args.names == list(NETWORKS) and args.target != "fake":
        result = {"device": device_name(args.target), "onnx_runtime": onnxruntime.__version__, "networks": table}
        (ROOT / f"results/networks_{args.target}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
