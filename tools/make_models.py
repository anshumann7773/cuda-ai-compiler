"""Creates the ONNX files and PyTorch's answers for the tests. Needs torch, onnx and onnxscript.

    python tools/make_models.py ../gpu-fluid-sim
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent


def export(network, x, path):
    torch.onnx.export(network.eval(), (x,), str(path), dynamo=True, external_data=False,
                      input_names=["x"], output_names=["y"], verbose=False)
    with torch.no_grad():
        return network(x).numpy()


def flow_input():
    """A disk at Reynolds number 100, prepared as in gpu-fluid-sim/surrogate/data.py."""
    y, x = np.mgrid[0:64, 0:256]
    distance = np.hypot(y - 32, x - 50) - 8
    channels = [distance <= 0, np.maximum(distance, 0) / 32, np.full(x.shape, np.log(100 / 55)),
                np.linspace(-1, 1, 256) * np.ones(x.shape)]
    return np.stack(channels)[None].astype(np.float32)


def main():
    sys.path.insert(0, str(Path(sys.argv[1]) / "surrogate"))
    from model import UNet
    unet = UNet()
    unet.load_state_dict(torch.load(Path(sys.argv[1]) / "surrogate/weights.pt", map_location="cpu"))
    x = flow_input()
    y = export(unet, torch.from_numpy(x), ROOT / "models/flow_unet.onnx")
    np.savez_compressed(ROOT / "tests/flow.npz", x=x, y=y)

    torch.manual_seed(0)
    small = nn.Sequential(
        nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=2, dilation=2, groups=4), nn.Sigmoid(), nn.MaxPool2d(3, 2, 1),
        nn.Conv2d(8, 12, 1), nn.Tanh(), nn.Flatten(), nn.Linear(12 * 5 * 4, 10), nn.Softmax(-1))
    small(torch.randn(16, 3, 20, 16))           # gives the batch normalisation its numbers
    x = torch.randn(2, 3, 20, 16)
    y = export(small, x, ROOT / "tests/small_cnn.onnx")
    np.savez_compressed(ROOT / "tests/small_cnn.npz", x=x.numpy(), y=y)


if __name__ == "__main__":
    main()
