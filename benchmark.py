"""Measures what every optimisation brings:  python benchmark.py --target cuda

    --profile             show the slowest kernels
    --fluid ../gpu-fluid-sim    also run the U-Net with PyTorch (needs torch)

Writes results/benchmark_<target>.json.
"""
import argparse
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import compiler as c
from models.llm import LanguageModel
from models.onnx_import import load

ROOT = Path(__file__).resolve().parent
LLM = ROOT / "models/SmolLM2-135M-Instruct"
VERSIONS = {            # each version adds one optimisation
    "one kernel per operation": c.Options(fuse=False, one_launch=False, layout=False, jam=1, pack=False),
    "+ fusion": c.Options(one_launch=False, layout=False, jam=1, pack=False),
    "+ memory layout": c.Options(one_launch=False, jam=1, pack=False),
    "+ unroll and jam": c.Options(one_launch=False, pack=False),
    "+ 16-bit weights": c.Options(one_launch=False),
    "+ one launch": c.Options(),
}
LLM_VERSIONS = {**{name: (options, False) for name, options in VERSIONS.items()},
                "+ 8-bit weights": (c.Options(), True)}         # rounds the weights
PROMPT = [5 + 37 * i for i in range(256)]       # any 256 tokens do, only the speed matters
COUNT = {"cpu": 24, "cuda": 128}                # tokens to write


def device_name(target):
    if target == "cuda":
        command = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    elif platform.system() == "Darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
    else:
        return re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())[1]
    return subprocess.check_output(command, text=True).strip()


def warm_up(run, seconds=3):
    """The T4 raises its clock in steps. In the first seconds it is only about half as fast."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        run()


def median_ms(run, repeats=30):
    warm_up(run)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return 1000 * statistics.median(times)


def llm_speed(model, count):
    model.reset()
    start = time.perf_counter()
    scores = model.forward(PROMPT)
    middle = time.perf_counter()
    for _ in range(count):
        scores = model.forward([int(scores.argmax())])
    return len(PROMPT) / (middle - start), count / (time.perf_counter() - middle)


def show_profile(program, **arguments):
    totals = defaultdict(lambda: [0, 0])
    for kernel, seconds in zip(program.kernels, program.profile(**arguments)):
        totals[kernel.name][0] += 1
        totals[kernel.name][1] += seconds * 1000
    print(f"\n    {'slowest kernels':40}{'runs':>6}{'ms':>9}")
    for name, (runs, ms) in sorted(totals.items(), key=lambda item: -item[1][1])[:10]:
        print(f"    {name:40}{runs:6}{ms:9.3f}")
    print(f"    {'all':40}{len(program.kernels):6}{sum(ms for _, ms in totals.values()):9.3f}\n")


def benchmark_flow(target, runs, profile):
    x = np.load(ROOT / "tests/flow.npz")["x"]
    outputs = load(ROOT / "models/flow_unet.onnx")
    programs = {name: c.compile(outputs, target, options) for name, options in VERSIONS.items()}
    # Go through all versions, then start over. A slow moment of the computer then hits
    # every version and not just one.
    times = defaultdict(list)
    for _ in range(runs):
        for name, program in programs.items():
            times[name].append(median_ms(lambda: program(x=x)))
    print(f"\nU-Net for flows{'':16}{'kernels':>8}{'memory':>11}{'time':>12}")
    result = {}
    for name, program in programs.items():
        ms = statistics.median(times[name])
        print(f"{name:31}{len(program.kernels):8}{program.memory / 1e6:8.1f} MB{ms:9.2f} ms")
        result[name] = {"kernels": len(program.kernels), "memory_mb": round(program.memory / 1e6, 2),
                        "ms": round(ms, 3)}
    if profile:
        show_profile(program, x=x)
    return result


def benchmark_torch(folder, target, runs):
    """The same U-Net with PyTorch, on the same machine and with the same copies to the GPU."""
    import torch
    sys.path.insert(0, str(Path(folder) / "surrogate"))
    from model import UNet
    device = "cuda" if target == "cuda" else "cpu"
    network = UNet().to(device).eval()
    network.load_state_dict(torch.load(Path(folder) / "surrogate/weights.pt", map_location=device))
    x = np.load(ROOT / "tests/flow.npz")["x"]
    result = {}
    with torch.inference_mode():
        for name, version in (("PyTorch", network), ("PyTorch with torch.compile", torch.compile(network))):
            def run():
                return version(torch.from_numpy(x).to(device)).cpu()
            ms = statistics.median(median_ms(run) for _ in range(runs))
            print(f"{name:50}{ms:12.2f} ms")
            result[name] = {"ms": round(ms, 3)}
    return result


def benchmark_llm(target, runs, profile):
    print(f"\nSmolLM2-135M{'':19}{'kernels':>8}{'reading':>11}{'writing':>12}   tokens per second")
    result = {}
    for name, (options, int8) in LLM_VERSIONS.items():      # one at a time, to save memory
        model = LanguageModel(LLM, target, options, int8=int8)
        warm_up(lambda: llm_speed(model, 5))
        reading, writing = (statistics.median(v) for v in zip(
            *(llm_speed(model, COUNT[target]) for _ in range(runs))))
        kernels = len(model.program.kernels)
        print(f"{name:31}{kernels:8}{reading:11.0f}{writing:12.1f}")
        result[name] = {"kernels": kernels, "reading": round(reading, 1), "writing": round(writing, 1)}
    if profile:
        show_profile(model.program, tokens=[5], length=300)
        show_profile(model.program, tokens=PROMPT, length=256)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--fluid", help="folder of the gpu-fluid-sim project")
    args = parser.parse_args()

    result = {"device": device_name(args.target), "runs": args.runs}
    print(result["device"])
    result["flow"] = benchmark_flow(args.target, args.runs, args.profile)
    if args.fluid:
        result["flow"] |= benchmark_torch(args.fluid, args.target, args.runs)
    if (LLM / "model.safetensors").exists():
        result["llm"] = benchmark_llm(args.target, args.runs, args.profile)
    else:
        print("\nNo language model. Run: python tools/download_model.py")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / f"results/benchmark_{args.target}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
