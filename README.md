# CUDA AI compiler

A small compiler that takes a neural network and writes the **CUDA** kernels for it. It decides by itself which steps to join into one kernel, how to lay out the numbers in memory and how to share the work between threads.

It compiles the networks of two earlier projects:

- the U-Net of [gpu-fluid-sim](https://github.com/anshumann7773/gpu-fluid-sim), which predicts the flow around an obstacle, from an ONNX file
- SmolLM2, the language model of [cuda-llm-engine](https://github.com/anshumann7773/cuda-llm-engine), which has its own kernels

## An example

```python
import compiler as c

x = c.input("x", 8, 64)
y = (x @ c.weight(w) + c.weight(b)).relu()
program = c.compile([y], target="cuda")
result = program(x=data)
```

A multiplication, an addition and a ReLU become one kernel. This is the generated code without optimisation for several results at once (`jam=1`), slightly shortened:

```c++
__global__ void matmul_add_relu(float* out, const float* x_in, const float* w, const float* b, ...) {
    ...                                     // which result does this thread compute?
    float sum1 = 0;
    for (int i0 = group; i0 < 64; i0 += groups) {
        sum1 += x_in[64*a0 + i0] * w[32*i0 + a1];
    }
    sum1 = combine_columns<Add>(sum1, team, groups, false);
    if (group == 0 && place.exists) {
        out[32*a0 + a1] = larger(sum1 + b[a1], 0.0f);
    }
}
```

## Results

Measured on a Tesla T4 in Google Colab, medians of 3 runs.

**SmolLM2-135M**, in tokens per second:

| | reading a prompt | writing |
|---|---|---|
| **This compiler, 8-bit weights** | **12,246** | **518** |
| **This compiler, 16-bit weights** | **11,030** | **427** |
| cuda-llm-engine, first version | 2,209 | 122 |
| cuda-llm-engine, 16-bit weights | 10,981 | 292 |
| cuda-llm-engine, 16-bit weights and one launch per token | 11,035 | 417 |
| cuda-llm-engine, 8-bit weights and one launch per token | 10,778 | 525 |
| PyTorch, float16 | 6,531 | 26 |
| PyTorch, float16, `torch.compile` | not measured | 268 |

The numbers come from different Colab sessions. Speeds change by up to about 10% from run to run. The newest version of cuda-llm-engine is ahead again when writing: 495 tokens per second with 16 bits and 650 with 8 bits.

With 16 bits, the results are the same as with the original weights. 8 bits round them: on 4,925 tokens of text, the perplexity (lower is better) went from 24.97 to 25.02.

**U-Net of the fluid simulator**, one image, including the copies to and from the GPU:

| | time |
|---|---|
| **This compiler** | **1.6 ms** |
| PyTorch | 4.0 to 4.5 ms, in five sessions |
| PyTorch with `torch.compile` | 2.5 to 4.0 ms, in five sessions |

One image is a small job. Larger batches were not measured.

What each optimisation brings is in [3. What it brings](docs/03-measurements.md).

## What the compiler does

| Step | File | What happens |
|---|---|---|
| Read the network | [onnx_import.py](models/onnx_import.py), [tensor.py](compiler/tensor.py) | every tensor becomes a shape and a formula |
| Simplify | [expr.py](compiler/expr.py) | reshaping and slicing cancel out, equal work is found |
| Fuse | [fuse.py](compiler/fuse.py) | decides what to store, joins the rest into kernels |
| Plan the memory | [plan.py](compiler/plan.py) | order of the numbers, unroll and jam, shared memory, order of the kernels |
| Write the code | [codegen.py](compiler/codegen.py) | CUDA or C++, compiled by `nvcc` or the C++ compiler |

The explanations: [1. Tensors are formulas](docs/01-tensors-are-formulas.md), [2. Which kernels, and where the numbers lie](docs/02-fusion-and-memory.md) and [3. What it brings](docs/03-measurements.md).

## Run it

```bash
pip install -r requirements.txt
python -m pytest                                    # about 2 minutes, needs a C++ compiler
python tools/download_model.py                      # about 270 MB
python generate.py "What is gravity?"               # on the CPU
python generate.py "What is gravity?" --target cuda --int8
python tools/check_int8.py                          # what rounding to 8 bits costs, a few minutes
python benchmark.py --target cuda --profile
```

**On a free GPU:** open [notebooks/colab.ipynb](https://colab.research.google.com/github/anshumann7773/cuda-ai-compiler/blob/main/notebooks/colab.ipynb) in Colab, choose a T4 runtime, then *Runtime > Run all*.

## How it is tested

- Random networks are compiled and compared with NumPy, with random optimisations switched off.
- The U-Net, the language model and a small image classifier have to match PyTorch.
- The CUDA kernels also run without a GPU, using a small stand-in for CUDA, with their threads in both orders.
- Some tests check the generated code itself, for example that softmax is one kernel.

## Limits

- It only runs finished networks. It cannot train them.
- The importer knows about 35 ONNX operations, and the shapes in an ONNX file have to be fixed.
- Kernels are chosen with a simple estimate of memory traffic, not by measuring them.
- There is no special code for convolutions, where NVIDIA's cuDNN uses much better methods.
