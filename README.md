# CUDA AI compiler

A small compiler that takes a neural network and writes the **CUDA** kernels for it. It decides by itself which steps to join into one kernel, how to lay out the numbers in memory and how to share the work between threads.

It compiles the networks of two earlier projects:

- the U-Net of [gpu-fluid-sim](https://github.com/anshumann7773/gpu-fluid-sim), which predicts the flow around an obstacle, from an ONNX file
- SmolLM2, the language model of [cuda-llm-engine](https://github.com/anshumann7773/cuda-llm-engine), which has its own kernels

## An example

```python
import compiler as c

x = c.input("x", 8, 64)
y = (x @ c.weight(w, "w") + c.weight(b, "b")).relu()
program = c.compile([y], target="cuda")
result = program(x=data)
```

A multiplication, an addition and a ReLU become one kernel. This is the generated code, slightly shortened, as [example.py](example.py) prints it. That also works without a GPU.

```c++
__global__ void matmul_add_relu(float* out, const float* x_in, const float* w, const float* b, ...) {
    ...                                     // which result does this thread compute?
    float sum1 = 0;
    for (int i0 = group; i0 < 16; i0 += groups) {
        const auto v2 = four(x_in + 64*a0 + 4*i0);      // four numbers with one load
        sum1 += v2.x * w[128*i0 + a1];
        sum1 += v2.y * w[128*i0 + a1 + 32];
        sum1 += v2.z * w[128*i0 + a1 + 64];
        sum1 += v2.w * w[128*i0 + a1 + 96];
    }
    sum1 = combine_columns<Add>(sum1, team, groups, false);
    if (group == 0 && place.exists) {
        out[32*a0 + a1] = larger(sum1 + b[a1], 0.0f);
    }
}
```

The example switches off one optimisation, several results per thread (`jam=1`), because the code would be longer with it.

## Results

Measured on a Tesla T4 in Google Colab, medians of 3 runs.

**SmolLM2-135M**, in tokens per second:

| | reading a prompt | writing |
|---|---|---|
| **This compiler, 8-bit weights** | **12,922** | **521** |
| **This compiler, 16-bit weights** | **10,796** | **430** |
| cuda-llm-engine, 8-bit weights | 11,338 | 650 |
| cuda-llm-engine, 16-bit weights | 11,839 | 495 |
| PyTorch, float16 | 6,517 | 27 |
| PyTorch, float16, `torch.compile` | 6,681 | 257 |

The compiler, the engine and PyTorch were measured in three different Colab sessions. Speeds change by up to about 10% from run to run. The engine is written for this one model and is still faster at writing. Its softmax and norms use more processors, as [3. What it brings](docs/03-measurements.md) explains.

With 16 bits, the results are the same as with the original weights. 8 bits round them: on 4,925 tokens of text, the perplexity (lower is better) went from 24.97 to 25.02.

![What each optimisation brings, for reading and for writing](docs/steps.svg)

**U-Net of the fluid simulator**, one image, including the copies to and from the GPU:

| | time |
|---|---|
| **This compiler** | **1.3 to 1.5 ms** |
| PyTorch | 3.6 to 4.5 ms, in eight sessions |
| PyTorch with `torch.compile` | 2.3 to 4.0 ms, in eight sessions |

One image is a small job. Larger batches were not measured.

**Well-known image networks** from the ONNX model zoo, one image, next to Microsoft's ONNX Runtime, which uses NVIDIA's cuDNN for convolutions:

| | operations | kernels | this compiler | ONNX Runtime |
|---|---|---|---|---|
| MobileNetV2 | 135 | 54 | **1.30 ms** | 1.57 ms |
| ShuffleNetV2 | 153 | 59 | **0.96 ms** | 1.45 ms |
| SqueezeNet | 57 | 30 | 1.17 ms | **0.86 ms** |
| DenseNet-121 | 669 | 184 | 6.51 ms | **5.50 ms** |
| EfficientNet-Lite4 | 247 | 94 | 4.44 ms | **3.40 ms** |
| ResNet-18 | 81 | 32 | 3.13 ms | **2.27 ms** |
| ResNet-50 | 225 | 70 | 7.76 ms | **4.53 ms** |

The results are the same up to rounding. ResNet spends its time in large convolutions. The compiler uses [Winograd's method](models/winograd.py) for those with 3 x 3 pixels and many channels, which made ResNet-18 1.5 times as fast. cuDNN is still ahead there.

What each optimisation brings is in [3. What it brings](docs/03-measurements.md).

## What the compiler does

| Step | File | What happens |
|---|---|---|
| Read the network | [onnx_import.py](models/onnx_import.py), [winograd.py](models/winograd.py), [tensor.py](compiler/tensor.py) | every tensor becomes a shape and a formula |
| Simplify | [expr.py](compiler/expr.py) | reshaping and slicing cancel out, equal work is found |
| Fuse | [fuse.py](compiler/fuse.py) | decides what to store, joins the rest into kernels |
| Plan the memory | [plan.py](compiler/plan.py) | order of the numbers, unroll and jam, shared memory, order of the kernels |
| Write the code | [codegen.py](compiler/codegen.py) | CUDA or C++, compiled by `nvcc` or the C++ compiler |

The explanations: [1. Tensors are formulas](docs/01-tensors-are-formulas.md), [2. Which kernels, and where the numbers lie](docs/02-fusion-and-memory.md) and [3. What it brings](docs/03-measurements.md).

## Run it

```bash
pip install -r requirements.txt
python example.py                                   # shows the generated CUDA code, needs a C++ compiler
python -m pytest                                    # 2 to 4 minutes
python tools/download_model.py                      # about 270 MB
python generate.py "What is gravity?"               # on the CPU
python generate.py "What is gravity?" --target cuda --int8
python tools/check_int8.py                          # what rounding to 8 bits costs, a few minutes
python benchmark.py --target cuda --profile
python tools/try_networks.py --target cuda          # ResNet and others, needs onnxruntime-gpu
```

**On a free GPU:** open [notebooks/colab.ipynb](https://colab.research.google.com/github/anshumann7773/cuda-ai-compiler/blob/main/notebooks/colab.ipynb) in Colab, choose a T4 runtime, then *Runtime > Run all*.

## How it is tested

- Random networks are compiled and compared with NumPy, with random optimisations switched off.
- Every ONNX operation that the importer knows is compared with ONNX's own reference program. The rules of older files are tested too.
- The U-Net, the language model and a small image classifier have to match PyTorch.
- The CUDA kernels also run without a GPU, using a small stand-in for CUDA, with their threads in both orders.
- Some tests check the generated code itself, for example that softmax is one kernel.

## Limits

- It only runs finished networks. It cannot train them.
- The importer knows about 40 ONNX operations, and all shapes have to be known when it compiles.
- Kernels are chosen with a simple estimate of memory traffic, not by measuring them.
- For convolutions, NVIDIA's cuDNN chooses between more methods. This compiler has two: the usual one, and Winograd's for large 3 x 3 convolutions.

I built this project with the help of an AI coding assistant.
