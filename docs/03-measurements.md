# 3. What it brings

`python benchmark.py --target cuda --profile` switches the optimisations on one after the other. These are medians of 3 runs on a Tesla T4 in Google Colab. The numbers are in [benchmark_cuda.json](../results/benchmark_cuda.json).

## The language model

SmolLM2-135M, reading a prompt of 256 tokens and then writing 128:

| | kernels per run | reading, tokens/s | writing, tokens/s |
|---|---|---|---|
| one kernel per operation | 1,298 | 960 | 161 |
| + fusion | 392 | 952 | 213 |
| + memory layout | 392 | 2,863 | 261 |
| + unroll and jam | 392 | 8,746 | 258 |
| + 16-bit weights | 392 | 11,420 | 352 |
| + one launch | 392 | 10,796 | 430 |
| + 8-bit weights | 392 | 12,922 | 521 |

**Fusion** removes two thirds of the kernels and makes writing a third faster. It hardly helps with reading. There, almost all of the time goes into the large matrix multiplies, and fusion does not make those faster.

**The memory layout** makes reading 3 times as fast. Before, 32 threads that move together loaded numbers from 32 distant places.

**Unroll and jam** makes reading another 3 times as fast, but does nothing for writing. With a single token there is only one row, so there are no neighbouring tokens to share the weights with.

**16-bit weights** help both. Half as many bytes have to come from memory, and one instruction loads two weights.

**One launch** makes writing 22% faster. A prompt of 256 tokens still uses separate kernels, so reading should not change. The small difference shows how much such numbers vary.

**8-bit weights** make writing another 21% faster and reading 20%. Unlike all other steps, this one changes the results, because it rounds the weights. `python tools/check_int8.py --target cuda --tokens 6000` lets the model predict the documentation of this project, 4,925 tokens:

| | original weights | 8 bits |
|---|---|---|
| perplexity, lower is better | 24.97 | 25.02 |

In 96.2% of the cases, the most likely next token stays the same.

## The U-Net

| | kernels | time |
|---|---|---|
| one kernel per operation | 128 | 2.95 ms |
| + fusion | 39 | 2.81 ms |
| + memory layout | 39 | 2.78 ms |
| + unroll and jam | 39 | 1.37 ms |
| + 16-bit weights | 39 | 1.35 ms |
| + one launch | 39 | 1.38 ms |
| PyTorch | | 3.60 ms |
| PyTorch with `torch.compile` | | 2.64 ms |

The last two steps change nothing here. The weights of this network are real 32-bit numbers, and its kernels are so large that the compiler never uses a single launch.

In eight sessions, PyTorch took 3.6 to 4.5 ms, `torch.compile` 2.3 to 4.0 ms, and the compiler 1.3 to 1.9 ms. The newest version, with the changes described below, took 1.3 to 1.5 ms.

## Image networks

`python tools/try_networks.py --target cuda` compiles seven well-known networks. The first try gave the right results, but it was slow. The profile and the generated code showed three reasons:

- **Rows that are too short.** At the end of such a network, images have only 7 x 7 pixels. 32 threads that move together took one row of 7, and 25 of them had nothing to do. Now they take several rows.
- **A sum inside a sum.** The average over the last image had been fused with the convolution before it. That kernel had only 512 results, so few threads shared most of its work. In ResNet-18, it took a third of the time. Now the convolution gets its own kernel.
- **One launch for too much work.** The compiler counted a 3 x 3 convolution as one multiplication per round, not as nine. So it took SqueezeNet for a tiny network and used the single launch, without unroll and jam.

| | first try | now | ONNX Runtime |
|---|---|---|---|
| MobileNetV2 | 4.10 ms | 1.30 ms | 1.57 ms |
| ShuffleNetV2 | 4.49 ms | 0.96 ms | 1.45 ms |
| SqueezeNet | 6.99 ms | 1.17 ms | 0.86 ms |
| DenseNet-121 | 11.57 ms | 6.51 ms | 5.50 ms |
| EfficientNet-Lite4 | 9.54 ms | 4.44 ms | 3.40 ms |
| ResNet-18 | 10.78 ms | 3.13 ms | 2.27 ms |
| ResNet-50 | 19.86 ms | 7.76 ms | 4.53 ms |

The numbers for *now* are in [networks_cuda.json](../results/networks_cuda.json). They include Winograd's method, which the next section explains. The first try was measured in another session and with a shorter warm-up, so a part of the difference can come from the clock of the GPU (see below). The language model did not get faster, because its rows are long.

## Fewer multiplications

After that, ResNet still spent most of its time in 3 x 3 convolutions. [winograd.py](../models/winograd.py) computes them with 4 multiplications per result and not with 9. For that, it first adds up neighbouring pixels in 16 ways, and it needs more sums at the end. The compiler did not have to change: the method is written with ordinary tensors, and it becomes three kernels, one of them a normal matrix multiply.

One convolution on its own, with as many outputs as inputs:

| channels | image | usual method | Winograd |
|---|---|---|---|
| 64 | 56 x 56 | 0.21 ms | 0.35 ms |
| 128 | 28 x 28 | 0.24 ms | 0.27 ms |
| 256 | 14 x 14 | 0.63 ms | 0.24 ms |
| 512 | 7 x 7 | 1.35 ms | 0.31 ms |

The extra sums grow with the number of channels, but the multiplications grow with its square. So the method pays off with many channels, and the importer uses it from 256 on. In the whole networks, 128 was equally fast and 64 a little slower. With 256, ResNet-18 went from 4.55 to 3.11 ms and ResNet-50 from 9.47 to 7.49 ms, measured in the same session.

There is a version for squares of 4 x 4 results, with only 2.25 multiplications per result. It made the two networks 3% faster, but its rounding errors were up to 9 times as large in the single convolutions. It is not in the code.

## A cold clock

The first version of these measurements ran every network ten times to warm up. In one session, all numbers were suddenly much slower, also those of ONNX Runtime. The reason is that the T4 saves power: without work, its processors run at 300 MHz and not at more than 1,300. When work arrives, it raises the clock in steps, and that takes between a few tenths of a second and a few seconds. ResNet-18 took 5.6 ms at first and 3.1 ms after 40 more runs.

Now every measurement starts after 3 seconds of work, for this compiler and for the others.

## Two rounds of improvements for reading

The first version read 3,091 tokens per second and wrote 179. The profile pointed at the matrix multiplies, and the generated code showed why:

- **Too many load instructions when reading.** A thread computed 4 results at once and needed 5 loads for 4 multiplications. A tile of 4 x 4 results needs 8 numbers for 16 multiplications.
- **One load per 16-bit weight.** Now two weights share a 32-bit word and arrive together.

Blocks with split sums also became smaller, 256 threads and not 512, and threads that need the same weights now sit in the same block.

After that it read 7,705 tokens per second and wrote 312, so 2.5 and 1.7 times as many. All changes were measured together, so these numbers do not say how much each one brought.

The second round was about loads again, and reached 11,475:

- **Four numbers per instruction.** A sum now takes four columns per round. Four neighbours of `x` arrive as one `float4`.
- **Better neighbours.** Before, a thread computed 4 results side by side, so 32 threads needed 128 numbers from 4 different pieces of memory for every load. Now the 4 results of a thread lie far apart and the threads are neighbours. Every load brings one or two pieces.

In the kernel for `gate_proj` and `up_proj`, one round now does 128 multiplications with 20 load instructions.

A larger tile was tried too. With 8 x 8 results per thread, the kernels for a prompt took 38.9 ms in total, with 4 x 4 only 25.8 to 26.5 ms. More results need more registers, up to 254 per thread in the largest kernel, and a processor then has room for fewer threads.

## More threads, but slower

A T4 processor can hold 1,024 threads. In the single launch, that was slower than 512:

| threads per block | writing, tokens/s |
|---|---|
| 1,024 | 287 |
| 512 | 386 |

All threads of a processor share its registers. With 1,024 threads, each gets 64. The compiled kernel needs up to 128, so `nvcc` had to move numbers to slower memory and back (`-Xptxas -v` shows this as *spill*). With 512 threads, nothing is moved. That is the most likely reason; it was not tested on its own.

## Idle processors

With 8-bit weights, writing first reached 464 tokens per second. To see where the time went, a temporary version stored the clock of every processor whenever it arrived at `wait_for_all`, and when it was allowed to go on. A T4 has 40 processors, and on average each one worked only 47% of the time.

| stage | share of the time | processors at work, on average |
|---|---|---|
| `gate_proj` and `up_proj` | 21% | 90% |
| queries, keys and values | 19% | 29% |
| `down_proj` | 16% | 43% |

Queries, keys and values have work for 18 + 6 + 6 blocks. They could run side by side, but all three started at block 0. Now each stage begins where the one before has ended. This stage then needed 45% fewer clock cycles, and writing went from 464 to between 514 and 523 tokens per second.

Three other ideas did not help, so they are not in the code:

| idea | writing, tokens/s |
|---|---|
| none of them | 523 |
| request the numbers of 2, 3 or 5 rounds before using the first | 458, 502, 490 |

| idea | writing, tokens/s |
|---|---|
| none of them | 514 |
| split `down_proj` and others into twice or four times as many blocks | 500, 500 |

| idea | writing, tokens/s |
|---|---|
| none of them | 464 |
| 8 or 16 columns per round of a sum and not 4 | 436, 392 |

The second one is a surprise: twice as many processors work on `down_proj`, and a token still takes as long. The time of such a small stage is probably set by how long a single load takes, and not by the number of threads.

## Where the rest of the time goes

- **Writing:** a token takes 1.9 ms. Reading all 8-bit weights once, about 135 MB, would take about 0.6 ms at the 241 GB/s that cuda-llm-engine measured. Most of the rest is waiting: about 300 times, all blocks wait for each other.
- **Softmax and the norms** have only 1 to 9 rows for one token, so most processors have nothing to do there. Together they take about 16% of the time. The newest version of cuda-llm-engine shares one row between several blocks and writes 619 to 650 tokens per second.
- **Reading** is as fast as in cuda-llm-engine, which read 11,612 tokens per second with 16 bits. That engine copies parts of the inputs into shared memory first. The generated kernels reach the same speed without it.

## Test yourself

1. Why does fusion help more with writing than with reading?
2. Why does unroll and jam do nothing for a single token?
3. 576 results, 256 threads per block, 8 groups of 32: how many blocks are there? How many threads work on one result?
4. Why does each version run several times, in turns with the others?
5. Why can fewer threads be faster?
6. 8-bit weights have half as many bytes as 16-bit weights. Why is writing not twice as fast?
7. Why did it help to start each stage at another processor?
8. Why does a benchmark have to warm up for a few seconds, and not for a few runs?
9. A convolution has 512 results of 7 x 7. How many of 32 threads work if each group takes one row? And if it takes several?
10. Winograd's method needs fewer than half of the multiplications. Why is it slower with 64 channels?
11. What would you build next to make writing faster, and how would you check that it worked?
