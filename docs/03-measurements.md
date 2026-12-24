# 3. What it brings

`python benchmark.py --target cuda --profile` switches the optimisations on one after the other. These are medians of 3 runs on a Tesla T4 in Google Colab. The numbers are in [benchmark_cuda.json](../results/benchmark_cuda.json).

## The language model

SmolLM2-135M, reading a prompt of 256 tokens and then writing 128:

| | kernels per run | reading, tokens/s | writing, tokens/s |
|---|---|---|---|
| one kernel per operation | 1,298 | 964 | 161 |
| + fusion | 392 | 956 | 214 |
| + memory layout | 392 | 2,917 | 256 |
| + unroll and jam | 392 | 8,496 | 261 |
| + 16-bit weights | 392 | 11,499 | 341 |
| + one launch | 392 | 11,050 | 421 |
| + 8-bit weights | 392 | 12,259 | 507 |

**Fusion** removes two thirds of the kernels and makes writing a third faster. It hardly helps with reading. There, almost all of the time goes into the large matrix multiplies, and fusion does not make those faster.

**The memory layout** makes reading 3 times as fast. Before, 32 threads that move together loaded numbers from 32 distant places.

**Unroll and jam** makes reading another 2.9 times as fast, but does nothing for writing. With a single token there is only one row, so there are no neighbouring tokens to share the weights with.

**16-bit weights** help both. Half as many bytes have to come from memory, and one instruction loads two weights.

**One launch** makes writing 23% faster. A prompt of 256 tokens still uses separate kernels, so reading should not change. The small difference shows how much such numbers vary.

**8-bit weights** make writing another 20% faster and reading 11%. Unlike all other steps, this one changes the results, because it rounds the weights. `python tools/check_int8.py --target cuda --tokens 6000` lets the model predict the documentation of this project, 4,925 tokens:

| | original weights | 8 bits |
|---|---|---|
| perplexity, lower is better | 24.97 | 25.02 |

In 96.2% of the cases, the most likely next token stays the same.

## The U-Net

| | kernels | time |
|---|---|---|
| one kernel per operation | 128 | 2.88 ms |
| + fusion | 39 | 2.66 ms |
| + memory layout | 39 | 2.69 ms |
| + unroll and jam | 39 | 1.39 ms |
| + 16-bit weights | 39 | 1.31 ms |
| + one launch | 39 | 1.31 ms |
| PyTorch | | 3.90 ms |
| PyTorch with `torch.compile` | | 2.95 ms |

The last two steps change nothing here. The weights of this network are real 32-bit numbers, and its kernels are so large that the compiler never uses a single launch.

In seven sessions, PyTorch took 3.9 to 4.5 ms, `torch.compile` 2.3 to 4.0 ms, and the compiler 1.3 to 1.9 ms. The newest version, with the changes described below, took 1.3 to 1.5 ms.

## Image networks

`python tools/try_networks.py --target cuda` compiles seven well-known networks. The first try gave the right results, but it was slow. The profile and the generated code showed three reasons:

- **Rows that are too short.** At the end of such a network, images have only 7 x 7 pixels. 32 threads that move together took one row of 7, and 25 of them had nothing to do. Now they take several rows.
- **A sum inside a sum.** The average over the last image had been fused with the convolution before it. That kernel had only 512 results, so few threads shared most of its work. In ResNet-18, it took a third of the time. Now the convolution gets its own kernel.
- **One launch for too much work.** The compiler counted a 3 x 3 convolution as one multiplication per round, not as nine. So it took SqueezeNet for a tiny network and used the single launch, without unroll and jam.

| | before | after | ONNX Runtime |
|---|---|---|---|
| MobileNetV2 | 4.10 ms | 1.27 ms | 1.32 ms |
| ShuffleNetV2 | 4.49 ms | 1.92 ms | 1.99 ms |
| SqueezeNet | 6.99 ms | 1.23 ms | 0.95 ms |
| DenseNet-121 | 11.57 ms | 6.73 ms | 5.67 ms |
| EfficientNet-Lite4 | 9.54 ms | 4.84 ms | 3.45 ms |
| ResNet-18 | 10.78 ms | 4.94 ms | 2.38 ms |
| ResNet-50 | 19.86 ms | 10.41 ms | 4.81 ms |

*Before* was measured in another session. The U-Net gained too, from 1.64 to 1.31 ms. The language model stayed the same, because its rows are long.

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

- **Writing:** a token takes 2.0 ms. Reading all 8-bit weights once, about 135 MB, would take about 0.6 ms at the 241 GB/s that cuda-llm-engine measured. Most of the rest is waiting: about 300 times, all blocks wait for each other.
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
8. A convolution has 512 results of 7 x 7. How many of 32 threads work if each group takes one row? And if it takes several?
9. What would you build next to make writing faster, and how would you check that it worked?
