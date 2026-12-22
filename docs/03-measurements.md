# 3. What it brings

`python benchmark.py --target cuda --profile` switches the optimisations on one after the other. These are medians of 3 runs on a Tesla T4 in Google Colab. The numbers are in [benchmark_cuda.json](../results/benchmark_cuda.json).

## The language model

SmolLM2-135M, reading a prompt of 256 tokens and then writing 128:

| | kernels per run | reading, tokens/s | writing, tokens/s |
|---|---|---|---|
| one kernel per operation | 1,298 | 963 | 158 |
| + fusion | 392 | 984 | 212 |
| + memory layout | 392 | 3,040 | 258 |
| + unroll and jam | 392 | 8,148 | 248 |
| + 16-bit weights | 392 | 11,475 | 346 |
| + one launch | 392 | 10,670 | 389 |

**Fusion** removes two thirds of the kernels and makes writing a third faster. It hardly helps with reading. There, almost all of the time goes into the large matrix multiplies, and fusion does not make those faster.

**The memory layout** makes reading 3 times as fast. Before, 32 threads that move together loaded numbers from 32 distant places.

**Unroll and jam** makes reading another 2.7 times as fast, but does nothing for writing. With a single token there is only one row, so there are no neighbouring tokens to share the weights with.

**16-bit weights** help both. Half as many bytes have to come from memory, and one instruction loads two weights.

**One launch** makes writing 12% faster. In the session before, it was 22%. A prompt of 256 tokens still uses separate kernels, so reading should not change. The 7% difference shows how much such numbers vary.

## The U-Net

| | kernels | time |
|---|---|---|
| one kernel per operation | 128 | 2.82 ms |
| + fusion | 39 | 2.66 ms |
| + memory layout | 39 | 2.66 ms |
| + unroll and jam | 39 | 1.75 ms |
| + 16-bit weights | 39 | 1.72 ms |
| + one launch | 39 | 1.73 ms |
| PyTorch | | 4.49 ms |
| PyTorch with `torch.compile` | | 3.08 ms |

The last two steps change nothing here. The weights of this network are real 32-bit numbers, and its kernels are so large that the compiler never uses a single launch.

In four sessions, PyTorch took 4.0 to 4.5 ms, `torch.compile` 2.9 to 4.0 ms, and the compiler 1.7 to 1.9 ms.

## Two rounds of improvements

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

## Where the rest of the time goes

- **Writing:** a token takes 2.6 ms. Reading all 16-bit weights once, about 270 MB, would take about 1.1 ms at the 241 GB/s that cuda-llm-engine measured. The rest is waiting: about 300 times, all blocks wait for each other, and in most stages many processors have little to do.
- **Reading:** about as fast as cuda-llm-engine, which reads 11,035 tokens per second. That engine copies parts of the inputs into shared memory first. The generated kernels reach the same speed without it.

## Test yourself

1. Why does fusion help more with writing than with reading?
2. Why does unroll and jam do nothing for a single token?
3. 576 results, 256 threads per block, 8 groups of 32: how many blocks are there? How many threads work on one result?
4. Why does each version run several times, in turns with the others?
5. Why can fewer threads be faster?
6. What would you build next to make writing faster, and how would you check that it worked?
