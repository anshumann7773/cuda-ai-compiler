# 3. What it brings

`python benchmark.py --target cuda --profile` switches the optimisations on one after the other. These are medians of 3 runs on a Tesla T4 in Google Colab. The numbers are in [benchmark_cuda.json](../results/benchmark_cuda.json).

## The language model

SmolLM2-135M, reading a prompt of 256 tokens and then writing 128:

| | kernels per run | reading, tokens/s | writing, tokens/s |
|---|---|---|---|
| one kernel per operation | 1,298 | 271 | 102 |
| + fusion | 392 | 274 | 125 |
| + memory layout | 392 | 2,522 | 217 |
| + unroll and jam | 392 | 5,080 | 220 |
| + 16-bit weights | 392 | 7,705 | 312 |

**Fusion** removes two thirds of the kernels, but it hardly helps with reading. There, almost all of the time goes into the large matrix multiplies, and fusion does not make those faster.

**The memory layout** matters most: reading becomes 9 times faster. Before, 32 threads that move together loaded numbers from 32 distant places.

**Unroll and jam** doubles the reading speed, but does nothing for writing. With a single token there is only one row, so there are no neighbouring tokens to share the weights with.

**16-bit weights** help both. Half as many bytes have to come from memory, and one instruction loads two weights.

## The U-Net

| | kernels | time |
|---|---|---|
| one kernel per operation | 128 | 3.09 ms |
| + fusion | 39 | 2.91 ms |
| + memory layout | 39 | 2.86 ms |
| + unroll and jam | 39 | 1.94 ms |
| + 16-bit weights | 39 | 1.92 ms |
| PyTorch | | 4.39 ms |
| PyTorch with `torch.compile` | | 4.03 ms |

The weights of this network are real 32-bit numbers, so the compiler cannot pack them.

`torch.compile` took 2.93 ms in an earlier session, so its time varies. The compiler was faster in both.

## Learning from the first try

The first version read 3,091 tokens per second and wrote 179. The profile pointed at the matrix multiplies, and the generated code showed why:

- **Too many load instructions when reading.** A thread computed 4 results at once and needed 5 loads for 4 multiplications. A tile of 4 x 4 results needs 8 numbers for 16 multiplications.
- **One load per 16-bit weight.** Now two weights share a 32-bit word and arrive together.

Blocks with split sums also became smaller, 256 threads and not 512, and threads that need the same weights now sit in the same block.

Now it reads 2.5 times and writes 1.7 times as fast. All changes were measured together, so these numbers do not say how much each one brought.

## Where the rest of the time goes

- **Writing:** a token takes about 3.2 ms and needs 392 kernel launches. Many kernels finish in about 10 microseconds, close to the least a launch takes in this measurement. The hand-written engine puts a whole token into one launch. Also, 576 results make only 18 blocks, so at least 22 of the T4's 40 processors have nothing to do in those kernels.
- **Reading:** the hand-written engine is 1.4 times as fast. Its threads copy parts of the inputs into shared memory first. The compiler does not do that yet.

## Test yourself

1. Why does fusion help more with writing than with reading?
2. Why does unroll and jam do nothing for a single token?
3. 576 results, 256 threads per block, 8 groups of 32: how many blocks are there? How many threads work on one result?
4. Why does each version run several times, in turns with the others?
5. What would you build next to make writing faster, and how would you check that it worked?
