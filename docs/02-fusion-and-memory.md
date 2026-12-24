# 2. Which kernels, and where the numbers lie

Putting *all* formulas into each other would give one kernel, and it would be terribly slow. This part is about the decisions in between.

## When fusing is wrong

```python
y = x @ a @ b
```

Each number of `y` needs a whole row of `x @ a`. All numbers in a row of `y` need the *same* row. Fused into one kernel, every number of `x @ a` would be computed again for each of them, hundreds of times.

So for every tensor, [fuse.py](../compiler/fuse.py) counts:

```
repeats = how often the kernels would compute it / how many numbers it has
```

- **Repeats of at most 1:** fuse it. Nothing is computed twice.
- **A few repeats of something cheap:** fuse it too, if storing it would not save any memory reads.
- **Otherwise:** store it. It gets its own kernel.

There is one exception. `relu(x @ w).mean()` computes nothing twice, but as one kernel it has very few results and very much work, and few threads can share it. So a sum inside another sum gets its own kernel, unless both are axes of the same sum.

The compiler goes from the results back to the inputs. When it reaches a tensor, it already knows all kernels that use it.

## Rows that share a sum

Softmax divides every number of a row by the sum of that row. By the rule above, the sum would be computed once per number. But the threads can work together: a block of threads takes one row, each thread adds up its share, and all of them use the total.

The compiler calls such kernels `rows`. It finds out by itself that softmax, RMSNorm and group normalisation fit this form, even with other steps before and after them.

The shares are put together in two steps, in `combine_row` in [cuda.h](../compiler/runtime/cuda.h). First, the 32 threads that move together swap numbers directly (`__shfl_xor_sync`), as in a tournament: after 5 rounds, each of them has the sum of all 32. Then each group of 32 puts its sum into shared memory, and the same tournament adds up these sums. `__syncthreads()` makes everybody wait before and after the writing, because otherwise a thread could read an old number.

## Filling the GPU

In a matrix multiply, 32 threads that move together compute 32 neighbours in a row of the result. When a language model writes one token, there are only 576 results, and 576 threads leave most of the GPU idle. So with few results, several groups of threads split the sums. `groups_for` in [cuda.h](../compiler/runtime/cuda.h) decides that when the kernel starts, because only then is the number of tokens known.

The 32 neighbours need not be in one row. In an image of 7 x 7, a row has work for only 7 threads, and the other 25 would do nothing. Then `column_axes` in [codegen.py](../compiler/codegen.py) counts through several axes as if they were one.

With many results, no sum is split. Then a block takes the same columns for up to 8 different rows, because those need the same weights at about the same time. `find_place` gives every thread its results.

There is a limit to this. One token still gives only 576 / 32 = 18 blocks, and a T4 has 40 processors that each work on whole blocks. More groups make the blocks bigger, but they do not give the other processors any work.

## The order of the numbers in memory

32 GPU threads move together, and memory arrives in pieces of up to 128 bytes, or 32 numbers. It is ideal if the 32 threads need 32 neighbours. A CPU core works alone and prefers the numbers of one sum side by side.

In the LLM engine, that was decided separately for every kernel. Here `choose_layouts` in [plan.py](../compiler/plan.py) tries each axis of a tensor as the innermost one and estimates how many pieces of memory all kernels need together. It picks columns for the GPU and rows for the CPU, from the same network.

It also changes something that the first version of the engine missed: the keys in the KV cache. Neighbouring threads compare one query with *different* tokens, so the compiler puts the same number of all tokens side by side.

## Unroll and jam

```
y[t, r] = sum over i of x[t, i] * w[r, i]
```

`w[r, i]` does not depend on `t`. A thread that computes `t`, `t+1`, `t+2` and `t+3` together loads each weight once instead of four times. The compiler looks for the axis that saves the most memory traffic this way. If the length is not a multiple of 4, a second kernel does the rest.

On the GPU, a thread also takes 4 results along the other axis, so it computes a tile of 4 x 4 results. Each round of the sum then does 16 multiplications with only 4 + 4 numbers, where the simple version loads 2 numbers for a single multiplication.

The code generator needs little for this. It writes the formula 16 times, and because equal formulas are one object, every shared number is loaded once.

## Five smaller ones

- **Loops without conditions.** A sum over two joined tensors would check in every round which one it is in. It becomes two loops.
- **16-bit weights.** The model file has its weights in *bfloat16*, the upper half of a float. The compiler notices that the lower half is always zero and stores 16 bits. The results stay exactly the same.
- **Several weights per load.** On the GPU, two 16-bit or four 8-bit weights that a sum needs one after the other are stored in one 32-bit word, so one instruction loads them all.
- **Four numbers per load.** A GPU thread can load 2 or 4 neighbours with one instruction, if their address is a multiple of that. The compiler takes four rounds of a sum at once and looks for such neighbours.
- **Shared memory for temporary tensors.** Once the last kernel has read a tensor, its place is free for another one.

## 8-bit weights

`c.quantized(w)` stores a table in 8 bits per number: whole numbers from -127 to 127, and a scale for each row. The scale is the largest weight of the row divided by 127. This rounds the weights, so it is a choice of the user and not of the compiler.

For the compiler, it is an ordinary multiplication of two weights:

```
y[t, r] = sum over i of x[t, i] * (w[r, i] * scale[r])
```

Two general rules turn this into fast code:

- **Pull factors out of sums.** `scale[r]` is the same in every round. `pull_out` in [expr.py](../compiler/expr.py) moves it behind the sum, so it costs one multiplication per result.
- **Store numbers in as few bits as possible.** `pack` in [program.py](../compiler/program.py) sees that all numbers of `w` are small whole numbers and stores them in 8 bits. It would do that for any other weight, too.

## One launch for everything

Starting a kernel takes several microseconds. For one token, the language model needs 392 kernels that each have only a little to do, so starting them costs more than their work.

So the compiler also writes one large kernel, `all_kernels`, with all others as *stages*. It is started once. One block per processor stays on the GPU until the end, and `Teams` in [cuda.h](../compiler/runtime/cuda.h) deals out the work of each stage.

- **Waiting.** A stage may only start when the numbers that it reads are finished, also those from other blocks. `__syncthreads()` works only inside a block, so `wait_for_all` counts in global memory how many blocks have arrived.
- **Waiting less often.** The queries, keys and values of a layer do not need each other. `sort_by_levels` puts such kernels side by side, with no wait in between. Then their results must not share memory, so the memory is planned after the sorting.
- **Using all processors.** Many stages have work for only a few blocks. `Teams` lets each stage begin at the block after the last one of the stage before, so queries, keys and values are computed by different processors at the same time.
- **When.** The stages do without unroll and jam. The program decides at every start: a few tokens use the single launch, a long prompt uses separate kernels.

## How it is tested

- **Random networks.** `tests/test_random.py` builds networks out of random steps and compares them with NumPy, with random optimisations switched off. This found a real bug: a network whose result was directly one of its inputs returned garbage.
- **Real networks** are compared with PyTorch.
- **CUDA without a GPU.** The kernels also run on the CPU through a [small stand-in](../compiler/runtime/fake/cuda_runtime.h), with all threads in both orders. Four blocks run at the same time, because `wait_for_all` needs that. If threads or blocks do not wait for each other correctly, the results usually differ.
- **Which kernels come out** is tested too. A compiler can be right and still have lost an optimisation.

## Test yourself

1. Why does `x @ a @ b` need two kernels, but `(x @ a).relu()` only one?
2. Softmax needs the largest number of a row, then a sum, then a division. Why can one kernel do it all?
3. Why does the GPU want the weights by columns and the CPU by rows?
4. What does unroll and jam save, and what limits how far you can take it?
5. Why does each row of an 8-bit table have its own scale? And why may the scale leave the sum?
6. Two temporary tensors share memory. What would go wrong if the compiler got the last use of one of them wrong?
7. Why does `wait_for_all` need `__threadfence()`? And what would happen if there were more blocks than the GPU can run at the same time?
8. Where can this cost estimate be wrong? What would you measure to improve it?
