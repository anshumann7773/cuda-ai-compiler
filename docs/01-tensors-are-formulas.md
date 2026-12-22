# 1. Tensors are formulas

A neural network is a list of steps: multiply by a table, add, apply a curve, add up. A program can run each step with one GPU kernel. That is simple, but every step then writes its whole result to memory, and the next one reads it back. On a GPU, memory is usually the slow part.

A compiler sees the whole network first and can do better. This one works in five steps:

```
network -> formulas -> kernels -> memory plan -> CUDA or C++ code
tensor.py  expr.py    fuse.py     plan.py        codegen.py
```

## The main idea

A tensor in this compiler has a shape and a *formula* for the number at one position:

```
c = a + b               c[i, j] = a[i, j] + b[i, j]
c = a.transpose(0, 1)   c[i, j] = a[j, i]
c = a.sum(1)            c[i]    = sum over k of a[i, k]
c = a @ b               c[i, j] = sum over k of a[i, k] * b[k, j]
```

To join two steps, the compiler puts one formula into the other. Take one layer of a network:

```python
y = (x @ w + b).relu()
```

`relu` asks for the number at `[i, j]` of the sum, which asks for the same position of `x @ w`, and so on. What comes out is one formula for the whole layer:

```
y[i, j] = max(sum over k of x[i, k] * w[k, j] + b[j], 0)
```

This is *operator fusion*. It needs no list of known patterns such as "matmul, then add, then relu". Any chain of steps works.

## Reshaping costs nothing

Transposing, slicing, padding or joining tensors only changes *positions*. In the formula, `a.transpose(0, 1)` swaps `i` and `j`, and no number moves. In the finished program these steps have disappeared.

Changing the shape is harder, because it brings divisions. Group normalisation, for example, turns 16 channels of 64 x 256 pixels into 8 groups and back again. The position in memory becomes:

```
32768*g + 16384*(i / 16384) + 256*(i / 256 % 64) + i % 256
```

That is just `32768*g + i`. The compiler finds this out with a few rules in [expr.py](../compiler/expr.py):

- `(a / k) * k + a % k` is `a`
- `(8*a + b) / 8` is `a`, if `b` is known to stay below 8
- `a / 4 / 2` is `a / 8`

The second rule needs *bounds*: every formula knows its smallest and largest possible value. Bounds also remove conditions that are always true, and prove that a position lies inside an array.

## Equal formulas are one object

`make` in `expr.py` looks up every new formula in a table. If it exists already, the old object is returned. So work that appears twice in a network is found without searching: it is the same object. Compilers call this *hash-consing*, and using it to avoid repeated work *common subexpression elimination*.

## Sizes that are not known yet

A language model reads a different number of tokens each time. Such a size is a `symbol`, a variable with bounds, and it can appear in shapes and positions. The generated kernels take it as an argument, so one program works for every text length.

## Test yourself

1. What is `y[i, j]` for `y = (a + b).transpose(0, 1)`?
2. Why does a transpose cost nothing here, but often costs a copy in a program without a compiler?
3. Why is `(8*a + b) / 8 = a` only right if `b` stays below 8?
4. What would go wrong if two equal formulas could be different objects?
5. PyTorch normally runs one kernel per operation. What does it gain from that, compared with a compiler?
