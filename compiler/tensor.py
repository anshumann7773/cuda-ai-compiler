"""Tensors: the front end of the compiler.

A tensor is a shape and a *formula*, which says how to compute the number at one position
from numbers of other tensors:

    y = a + b            y[i, j] = a[i, j] + b[i, j]
    y = a.permute(1, 0)  y[i, j] = a[j, i]
    y = a.sum(1)         y[i]    = sum over k of a[i, k]

Nothing is computed here. Reshaping, slicing or repeating a tensor only changes positions
inside a formula, so it costs nothing in the finished program.

`kind` tells the compiler what a tensor costs:

    input, weight, state    already in memory
    view                    only changes positions
    map                     one calculation per number
    reduce                  a sum or maximum over the last axis of its argument
    write                   puts new numbers into a state (the KV cache of a language model)
"""
import functools
import itertools
import math

import numpy as np

from compiler import expr
from compiler.expr import Expr, wrap

_numbers = itertools.count()
_inside_operation = 0


def operation(method):
    """Marks the result of a whole operation, such as softmax, which has several steps.

    The mark gives kernels their names. With fusion switched off, every marked tensor gets
    its own kernel, as in a program that calls one library function per operation.
    """
    @functools.wraps(method)
    def wrapped(*args, **options):
        global _inside_operation
        _inside_operation += 1
        try:
            result = method(*args, **options)
        finally:
            _inside_operation -= 1
        if not _inside_operation and result.kind in ("map", "reduce") and not result.operation:
            result.operation = method.__name__.strip("_").replace("truediv", "div")
        return result
    return wrapped


def size_of(x):
    return x if isinstance(x, Expr) else wrap(x, "int")


def largest(size):
    return size.bounds[1]


def symbol(name, low, high):
    """A size that is only known when the program runs, such as the length of a text."""
    return expr.var(name, low, high)


class Tensor:
    def __init__(self, kind, shape, args=(), formula=None, name=None, type="float", **extra):
        self.kind, self.args, self.formula, self.type = kind, tuple(args), formula, type
        self.shape = tuple(size_of(s) for s in shape)
        self.number = next(_numbers)
        self.name = name or f"{kind}{self.number}"
        self.operation = None
        self.data = extra.get("data")               # weight: the numbers
        self.reduction = extra.get("reduction")     # reduce: "sum" or "max", and the size
        self.offset = extra.get("offset")           # write: first position in the state
        self.limit = extra.get("limit")             # int input: numbers are below this

    def __repr__(self):
        return f"{self.name}[{', '.join(map(str, self.shape))}]"

    @property
    def rank(self):
        return len(self.shape)

    def largest_size(self):
        return math.prod(largest(s) for s in self.shape)

    # --- one calculation per number ---

    @operation
    def __add__(self, other): return map_tensors(expr.add, self, other)
    @operation
    def __mul__(self, other): return map_tensors(expr.multiply, self, other)
    @operation
    def __sub__(self, other): return map_tensors(lambda a, b: a - b, self, other)
    @operation
    def __truediv__(self, other): return divide(self, other)
    __radd__, __rmul__ = __add__, __mul__
    def __rsub__(self, other): return constant(other) - self
    def __rtruediv__(self, other): return constant(other) / self
    def __neg__(self): return self * -1

    @operation
    def exp(self): return self._call("exp")
    @operation
    def sqrt(self): return self._call("sqrt")
    @operation
    def tanh(self): return self._call("tanh")
    @operation
    def erf(self): return self._call("erf")
    @operation
    def relu(self): return maximum(self, 0)
    @operation
    def sigmoid(self): return 1 / (1 + (-self).exp())
    @operation
    def silu(self): return self * self.sigmoid()
    @operation
    def gelu(self, approximate="none"):
        if approximate == "tanh":
            return 0.5 * self * (1 + (math.sqrt(2 / math.pi) * (self + 0.044715 * self * self * self)).tanh())
        return 0.5 * self * (1 + (self * math.sqrt(0.5)).erf())

    def _call(self, name):
        return map_tensors(lambda a: expr.call(name, a), self)

    # --- sums and maxima ---

    def _reduce(self, kind, axes, keep):
        axes = range(self.rank) if axes is None else [axes] if isinstance(axes, int) else axes
        axes = sorted(a % self.rank for a in axes)
        x = self.permute(*[a for a in range(self.rank) if a not in axes], *axes)
        for _ in axes:
            x = Tensor("reduce", x.shape[:-1], [x], reduction=(kind, x.shape[-1]))
        if not keep:
            return x
        result = x.reshape(*[1 if a in axes else s for a, s in enumerate(self.shape)])
        return result

    @operation
    def sum(self, axes=None, keep=False): return self._reduce("sum", axes, keep)
    @operation
    def max(self, axes=None, keep=False): return self._reduce("max", axes, keep)

    @operation
    def mean(self, axes=None, keep=False):
        chosen = range(self.rank) if axes is None else [axes] if isinstance(axes, int) else axes
        count = math.prod(as_int(self.shape[a]) for a in chosen)
        return self._reduce("sum", axes, keep) * (1 / count)

    @operation
    def softmax(self, axis=-1):
        powers = (self - self.max(axis, keep=True)).exp()       # the largest becomes exp(0) = 1
        return powers / powers.sum(axis, keep=True)

    @operation
    def matmul(self, other):
        """self[..., m, k] @ other[..., k, n]. A tensor with one axis counts as a row or a column."""
        if self.rank == 1:
            result = self.reshape(1, *self.shape) @ other
            return result.reshape(*result.shape[:-2], *result.shape[-1:])
        if other.rank == 1:
            result = self @ other.reshape(*other.shape, 1)
            return result.reshape(*result.shape[:-1])
        if self.shape[-1] is not other.shape[-2]:
            raise ValueError(f"cannot multiply {self} and {other}")
        rows = self.reshape(*self.shape[:-1], 1, self.shape[-1])
        columns = other.transpose(-1, -2)
        columns = columns.reshape(*columns.shape[:-2], 1, *columns.shape[-2:])
        return (rows * columns).sum(-1)

    __matmul__ = matmul

    # --- views: only positions change ---

    def _view(self, shape, move):
        """`move` turns a position in the new tensor into a position in this one."""
        return Tensor("view", shape, [self], lambda at, read: read(self, move(at)), type=self.type)

    def copy(self):
        return self._view(self.shape, lambda at: at)

    def permute(self, *axes):
        axes = [a % self.rank for a in axes]
        if axes == list(range(self.rank)):
            return self
        return self._view([self.shape[a] for a in axes],
                          lambda at: [at[axes.index(a)] for a in range(self.rank)])

    def transpose(self, a, b):
        axes = list(range(self.rank))
        axes[a], axes[b] = axes[b], axes[a]
        return self.permute(*axes)

    def expand(self, *shape):
        """Repeats axes of size 1, and adds axes in front."""
        shape = [size_of(s) for s in shape]
        if shape == list(self.shape):
            return self
        skipped = len(shape) - self.rank
        for old, new in zip(self.shape, shape[skipped:]):
            if old is not new and not is_one(old):
                raise ValueError(f"cannot expand {self} to {shape}")
        return self._view(shape, lambda at: [wrap(0, "int") if is_one(s) else at[skipped + a]
                                             for a, s in enumerate(self.shape)])

    def reshape(self, *shape):
        shape = [size_of(s) for s in shape]
        if shape == list(self.shape):
            return self
        # Axes of size 1 can come and go. What is left often matches, even with unknown sizes.
        old = [a for a, s in enumerate(self.shape) if not is_one(s)]
        new = [a for a, s in enumerate(shape) if not is_one(s)]
        front = 0
        while front < min(len(old), len(new)) and self.shape[old[front]] is shape[new[front]]:
            front += 1
        old_rest, new_rest = old[front:], new[front:]
        old_sizes = [as_int(self.shape[a]) for a in old_rest]
        new_sizes = [as_int(shape[a]) for a in new_rest]
        if math.prod(old_sizes) != math.prod(new_sizes):
            raise ValueError(f"cannot reshape {self} to {shape}")

        def move(at):
            result = [wrap(0, "int")] * self.rank
            for a, b in zip(old[:front], new):
                result[a] = at[b]
            position = flatten([at[a] for a in new_rest], new_sizes)
            for a, i in zip(old_rest, unflatten(position, old_sizes)):
                result[a] = i
            return result
        return self._view(shape, move)

    def slice(self, axis, start, size, step=1):
        axis %= self.rank
        first, count = size_of(start), size_of(size)
        beyond = first + (count - 1) * step - self.shape[axis]
        # Sizes can be unknown until the program runs, so this finds only what is wrong for all of them.
        if first.bounds[1] < 0 or count.bounds[1] < 0 or (beyond.bounds[0] >= 0 and count.bounds[0] > 0):
            raise ValueError(f"cannot slice {size} numbers from {start} in steps of {step} "
                             f"out of axis {axis} of {self}")
        shape = [*self.shape[:axis], size, *self.shape[axis + 1:]]
        return self._view(shape, lambda at: [*at[:axis], at[axis] * step + start, *at[axis + 1:]])

    def windows(self, axis, size, stride=1, dilation=1):
        """Adds a last axis that runs over the `size` numbers of a sliding window."""
        axis %= self.rank
        count = (as_int(self.shape[axis]) - dilation * (size - 1) - 1) // stride + 1
        if count < 1:
            raise ValueError(f"a window of {size} numbers does not fit into axis {axis} of {self}")
        shape = [*self.shape[:axis], count, *self.shape[axis + 1:], size]
        return self._view(shape, lambda at: [*at[:axis], at[axis] * stride + at[-1] * dilation,
                                             *at[axis + 1:-1]])

    def repeat_each(self, axis, times):
        """a b c -> a a b b c c"""
        axis %= self.rank
        shape = [s * times if a == axis else s for a, s in enumerate(self.shape)]
        return self._view(shape, lambda at: [*at[:axis], at[axis] // times, *at[axis + 1:]])

    def pad(self, axis, before, after, mode="constant", value=0.0):
        """Makes an axis longer, with a fixed value or with numbers from the other end."""
        axis %= self.rank
        if before == after == 0:
            return self
        size = self.shape[axis]
        shape = [*self.shape[:axis], size + before + after, *self.shape[axis + 1:]]
        if mode == "wrap":
            n = as_int(size)
            return self._view(shape, lambda at: [*at[:axis], (at[axis] - before + n) % n, *at[axis + 1:]])

        def formula(at, read):
            i = at[axis] - before
            inside = read(self, [*at[:axis], i, *at[axis + 1:]])
            return expr.select(i < 0, wrap(value), expr.select(i < size, inside, wrap(value)))
        return Tensor("view", shape, [self], formula, type=self.type)

    def take(self, rows):
        """self[rows]: picks rows by number, as an embedding table does."""
        if rows.limit and rows.limit > largest(self.shape[0]):
            raise ValueError(f"{rows} can be up to {rows.limit - 1}, but {self} has only {self.shape[0]} rows")

        def formula(at, read):
            return read(self, [read(rows, at[:rows.rank]), *at[rows.rank:]])
        return Tensor("map", [*rows.shape, *self.shape[1:]], [self, rows], formula)

    def write(self, axis, start, new):
        """Puts `new` into this state. The result is the state after the change."""
        if self.kind != "state":
            raise ValueError("only a state can be written")
        offset = [start if a == axis else wrap(0, "int") for a in range(self.rank)]
        return Tensor("write", self.shape, [self, new], name=self.name, offset=offset)


def is_one(size):
    return size.op == "int" and size.value == 1


def as_int(size):
    size = size_of(size)
    if size.op != "int":
        raise ValueError(f"this operation needs a fixed size, not {size}")
    return size.value


def flatten(position, sizes):
    result = wrap(0, "int")
    for i, s in zip(position, sizes):
        result = result * s + i
    return result


def unflatten(position, sizes):
    result = []
    for s in reversed(sizes[1:]):
        result.append(position % s)
        position = position // s
    return ([position] if sizes else []) + result[::-1]


def input(name, *shape, limit=None):
    """Data that changes from run to run. With `limit`, whole numbers below that limit."""
    return Tensor("input", shape, name=name, type="int" if limit else "float", limit=limit)


def weight(data, name=None):
    data = np.asarray(data, np.float32)
    return Tensor("weight", data.shape, name=name, data=data)


def quantized(data, name=None):
    """A weight in 8 bits per number: whole numbers from -127 to 127, and a scale for each row.

    This rounds the weights, so the results change a little. The multiplication by the scale is
    free: in a matrix product it leaves the sum, see `pull_out` in expr.py. So this is a view.
    """
    data = np.asarray(data, np.float32)
    scale = np.abs(data).max(-1, keepdims=True) / 127
    scale[scale == 0] = 1
    numbers, scales = weight(np.round(data / scale), name), weight(scale[..., 0], f"{name}.scale")
    return Tensor("view", data.shape, [numbers, scales],
                  lambda at, read: read(numbers, at) * read(scales, at[:-1]))


def state(name, *shape):
    """Memory that keeps its numbers between runs. Starts with zeros."""
    return Tensor("state", shape, name=name)


def constant(value):
    return Tensor("view", (), (), lambda at, read: wrap(value))


def arange(size, start=0):
    """start, start + 1, ... as whole numbers, to be used in `where`."""
    return Tensor("view", [size], (), lambda at, read: at[0] + start, type="int")


def map_tensors(function, *tensors):
    tensors = [t if isinstance(t, Tensor) else constant(t) for t in tensors]
    shape = []
    for axis in range(-max(t.rank for t in tensors), 0):
        sizes = [t.shape[axis] for t in tensors if t.rank >= -axis]
        shape.append(next((s for s in sizes if not is_one(s)), sizes[0]))
    tensors = [t.expand(*shape) for t in tensors]
    return Tensor("map", shape, tensors, lambda at, read: function(*(read(t, at) for t in tensors)))


@operation
def divide(a, b): return map_tensors(lambda x, y: expr.call("div", x, y), a, b)
@operation
def maximum(a, b): return map_tensors(lambda x, y: expr.call("max", x, y), a, b)
@operation
def minimum(a, b): return map_tensors(lambda x, y: expr.call("min", x, y), a, b)


@operation
def where(smaller, larger, yes, no):
    """yes where smaller < larger, otherwise no."""
    return map_tensors(lambda a, b, x, y: expr.select(a < b, x, y), smaller, larger, yes, no)


def concat(tensors, axis):
    """Joins tensors along one axis."""
    axis %= tensors[0].rank
    for t in tensors[1:]:
        if t.rank != tensors[0].rank or any(a is not b for k, (a, b) in enumerate(zip(t.shape, tensors[0].shape))
                                            if k != axis):
            raise ValueError(f"cannot join {tensors[0]} and {t} along axis {axis}")
    ends = list(itertools.accumulate(t.shape[axis] for t in tensors))

    def formula(at, read):
        parts = [read(t, [*at[:axis], at[axis] - (end - t.shape[axis]), *at[axis + 1:]])
                 for t, end in zip(tensors, ends)]
        result = parts[-1]
        for part, end in zip(parts[-2::-1], ends[-2::-1]):
            result = expr.select(at[axis] < end, part, result)
        return result
    shape = [*tensors[0].shape[:axis], ends[-1], *tensors[0].shape[axis + 1:]]
    return Tensor("view", shape, tensors, formula)
