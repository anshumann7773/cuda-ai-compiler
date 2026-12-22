"""Three decisions about memory, made after fusion.

choose_layouts  in which order the numbers of each tensor lie in memory
choose_jam      which numbers of the result one thread should compute together
plan_memory     which temporary tensors can use the same memory, one after the other
"""
import math
from dataclasses import dataclass

import numpy as np

from compiler import expr
from compiler.expr import wrap
from compiler.fuse import is_loop
from compiler.tensor import as_int, flatten, largest

LINE = {"cuda": 32, "cpu": 16}      # floats that memory delivers in one piece
CACHE = 1 << 20                     # numbers in smaller arrays probably come from a cache
ALIGNMENT = 256
SHORT = 4                           # loops with so few rounds are written out


@dataclass(frozen=True)
class Layout:
    """The axes of a tensor, from the one with the largest steps in memory to the smallest.

    With `shared`, two 16-bit or four 8-bit neighbours along that axis share one 32-bit word.
    """
    order: tuple
    shared: int = None
    per_word: int = 1

    def address(self, index, shape):
        """The number of the word. With shared words, `index` already counts words."""
        sizes = [as_int(s) // self.per_word if a == self.shared else s for a, s in enumerate(shape)]
        return flatten([index[a] for a in self.order], [sizes[a] for a in self.order])

    def arrange(self, data):
        """Puts the numbers of a weight into this order."""
        if self.shared is None:
            return np.ascontiguousarray(data.transpose(self.order))
        bits = data.view(f"uint{8 * data.itemsize}").astype(np.uint32)
        words = sum(bits.take(range(k, data.shape[self.shared], self.per_word), self.shared)
                    << 32 // self.per_word * k for k in range(self.per_word))
        return np.ascontiguousarray(words.astype(np.uint32).transpose(self.order))


def natural(tensor):
    return Layout(tuple(range(tensor.rank)))


def at_start(formula, one=None):
    """The value of an int formula with all variables at 0, except `one`, which is 1."""
    new = {v: wrap(int(v is one), "int") for v in formula.free}
    # Positions that come from data are unknown. 0 is as good as any other.
    new |= {e: wrap(0, "int") for e in expr.walk(formula) if e.op == "load"}
    return expr.substitute(formula, new).value if new else formula.value


def neighbour_variable(kernel, index, target):
    """The variable that differs between numbers that are computed at the same moment.

    On a GPU, 32 threads move together, each with its own number of the result. A CPU core
    works alone and goes through its innermost loop.
    """
    if target == "cpu":
        loops = [v for v in frozenset().union(*(i.free for i in index)) if is_loop(v)]
        if loops:
            return max(loops, key=lambda v: v.value[0])
    return kernel.space[-1][0] if kernel.space else None


def access_cost(kernel, index, tensor, layout, target):
    """Pieces of memory that one access needs: 1 / LINE if neighbours use the same piece."""
    variable = neighbour_variable(kernel, index, target)
    if variable is None:
        return 1
    address = layout.address(index, [wrap(largest(s), "int") for s in tensor.shape])
    step = abs(at_start(address, variable) - at_start(address))
    return min(max(step, 1), LINE[target]) / LINE[target]


def choose_layouts(kernels, outputs, target, enabled=True):
    """Tries every axis as the one whose neighbours lie side by side."""
    accesses = {}
    for kernel in kernels:
        accesses.setdefault(kernel.buffer, []).append((kernel, kernel.store_index))
        for load in kernel.loads():
            accesses.setdefault(load.value, []).append((kernel, load.args))

    layouts = {}
    for tensor, uses in accesses.items():
        choices = [natural(tensor)]
        if enabled and tensor.kind != "input" and tensor not in outputs:
            axes = range(tensor.rank)
            choices += [Layout((*(b for b in axes if b != a), a)) for a in axes]
        layouts[tensor] = min(choices, key=lambda layout: sum(
            kernel.evaluations(index) * access_cost(kernel, index, tensor, layout, target)
            for kernel, index in uses))
    return layouts


def share_words(kernels, layouts, packed):
    """Lets a thread load two 16-bit or four 8-bit weights with one instruction.

    They have to be needed one after the other, so they are neighbours along the axis over
    which the kernel adds up.
    """
    loads = [(kernel.evaluations(load.args), load) for kernel in kernels if kernel.kind == "each"
             for load in kernel.loads() if load.value in packed]
    for _, load in sorted(loads, key=lambda item: item[0]):         # the busiest kernel decides
        per_word = 4 // packed[load.value].itemsize
        for a, i in enumerate(load.args):
            if (i.op == "var" and i.value[0] == "i0" and as_int(load.value.shape[a]) % per_word == 0
                    and i.bounds[1] + 1 == as_int(load.value.shape[a]) > SHORT
                    and layouts[load.value].order[-1] != a):
                layouts[load.value] = Layout(layouts[load.value].order, a, per_word)


def choose_jam(kernel, layouts, target, width):
    """Unroll and jam: one thread computes `width` neighbours along one axis together.

    In y[t, r] = sum of x[t, i] * w[r, i], the numbers for t, t+1, t+2 and t+3 need the same
    weights. A thread that computes all four loads each weight once instead of four times.
    Returns the position of the best axis in the kernel's space, or None.
    """
    if kernel.kind != "each" or width < 2:
        return None
    best, most = None, 0
    # On a GPU, the last axis already belongs to the threads that move together.
    axes = kernel.space[:-1] if target == "cuda" else kernel.space
    for a, (variable, size) in enumerate(axes):
        if largest(size) < width:
            continue
        saved = 0
        for load in kernel.loads():
            free = frozenset().union(*(i.free for i in load.args))
            if variable not in free and any(is_loop(v) for v in free):
                cost = access_cost(kernel, load.args, load.value, layouts[load.value], target)
                saved += (kernel.evaluations(load.args) * cost
                          * min(1, 4 * load.value.largest_size() / CACHE))
        if saved > most:
            best, most = a, saved
    return best


def sort_by_levels(kernels):
    """Puts kernels that do not need each other next to each other.

    Returns the kernels in the new order and the level of each. Kernels of one level can run
    at the same time. Everything they read was written on an earlier level.
    """
    written, read = {}, {}                          # tensor -> the last level that did it
    levels = {}
    for kernel in kernels:
        sources = {load.value for load in kernel.loads()}
        earlier = [written.get(t, -1) for t in (*sources, kernel.buffer)] + [read.get(kernel.buffer, -1)]
        level = levels[kernel] = 1 + max(earlier)
        written[kernel.buffer] = level
        for t in sources:
            read[t] = max(read.get(t, -1), level)
    kernels = sorted(kernels, key=levels.get)       # keeps the order within a level
    return kernels, [levels[k] for k in kernels]


def plan_memory(kernels, outputs, reuse=True, levels=None):
    """Gives every temporary tensor a place in one big block of memory.

    With `levels`, kernels of the same level run at the same time.
    A place is free again after the last kernel that reads it. Large tensors choose first.
    Returns the positions in bytes and the size of the block.
    """
    first, last = {}, {}
    for step, kernel in zip(levels or range(len(kernels)), kernels):
        tensor = kernel.buffer
        if tensor.kind != "state" and tensor not in outputs:
            first[tensor] = last[tensor] = step
        for load in kernel.loads():
            if load.value in last:
                last[load.value] = step
    if not reuse:
        first, last = dict.fromkeys(first, 0), dict.fromkeys(last, len(kernels))

    placed, total = {}, 0
    for tensor in sorted(first, key=lambda t: (-t.largest_size(), t.number)):
        size = math.ceil(4 * tensor.largest_size() / ALIGNMENT) * ALIGNMENT
        # Tensors that are needed at the same time must not overlap.
        taken = sorted((start, start + bytes) for other, (start, bytes) in placed.items()
                       if first[other] <= last[tensor] and first[tensor] <= last[other])
        start = 0
        for low, high in taken:
            if low - start >= size:
                break
            start = max(start, high)
        placed[tensor] = start, size
        total = max(total, start + size)
    return {tensor: start for tensor, (start, _) in placed.items()}, total
