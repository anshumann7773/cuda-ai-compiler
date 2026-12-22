"""Compiles random networks and compares every result with NumPy.

People test the combinations they think of. Random networks find the others. Each network is
built twice, once from the compiler's tensors and once from NumPy arrays.
"""
import numpy as np
import pytest

import compiler as c


class RandomNetwork:
    def __init__(self, seed, steps=12):
        self.random = np.random.default_rng(seed)
        self.inputs, self.pairs = {}, []
        self.add_input()
        self.add_weight()
        for _ in range(steps):
            getattr(self, self.random.choice(
                ["function", "function", "binary", "binary", "reduce", "softmax", "matmul", "shape",
                 "shape", "slice", "pad", "concat", "normalize", "windows", "add_weight"]))()
        self.outputs = self.pairs[-3:]          # several results, which may use each other

    def shape_of_rank(self, rank):
        return [int(s) for s in self.random.choice([1, 2, 3, 4, 5, 8, 12], rank)]

    def numbers(self, shape):
        return self.random.normal(size=shape).astype(np.float32)

    def pick(self, usable=lambda x: True):
        usable = [p for p in self.pairs if usable(p[1])]
        return usable[self.random.integers(max(0, len(usable) - 5), len(usable))] if usable else None

    def keep(self, tensor, array):
        assert tuple(s.value for s in tensor.shape) == array.shape
        if 0 < array.size <= 3000:
            self.pairs.append((tensor, array.astype(np.float32)))

    def add_input(self):
        array = self.numbers(self.shape_of_rank(self.random.integers(2, 4)))
        name = f"input{len(self.inputs)}"
        self.inputs[name] = array
        self.keep(c.input(name, *array.shape), array)

    def add_weight(self):
        array = self.numbers(self.shape_of_rank(self.random.integers(1, 4)))
        if self.random.random() < 0.5:          # numbers that fit into 16 bits
            array = np.round(array * 4) / 4
        self.keep(c.weight(array), array)

    def function(self):
        t, a = self.pick()
        kind = self.random.choice(["relu", "sigmoid", "tanh", "scale", "square"])
        results = {"relu": lambda: (t.relu(), np.maximum(a, 0)),
                   "sigmoid": lambda: (t.sigmoid(), 1 / (1 + np.exp(-a))),
                   "tanh": lambda: (t.tanh(), np.tanh(a)),
                   "scale": lambda: (t * 0.5 - 1, a * 0.5 - 1),
                   "square": lambda: (t * t / (1 + t * t), a * a / (1 + a * a))}
        self.keep(*results[kind]())

    def binary(self):
        t, a = self.pick()
        shape = [s if self.random.random() < 0.7 else 1 for s in a.shape]
        partner = self.pick(lambda b: b.ndim <= a.ndim and all(
            x == y or 1 in (x, y) for x, y in zip(b.shape[::-1], a.shape[::-1])))
        if self.random.random() < 0.4:
            numbers = self.numbers(shape)
            partner = c.weight(numbers), numbers
        u, b = partner
        self.keep(*[(t + u, a + b), (t - u, a - b), (u * t.tanh(), b * np.tanh(a)),
                    (c.maximum(t, u), np.maximum(a, b))][self.random.integers(4)])

    def reduce(self):
        t, a = self.pick(lambda a: a.ndim)
        axes = [int(x) for x in self.random.permutation(a.ndim)[:self.random.integers(1, a.ndim + 1)]]
        keep = bool(self.random.random() < 0.6)
        kind = self.random.choice(["mean", "max"])
        self.keep(getattr(t, kind)(axes, keep), getattr(a, kind)(tuple(axes), keepdims=keep))

    def softmax(self):
        t, a = self.pick(lambda a: a.ndim)
        axis = int(self.random.integers(a.ndim))
        e = np.exp(a - a.max(axis, keepdims=True))
        self.keep(t.softmax(axis), e / e.sum(axis, keepdims=True))

    def normalize(self):
        t, a = self.pick(lambda a: a.ndim)
        t, a = t - t.mean(-1, keep=True), a - a.mean(-1, keepdims=True)
        self.keep(t / ((t * t).mean(-1, keep=True) + 0.1).sqrt(),
                  a / np.sqrt((a * a).mean(-1, keepdims=True) + 0.1))

    def matmul(self):
        t, a = self.pick(lambda a: a.ndim >= 2)
        numbers = self.numbers([a.shape[-1], int(self.random.integers(1, 40))])
        weight = c.weight(numbers)
        if self.random.random() < 0.5:          # 8 bits per number
            weight = c.quantized(numbers.T).transpose(0, 1)
            numbers = rounded(numbers.T).T
        self.keep(t @ weight * 0.3, a @ numbers * 0.3)

    def shape(self):
        t, a = self.pick(lambda a: a.ndim)
        if self.random.random() < 0.5:
            order = [int(x) for x in self.random.permutation(a.ndim)]
            return self.keep(t.permute(*order), a.transpose(order))
        shape, rest = [], a.size
        while rest > 1 and len(shape) < 3:
            divisors = [d for d in range(1, rest + 1) if rest % d == 0]
            shape.append(int(self.random.choice(divisors)))
            rest //= shape[-1]
        shape.append(rest)
        self.keep(t.reshape(*shape), a.reshape(shape))

    def slice(self):
        t, a = self.pick(lambda a: a.ndim)
        axis = int(self.random.integers(a.ndim))
        start = int(self.random.integers(a.shape[axis]))
        size, step = int(self.random.integers(1, a.shape[axis] - start + 1)), int(self.random.integers(1, 3))
        size = len(range(start, start + size, step))
        self.keep(t.slice(axis, start, size, step), a.take(start + step * np.arange(size), axis))

    def pad(self):
        t, a = self.pick(lambda a: a.ndim)
        axis = int(self.random.integers(a.ndim))
        mode = str(self.random.choice(["constant", "wrap"]))
        before, after = (int(self.random.integers(0, min(3, a.shape[axis] + 1))) for _ in range(2))
        widths = [(before, after) if k == axis else (0, 0) for k in range(a.ndim)]
        self.keep(t.pad(axis, before, after, mode), np.pad(a, widths, mode=mode))

    def concat(self):
        t, a = self.pick(lambda a: a.ndim)
        u, b = self.pick(lambda b: b.shape == a.shape)
        axis = int(self.random.integers(a.ndim))
        self.keep(c.concat([t, u.tanh(), t], axis), np.concatenate([a, np.tanh(b), a], axis))

    def windows(self):
        t, a = self.pick(lambda a: a.ndim and a.shape[-1] >= 3) or (None, None)
        if t is None:
            return
        slices = np.lib.stride_tricks.sliding_window_view(a, 3, axis=-1)
        kernel = self.numbers([3])
        self.keep((t.windows(-1, 3) * c.weight(kernel)).sum(-1), (slices * kernel).sum(-1))


def rounded(rows):
    """What `quantized` makes of these numbers."""
    scale = np.abs(rows).max(-1, keepdims=True) / 127
    return np.round(rows / scale) * scale


def random_options(random):
    on = lambda: bool(random.random() < 0.75)
    return c.Options(fuse=on(), layout=on(), jam=int(random.choice([1, 2, 4])), pack=on(), reuse_memory=on(),
                     one_launch=on())


@pytest.mark.parametrize("target", ["cpu", "fake"])
@pytest.mark.parametrize("seed", range(30))
def test_random_network(seed, target, monkeypatch):
    network = RandomNetwork(seed)
    options = c.Options() if seed % 2 else random_options(network.random)
    program = c.compile([t for t, _ in network.outputs], target, options)
    results = [program(**{t.name: network.inputs[t.name] for t in program.inputs})]
    if target == "fake":            # all threads in the opposite order
        monkeypatch.setenv("FAKE_CUDA_REVERSE", "1")
        results.append(program(**{t.name: network.inputs[t.name] for t in program.inputs}))
    for result in results:
        result = result if isinstance(result, list) else [result]
        for array, (_, expected) in zip(result, network.outputs):
            np.testing.assert_allclose(array, expected, rtol=2e-3, atol=2e-4)
