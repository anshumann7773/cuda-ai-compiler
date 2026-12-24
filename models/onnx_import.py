"""Reads ONNX files, the format in which PyTorch and others save finished networks.

An ONNX file lists the operations of a network in order. Each one is translated into the
compiler's tensors by a small function below. All shapes have to be known.
"""
import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

import compiler as c
from compiler.tensor import Tensor, as_int, operation
from models import winograd

OPERATIONS = {}


def onnx_operation(function):
    OPERATIONS[function.__name__.removesuffix("_")] = function
    return function


def load(path, **sizes):
    """Returns the outputs of the network as {name: tensor}.

    Some files leave sizes open and give them a name, usually the number of images. They are
    set here: load("resnet18.onnx", N=1)
    """
    model = onnx.load(str(path))
    graph = model.graph
    version = next(v.version for v in model.opset_import if v.domain in ("", "ai.onnx"))
    if version < 7:                                 # those have other rules for a + b
        raise ValueError(f"ONNX files need at least version 7 of the operations, this one has {version}")
    # Numbers from the file stay NumPy arrays until an operation needs them as tensors:
    # some of them are not weights, but the shapes and axes of an operation.
    values = {w.name: numpy_helper.to_array(w) for w in graph.initializer}
    for item in graph.input:
        if item.name not in values:
            shape = [d.dim_value or sizes.get(d.dim_param) for d in item.type.tensor_type.shape.dim]
            if not all(shape):
                open_sizes = [d.dim_param or "?" for d in item.type.tensor_type.shape.dim if not d.dim_value]
                raise ValueError(f"the input {item.name} has open sizes, set them: {', '.join(open_sizes)}")
            values[item.name] = c.input(item.name, *shape)
    names = {id(v): k for k, v in values.items()}

    for node in graph.node:
        arguments = [values[name] if name else None for name in node.input]
        if not any(isinstance(a, Tensor) for a in arguments) and node.op_type not in CHANGED:
            # All numbers are known, so compute it now.
            given = {name: a for name, a in zip(node.input, arguments) if name}
            values.update(zip(node.output, compute_now(node, given, model.opset_import)))
            continue
        if node.op_type not in OPERATIONS:
            raise ValueError(f"the operation {node.op_type} is not supported yet")
        if node.op_type in TENSORS_ONLY:
            arguments = [tensor(a, names) for a in arguments]
        options = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        options = {k: v.decode() if isinstance(v, bytes) else v for k, v in options.items()}
        if node.op_type in CHANGED:
            options["version"] = version
        if node.op_type == "Split":
            options["count"] = len(node.output)
        results = OPERATIONS[node.op_type](*arguments, **options)
        # Other second outputs, such as the indices of MaxPool, are not supported.
        values.update(zip(node.output, results if isinstance(results, list) else [results]))
    return {o.name: values[o.name] for o in graph.output}


def compute_now(node, known, versions):
    """Runs one operation with ONNX's own, slow reference program."""
    graph = helper.make_graph([node], node.op_type, [], [helper.make_empty_tensor_value_info(o) for o in node.output],
                              [numpy_helper.from_array(np.asarray(v), k) for k, v in known.items()])
    return ReferenceEvaluator(helper.make_model(graph, opset_imports=versions)).run(None, {})


def tensor(x, names=None):
    if not isinstance(x, np.ndarray):
        return x
    if x.size == 1 and x.ndim == 0:
        return c.constant(x.item())
    return c.weight(x, (names or {}).get(id(x)))


TENSORS_ONLY = {"Add", "Sub", "Mul", "Div", "Max", "Min", "MatMul", "Gemm", "Conv", "InstanceNormalization",
                "BatchNormalization", "LayerNormalization", "Concat", "Softmax"}
CHANGED = {"Softmax", "Resize"}         # operations that did something else in older files


def numbers(x):
    return [int(v) for v in np.asarray(x).ravel()]


def sizes(x):
    return [as_int(s) for s in x.shape]


for name, function in {
    "Add": lambda a, b: a + b, "Sub": lambda a, b: a - b, "Mul": lambda a, b: a * b,
    "Div": lambda a, b: a / b, "MatMul": lambda a, b: a @ b,
    "Relu": Tensor.relu, "Sigmoid": Tensor.sigmoid, "Tanh": Tensor.tanh, "Exp": Tensor.exp,
    "Sqrt": Tensor.sqrt, "Erf": Tensor.erf, "Gelu": Tensor.gelu, "Neg": lambda x: -x,
    "Max": lambda a, b: c.maximum(a, b), "Min": lambda a, b: c.minimum(a, b),
    "Identity": lambda x: x, "Dropout": lambda x, *_, **__: x,
}.items():
    OPERATIONS[name] = function


@onnx_operation
def Softmax(x, axis=None, version=13):
    if version >= 13:
        return x.softmax(-1 if axis is None else axis)
    # Before version 13, all axes from this one on counted as one.
    axis = 1 if axis is None else axis % x.rank
    return Flatten(x, axis).softmax().reshape(*x.shape)


@onnx_operation
def Clip(x, low=None, high=None, min=None, max=None):       # old files have the limits as options
    low, high = min if low is None else low, max if high is None else high
    x = x if low is None else c.maximum(x, np.asarray(low).item())
    return x if high is None else c.minimum(x, np.asarray(high).item())


@onnx_operation
def LeakyRelu(x, alpha=0.01):
    return c.maximum(x, 0) + c.minimum(x, 0) * alpha


@onnx_operation
def HardSigmoid(x, alpha=0.2, beta=0.5):
    return Clip(x * alpha + beta, 0, 1)


@onnx_operation
def HardSwish(x):
    return x * HardSigmoid(x, 1 / 6, 0.5)


@onnx_operation
def Gemm(a, b, bias=None, alpha=1.0, beta=1.0, transA=0, transB=0):
    a = a.transpose(0, 1) if transA else a
    b = b.transpose(0, 1) if transB else b
    y = a @ b if alpha == 1 else a @ b * alpha
    return y if bias is None else y + (bias if beta == 1 else bias * beta)


# --- shapes ---

@onnx_operation
def Reshape(x, shape, allowzero=0):
    old, new = sizes(x), numbers(shape)
    new = [old[k] if s == 0 and not allowzero else s for k, s in enumerate(new)]
    if -1 in new:
        new[new.index(-1)] = int(np.prod(old)) // -int(np.prod(new))
    return x.reshape(*new)


@onnx_operation
def Flatten(x, axis=1):
    s = sizes(x)
    return x.reshape(int(np.prod(s[:axis])), int(np.prod(s[axis:])))


@onnx_operation
def Transpose(x, perm=None):
    return x.permute(*(perm or range(x.rank)[::-1]))


@onnx_operation
def Squeeze(x, axes=None):
    axes = [a % x.rank for a in numbers(axes)] if axes is not None else \
        [a for a, s in enumerate(sizes(x)) if s == 1]
    return x.reshape(*(s for a, s in enumerate(x.shape) if a not in axes))


@onnx_operation
def Unsqueeze(x, axes):
    rank = x.rank + len(numbers(axes))
    axes, old = [a % rank for a in numbers(axes)], iter(x.shape)
    return x.reshape(*(1 if a in axes else next(old) for a in range(rank)))


@onnx_operation
def Concat(*tensors, axis):
    return c.concat(tensors, axis)


@onnx_operation
def Split(x, parts=None, axis=0, split=None, num_outputs=None, count=1):
    size = sizes(x)[axis]
    parts = split if parts is None else numbers(parts)
    if not parts:                                   # equal parts, the last one may be shorter
        most = -(-size // count)
        parts = [min(most, size - k * most) for k in range(count)]
    return [x.slice(axis, sum(parts[:k]), part) for k, part in enumerate(parts)]


@onnx_operation
def Shape(x, start=0, end=None):
    return np.array(sizes(x)[start:end])


@onnx_operation
def Slice(x, starts, ends, axes=None, steps=None):
    starts, ends = numbers(starts), numbers(ends)
    axes = numbers(axes) if axes is not None else range(len(starts))
    steps = numbers(steps) if steps is not None else [1] * len(starts)
    for axis, start, end, step in zip(axes, starts, ends, steps):
        if step < 1:
            raise ValueError("Slice with a negative step is not supported")
        start, end, step = slice(start, end, step).indices(sizes(x)[axis])
        x = x.slice(axis, start, len(range(start, end, step)), step)
    return x


@onnx_operation
def Pad(x, pads, value=None, axes=None, mode="constant"):
    pads = numbers(pads)
    axes = numbers(axes) if axes is not None else range(x.rank)
    if mode not in ("constant", "wrap"):
        raise ValueError(f"Pad with mode {mode} is not supported")
    value = 0.0 if value is None or not np.size(value) else np.asarray(value).item()
    for axis, before, after in zip(axes, pads, pads[len(pads) // 2:]):
        x = x.pad(axis, before, after, mode, value)
    return x


@onnx_operation
def Resize(x, roi=None, scales=None, new_sizes=None, mode="nearest",
           coordinate_transformation_mode="half_pixel", nearest_mode="round_prefer_floor", version=11, **_):
    if version < 11:                                # Resize(x, scales), with only one kind of "nearest"
        scales, coordinate_transformation_mode, nearest_mode = roi, "asymmetric", "floor"
    old = sizes(x)
    new = numbers(new_sizes) if new_sizes is not None else \
        [int(s * f) for s, f in zip(old, np.asarray(scales).ravel())]
    # Which number is the nearest one? Only these answers mean  a b c -> a a b b c c.
    repeats = (nearest_mode == "floor" if coordinate_transformation_mode == "asymmetric" else
               "half_pixel" in coordinate_transformation_mode and nearest_mode.startswith("round"))
    if mode != "nearest" or not repeats or any(b % a for a, b in zip(old, new)):
        raise ValueError("Resize can only repeat every number a whole number of times")
    for axis, (a, b) in enumerate(zip(old, new)):
        if a != b:
            x = x.repeat_each(axis, b // a)
    return x


# --- sums and norms ---

def chosen(axes):
    """None means all axes."""
    return None if axes is None or not np.size(axes) else numbers(axes)


@onnx_operation
def ReduceMean(x, axes=None, keepdims=1, noop_with_empty_axes=0):
    if noop_with_empty_axes and chosen(axes) is None:
        return x
    return x.mean(chosen(axes), bool(keepdims))


@onnx_operation
def ReduceSum(x, axes=None, keepdims=1, noop_with_empty_axes=0):
    if noop_with_empty_axes and chosen(axes) is None:
        return x
    return x.sum(chosen(axes), bool(keepdims))


@onnx_operation
def GlobalAveragePool(x):
    return x.mean(range(2, x.rank), keep=True)


@operation
def normalize(x, axes, epsilon):
    x = x - x.mean(axes, keep=True)
    return x / ((x * x).mean(axes, keep=True) + epsilon).sqrt()


def per_channel(x, like):
    """[channels] -> [1, channels, 1, 1]"""
    return x.reshape(1, x.shape[0], *[1] * (like.rank - 2))


@onnx_operation
def InstanceNormalization(x, scale, bias, epsilon=1e-5):
    # Group normalisation arrives here too, with its groups as channels.
    last = x.reshape(*x.shape[:2], int(np.prod(sizes(x)[2:])))
    y = normalize(last, -1, epsilon).reshape(*x.shape)
    return y * per_channel(scale, x) + per_channel(bias, x)


@onnx_operation
def LayerNormalization(x, scale, bias=None, axis=-1, epsilon=1e-5, **_):
    y = normalize(x, range(axis % x.rank, x.rank), epsilon) * scale
    return y if bias is None else y + bias


@onnx_operation
def BatchNormalization(x, scale, bias, mean, variance, epsilon=1e-5, spatial=1, training_mode=0, **_):
    if not spatial or training_mode:
        raise ValueError("BatchNormalization is only supported for finished networks, with one mean per channel")
    # The mean and the variance are fixed after training, so all of this is known now.
    factor = scale.data / np.sqrt(variance.data + epsilon)
    offset = bias.data - mean.data * factor
    return x * per_channel(c.weight(factor), x) + per_channel(c.weight(offset), x)


# --- sliding windows ---

def pad(x, count, pads, auto_pad, value=0.0):
    if auto_pad not in ("NOTSET", "VALID"):
        raise ValueError(f"auto_pad {auto_pad} is not supported")
    pads = pads or [0] * 2 * count
    for k in range(count):
        x = x.pad(2 + k, pads[k], pads[count + k], value=value)
    return x


def pad_and_slide(x, size, stride, dilation, pads, auto_pad, value=0.0):
    """[b, c, h, w] -> [b, c, new h, new w, window h, window w]"""
    count = len(size)
    x = pad(x, count, pads, auto_pad, value)
    for k in range(count):
        x = x.windows(2 + k, size[k], (stride or [1] * count)[k], (dilation or [1] * count)[k])
    return x


@onnx_operation
@operation
def Conv(x, w, bias=None, strides=None, pads=None, dilations=None, group=1, auto_pad="NOTSET", **_):
    outputs, inputs, *window = sizes(w)
    count = len(window)
    if w.kind == "weight" and winograd.worth_it(inputs, outputs, window, strides, dilations, group):
        y = winograd.convolution(pad(x, count, pads, auto_pad), w.data)
        return y if bias is None else y + per_channel(bias, y)
    x = pad_and_slide(x, window, strides, dilations, pads, auto_pad)
    b, _, *place = sizes(x)[:2 + count]
    # y[b, g, o, h, w] = sum over i, kh, kw of x[b, g, i, h + kh, w + kw] * w[g, o, i, kh, kw]
    x = x.reshape(b, group, 1, inputs, *place, *window)
    w = w.reshape(1, group, outputs // group, inputs, *[1] * count, *window)
    y = (x * w).sum([3, *range(4 + count, 4 + 2 * count)]).reshape(b, outputs, *place)
    return y if bias is None else y + per_channel(bias, y)


@onnx_operation
@operation
def MaxPool(x, kernel_shape, strides=None, pads=None, dilations=None, auto_pad="NOTSET",
            ceil_mode=0, **_):
    if ceil_mode:
        raise ValueError("ceil_mode is not supported")
    x = pad_and_slide(x, kernel_shape, strides, dilations, pads, auto_pad, float("-inf"))
    return x.max(range(x.rank - len(kernel_shape), x.rank))


@onnx_operation
@operation
def AveragePool(x, kernel_shape, strides=None, pads=None, dilations=None, auto_pad="NOTSET",
                ceil_mode=0, count_include_pad=0, **_):
    if ceil_mode or any(pads or []) and not count_include_pad:
        raise ValueError("this kind of padding is not supported")
    x = pad_and_slide(x, kernel_shape, strides, dilations, pads, auto_pad)
    return x.mean(range(x.rank - len(kernel_shape), x.rank))
