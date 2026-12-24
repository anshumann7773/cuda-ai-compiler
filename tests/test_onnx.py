"""Every ONNX operation has to give the same numbers as ONNX's own reference program."""
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

import compiler as c
from models import winograd
from models.onnx_import import load

RANDOM = np.random.default_rng(0)


def numbers(*shape):
    return RANDOM.normal(size=shape).astype(np.float32)


def ints(*values):
    return np.array(values, np.int64)


IMAGE = (2, 4, 9, 10)
CASES = [       # operation, shape of the input, other inputs, options
    ("Add", (3, 4), [numbers(4)], {}),
    ("Sub", (3, 4), [numbers(3, 1)], {}),
    ("Mul", (3, 1, 4), [numbers(2, 1)], {}),
    ("Div", (3, 4), [numbers(3, 4) + 9], {}),
    ("MatMul", (2, 3, 4), [numbers(4, 5)], {}),
    ("MatMul", (2, 3, 4), [numbers(2, 4, 5)], {}),
    ("MatMul", (3, 4), [numbers(4)], {}),
    ("MatMul", (4,), [numbers(4, 3)], {}),
    ("Gemm", (3, 4), [numbers(4, 5), numbers(5)], {}),
    ("Gemm", (4, 3), [numbers(5, 4), numbers(3, 1)], {"transA": 1, "transB": 1, "alpha": 0.5, "beta": 2.0}),
    ("Relu", (3, 4), [], {}),
    ("Sigmoid", (3, 4), [], {}),
    ("Tanh", (3, 4), [], {}),
    ("Exp", (3, 4), [], {}),
    ("Erf", (3, 4), [], {}),
    ("Gelu", (3, 4), [], {}),
    ("Gelu", (3, 4), [], {"approximate": "tanh"}),
    ("Neg", (3, 4), [], {}),
    ("Max", (3, 4), [numbers(4)], {}),
    ("Min", (3, 4), [numbers(4)], {}),
    ("Clip", (3, 4), [np.float32(-0.5), np.float32(0.5)], {}),
    ("Clip", (3, 4), [None, np.float32(0.5)], {}),
    ("LeakyRelu", (3, 4), [], {"alpha": 0.2}),
    ("HardSigmoid", (3, 4), [], {}),
    ("HardSwish", (3, 4), [], {}),
    ("Identity", (3, 4), [], {}),
    ("Softmax", (3, 4, 5), [], {}),
    ("Softmax", (3, 4, 5), [], {"axis": 1}),
    ("Reshape", (3, 4, 5), [ints(0, -1)], {}),
    ("Flatten", (3, 4, 5), [], {}),
    ("Flatten", (3, 4, 5), [], {"axis": 0}),
    ("Flatten", (3, 4, 5), [], {"axis": -1}),
    ("Transpose", (3, 4, 5), [], {}),
    ("Transpose", (3, 4, 5), [], {"perm": [1, 2, 0]}),
    ("Squeeze", (3, 1, 5, 1), [], {}),
    ("Squeeze", (3, 1, 5, 1), [ints(-1)], {}),
    ("Unsqueeze", (3, 4), [ints(0, -1)], {}),
    ("Concat", (3, 4), [numbers(3, 2)], {"axis": -1}),
    ("Slice", (6, 7), [ints(1, -5), ints(100, -1), ints(0, 1), ints(2, 1)], {}),
    ("Slice", (6, 7), [ints(2), ints(4)], {}),
    ("Split", (3, 7), [ints(5, 2)], {"axis": 1}),
    ("Pad", (3, 4), [ints(1, 0, 2, 3), np.float32(1.5)], {}),
    ("Pad", (3, 4), [ints(1, 2), None, ints(-1)], {"mode": "wrap"}),
    ("Pad", (3, 4), [ints(-1, 0, 0, -2)], {}),
    ("Resize", IMAGE, [None, np.float32([1, 1, 2, 3])], {"mode": "nearest"}),
    ("Resize", IMAGE, [None, None, ints(2, 4, 18, 30)], {"mode": "nearest"}),
    ("Resize", IMAGE, [None, np.float32([1, 1, 3, 3])],
     {"mode": "nearest", "coordinate_transformation_mode": "asymmetric", "nearest_mode": "floor"}),
    ("ReduceMean", (3, 4, 5), [ints(1)], {}),
    ("ReduceMean", (3, 4, 5), [], {}),
    ("ReduceMean", (3, 4, 5), [], {"noop_with_empty_axes": 1}),
    ("ReduceMean", (3, 4, 5), [ints(-1, 0)], {"keepdims": 0}),
    ("ReduceSum", (3, 4, 5), [ints(2)], {"keepdims": 0}),
    ("GlobalAveragePool", IMAGE, [], {}),
    ("InstanceNormalization", IMAGE, [numbers(4), numbers(4)], {}),
    ("LayerNormalization", (3, 4, 5), [numbers(5), numbers(5)], {}),
    ("LayerNormalization", (3, 4, 5), [numbers(4, 5)], {"axis": 1, "epsilon": 0.1}),
    ("BatchNormalization", IMAGE, [numbers(4), numbers(4), numbers(4), numbers(4) ** 2 + 1], {}),
    ("Conv", IMAGE, [numbers(6, 4, 3, 2), numbers(6)], {"pads": [1, 0, 2, 1], "strides": [2, 1]}),
    ("Conv", IMAGE, [numbers(8, 1, 3, 3)], {"group": 4, "dilations": [2, 1]}),
    ("Conv", (2, 3, 12), [numbers(5, 3, 4)], {}),
    ("MaxPool", IMAGE, [], {"kernel_shape": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1]}),
    ("AveragePool", IMAGE, [], {"kernel_shape": [2, 3], "strides": [1, 2]}),
    ("AveragePool", IMAGE, [], {"kernel_shape": [3, 3], "pads": [1, 1, 1, 1], "count_include_pad": 1}),
]


def network(operation, shape, others, options, opset=20):
    names = ["x", *("" if o is None else f"w{k}" for k, o in enumerate(others))]
    graph = helper.make_graph(
        [helper.make_node(operation, names, ["y"], **options)], "one operation",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(np.asarray(o), n) for o, n in zip(others, names[1:]) if o is not None])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


@pytest.mark.parametrize("operation, shape, others, options", CASES,
                         ids=[f"{k}-{case[0]}" for k, case in enumerate(CASES)])
def test_operation(operation, shape, others, options, tmp_path):
    model, x = network(operation, shape, others, options), numbers(*shape)
    expected = ReferenceEvaluator(model).run(None, {"x": x})[0]
    onnx.save(model, tmp_path / "network.onnx")
    result, = c.compile(load(tmp_path / "network.onnx"))(x=x).values()
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("operation, others, options", [
    ("Resize", [None, np.float32([1, 1, 3, 3])], {"mode": "linear"}),
    ("Resize", [None, np.float32([1, 1, 3, 3])], {"coordinate_transformation_mode": "asymmetric"}),
    ("Pad", [ints(0, 0, 1, 1, 0, 0, 1, 1)], {"mode": "reflect"}),
    ("Conv", [numbers(6, 4, 3, 3)], {"auto_pad": "SAME_UPPER"}),
    ("Det", [], {}),
])
def test_what_is_not_supported_is_refused(operation, others, options, tmp_path):
    onnx.save(network(operation, IMAGE, others, options), tmp_path / "network.onnx")
    with pytest.raises(ValueError):
        load(tmp_path / "network.onnx")


def test_open_sizes_and_known_values(tmp_path):
    """Exporters often write y = x.reshape(len(x), -1) as five operations."""
    nodes = [helper.make_node("Shape", ["x"], ["shape"]),
             helper.make_node("Constant", [], ["zero"], value=numpy_helper.from_array(np.array(0))),
             helper.make_node("Gather", ["shape", "zero"], ["length"]),
             helper.make_node("Unsqueeze", ["length", "axes"], ["length1"]),
             helper.make_node("Concat", ["length1", "rest"], ["new"], axis=0),
             helper.make_node("Reshape", ["x", "new"], ["y"])]
    graph = helper.make_graph(nodes, "flatten", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 3, 4])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
                              [numpy_helper.from_array(ints(0), "axes"), numpy_helper.from_array(ints(-1), "rest")])
    onnx.save(helper.make_model(graph), tmp_path / "network.onnx")
    with pytest.raises(ValueError, match="N"):
        load(tmp_path / "network.onnx")
    x = numbers(2, 3, 4)
    result, = c.compile(load(tmp_path / "network.onnx", N=2))(x=x).values()
    np.testing.assert_array_equal(result, x.reshape(2, 12))


@pytest.mark.parametrize("target", ["cpu", "fake"])
@pytest.mark.parametrize("height, width", [(8, 6), (7, 9), (1, 2)])
def test_winograd_gives_the_same_as_the_usual_convolution(height, width, target, monkeypatch, tmp_path):
    x = numbers(2, 5, height, width)
    model = network("Conv", x.shape, [numbers(40, 5, 3, 3), numbers(40)], {"pads": [1, 1, 1, 1]})
    onnx.save(model, tmp_path / "network.onnx")
    results = []
    for channels in (1, 256):                       # from how many channels on is it used?
        monkeypatch.setattr(winograd, "CHANNELS", channels)
        program = c.compile(load(tmp_path / "network.onnx"), target)
        assert len(program.kernels) == (3 if channels == 1 else 1)
        results += program(x=x).values()
    np.testing.assert_allclose(*results, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("version, options, axes", [
    (11, {}, (1, 2)), (11, {"axis": 2}, 2), (11, {"axis": 0}, (0, 1, 2)), (12, {"axis": -2}, (1, 2)),
    (13, {}, 2), (13, {"axis": 1}, 1)])
def test_softmax_of_old_files(version, options, axes, tmp_path):
    """Before version 13, it ran over several axes. ONNX's reference program does not know that."""
    onnx.save(network("Softmax", (2, 3, 4), [], options, version), tmp_path / "network.onnx")
    x = numbers(2, 3, 4)
    result, = c.compile(load(tmp_path / "network.onnx"))(x=x).values()
    np.testing.assert_allclose(result, np.exp(x) / np.exp(x).sum(axes, keepdims=True), rtol=1e-5)


def test_resize_of_old_files(tmp_path):
    onnx.save(network("Resize", (1, 1, 2, 2), [np.float32([1, 1, 3, 2])], {}, 10), tmp_path / "network.onnx")
    x = numbers(1, 1, 2, 2)
    result, = c.compile(load(tmp_path / "network.onnx"))(x=x).values()
    np.testing.assert_array_equal(result, x.repeat(3, 2).repeat(2, 3))


def test_very_old_files_are_refused(tmp_path):
    onnx.save(network("Relu", (2, 3), [], {}, 6), tmp_path / "network.onnx")
    with pytest.raises(ValueError, match="version 7"):
        load(tmp_path / "network.onnx")
