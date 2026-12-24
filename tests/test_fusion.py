"""Checks which kernels come out, not just whether their results are right."""
import re

import numpy as np
import pytest

import compiler as c


def kernels(*outputs, target="cpu", **options):
    return c.compile(list(outputs), target, c.Options(**options)).kernels


def table(*shape):
    return c.weight(np.random.default_rng(0).normal(size=shape))


x = c.input("x", 8, 64)


def test_chain_of_operations_is_one_kernel():
    assert len(kernels(((x + 1) * 2).tanh().relu())) == 1


def test_softmax_is_one_kernel():
    kernel, = kernels(x.softmax())
    assert kernel.kind == "rows"


def test_group_norm_is_one_kernel():
    image = c.input("image", 1, 16, 8, 8)
    groups = image.reshape(1, 4, 256)
    groups = groups - groups.mean(-1, keep=True)
    y = (groups / ((groups * groups).mean(-1, keep=True) + 1e-5).sqrt()).reshape(1, 16, 8, 8)
    program = c.compile([(y * table(1, 16, 1, 1) + table(1, 16, 1, 1)).gelu()])
    assert [k.kind for k in program.kernels] == ["rows"]
    assert "%" not in program.source            # all the reshaping has cancelled out


def test_two_sums_over_the_same_data_share_a_loop():
    program = c.compile([(x @ table(64, 32)).silu() * (x @ table(64, 32))], "cpu", c.Options(jam=1))
    assert len(program.kernels) == 1
    assert program.source.count("int i0 = 0") == 1


def test_expensive_work_is_not_repeated():
    # Every number of the first product is needed 32 times, so it has to be stored.
    assert len(kernels(x @ table(64, 64) @ table(64, 32))) == 2


def test_result_with_two_users_is_computed_once():
    y = x @ table(64, 64)
    assert len(kernels(y.relu(), y.tanh())) == 3


def test_views_cost_nothing():
    y = x.reshape(8, 8, 8).permute(1, 0, 2).slice(0, 2, 4).reshape(32, 8)
    assert len(kernels(y + 1)) == 1


def test_weights_are_stored_as_the_target_needs_them():
    """A GPU wants neighbouring rows side by side, a CPU core wants the numbers of one row."""
    for target, order in (("cpu", (0, 1)), ("fake", (1, 0))):
        w = table(32, 64)
        program = c.compile([x @ w.transpose(0, 1)], target)
        assert program.layouts[w].order == order


def test_sum_over_joined_tensors_has_no_condition():
    joined = c.concat([x, c.input("y", 8, 32)], 1)
    program = c.compile([joined.tanh() @ table(96, 16)], options=c.Options(jam=1))
    assert "?" not in program.source.split("matmul(")[1].split("Program")[0]


def test_jam_loads_each_weight_once():
    w = c.weight(np.random.default_rng(0).normal(size=(512, 512)), "w")
    source = c.compile([c.input("x", 8, 512) @ w], "cpu", c.Options(jam=4)).source
    assert len(re.findall(r"\bw\[", source)) == 1 and "sum4" in source


def test_weights_are_packed_only_without_loss():
    exact, other = np.full((8, 64), 0.5), np.full((8, 64), 0.1)
    assert "uint16_t" in c.compile([x + c.weight(exact)]).source.split("Program::run")[0]
    assert "uint16_t" not in c.compile([x + c.weight(other)]).source


def test_scales_of_8_bit_weights_leave_the_sum():
    w = c.quantized(np.random.default_rng(0).normal(size=(32, 64)), "w")
    for target in "cpu", "fake":
        program = c.compile([x @ w.transpose(0, 1)], target)
        assert len(program.kernels) == 1
        added = [line for line in program.source.splitlines() if "+=" in line and "sum" in line]
        assert added and not any("scale" in line for line in added)
    assert "quarter(" in program.source         # four weights with one load


def test_temporary_memory_is_reused():
    y = x
    for _ in range(10):
        y = (y @ table(64, 64)).tanh()
    assert c.compile([y]).memory == 2 * 8 * 64 * 4
    assert c.compile([y], options=c.Options(reuse_memory=False)).memory == 9 * 8 * 64 * 4


def test_result_that_is_an_input_or_appears_twice():
    data = np.random.default_rng(0).normal(size=(8, 64)).astype(np.float32)
    y = x + 1
    for array, expected in zip(c.compile([x, y, y])(x=data), [data, data + 1, data + 1]):
        np.testing.assert_array_equal(array, expected)


def test_wrong_arguments_are_refused():
    n = c.symbol("n", 1, 8)
    program = c.compile([c.input("x", n, 4) + 1])
    assert program(x=np.zeros((3, 4))).shape == (3, 4)
    for wrong in ({"x": np.zeros((9, 4))}, {"x": np.zeros((3, 5))}, {}, {"x": np.zeros((3, 4)), "y": 1}):
        with pytest.raises(ValueError):
            program(**wrong)
    with pytest.raises(ValueError):
        c.compile([table(10, 4).take(c.input("rows", 2, limit=10))])(rows=[3, 10])


def test_kernels_that_do_not_need_each_other_share_a_level():
    x = c.input("x", 4, 8)
    a, b = (x @ c.weight(np.ones((8, 16), np.float32)) for _ in range(2))
    y = (a.softmax() @ c.weight(np.ones((16, 8), np.float32))) + (b.softmax() @ c.weight(np.ones((16, 8), np.float32)))
    source = c.compile([y], "fake").source
    kernels = source.count("_stage(t.team")
    waits = source.count("wait_for_all(")
    assert waits < kernels - 1              # one by one, there would be a wait between any two


def test_neighbours_are_loaded_with_one_instruction():
    source = c.compile([x @ table(64, 32)], "fake").source
    assert "four(x_in + " in source
    assert c.compile([x @ table(64, 32)], "cpu").source.count("four(") == 0


def test_average_of_an_activation_gets_a_kernel_of_its_own():
    """One kernel for both would have only 32 results, too few to keep a GPU busy."""
    y = (x @ table(64, 32)).relu()
    assert len(kernels(y.mean(0))) == 2
    assert len(kernels(x.sum([0, 1]))) == 1         # two axes of one sum stay together


def test_threads_that_move_together_all_have_work():
    """Images of 7 x 7: with one row for 32 threads, 25 of them would do nothing."""
    image, w = c.input("image", 64, 49), table(64, 16)
    y = (image.permute(1, 0) @ w).permute(1, 0).reshape(16, 7, 7)
    program = c.compile([y], "fake", c.Options(jam=1))
    assert "columns = 7 * 7," in program.source
    data = np.random.default_rng(1).normal(size=(64, 49)).astype(np.float32)
    np.testing.assert_allclose(program(image=data), (w.data.T @ data).reshape(16, 7, 7), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("size, single", [(8, True), (64, False)])
def test_large_networks_do_not_use_a_single_launch(size, single):
    a = c.input("a", size, 8 * size)
    y = (a @ table(8 * size, 8 * size)).relu() @ table(8 * size, 8 * size)
    assert ("all_kernels" in c.compile([y], "fake").source) == single
