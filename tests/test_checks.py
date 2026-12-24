"""Mistakes in a network have to be reported. Reading past the end of an array would give random numbers."""
import numpy as np
import pytest

import compiler as c

X = np.arange(6, dtype=np.float32)


@pytest.mark.parametrize("start, size, step", [(4, 4, 1), (-2, 2, 1), (0, 4, 2), (6, 1, 1)])
def test_slice_outside_of_the_tensor(start, size, step):
    with pytest.raises(ValueError, match="cannot slice"):
        c.input("a", 6).slice(0, start, size, step)


def test_slice_up_to_the_end():
    result = c.compile([c.input("a", 6).slice(0, 1, 3, 2) * 1])(a=X)
    np.testing.assert_array_equal(result, [1, 3, 5])


def test_window_larger_than_the_axis():
    with pytest.raises(ValueError, match="does not fit"):
        c.input("a", 6).windows(0, 9)


def test_concat_needs_matching_shapes():
    with pytest.raises(ValueError, match="cannot join"):
        c.concat([c.input("a", 2, 3), c.input("b", 2, 2)], 0)


def test_take_needs_a_row_for_every_number():
    with pytest.raises(ValueError, match="6 rows"):
        c.weight(X).take(c.input("i", 1, limit=50))


def test_number_as_input():
    np.testing.assert_array_equal(c.compile([c.input("x") * 2])(x=3), 6)


def test_whole_numbers_that_do_not_fit():
    program = c.compile([c.weight(X).take(c.input("i", 1, limit=6))])
    np.testing.assert_array_equal(program(i=[1]), [1])
    for wrong in ([2 ** 32 + 1], [6], [-1], [1.5]):
        with pytest.raises(ValueError):
            program(i=np.array(wrong))


def test_empty_weight():
    joined = c.concat([c.input("a", 6), c.weight(np.zeros(0))], 0)
    np.testing.assert_array_equal(c.compile([joined])(a=X), X)
