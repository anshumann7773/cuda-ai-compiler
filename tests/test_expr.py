"""The simplifier has to find short formulas, and must never change a value."""
import random

from compiler import expr
from compiler.expr import divide, modulo, substitute, var, wrap

a, b, n = var("a", 0, 7), var("b", 0, 11), var("n", 1, 64)


def test_equal_formulas_are_one_object():
    assert (a + b) * 3 is b * 3 + a * 3
    assert a + 3 - 3 is a
    assert n * a + a is a * (n + 1)


def test_positions_survive_a_reshape():
    position = a * 12 + b                       # [8, 12] -> [96] -> [8, 12]
    assert position // 12 is a
    assert position % 12 is b


def test_split_and_joined_positions_become_simple():
    i = var("i", 0, 95)
    assert (i // 12) * 12 + i % 12 is i         # [96] -> [8, 12] -> [96]
    assert (i // 12) * 12 + (i % 12 // 4) * 4 + i % 4 is i
    assert (i // 4) % 3 * 4 + i % 4 is i % 12


def test_conditions_that_are_always_true():
    assert (a < 8).value is True
    assert (b < 0).value is False
    assert (a < 7).op == "negative"             # depends on a


def value(e, values):
    return substitute(e, {v: wrap(x, "int") for v, x in values.items()}).value


def test_random_formulas_keep_their_value():
    """Builds formulas with the compiler and with Python's own whole numbers."""
    rng = random.Random(0)
    for _ in range(300):
        values = {v: rng.randint(*v.bounds) for v in (a, b, n)}
        pairs = [(v, x) for v, x in values.items()]
        for _ in range(8):
            (e, x), (f, y), k = rng.choice(pairs), rng.choice(pairs), rng.randint(1, 13)
            pairs.append(rng.choice([
                lambda: (e + f, x + y), lambda: (e - f, x - y), lambda: (e * k + 1, x * k + 1),
                lambda: (divide(e, k), x // k), lambda: (modulo(e, k), x % k),
                lambda: (e * f, x * y)])())
        for e, x in pairs:
            assert value(e, values) == x
            assert e.bounds[0] <= x <= e.bounds[1]


def test_known_numbers_are_computed_at_once():
    assert expr.call("sqrt", wrap(16.0)).value == 4
    x = expr.load("x", [a])
    assert x * 1 is x and x + 0 is x
