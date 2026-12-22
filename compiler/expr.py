"""Formulas for single numbers: the language in which the compiler thinks.

An `Expr` is one node of a formula, such as `x[t, i] * w[r, i]`. There are three types:

- int:   positions in arrays. Always kept in a simplified form, see `linear`.
- float: the numbers of the network.
- bool:  conditions for `select`.

Equal formulas are the same Python object, because `make` looks up every new one in a
table. So `a is b` compares whole formulas, and work that appears twice is found for free.
"""
import functools
import math

_table = {}
ROUNDS = 4          # of a sum of products that a GPU thread computes at once


class Expr:
    __slots__ = ("op", "args", "value", "type", "free", "number", "bounds")

    # Arithmetic picks the int or the float rules by type.
    def __add__(self, other): return add(self, wrap(other, self.type))
    def __radd__(self, other): return add(wrap(other, self.type), self)
    def __sub__(self, other): return self + wrap(other, self.type) * -1
    def __rsub__(self, other): return wrap(other, self.type) + self * -1
    def __mul__(self, other): return multiply(self, wrap(other, self.type))
    def __rmul__(self, other): return multiply(wrap(other, self.type), self)
    def __floordiv__(self, k): return divide(self, k)
    def __mod__(self, k): return modulo(self, k)
    def __lt__(self, other): return less(self, wrap(other, "int"))
    def __repr__(self): return show(self)


def make(op, args=(), value=None, type="float", bounds=None):
    key = (op, args, value, type)
    if key not in _table:
        e = Expr()
        e.op, e.args, e.value, e.type, e.bounds = op, args, value, type, bounds
        e.number = len(_table)                  # gives sums a fixed order
        free = frozenset().union(*(a.free for a in args))   # variables without a value yet
        if op == "var":
            free = frozenset([e])
        elif op == "reduce":                    # the loop gives its own variable a value
            free = (args[1].free - {args[0]}) | args[2].free
        e.free = free
        _table[key] = e
    return _table[key]


def wrap(x, type="float"):
    if isinstance(x, Expr):
        return x
    if type == "int":
        return make("int", value=int(x), type="int", bounds=(int(x), int(x)))
    return make("float", value=float(x))


def var(name, low, high):
    """An int variable. Its smallest and largest value let the compiler prove things."""
    return make("var", value=(name, low, high), type="int", bounds=(low, high))


def load(buffer, index, type="float", bounds=None):
    """The number at position `index` of a tensor that is stored in memory."""
    return make("load", tuple(index), buffer, type, bounds)


def reduce(kind, variable, size, body):
    """Adds up `body` (or takes the largest) for variable = 0 .. size-1."""
    return make("reduce", (variable, body, size), kind)


# --- int formulas ------------------------------------------------------------------------

def terms_of(e):
    """Splits e into {part: factor} and a constant."""
    if e.op == "int":
        return {}, e.value
    if e.op == "linear":
        return dict(zip(e.args, e.value[0])), e.value[1]
    return {e: 1}, 0


def linear(terms, constant):
    """factor * part + factor * part + ... + constant, in the one form that is allowed.

    Every int formula has this shape, so 2*(i+3) and i+i+6 become the same object.
    """
    terms = {part: factor for part, factor in terms.items() if factor}
    for part in terms:
        # Splitting a position and putting it together again gives the old position:
        #     (a / k) * k + a % k            is  a
        #     (a / k) % m * k + a % k        is  a % (k * m)
        quotient = part.args[0] if part.op == "mod" else part
        if quotient.op != "div":
            continue
        a, k = quotient.args[0], quotient.value
        rest = modulo(a, k)
        factor, remainder = divmod(terms[part], k)
        if remainder == 0 and rest.op == "mod" and terms.get(rest) == factor:
            whole, more = terms_of(a if part is quotient else modulo(a, k * part.value))
            others = {p: f for p, f in terms.items() if p is not part and p is not rest}
            for p, f in whole.items():
                others[p] = others.get(p, 0) + f * factor
            return linear(others, constant + more * factor)
    if not terms:
        return wrap(constant, "int")
    parts = tuple(sorted(terms, key=lambda e: e.number))
    if len(parts) == 1 and terms[parts[0]] == 1 and constant == 0:
        return parts[0]
    ends = [sorted((terms[p] * p.bounds[0], terms[p] * p.bounds[1])) for p in parts]
    bounds = (sum(e[0] for e in ends) + constant, sum(e[1] for e in ends) + constant)
    return make("linear", parts, (tuple(terms[p] for p in parts), constant), "int", bounds)


def divide(a, k):
    """a / k, rounded down. Parts that k divides leave the division."""
    if k == 1:
        return a
    terms, constant = terms_of(a)
    inside = {p: f for p, f in terms.items() if f % k}
    outside = {p: f // k for p, f in terms.items() if f % k == 0}
    rest = linear(inside, constant % k)
    low, high = rest.bounds
    if low // k == high // k:                   # the same answer for every possible value
        return linear(outside, constant // k + low // k)
    if rest.op == "div":                        # a / j / k = a / (j * k)
        quotient = divide(rest.args[0], rest.value * k)
    else:
        quotient = make("div", (rest,), k, "int", (low // k, high // k))
    return linear(outside, constant // k) + quotient


def modulo(a, k):
    """a % k, never negative."""
    terms, constant = terms_of(a)
    rest = linear({p: f for p, f in terms.items() if f % k}, constant % k)
    low, high = rest.bounds
    if low // k == high // k:
        return rest - low // k * k
    if rest.op == "mod" and rest.value % k == 0:            # a % 12 % 4 = a % 4
        return modulo(rest.args[0], k)
    return make("mod", (rest,), k, "int", (0, k - 1))


def less(a, b):
    """a < b, stored as a - b < 0."""
    difference = a - b
    if difference.bounds[1] < 0 or difference.bounds[0] >= 0:
        return make("bool", value=difference.bounds[1] < 0, type="bool")
    return make("negative", (difference,), type="bool")


# --- float formulas ----------------------------------------------------------------------

FUNCTIONS = {
    "add": lambda a, b: a + b, "mul": lambda a, b: a * b, "div": lambda a, b: a / b,
    "max": max, "min": min, "exp": math.exp, "sqrt": math.sqrt, "tanh": math.tanh,
    "erf": math.erf, "log": math.log, "sin": math.sin, "cos": math.cos, "abs": abs,
    "to_float": float,
}


def add(a, b):
    if a.type == "int":
        terms, constant = terms_of(a)
        more, extra = terms_of(b)
        for part, factor in more.items():
            terms[part] = terms.get(part, 0) + factor
        return linear(terms, constant + extra)
    if a.op == "float" and a.value == 0: return b
    if b.op == "float" and b.value == 0: return a
    return call("add", a, b)


def multiply(a, b):
    if a.type == "int":
        result = wrap(0, "int")
        (left, c), (right, d) = terms_of(a), terms_of(b)
        for p, f in left.items():
            result = result + linear({p: f * d}, 0)
            for q, g in right.items():
                x, y = sorted((p, q), key=lambda e: e.number)
                ends = [m * n for m in x.bounds for n in y.bounds]
                product = make("product", (x, y), None, "int", (min(ends), max(ends)))
                result = result + linear({product: f * g}, 0)
        return result + linear({q: g * c for q, g in right.items()}, c * d)
    if a.op == "float" and a.value == 1: return b
    if b.op == "float" and b.value == 1: return a
    return call("mul", a, b)


def call(name, *args):
    if name == "div" and args[1].op == "float" and args[1].value == 1:
        return args[0]
    if all(a.op in ("float", "int") for a in args):         # everything is known: compute it now
        try:
            return wrap(FUNCTIONS[name](*(a.value for a in args)))
        except (ArithmeticError, ValueError):
            pass                                            # leave 1/0 to the program
    return make(name, args)


def select(condition, yes, no):
    if condition.op == "bool":
        return yes if condition.value else no
    return yes if yes is no else make("select", (condition, yes, no))


# --- tools -------------------------------------------------------------------------------

def rebuild(e, args):
    """The same formula with other arguments, simplified again."""
    if e.op == "linear":
        result = wrap(e.value[1], "int")
        for part, factor in zip(args, e.value[0]):
            result = result + part * factor
        return result
    if e.op == "product": return args[0] * args[1]
    if e.op == "div" and e.type == "int": return divide(args[0], e.value)
    if e.op == "mod": return modulo(args[0], e.value)
    if e.op == "negative": return less(args[0], wrap(0, "int"))
    if e.op == "add": return add(*args)
    if e.op == "mul": return multiply(*args)
    if e.op == "select": return select(*args)
    if e.op in FUNCTIONS: return call(e.op, *args)
    return make(e.op, args, e.value, e.type, e.bounds)


def substitute(e, new):
    """Replaces variables and simplifies again. `new` maps variables to formulas."""
    done = dict(new)

    def visit(e):
        if e in done:
            return done[e]
        if not e.free & new.keys():
            return e
        args = tuple(visit(a) for a in e.args)
        result = rebuild(e, args)
        done[e] = result
        return result

    return visit(e)


def split_sums(e, done=None):
    """Splits a loop with a condition into two loops without one:

        sum over i < 48 of (i < 32 ? a[i] : b[i - 32])
        = sum over i < 32 of a[i]  +  sum over i < 16 of b[i]

    Such conditions come from joined tensors. Inside a loop they cost time in every round.
    """
    done = {} if done is None else done
    if e in done or not e.args:
        return done.get(e, e)
    args = tuple(split_sums(a, done) for a in e.args)
    result = e if args == e.args else rebuild(e, args)
    if result.op == "reduce":
        variable, body, size = result.args
        limit = next((-c.args[0].value[1] for c in walk(body) if c.op == "negative"
                      and c.args[0].op == "linear" and c.args[0].args == (variable,)
                      and c.args[0].value[0] == (1,)), None)
        if limit is not None and size.op == "int":
            def part(start, end):
                loop = var(variable.value[0], 0, end - start - 1)
                return split_sums(reduce(result.value, loop, wrap(end - start, "int"),
                                         substitute(body, {variable: loop + start})), done)
            halves = part(0, limit), part(limit, size.value)
            result = add(*halves) if result.value == "sum" else call("max", *halves)
    done[e] = result
    return result


def pull_out(e, done=None):
    """Moves factors that are the same in every round out of a sum:

        sum of x[i] * (w[r, i] * scale[r])  =  scale[r] * sum of x[i] * w[r, i]
    """
    done = {} if done is None else done
    if e in done or not e.args:
        return done.get(e, e)
    args = tuple(pull_out(a, done) for a in e.args)
    result = e if args == e.args else rebuild(e, args)
    if result.op == "reduce" and result.value == "sum":
        variable, body, size = result.args
        factors = factors_of(body)
        same = [f for f in factors if variable not in f.free]
        if same and len(same) < len(factors):
            rest = functools.reduce(multiply, (f for f in factors if variable in f.free))
            result = functools.reduce(multiply, same, reduce("sum", variable, size, rest))
    done[e] = result
    return result


def factors_of(e):
    return [f for a in e.args for f in factors_of(a)] if e.op == "mul" else [e]


def unroll(e, short, groups, done=None):
    """Writes out loops, so that work which rounds have in common is found.

    short   loops with at most this many rounds disappear completely
    groups  {size: rounds}: outermost loops over these sizes take several rounds at once

    With `groups`, a loop over simple products even takes ROUNDS at once. The numbers that
    it needs are often neighbours in memory, so one instruction can load several of them.
    """
    done = {} if done is None else done
    if e in done or not e.args:
        return done.get(e, e)
    args = tuple(unroll(a, short, groups, done) for a in e.args)
    result = e if args == e.args else rebuild(e, args)
    if result.op == "reduce" and result.args[2].op == "int":
        variable, body, size = result.args
        join = add if result.value == "sum" else lambda a, b: call("max", a, b)
        if size.value <= short:
            result = substitute(body, {variable: wrap(0, "int")})
            for k in range(1, size.value):
                result = join(result, substitute(body, {variable: wrap(k, "int")}))
        elif groups is not None and variable.value[0] == "i0":
            simple = body.op == "mul" and size.value % ROUNDS == 0 and size.value >= 4 * ROUNDS
            step = ROUNDS if simple else groups.get(size.value, 1)
            if step > 1:
                loop = var("i0", 0, size.value // step - 1)
                rounds = [substitute(body, {variable: loop * step + k}) for k in range(step)]
                result = reduce(result.value, loop, wrap(size.value // step, "int"),
                                functools.reduce(join, rounds))
    done[e] = result
    return result


def walk(e, seen=None):
    """Every formula inside e, once."""
    seen = set() if seen is None else seen
    if e not in seen:
        seen.add(e)
        yield e
        for a in e.args:
            yield from walk(a, seen)


def show(e):
    """Short text for people. The code generators have their own version."""
    if e.op in ("int", "float", "bool"): return f"{e.value:g}" if e.op == "float" else str(e.value)
    if e.op == "var": return e.value[0]
    if e.op == "linear":
        text = " + ".join((f"{f}*" if f != 1 else "") + show(p) for p, f in zip(e.args, e.value[0]))
        return text + (f" + {e.value[1]}" if e.value[1] else "")
    if e.op == "product": return f"{show(e.args[0])}*{show(e.args[1])}"
    if e.op in ("div", "mod") and e.type == "int":
        return f"({show(e.args[0])}){'/' if e.op == 'div' else '%'}{e.value}"
    if e.op == "negative": return f"{show(e.args[0])} < 0"
    if e.op == "load": return f"{e.value.name}[{', '.join(map(show, e.args))}]"
    if e.op == "part": return f"part {e.args[1]} of {show(e.args[0])}"
    if e.op == "reduce": return f"{e.value}({show(e.args[0])} < {show(e.args[2])}: {show(e.args[1])})"
    if e.op in ("add", "mul"):
        return f"({show(e.args[0])} {'+' if e.op == 'add' else '*'} {show(e.args[1])})"
    return f"{e.op}({', '.join(map(show, e.args))})"
