"""Fusion: decides which tensors are worth storing, and turns the rest into kernels.

A *kernel* fills one stored tensor. All other tensors disappear into the formulas of the
kernels that use them. That saves memory traffic, which is what limits most GPU programs:
`(a * b + c)` as three kernels writes and reads two temporary arrays, as one kernel none.

Fusing has a price. If a kernel asks for the same number many times, the number is computed
many times. So the central question for every tensor is:

    how often would the kernels compute it, compared with its size?

There are two kinds of kernels:

    each    every thread computes one number of the result, including its sums
    rows    a group of threads shares one row, for formulas such as softmax, in which a whole
            row needs the same sum
"""
import math
from dataclasses import dataclass, field

from compiler import expr
from compiler.expr import wrap
from compiler.tensor import (Tensor, as_int, flatten, is_one, largest, unflatten)

MAX_REPEATS = 3         # recomputing a cheap number up to 3 times beats storing it
STORED = ("input", "weight", "state")


@dataclass(eq=False)
class Kernel:
    root: Tensor                                    # the tensor that this kernel computes
    kind: str = "each"
    space: list = field(default_factory=list)       # (variable, size) for every loop over the result
    index: tuple = ()                               # position in the root, written with these variables
    members: list = field(default_factory=list)     # fused tensors, last one first
    value: expr.Expr = None                         # the complete formula
    name: str = ""

    @property
    def buffer(self):
        return buffer_of(self.root)

    @property
    def store_index(self):
        if self.root.kind != "write":
            return self.index
        return tuple(i + o for i, o in zip(self.index, self.root.offset))

    def loads(self):
        return [e for e in expr.walk(self.value) if e.op == "load"]

    def evaluations(self, position, copies=True):
        """How often the kernel computes a number whose position is this formula.

        If the position is the same for many threads, each of them computes its own copy.
        copies=False counts these only once.
        """
        free = frozenset().union(*(i.free for i in position))
        axes = {v for v, _ in self.space}
        used = {v for v in free if v in axes or is_loop(v)}
        if self.kind == "each" and copies:
            used |= axes
        count = math.prod(v.bounds[1] + 1 for v in used)
        if not copies:                              # as in x[a0 / 4], the same for 4 values of a0
            count = min(count, math.prod(i.bounds[1] - i.bounds[0] + 1 for i in position))
        return count


def is_loop(variable):
    return variable.value[0].startswith("i") and variable.value[0][1:].isdigit()


def buffer_of(tensor):
    return tensor.args[0] if tensor.kind == "write" else tensor


def axis_variables(shape):
    """One loop variable for every axis that has more than one position."""
    return [wrap(0, "int") if is_one(s) else expr.var(f"a{a}", 0, largest(s) - 1)
            for a, s in enumerate(shape)]


def loop_variable(position, size):
    """The variable of a sum. Its number says how many other sums it is inside of."""
    free = frozenset().union(*(i.free for i in position))
    depth = 1 + max((int(v.value[0][1:]) for v in free if is_loop(v)), default=-1)
    return expr.var(f"i{depth}", 0, largest(size) - 1)


def inside(position, shape):
    """Can the compiler prove that this position exists?"""
    return all(i.bounds[0] >= 0 and i.bounds[1] < largest(s) for i, s in zip(position, shape))


class Fusion:
    def __init__(self, outputs, fuse=True):
        self.outputs, self.fuse = list(outputs), fuse
        self.requests = {}          # tensor -> kernel -> positions that the kernel asks for
        self.kernels = []
        self.users = {}             # tensor -> the tensors that are computed from it
        for tensor in reachable(self.outputs):
            for a in tensor.args:
                self.users.setdefault(a, []).append(tensor)

    def run(self):
        # From the results back to the inputs, so all users of a tensor come before it.
        for tensor in sorted(reachable(self.outputs), key=lambda t: -t.number):
            if tensor.kind in STORED:
                continue
            if tensor in self.outputs or tensor.kind == "write" or not self.can_fuse(tensor):
                self.start_kernel(tensor)
            else:
                for kernel in self.requests[tensor]:
                    kernel.members.append(tensor)
                    self.request_arguments(tensor, kernel)
        self.kernels.reverse()
        stored = {k.root for k in self.kernels}
        for kernel in self.kernels:
            kernel.value = expr.pull_out(expr.split_sums(lower(kernel, stored)))
        return self.kernels

    def start_kernel(self, tensor):
        result = tensor.args[1] if tensor.kind == "write" else tensor
        index = tuple(axis_variables(result.shape))
        space = [(v, s) for v, s in zip(index, result.shape) if v.op == "var"]
        kernel = Kernel(tensor, space=space, index=index)
        self.kernels.append(kernel)
        self.request_start(kernel)

    def request_start(self, kernel):
        root = kernel.root
        if root.kind == "write":
            self.request(root.args[1], kernel, kernel.index)
        else:
            self.request_arguments(root, kernel, [kernel.index])

    def request(self, tensor, kernel, position):
        self.requests.setdefault(tensor, {}).setdefault(kernel, {})[tuple(position)] = True

    def request_arguments(self, tensor, kernel, positions=None):
        """If a kernel computes `tensor` itself, which numbers of other tensors does it need?"""
        def read(argument, at):
            self.request(argument, kernel, at)
            if argument.type == "int":
                return int_value(argument, at)
            return expr.load(argument, at)          # only a stand-in here
        for position in positions or list(self.requests[tensor][kernel]):
            if tensor.kind == "reduce":
                loop = loop_variable(position, tensor.reduction[1])
                self.request(tensor.args[0], kernel, [*position, loop])
            else:
                tensor.formula(position, read)

    # --- the decision ---

    def can_fuse(self, tensor):
        if tensor.kind == "view":                   # costs nothing
            return not (len(tensor.args) > 1 and self.repeats(tensor) > 1 and is_one_result(tensor))
        if not self.fuse and tensor.operation:
            return False
        users = self.requests[tensor]
        repeats = self.repeats(tensor)
        if tensor.kind == "map":
            return repeats <= 1 or repeats <= MAX_REPEATS and cheap_to_repeat(tensor)
        # A sum is expensive, so it is never computed twice.
        if len(users) > 1:
            return False
        (kernel, positions), = users.items()
        if not all(inside(p, tensor.shape) for p in positions):
            return False
        # The average of an activation, as in  relu(x @ w).mean(),  has few results and much work.
        # In one kernel, few threads could share it. A sum over several axes is no such case.
        if any(is_loop(v) for p in positions for i in p for v in i.free) and not self.continues(tensor):
            return False
        return repeats <= 1 or self.share_rows(kernel, tensor)

    def continues(self, tensor):
        """Is this sum only one axis of a larger sum?"""
        users = self.users[tensor]
        return all(u.kind == "reduce" or u.kind == "view" and self.continues(u) for u in users)

    def repeats(self, tensor):
        count = 0
        for kernel, positions in self.requests[tensor].items():
            for position in positions:
                # One number per row, such as 1 / sum, may be computed by every thread of the
                # row. But inside a sum, every copy would cost a whole loop of extra work.
                copies = tensor.kind == "reduce" or any(is_loop(v) for i in position for v in i.free)
                count += kernel.evaluations(position, copies) * part_inside(position, tensor.shape)
        return count / tensor.largest_size()

    def share_rows(self, kernel, tensor):
        """Tries to let groups of threads share the rows of the result, and with them this sum.

        It works if the result has one row for every sum, as long as the row that is added up.
        """
        length = tensor.reduction[1]
        if (kernel.kind != "each" or kernel.root.kind == "write"
                or any(m.kind == "reduce" for m in [kernel.root, *kernel.members])
                or kernel.root.largest_size() != tensor.largest_size() * largest(length)):
            return False
        space = rows_and_length(kernel.root.shape, tensor.shape, length)
        if space is None:
            return False
        before = kernel.space, kernel.index
        kernel.kind = "rows"
        kernel.space, kernel.index = space
        self.ask_again(kernel)
        if self.repeats(tensor) <= 1:
            return True
        kernel.kind = "each"
        kernel.space, kernel.index = before
        self.ask_again(kernel)
        return False

    def ask_again(self, kernel):
        """The loops of a kernel have changed, so all its requests have to be written anew."""
        for users in self.requests.values():
            users.pop(kernel, None)
        self.request_start(kernel)
        for member in kernel.members:
            self.request_arguments(member, kernel)


def rows_and_length(shape, rows, length):
    """Loops over (rows..., length) that visit every position of `shape`, or None."""
    sizes = [s for s in shape if not is_one(s)]
    wanted = [s for s in [*rows, length] if not is_one(s)]
    if [*map(id, sizes)] == [*map(id, wanted)]:         # `shape` already has this form
        index = tuple(axis_variables(shape))
        return [(v, s) for v, s in zip(index, shape) if v.op == "var"], index
    if any(s.op != "int" for s in sizes + wanted):
        return None
    variables = axis_variables(wanted)
    position = flatten(variables, [as_int(s) for s in wanted])
    index = tuple(unflatten(position, [as_int(s) for s in shape]))
    return list(zip(variables, wanted)), index


def part_inside(position, shape):
    """Which part of the requested positions exists? For the rest, a condition skips the work.

    Joining two tensors of the same length, for example, asks each of them for twice its size.
    """
    part = 1
    for i, size in zip(position, shape):
        if all(v.value[0].startswith("a") or is_loop(v) for v in i.free):
            part *= min(1, largest(size) / (i.bounds[1] - i.bounds[0] + 1))
    return part


def sources(tensor):
    """The tensors that a map reads. Views are looked through."""
    found = set()
    for a in tensor.args:
        found |= sources(a) if a.kind == "view" else {a}
    return found


def is_one_result(joined):
    """Are the parts of this joined tensor computed from the same data?

    Then they are halves of one result, such as the two halves of a rotation. One kernel can
    compute both, and it reads the data only once.
    """
    def data(tensor):
        if tensor.kind != "map":
            return {tensor}
        return set().union(*map(data, sources(tensor)))
    parts = [data(s) for s in sources(joined) if s.kind == "map"]
    return len(parts) == len(joined.args) and all(p == parts[0] for p in parts)


def cheap_to_repeat(tensor):
    """Is computing this map again as cheap as reading a stored result?"""
    def is_large(t):
        return 8 * t.largest_size() > tensor.largest_size()

    if sum(map(is_large, sources(tensor))) > 1:         # it would read more memory than its result
        return False
    # If the map only continues a sum, as in  matmul + bias,  the sum has to be stored anyway.
    # Then it is better to finish the work in that kernel and to store this result instead.
    sums, waiting = set(), [tensor]
    while waiting:
        for t in sources(waiting.pop()):
            if t.kind == "reduce":
                sums.add(t)
            elif t.kind == "map":
                waiting.append(t)
    return not any(map(is_large, sums)) or not all(map(is_large, sums))


def reachable(outputs):
    found, waiting = set(), list(outputs)
    while waiting:
        tensor = waiting.pop()
        if tensor not in found:
            found.add(tensor)
            waiting += tensor.args
    return found


def int_value(tensor, at):
    """Whole numbers are only used as positions and in conditions."""
    if tensor.kind == "view":
        return tensor.formula(at, int_value)
    return expr.load(tensor, at, "int", (0, tensor.limit - 1))


def lower(kernel, stored):
    """Writes the whole kernel as one formula. Only stored tensors are left in it."""
    done = {}

    def compute(tensor, at):
        at = tuple(at)
        if (tensor, at) not in done:
            if tensor.kind == "reduce":
                kind, size = tensor.reduction
                loop = loop_variable(at, size)
                value = expr.reduce(kind, loop, size, read(tensor.args[0], (*at, loop)))
            else:
                value = tensor.formula(at, read)
            done[tensor, at] = value
        return done[tensor, at]

    def read(tensor, at):
        if tensor.type == "int":
            return int_value(tensor, at)
        if tensor.kind == "weight" and tensor.largest_size() == 1:
            return wrap(tensor.data.item())
        if tensor in stored or tensor.kind in STORED:
            return expr.load(buffer_of(tensor), at)
        return compute(tensor, at)

    root = kernel.root
    if root.kind == "write":
        return read(root.args[1], kernel.index)
    return compute(root, kernel.index)
