"""Writes kernels as C++ or CUDA code.

`Body` turns formulas into statements and is the same for both languages. The rest of the
file puts the loops or threads of each language around it.
"""
import math
import re

import numpy as np

from compiler import expr
from compiler.expr import terms_of, wrap
from compiler.fuse import inside
from compiler.plan import SHORT
from compiler.tensor import as_int, largest


LANES = 16                  # results that a CPU core computes together, as in runtime/cpu.h
THREADS_TOGETHER = 32       # threads of a GPU that move together, as LANES in runtime/cuda.h


def number(value):
    if value == float("inf"): return "INFINITY"
    if value == float("-inf"): return "-INFINITY"
    text = f"{np.float32(value):.9g}"
    return text + ("f" if "." in text or "e" in text else ".0f")


def integer(e, rename=None):
    """An int formula as C code, without brackets around it."""
    if e.op == "int": return str(e.value)
    if e.op == "var": return e.value[0]
    if e.op == "product": return "*".join(brackets(integer(a, rename)) for a in e.args)
    if e.op == "div": return f"{brackets(integer(e.args[0], rename))} / {e.value}"
    if e.op == "mod": return f"{brackets(integer(e.args[0], rename))} % {e.value}"
    if e.op == "load": return rename(e)
    terms, constant = terms_of(e)
    parts = [(f, integer(p, rename)) for p, f in terms.items()] + [(constant, None)] * bool(constant)
    # The largest steps first, constants last, and nothing negative at the start.
    parts.sort(key=lambda part: (part[0] < 0, part[1] is None, -abs(part[0])))
    text = ""
    for factor, part in parts:
        size = abs(factor)
        piece = str(size) if part is None else part if size == 1 else f"{size}*{brackets(part)}"
        if part is not None and size == 1 and factor < 0 and " + " in part:
            piece = brackets(part)
        sign = "-" if factor < 0 else "+"
        text += f" {sign} {piece}" if text else ("-" if factor < 0 else "") + piece
    return text


def brackets(text):
    return text if re.fullmatch(r"[\w.]+(\[[^\[\]]*\])?", text) else f"({text})"


class Names:
    """Short and unique names for the arrays that a kernel uses."""

    def __init__(self):
        self.of = {}

    def __call__(self, tensor):
        if tensor not in self.of:
            words = [w for w in re.split(r"\W+", tensor.name) if w and not w.isdigit() and w != "weight"]
            base = words[-1] if words else "table"
            if tensor.kind in ("map", "reduce", "view"):
                base = tensor.operation or tensor.kind
            base = re.sub(r"^(?=\d)", "_", base)
            if base in ("x", "y", "float", "int"): base += "_in"
            name, count = base, 1
            while name in self.of.values():
                count += 1
                name = f"{base}_{count}"
            self.of[tensor] = name
        return self.of[tensor]


def added_parts(e):
    return [p for a in e.args for p in added_parts(a)] if e.op == "add" else [e]


def nested_loops(sums):
    """A sum of sums needs only one total. Returns the loops as (variable, size), and what to add."""
    nest, bodies = [], sums
    while all(b.op == "reduce" and b.value == s.value and b.args[0] is bodies[0].args[0]
              and b.args[2] is bodies[0].args[2] for s, b in zip(sums, bodies)):
        nest.append((bodies[0].args[0], bodies[0].args[2]))
        bodies = [b.args[1] for b in bodies]
    if any(e.op == "reduce" for b in bodies for e in expr.walk(b)):
        return nest[:1], [s.args[1] for s in sums]          # not that simple
    return nest, bodies


class Body:
    """Turns formulas into C statements.

    The order inside a block is: first the loops for all sums, then numbers that are used more
    than once, then the results. Sums over the same range share one loop.
    """

    def __init__(self, layouts, packed, names):
        self.layouts, self.packed, self.names = layouts, packed, names
        self.lines = []
        self.count = 0
        self.lane_variable = None
        self.neighbours = False         # load several numbers with one instruction?
        self.used_in_sums = set()       # sums that other sums need, as the maximum in softmax
        self.lengths = []               # how long the sums are that a group of threads can share

    def write(self, depth, text):
        self.lines.append("    " * depth + text)

    def new_name(self, base):
        self.count += 1
        return f"{base}{self.count}"

    def block(self, results, known, variables, depth, loops):
        """Writes everything that `results` need and returns one C expression for each.

        known      formulas that already have a name, extended here
        variables  the variables that have a value at this point
        loops      how to write the outermost loops: see `loop`
        """
        while waiting := self.sums(results, known, variables):
            # A sum may need other sums first: softmax needs the maximum before it can add up.
            ready = [s for s in waiting
                     if not any(e in waiting for e in expr.walk(s.args[1]))]
            for variable, size in dict.fromkeys((s.args[0], s.args[2]) for s in ready):
                together = [s for s in ready if s.args[0] is variable and s.args[2] is size]
                self.loop(together, variable, size, known, variables, depth, loops)

        if self.neighbours:
            self.load_neighbours(results, known, depth)
        uses = self.count_uses(results, known)
        for e, count in uses.items():       # arguments come before the formulas that use them
            if count > 1 and e.type in ("float", "word") and e.op not in ("float", "reduce") and not risky(e):
                name = self.new_name("v")
                kind = "float" if e.type == "float" else "uint32_t"
                self.write(depth, f"const {kind} {name} = {without_brackets(self.text(e, known))};")
                known[e] = name
        return [without_brackets(self.text(e, known)) for e in results]

    def load_neighbours(self, results, known, depth):
        """A GPU thread can load 2 or 4 neighbours at once, if the address is a multiple of that."""
        rows = {}                       # (tensor, address without its constant) -> {constant: load}
        for e in unconditional_loads(results, known):
            if e.type == "word" or e.type == "float" and e.value not in self.packed:
                terms, constant = terms_of(self.layouts[e.value].address(e.args, e.value.shape))
                rows.setdefault((e.value, tuple(terms.items())), {})[constant] = e
        for (tensor, terms), loads in rows.items():
            for width, kind in ((4, "four"), (2, "two")):
                if any(factor % width for _, factor in terms):
                    continue
                for start in sorted(loads):
                    together = [loads.get(start + k) for k in range(width)]
                    if start % width or None in together or any(e in known for e in together):
                        continue
                    name = self.new_name("v")
                    address = integer(expr.linear(dict(terms), start), self.load)
                    self.write(depth, f"const auto {name} = {kind}({self.names(tensor)} + {address});")
                    known.update((e, f"{name}.{part}") for e, part in zip(together, "xyzw"))

    @staticmethod
    def sums(results, known, variables):
        found, seen = [], set()

        def visit(e):
            if e in seen or e in known:
                return
            seen.add(e)
            if e.op == "reduce" and e.free <= variables:
                found.append(e)
            for a in e.args:
                visit(a)
        for e in results:
            visit(e)
        return found

    @staticmethod
    def count_uses(results, known):
        uses, order = {}, []

        def visit(e):
            uses[e] = uses.get(e, 0) + 1
            if uses[e] == 1:
                if e not in known and e.op not in ("load", "reduce") and e.type != "int":
                    for a in e.args:
                        visit(a)
                order.append(e)
        for e in results:
            visit(e)
        return {e: uses[e] for e in order if e not in known}

    def loop(self, sums, variable, size, known, variables, depth, loops):
        """One loop for several sums.

        loops = None: an ordinary loop. "each" or "rows": threads share the work and combine
        their parts afterwards. "simd": the CPU's vector instructions add up many numbers of
        one sum. "lanes": they work on neighbouring results, as a GPU does.
        """
        lanes = loops == "lanes"
        nest, bodies = nested_loops(sums)
        parts = {s: self.new_name("sum" if s.value == "sum" else "largest") for s in sums}
        for s, name in parts.items():
            start = "0" if s.value == "sum" else "-INFINITY"
            if lanes:
                self.write(depth, f"float {name}[LANES];")
                self.write(depth, f"for (float& part : {name}) part = {start};")
                parts[s] = f"{name}[lane]"
            else:
                self.write(depth, f"float {name} = {start};")
        if loops in ("each", "rows"):
            self.lengths.append(size)
        inside = depth
        for k, (v, size) in enumerate(nest):
            i, end = v.value[0], integer(size)
            header = f"int {i} = 0; {i} < {end}; ++{i}"
            if k == 0 and loops in ("each", "rows"):
                me, all = ("group", "groups") if loops == "each" else ("team.me", "team.threads")
                header = f"int {i} = {me}; {i} < {end}; {i} += {all}"
            innermost = k == len(nest) - 1 and not lanes
            if loops == "simd" and innermost and not any(e.op == "reduce" and v in e.free
                                                         for b in bodies for e in expr.walk(b)):
                kinds = {s.value for s in sums}
                if len(kinds) == 1:
                    sign = "+" if kinds == {"sum"} else "max"
                    self.write(inside, f"#pragma omp simd reduction({sign}:{', '.join(parts.values())})")
            self.write(inside, f"for ({header})" + " {" * innermost)
            inside += 1
        if lanes:
            inside = self.lane_loop(inside)
        # A multiplication can be joined with one addition in a single instruction. That works
        # best if the parts of a longer sum are added to the total one after the other.
        parts_of = [added_parts(b) if s.value == "sum" else [b] for s, b in zip(sums, bodies)]
        texts = iter(self.block([p for part in parts_of for p in part], dict(known),
                                variables | {v for v, _ in nest}, inside, "simd" if loops == "simd" else None))
        values = [[next(texts) for _ in part] for part in parts_of]
        for (s, name), value in zip(parts.items(), values):
            if s.value == "sum":
                for part in value:
                    self.write(inside, f"{name} += {part};")
            else:
                self.write(inside, f"{name} = larger({name}, {value[0]});")
        self.write(inside - 1, "}")
        for s, name in parts.items():
            operation = "Add" if s.value == "sum" else "Larger"
            if loops == "rows":
                self.write(depth, f"{name} = combine_row<{operation}>({name}, team);")
            elif loops == "each":
                everyone = "true" if s in self.used_in_sums else "false"
                self.write(depth, f"{name} = combine_columns<{operation}>({name}, team, groups, {everyone});")
            known[s] = name

    def lane_loop(self, depth):
        """Neighbouring results along the last axis, computed by one vector instruction."""
        self.write(depth, "#pragma omp simd")
        self.write(depth, "for (int lane = 0; lane < lanes; ++lane) {")
        self.write(depth + 1, f"const int {self.lane_variable} = start + lane;")
        return depth + 1

    def load(self, e):
        tensor = e.value
        shape = tensor.shape
        address = self.layouts[tensor].address(e.args, shape)
        text = f"{self.names(tensor)}[{integer(address, self.load)}]"
        return f"widen({text})" if tensor in self.packed and e.type != "word" else text

    def text(self, e, known):
        """A formula as a C expression."""
        if e in known: return known[e]
        if e.op == "float": return number(e.value)
        if e.op == "bool": return "true" if e.value else "false"
        if e.op == "load": return self.load(e)
        if e.op == "negative":                      # a - b < 0 reads better as a < b
            terms, constant = terms_of(e.args[0])
            left = expr.linear({p: f for p, f in terms.items() if f > 0}, max(constant, 0))
            right = expr.linear({p: -f for p, f in terms.items() if f < 0}, max(-constant, 0))
            return f"{integer(left, self.load)} < {integer(right, self.load)}"
        if e.op == "reduce":
            raise AssertionError(f"this sum was not computed: {e}")
        if e.op == "part":
            word, which = e.args
            text = self.text(word, known)
            if e.value == 2 and which.op == "int":
                return f"{('low', 'high')[which.value]}({text})"
            return f"{'half' if e.value == 2 else 'quarter'}({text}, {integer(which, self.load)})"
        a = [self.text(x, known) for x in e.args]
        if e.op == "select": return f"({a[0]} ? {a[1]} : {a[2]})"
        if e.op == "add":
            for x, y, other in ((e.args[1], a[0], e.args[0]), (e.args[0], a[1], e.args[1])):
                if x not in known and x.op == "mul" and x.args[1].op == "float" and x.args[1].value == -1:
                    return f"({y} - {self.text(x.args[0], known)})"
            return f"({a[0]} + {a[1]})"
        if e.op == "mul":
            if e.args[1].op == "float" and e.args[1].value == -1:
                return f"-{a[0]}"
            return f"{a[0]} * {a[1]}" if e.args[1].op != "div" else f"{a[0]} * ({a[1]})"
        if e.op == "div": return f"{a[0]} / {factor(a[1])}"
        if e.op == "max": return f"larger({without_brackets(a[0])}, {without_brackets(a[1])})"
        if e.op == "min": return f"smaller({without_brackets(a[0])}, {without_brackets(a[1])})"
        return f"{e.op}f({', '.join(map(without_brackets, a))})"


def in_brackets(text):
    """Is all of the text inside one pair of brackets, as in (a + b) but not (a) + (b)?"""
    if not (text.startswith("(") and text.endswith(")")):
        return False
    depth = 0
    for k, c in enumerate(text):
        depth += (c == "(") - (c == ")")
        if depth == 0:
            return k == len(text) - 1


def without_brackets(text):
    return text[1:-1] if in_brackets(text) else text


def factor(text):
    """Text that can stand after a division sign."""
    return text if in_brackets(text) or re.fullmatch(r"[\w.]+(\[[^\[\]]*\])?", text) else f"({text})"


def open_words(e, layouts, done):
    """Replaces every load from a layout with shared words by the right part of a 32-bit load."""
    if e not in done:
        args = tuple(open_words(a, layouts, done) for a in e.args)
        axis = layouts[e.value].shared if e.op == "load" else None
        if axis is not None:
            count = layouts[e.value].per_word
            index = [i // count if a == axis else i for a, i in enumerate(args)]
            done[e] = expr.make("part", (expr.load(e.value, index, "word"), args[axis] % count), count)
        else:
            done[e] = e if args == e.args else expr.rebuild(e, args)
    return done[e]


def unconditional_loads(results, known):
    """The loads that happen in any case, and not only if some condition is true."""
    found, seen = [], set()

    def visit(e):
        if e in seen or e in known or e.type == "int" and e.op != "load":
            return
        seen.add(e)
        if e.op == "load":
            found.append(e)
        elif e.op != "reduce":
            for a in e.args[:1] if e.op == "select" else e.args:
                visit(a)
    for e in results:
        visit(e)
    return found


def risky(e, done=None):
    """Could this formula read outside of an array? Then it has to stay behind its condition."""
    done = {} if done is None else done
    if e not in done:
        if e.op == "load":
            done[e] = not inside(e.args, e.value.shape)
        else:
            done[e] = e.op != "select" and any(risky(a, done) for a in e.args)
    return done[e]


def count_loads(value, places):
    """How many different numbers all these copies of a formula load in one round."""
    return len({e for p in places for e in expr.walk(expr.substitute(value, p)) if e.op == "load"})


def c_type(tensor, layouts, packed):
    if tensor.type == "int": return "int"
    if tensor not in packed: return "float"
    if layouts[tensor].shared is not None: return "uint32_t"
    return "uint16_t" if packed[tensor].itemsize == 2 else "int8_t"


# --- one kernel ----------------------------------------------------------------------------

class KernelCode:
    """The code of one kernel, and what is needed to start it.

    `jam` is the axis along which a thread computes `width` numbers together, or None. On a GPU
    the thread then also takes `wide` neighbours along the last axis, so it computes a small
    tile of results: 4 x 4 of them need only 4 + 4 numbers in every round of the sum.
    """

    def __init__(self, kernel, layouts, packed, symbols, target, jam=None, width=1):
        self.kernel, self.target, self.width, self.symbols = kernel, target, width, symbols
        self.jammed = jam is not None
        self.names = Names()
        self.names.of[None] = "out"
        self.body = Body(layouts, packed, self.names)

        self.space = list(kernel.space)
        if self.jammed:                             # the jammed axis becomes the outermost loop
            self.space.insert(0, self.space.pop(jam))
        value, index = kernel.value, kernel.store_index
        self.wide = self.scale = 1
        if target == "cuda":
            groups = {}                             # so that a round uses all parts of a word
            for layout, shape in ((layouts[e.value], e.value.shape) for e in kernel.loads()):
                if layout.shared is not None:
                    size = as_int(shape[layout.shared])
                    groups[size] = max(layout.per_word, groups.get(size, 1))
            value = expr.unroll(value, SHORT, groups if kernel.kind == "each" else None)
            self.body.neighbours = True
            last = self.space[-1][1] if len(self.space) > 1 else None
            if width > 1 and last is not None and last.op == "int" and last.value % width == 0:
                self.wide = width

        copies = [{}]
        if width > 1:
            old, size = self.space[0]
            first = expr.var(old.value[0], 0, max(largest(size) - width, 0))
            self.space[0] = first, size
            copies = [{old: first + k} for k in range(width)]
        if self.wide > 1:
            # Which results along the last axis? If the 32 threads that move together take 32
            # neighbours, and then the next 32, every load brings a full piece of memory. Four
            # neighbours for each thread are better only if they share loads, as in a 3x3 window.
            old, size = self.space[-1]
            part = size.value // self.wide
            far, near = expr.var(old.value[0], 0, part - 1), expr.var(old.value[0], 0, size.value - self.wide)
            choices = [(far, [{old: far + k * part} for k in range(self.wide)], 1),
                       (near, [{old: near + k} for k in range(self.wide)], self.wide)]
            first, places, self.scale = min(choices, key=lambda choice: count_loads(value, choice[1]))
            self.space[-1] = first, size
            copies = [{**c, **p} for c in copies for p in places]
        layout = layouts[kernel.buffer]
        self.values = [open_words(expr.substitute(value, c), layouts, {}) for c in copies]
        self.body.used_in_sums = {
            e for value in self.values for s in expr.walk(value) if s.op == "reduce"
            for e in expr.walk(s.args[1]) if e.op == "reduce"}
        self.addresses = [integer(layout.address([expr.substitute(i, c) for i in index], kernel.buffer.shape))
                          for c in copies]
        self.variables = frozenset(v for v, _ in self.space) | frozenset(symbols)
        text = self.cuda() if target == "cuda" else self.cpu()

        # The arrays are known only now, after the body has been written.
        self.buffers = [t for t in self.names.of if t is not None]
        parameters = ["float* __restrict__ out"]
        for t in self.buffers:
            parameters.append(f"const {c_type(t, layouts, packed)}* __restrict__ {self.names(t)}")
        if self.jammed:
            parameters += ["int first", "int steps"]
        parameters += [f"int {s.value[0]}" for s in symbols]
        self.text = text.replace("@PARAMETERS@", ", ".join(parameters))

    def store(self, depth, values, condition=""):
        for address, value in zip(self.addresses, values):
            self.body.write(depth, f"{condition}out[{address}] = {value};")

    # --- C++: ordinary loops ---

    def cpu(self):
        body, rows, lanes = self.body, self.kernel.kind == "rows", self.uses_lanes()
        outer = self.space[:-1] if rows else self.space
        depth = 1
        if outer:
            body.write(1, f"#pragma omp parallel for collapse({len(outer)}) schedule(static)")
        for k, (v, size) in enumerate(outer):
            name, end = v.value[0], integer(size)
            if k == 0 and self.jammed:
                body.write(depth, f"for (int {name} = first; {name} < first + steps * {self.width}; "
                                  f"{name} += {self.width})")
            elif lanes and k == len(outer) - 1:
                body.write(depth, f"for (int start = 0; start < {end}; start += LANES)")
            else:
                body.write(depth, f"for (int {name} = 0; {name} < {end}; ++{name})")
            depth += 1
        body.lines[-1:] = [body.lines[-1] + " {"] if outer else []
        if not outer:
            body.write(1, "{")
            depth = 2
        known = {}
        if rows:
            self.write_row(known, depth, "simd", "int {0} = 0; {0} < {1}; ++{0}")
        elif lanes:
            last, size = self.space[-1]
            body.lane_variable = last.value[0]
            body.write(depth, f"const int lanes = std::min(LANES, {integer(size)} - start);")
            body.block(body.sums(self.values, known, self.variables), known, self.variables, depth, "lanes")
            inside = body.lane_loop(depth)
            self.store(inside, body.block(self.values, known, self.variables, inside, None))
            body.write(depth, "}")
        else:
            self.store(depth, body.block(self.values, known, self.variables, depth, "simd"))
        body.write(depth - 1, "}")
        return "static void @NAME@(@PARAMETERS@) {\n" + "\n".join(body.lines) + "\n}\n"

    def uses_lanes(self):
        """Vector instructions need long loops. A 3x3 window is too short, a row of results is not."""
        if self.kernel.kind == "rows" or len(self.space) < 1 + self.jammed or largest(self.space[-1][1]) < LANES:
            return False
        sums = self.body.sums(self.values, {}, self.variables)
        nests = [nested_loops([s]) for s in sums]
        return any(largest(nest[-1][1]) < LANES for nest, _ in nests) and not any(
            e.op == "reduce" for _, bodies in nests for b in bodies for e in expr.walk(b))

    def write_row(self, known, depth, loops, header):
        """First the sums that the whole row needs, then the numbers of the row."""
        body = self.body
        last, size = self.space[-1]
        outside = self.variables - {last}
        shared = body.sums(self.values, known, outside)
        body.block(shared, known, outside, depth, loops)
        body.write(depth, f"for ({header.format(last.value[0], integer(size))}) {{")
        inner = dict(known)
        self.store(depth + 1, body.block(self.values, inner, self.variables, depth + 1,
                                         "simd" if loops == "simd" else None))
        body.write(depth, "}")

    # --- CUDA: threads instead of loops ---

    def cuda(self):
        body = self.body
        self.shares = self.kernel.kind == "rows" or bool(body.sums(self.values, {}, self.variables))
        if self.kernel.kind == "rows":
            more = []
            self.decode("team.number", range(len(self.space) - 1))
            self.write_row({}, 1, "rows", "int {0} = team.me; {0} < {1}; {0} += team.threads")
        elif self.shares:
            more = ["int columns", "int others", "int groups"]
            body.write(1, "const Place place = find_place(team, columns, others, groups);")
            body.write(1, "const int group = place.group;")
            end = len(self.space)
            self.decode("place.other", range(end - self.column_axes()))
            self.decode("place.column", range(end - self.column_axes(), end))
            values = body.block(self.values, {}, self.variables, 1, "each")
            body.write(1, "if (group == 0 && place.exists) {")
            self.store(2, values)
            body.write(1, "}")
        else:
            more = ["int count"]
            body.write(1, "const int index = team.number * team.threads + team.me;")
            body.write(1, "if (index >= count) return;")
            self.decode("index", range(len(self.space)))
            self.store(1, body.block(self.values, {}, self.variables, 1, None))
        return f"@START@{', '.join(['@PARAMETERS@', *more])}) {{\n@TEAM@" + "\n".join(body.lines) + "\n}\n"

    def function(self, name, stage=False):
        """The finished text: a kernel, or a stage of a kernel that contains several."""
        if stage:
            start, team = f"STAGE void {name}_stage(Team team, ", ""
        elif self.target == "cuda":
            start = f"__global__ void {name}("
            team = ("    __shared__ float shares[MAX_THREADS];\n    const Team team = whole_block(shares);\n"
                    if self.shares else "    const Team team = whole_block(nullptr);\n")
        else:
            return self.text.replace("@NAME@", name)
        return self.text.replace("@START@", start).replace("@TEAM@", team)

    def counts(self, steps):
        """How many different positions the threads have to visit along every axis."""
        counts = [brackets(integer(s)) for _, s in self.space]
        if self.jammed:
            counts[0] = brackets(steps)
        if self.wide > 1:
            counts[-1] = str(self.space[-1][1].value // self.wide)
        return counts

    def column_axes(self):
        """How many of the last axes do the 32 threads that move together share?

        In an image of 7 x 7, a row has work for only 7 of them. Then they take several rows.
        """
        axes, columns = min(1, len(self.space)), 1
        for k in range(len(self.space) - 1, self.jammed, -1):
            columns *= largest(self.space[k][1]) // (self.wide if axes == 1 else 1)
            if columns >= THREADS_TOGETHER or self.space[k][1].op != "int" or self.space[k - 1][1].op != "int":
                break
            axes += 1
        return axes

    def decode(self, index, axes):
        """Turns the number of a thread or block into one position for each of these axes."""
        rest = index
        counts = self.counts("steps")
        for k in reversed(axes):
            v = self.space[k][0]
            value = rest if k == axes[0] else f"{rest} % {counts[k]}"
            if k == 0 and self.jammed:
                value = f"first + {brackets(rest)}" + f" * {self.width}" * (self.width > 1)
            elif k == len(self.space) - 1 and self.scale > 1:
                value = f"{value} * {self.scale}"
            self.body.write(1, f"const int {v.value[0]} = {value};")
            rest = f"{rest} / {counts[k]}"

    # --- starting it ---

    def start(self, step, name, pointers, first=None, steps=None, stage=False):
        """The code that runs this kernel once, on its own or as a stage."""
        arguments = [*pointers]
        if self.jammed:
            arguments += [first, steps]
        arguments += [s.value[0] for s in self.symbols]
        if self.target == "cpu":
            return [f"{{ Timer timer({step}); {name}({', '.join(arguments)}); }}"]

        counts = self.counts(steps)
        if self.kernel.kind == "rows":
            before, blocks = "", " * ".join(counts[:-1]) or "1"
            threads = f"row_threads({counts[-1]}{', blockDim.x' * stage})"
        elif self.shares:
            length = max(largest(s) for s in self.body.lengths)
            end = len(counts) - self.column_axes()
            columns, others = " * ".join(counts[end:]) or "1", " * ".join(counts[:end]) or "1"
            before = (f"const int columns = {columns}, others = {others}, "
                      f"groups = groups_for(columns * others, {length}{', blockDim.x, room' * stage}); ")
            blocks, threads = "blocks_with_sums(columns, others, groups)", "threads_with_sums(others, groups)"
            arguments += ["columns", "others", "groups"]
        else:
            before = f"const int count = {' * '.join(counts) or '1'}; "
            blocks, threads = "blocks_for(count, SIMPLE_THREADS)", "SIMPLE_THREADS"
            arguments.append("count")
        if stage:
            return [f"{{ {before}for (Teams t({blocks}, {threads}, shares, taken); t.more(); t.next())",
                    f"    {name}_stage({', '.join(['t.team', *arguments])}); }}"]
        return [f"{{ {before}const int blocks = {blocks}, threads = {threads}; Timer timer({step});",
                f"  if (blocks > 0) {name}<<<blocks, threads>>>({', '.join(arguments)}); }}"]


# --- the whole program ---------------------------------------------------------------------

def generate(kernels, layouts, packed, jams, places, memory, symbols, inputs, outputs, target, width, levels):
    """Returns the source code, the weights and states in the order that it expects.

    With `levels`, the CUDA code also gets one large kernel that contains all others.
    """
    functions, names, calls, stages, stage_calls = {}, set(), [], {}, []
    weights, states = {}, {}

    def pointer(tensor, stage=False):
        kind = c_type(tensor, layouts, packed)
        if tensor.kind in ("weight", "state"):
            table = weights if tensor.kind == "weight" else states
            number = table.setdefault(tensor, len(table))
            place = f"{tensor.kind}s[{number}]"
            if stage:                               # see allocate_all in cuda.h
                place = f"{tensor.kind}s + {sum(round_up(size_in_bytes(t, packed)) for t in list(table)[:number])}"
        elif tensor.kind == "input": place = f"input{inputs.index(tensor)}" if stage else f"inputs[{inputs.index(tensor)}]"
        elif tensor in outputs: place = f"output{outputs.index(tensor)}" if stage else f"outputs[{outputs.index(tensor)}]"
        else: place = f"arena + {places[tensor]}"
        return f"({kind}*)({place})"

    def add(step, kernel, first=None, steps=None, stage=False, **options):
        code = KernelCode(kernel, layouts, packed, symbols, target, **options)
        table = stages if stage else functions
        if code.text not in table:                  # equal layers share their kernels
            label = kernel_label(kernel) + (f"_x{code.width * code.wide}" if code.width > 1 else "")
            if stage and code.text in functions:
                name = functions[code.text][0]
            else:
                name = next(n for n in (label, *(f"{label}_{k}" for k in range(2, 9999))) if n not in names)
            names.add(name)
            table[code.text] = name, code
        name = table[code.text][0]
        pointers = [pointer(t, stage) for t in (kernel.buffer, *code.buffers)]
        (stage_calls if stage else calls).extend(code.start(step, name, pointers, first, steps, stage))
        kernel.name = kernel.name or name

    for step, (kernel, jam) in enumerate(zip(kernels, jams)):
        calls.append(f"// {step}: {kernel.root}")
        if jam is None:
            add(step, kernel)
            continue
        size = kernel.space[jam][1]
        text = brackets(integer(size))
        fixed = size.value if size.op == "int" else None
        add(step, kernel, "0", f"{text} / {width}", jam=jam, width=width)
        if fixed is None or fixed % width:          # what is left after the last full group
            add(step, kernel, f"{text} / {width} * {width}", f"{text} % {width}", jam=jam, width=1)

    if levels:
        for step, kernel in enumerate(kernels):
            if step and levels[step] != levels[step - 1]:
                stage_calls.append("wait_for_all(arrived, goal);")
            add(step, kernel, stage=True)

    def table(name, tensors):
        return f"    {name} = {{{', '.join(bytes_of(t, packed) for t in tensors)}}};"
    parameters = "".join(f"    const int {s.value[0]} = symbols[{k}];\n" for k, s in enumerate(symbols))
    source = [f'// Written by the compiler. {len(kernels)} kernels per run.', f'#include "{target}.h"', ""]
    source += [code.function(name) for name, code in functions.values()]
    choice = ""
    if levels:
        source += [code.function(name, stage=True) for name, code in stages.values()]
        source.append(all_kernels(symbols, inputs, outputs, stage_calls))
        choice = start_all_kernels(kernels, jams, symbols, inputs, outputs)
    owner = "CudaProgram" if target == "cuda" else "Program"
    source += [f"void {owner}::run(const int* symbols) {{",
               parameters + choice + "    " + "\n    ".join(calls), "}", "",
               "void Program::sizes(const int* symbols) {", parameters.rstrip("\n"),
               table("input_bytes", inputs), table("output_bytes", outputs), "}", "",
               "void Program::describe() {",
               table("weight_bytes", weights), table("state_bytes", states),
               f"    arena_bytes = {max(memory, 256)};",
               f"    input_count = {len(inputs)}, output_count = {len(outputs)};", "}", ""]
    return "\n".join(source), list(weights), list(states)


def bytes_of(tensor, packed):
    sizes = [brackets(integer(s)) for s in tensor.shape] or ["1"]
    return " * ".join([str(bytes_per_number(tensor, packed)), *(f"size_t({s})" for s in sizes)])


def size_in_bytes(tensor, packed):
    return bytes_per_number(tensor, packed) * tensor.largest_size()


def bytes_per_number(tensor, packed):
    return packed[tensor].itemsize if tensor in packed else 4


def round_up(size, unit=256):
    return -(-size // unit) * unit


# --- one launch for everything ---

SMALL = 1 << 22         # multiplications of a kernel up to which unroll and jam hardly matters


def work(kernel):
    """About how many multiplications does a kernel do? Returns numbers and sizes to multiply."""
    sums = [e for e in expr.walk(kernel.value) if e.op == "reduce"]
    if not sums:
        return [1, *(s for _, s in kernel.space)]
    longest = max(sums, key=lambda e: largest(e.args[2]))
    loads = sum(e.op == "load" for e in expr.walk(longest))         # a 3 x 3 convolution has 9 pairs
    return [max(1, loads // 2), *(s for _, s in kernel.space), longest.args[2]]


def worth_one_launch(kernels, jams):
    """Can the work be small enough for a single launch? Its stages do without unroll and jam."""
    return len(kernels) > 1 and all(math.prod(s if isinstance(s, int) else s.bounds[0] for s in work(k)) <= SMALL
                                    for k, jam in zip(kernels, jams) if jam is not None)


def all_kernels(symbols, inputs, outputs, calls):
    parameters = ["char* weights", "char* states", "char* arena",
                  *(f"void* input{k}" for k in range(len(inputs))),
                  *(f"void* output{k}" for k in range(len(outputs))),
                  "int* arrived", *(f"int {s.value[0]}" for s in symbols)]
    return "\n".join(["// __launch_bounds__ makes nvcc use so few registers that a block of this size fits.",
                      f"__global__ __launch_bounds__(STAGE_THREADS) void all_kernels({', '.join(parameters)}) {{",
                      "    __shared__ float shares[STAGE_THREADS];",
                      "    const int room = gridDim.x * blockDim.x;",
                      "    int goal = 0, taken = 0;",
                      "    " + "\n    ".join(calls), "}", ""])


def start_all_kernels(kernels, jams, symbols, inputs, outputs):
    """The choice between one launch and many, made when the sizes are known."""
    amounts = {}
    for kernel, jam in zip(kernels, jams):
        if jam is not None:
            count, *sizes = work(kernel)
            amounts[" * ".join([f"{count}.0", *(brackets(integer(s)) for s in sizes)])] = None
    conditions = ["!kernel_seconds", *(f"{a} <= {SMALL}" for a in amounts)]
    arguments = ["weight_memory", "state_memory", "arena", *(f"inputs[{k}]" for k in range(len(inputs))),
                 *(f"outputs[{k}]" for k in range(len(outputs))), "arrived", *(s.value[0] for s in symbols)]
    return "\n".join(["    // Little work: a single launch for everything.",
                      f"    if ({' && '.join(conditions)}) {{",
                      "        static const int blocks = count_processors(), threads = STAGE_THREADS;",
                      "        CHECK(cudaMemset(arrived, 0, sizeof(int)));",
                      f"        all_kernels<<<blocks, threads>>>({', '.join(arguments)});",
                      "        return;", "    }", ""])


def kernel_label(kernel):
    """A readable name, made from the operations that were fused."""
    marked = [t.operation for t in reversed([kernel.root, *kernel.members]) if t.operation]
    if kernel.root.kind == "write":
        marked.append("write_" + re.sub(r"\W|\d", "", kernel.root.name.split(".")[-1]))
    words = [w for k, w in enumerate(marked) if k == 0 or marked[k - 1] != w]
    if len(words) > 4:
        words = [*words[:2], "etc", words[-1]]
    label = "_".join(words or [kernel.root.kind if kernel.root.kind != "view" else "copy"])
    return label + "_kernel" * (label in ("exp", "sqrt", "tanh", "erf", "sum", "max", "div"))
