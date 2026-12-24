"""From tensors to a running program: calls all steps of the compiler in order."""
import ctypes
import hashlib
import os
import platform
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from compiler.codegen import generate, worth_one_launch
from compiler.fuse import Fusion, reachable
from compiler.plan import choose_jam, choose_layouts, natural, plan_memory, share_words, sort_by_levels


RUNTIME = Path(__file__).resolve().parent / "runtime"
BUILD = Path(os.environ.get("COMPILER_BUILD", Path(tempfile.gettempdir()) / "cuda-ai-compiler"))


@dataclass(frozen=True)
class Options:
    """Every optimisation can be switched off, to measure what it brings."""
    fuse: bool = True           # merge operations into one kernel
    layout: bool = True         # choose the order of the numbers in memory
    jam: int = 4                # results that one thread computes together, 1: off
    pack: bool = True           # store weights in 16 or 8 bits where nothing gets lost
    reuse_memory: bool = True   # let temporary tensors share memory
    one_launch: bool = True     # CUDA: start all kernels together when there is little work


def compile(outputs, target="cpu", options=Options()):
    """Compiles the tensors in `outputs`, a list or a dictionary.

    target: "cuda", "cpu", or "fake" for the CUDA code on a CPU (slow, to find mistakes).
    """
    return Program(outputs, target, options)


class Program:
    def __init__(self, outputs, target="cpu", options=Options()):
        self.names = list(outputs) if isinstance(outputs, dict) else None
        self.outputs = list(outputs.values()) if isinstance(outputs, dict) else list(outputs)
        for k, tensor in enumerate(self.outputs):
            if tensor.kind in ("input", "weight", "state", "write") or tensor in self.outputs[:k]:
                self.outputs[k] = tensor.copy()     # a result needs memory of its own
        self.target, self.options = target, options
        language = "cpu" if target == "cpu" else "cuda"

        tensors = sorted(reachable(self.outputs), key=lambda t: t.number)
        self.inputs = [t for t in tensors if t.kind == "input"]
        self.symbols = sorted({v for t in tensors for s in t.shape for v in s.free},
                              key=lambda v: v.value[0])
        self.kernels = Fusion(self.outputs, options.fuse).run()
        self.layouts = choose_layouts(self.kernels, self.outputs, language, options.layout)
        for tensor in self.inputs:
            self.layouts.setdefault(tensor, natural(tensor))
        jams = [choose_jam(k, self.layouts, language, options.jam) for k in self.kernels]
        levels = None
        if language == "cuda" and options.one_launch and worth_one_launch(self.kernels, jams):
            jam_of = dict(zip(self.kernels, jams))
            self.kernels, levels = sort_by_levels(self.kernels)
            jams = [jam_of[k] for k in self.kernels]
        places, self.memory = plan_memory(self.kernels, self.outputs, options.reuse_memory, levels)
        packed = {t: p for t in tensors if t.kind == "weight" and options.pack
                  and (p := pack(t.data)) is not None}
        if language == "cuda" and options.layout:
            share_words(self.kernels, self.layouts, packed)
        self.source, weights, self.states = generate(
            self.kernels, self.layouts, packed, jams, places, self.memory, self.symbols,
            self.inputs, self.outputs, language, options.jam, levels)

        self.weights = [self.layouts[t].arrange(packed.get(t, t.data)) for t in weights]
        self.library = ctypes.CDLL(str(build(self.source, target)))
        self.library.program_load.restype = self.library.program_run.restype = ctypes.c_char_p
        self.library.program_free.argtypes = [ctypes.c_void_p]
        self.handle = ctypes.c_void_p()
        self._check(self.library.program_load(ctypes.byref(self.handle), pointers(self.weights)))
        if target != "cpu":
            self.weights = None                     # they are in GPU memory now

    def __call__(self, **arguments):
        """Runs the network. Takes the inputs, and any symbol that is not the size of an input."""
        return self._run(arguments, None)

    def profile(self, repeats=10, **arguments):
        """Seconds per kernel, the fastest of several runs."""
        times = np.empty((repeats, len(self.kernels)))
        for row in times:
            row[:] = 0
            self._run(arguments, row)
        return times.min(axis=0)

    def _run(self, arguments, times):
        arguments = dict(arguments)
        values = {s: arguments.pop(s.value[0]) for s in self.symbols if s.value[0] in arguments}
        arrays = []
        for tensor in self.inputs:
            if tensor.name not in arguments:
                raise ValueError(f"the input {tensor} is missing")
            given = np.asarray(arguments.pop(tensor.name))
            array = given.astype(np.int32 if tensor.type == "int" else np.float32, order="C", copy=False)
            if array.ndim != tensor.rank:
                raise ValueError(f"{tensor} got an array of shape {array.shape}")
            for size, actual in zip(tensor.shape, array.shape):
                if size.op == "var":
                    values.setdefault(size, actual)
            if array.shape != self._shape(tensor, values):
                raise ValueError(f"{tensor} got an array of shape {array.shape}")
            # Looks at the numbers as they were given. Large ones would change on the way to 32 bits.
            if tensor.type == "int" and given.size and not (0 <= given.min() and given.max() < tensor.limit):
                raise ValueError(f"{tensor} has to stay between 0 and {tensor.limit - 1}")
            if tensor.type == "int" and (array != given).any():
                raise ValueError(f"{tensor} needs whole numbers")
            arrays.append(array)
        if arguments:
            raise ValueError(f"unknown arguments: {', '.join(arguments)}")
        for s in self.symbols:
            if s not in values:
                raise ValueError(f"the size {s} is missing")
            if not s.bounds[0] <= values[s] <= s.bounds[1]:
                raise ValueError(f"{s} = {values[s]} is not between {s.bounds[0]} and {s.bounds[1]}")

        results = [np.empty(self._shape(t, values), np.float32) for t in self.outputs]
        symbols = (ctypes.c_int * max(1, len(self.symbols)))(*(int(values[s]) for s in self.symbols))
        seconds = None if times is None else ctypes.c_void_p(times.ctypes.data)
        self._check(self.library.program_run(self.handle, pointers(arrays), pointers(results), symbols, seconds))
        if self.names:
            return dict(zip(self.names, results))
        return results[0] if len(results) == 1 else results

    @staticmethod
    def _shape(tensor, values):
        return tuple(size_now(s, values) for s in tensor.shape)

    @staticmethod
    def _check(message):
        if message:
            raise RuntimeError(message.decode())

    def report(self):
        """A table of the kernels, for people."""
        lines = [f"{len(self.kernels)} kernel{'s' * (len(self.kernels) > 1)}, {self.memory / 1e6:.1f} MB of temporary memory"]
        for step, k in enumerate(self.kernels):
            loops = " x ".join(str(s) for _, s in k.space) or "1"
            lines.append(f"{step:4}  {k.name:<32} {k.kind}  {loops}")
        return "\n".join(lines)

    def __del__(self):
        if getattr(self, "handle", None):
            self.library.program_free(self.handle)


def size_now(size, values):
    from compiler.expr import substitute, wrap
    return substitute(size, {s: wrap(v, "int") for s, v in values.items()}).value


def pack(data):
    """The same numbers in fewer bits, or None if something would get lost.

    8 bits are enough for small whole numbers. 16 bits (bfloat16) are the upper half of a float,
    and they are enough if the lower half is always zero.
    """
    if np.abs(data).max(initial=0) <= 127 and (data == np.round(data)).all():
        return data.astype(np.int8)
    bits = np.ascontiguousarray(data).view(np.uint32).reshape(data.shape)
    return None if (bits & 0xFFFF).any() else (bits >> 16).astype(np.uint16)


def pointers(arrays):
    return (ctypes.c_void_p * max(1, len(arrays)))(*(a.ctypes.data for a in arrays))


def build(source, target):
    """Compiles the generated code into a library, unless it is already there."""
    if target == "fake":            # an ordinary compiler does not know the <<< >>> syntax
        source, starts = re.subn(r"(\w+)<<<(\w+), (\w+)>>>\(", r"fake::launch(\2, \3, \1, ", source)
    command = build_command(target)
    headers = "".join(p.read_text() for p in sorted(RUNTIME.rglob("*.h")))
    key = hashlib.sha256("\n".join([source, headers, *command]).encode()).hexdigest()[:16]
    BUILD.mkdir(parents=True, exist_ok=True)
    library = BUILD / f"{key}.so"
    if not library.exists():
        code = BUILD / f"{key}{'.cu' if target == 'cuda' else '.cpp'}"
        code.write_text(source)
        unfinished = BUILD / f"{key}.{os.getpid()}.tmp"
        done = subprocess.run([*command, str(code), "-o", str(unfinished)], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"{command[0]} could not compile {code}:\n{done.stderr[-4000:]}")
        unfinished.rename(library)
    return library


def build_command(target):
    include = f"-I{RUNTIME}"
    if target == "cuda":
        return [os.environ.get("NVCC", "nvcc"), "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", include]
    flags = ["-std=c++17", "-shared", "-fPIC", "-ffp-contract=fast", "-Wno-unknown-pragmas", include]
    mac = platform.system() == "Darwin"
    compiler = os.environ.get("CXX", "c++" if mac else "g++")
    if target == "fake":
        # macOS hides the functions that the fibers need, unless they are asked for.
        fibers = ["-D_XOPEN_SOURCE=700", "-D_DARWIN_C_SOURCE", "-Wno-deprecated-declarations"] if mac else []
        return [compiler, *flags, "-O1", *thread_flags(mac), *fibers, f"-I{RUNTIME / 'fake'}"]
    return [compiler, *flags, "-O3", "-mcpu=native" if mac else "-march=native", *thread_flags(mac)]


def thread_flags(mac):
    if not mac:
        return ["-fopenmp"]
    # Apple's compiler needs a separate library for threads: brew install libomp
    libomp = Path("/opt/homebrew/opt/libomp")
    if libomp.exists():
        return ["-Xpreprocessor", "-fopenmp", f"-I{libomp}/include", f"-L{libomp}/lib", "-lomp"]
    return ["-fopenmp-simd"]
