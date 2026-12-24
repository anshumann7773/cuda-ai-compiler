"""Compiles one small layer and shows the CUDA code. Needs a C++ compiler, but no GPU.

    python example.py
"""
import numpy as np

import compiler as c

random = np.random.default_rng(0)
w, b, data = random.normal(size=(64, 32)), random.normal(size=32), random.normal(size=(8, 64))

x = c.input("x", 8, 64)
y = (x @ c.weight(w, "w") + c.weight(b, "b")).relu()

# "fake" writes the same code as "cuda", but runs it on the CPU. jam=1 keeps it short.
program = c.compile([y], target="fake", options=c.Options(jam=1))
print(program.source)
print(program.report())

expected = np.maximum(data @ w + b, 0)
print(f"\nlargest difference from NumPy: {np.abs(program(x=data) - expected).max():.1e}")
