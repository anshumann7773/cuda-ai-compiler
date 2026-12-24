"""Winograd's method for 3 x 3 convolutions: 4 multiplications per result, where the usual way needs 9.

Take four neighbours d0..d3 of a row and a window w0..w2. The two results

    y0 = d0*w0 + d1*w1 + d2*w2        y1 = d1*w0 + d2*w1 + d3*w2

need 6 multiplications. But 4 are enough:

    m0 = (d0 - d2) * w0                         y0 = m0 + m1 + m2
    m1 = (d1 + d2) * (w0 + w1 + w2) / 2         y1 = m1 - m2 - m3
    m2 = (d2 - d1) * (w0 - w1 + w2) / 2
    m3 = (d1 - d3) * w2

In two dimensions, 16 multiplications give 2 x 2 results, and not 36. The sums of weights are
computed once, before the program is compiled. The sums of d and of m are extra work, but there
are few of them if the image has many channels.

Nothing here is special to the compiler: these are ordinary tensors, and it finds the kernels.
"""
import numpy as np

import compiler as c
from compiler.tensor import as_int

DATA = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]])
WINDOW = np.array([[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]])
RESULT = np.array([[1, 1, 1, 0], [0, 1, -1, -1]])
CHANNELS = 256          # with fewer, the extra sums cost more than they save (measured on a T4)


def worth_it(inputs, outputs, window, strides, dilations, group):
    every_position = all(k == 1 for k in [*(strides or []), *(dilations or []), group])
    return window == [3, 3] and every_position and min(inputs, outputs) >= CHANNELS


def convolution(x, w):
    """x[images, inputs, height + 2, width + 2] with the windows w[outputs, inputs, 3, 3]"""
    images, inputs, height, width = (as_int(s) for s in x.shape)
    height, width, outputs = height - 2, width - 2, w.shape[0]
    down, across = (height + 1) // 2, (width + 1) // 2          # squares of 2 x 2 results
    x = x.pad(2, 0, height % 2).pad(3, 0, width % 2).windows(2, 4, 2).windows(3, 4, 2)
    x = x.permute(0, 2, 3, 1, 4, 5).reshape(images * down * across, inputs, 1, 16)
    sums = (x * c.weight(np.kron(DATA, DATA))).sum(3)                               # [square, input, 16]

    w = np.einsum("pa,qb,oiab->pqio", WINDOW, WINDOW, w).reshape(16, inputs, outputs)
    products = sums.permute(2, 0, 1) @ c.weight(w)                                  # [16, square, output]

    products = products.permute(1, 2, 0).reshape(images, down, across, outputs, 1, 16)
    y = (products * c.weight(np.kron(RESULT, RESULT))).sum(5)
    y = y.reshape(images, down, across, outputs, 2, 2).permute(0, 3, 1, 4, 2, 5)
    return y.reshape(images, outputs, 2 * down, 2 * across).slice(2, 0, height).slice(3, 0, width)
