# SPDX-License-Identifier: MIT
"""Lab 23. Can a rank-one correction restore the route for a lost bag?"""
import numpy as np


# Rows are desks (train, bus, ferry). Columns count coach, platform, dock.
W = np.array([[.49, 1., 0.], [.51, 0., 0.], [0., 0., 1.]])
x = np.array([1., 0., 0.])
step = .25
codes = np.clip(np.rint(W / step), -8, 7).astype(np.int8)
base = codes * step  # Emulate four-bit values, without packing them.
assert np.allclose(W @ x, [.49, .51, 0.])
assert np.allclose(base @ x, [.5, .5, 0.])
assert np.argmax(W @ x) == 1 and np.argmax(base @ x) == 0
print("Coach scores:", W @ x, "rounded:", base @ x)

# Fit the original scores on this one example by squared error.
A = np.array([[1., 0., 0.]])
B = np.zeros((3, 1))
error = base @ x + B @ (A @ x) - W @ x
dB = np.outer(error, A @ x)
dA = np.outer(B.T @ error, x)
assert np.allclose(dB[:, 0], [.01, -.01, 0.]) and not dA.any()
B -= dB
A -= dA
corrected = base + B @ A
assert A.size + B.size == 6 and W.size == 9
assert np.allclose(corrected, W) and np.argmax(corrected @ x) == 1
print("After one step:", corrected @ x)

# A second independent rounding error survives the same training example.
target = W.copy()
target[2, 2] = .94
assert np.allclose(np.rint(target / step) * step, base)
assert np.allclose(target @ x, corrected @ x)
assert np.linalg.matrix_rank(target - base) == 2
dock = np.array([0., 0., 1.])
gap = (corrected @ dock - target @ dock)[2]
assert np.isclose(gap, .06)
print(f"Remaining dock error: {gap:.2f}")

# Keep only the largest singular direction, this time fitting all columns.
delta = target - base
u, s, vt = np.linalg.svd(delta)
best = s[0] * np.outer(u[:, 0], vt[0])
residual = np.linalg.norm(delta - best)
assert np.allclose(best @ dock, delta @ dock) and np.allclose(best @ x, 0)
assert np.isclose(residual, np.sqrt(2)*.01)
print(f"Best rank-one residual {residual:.5f}")


def storage(m, n, block=64, r=1):
    weights = m*n
    packed = (weights+1)//2
    steps = 2*((weights+block-1)//block)
    adapter = 2*r*(m+n)
    total = packed + steps + adapter
    print(f"{m} by {n} bytes: unpacked codes {weights}, packed {packed}, "
          f"steps {steps}, adapter {adapter}, total {total}, dense {2*weights}")
    return total, 2*weights


assert storage(3, 3) == (19, 18)
total, dense = storage(4096, 4096, r=8)
assert round(total/dense, 3) == .270

# MIT License
#
# Copyright (c) 2026 Anthony Mattas and contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
