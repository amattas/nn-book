# SPDX-License-Identifier: MIT
"""Lab 23. Can a rank-one correction restore the route for a lost bag?

Try: Set RANK to 16. What happens to adapter storage for the large layer?
"""
import numpy as np

RANK = 8

# Rows are desks (train, bus, ferry). Columns count coach, platform, dock.
W = np.array([[.49, 1., 0.], [.51, 0., 0.], [0., 0., 1.]])
x = np.array([1., 0., 0.])
step = .25


def quantize(matrix):
    return np.clip(np.rint(matrix / step), -8, 7).astype(np.int8)


q = quantize(np.array([3., -3.]))
assert q.tolist() == [7, -8], f"{q=}"
assert np.isclose(3 - q[0]*step, 1.25), f"{q=}"
codes = quantize(W)
base = codes * step  # Emulate four-bit values, without packing them.
assert np.allclose(W @ x, [0.49, 0.51, 0.0]), f"{W=}, {x=}"
assert np.allclose(base @ x, [0.5, 0.5, 0.0]), f"{base=}, {x=}"
assert np.argmax(W @ x) == 1, f"{W=}, {x=}"
assert np.argmax(base @ x) == 0, f"{base=}, {x=}"
print("Coach scores:", W @ x, "rounded:", base @ x)

# Fit the original scores on this one example by squared error.
A = np.array([[1., 0., 0.]])
B = np.zeros((3, 1))


def grads(A, B):
    error = base @ x + B @ (A @ x) - W @ x
    return np.outer(error, A @ x), np.outer(B.T @ error, x)


dB0, dA0 = grads(np.zeros_like(A), np.zeros_like(B))
assert not dB0.any(), f"{dB0=}"
assert not dA0.any(), f"{dA0=}"
dB, dA = grads(A, B)
assert np.allclose(dB[:, 0], [0.01, -0.01, 0.0]), f"{dB=}"
assert not dA.any(), f"{dA=}"
B -= dB
A -= dA
corrected = base + B @ A
assert A.size + B.size == 6, f"{A=}, {B=}"
assert W.size == 9, f"{W=}"
assert np.allclose(corrected, W), f"{corrected=}, {W=}"
assert np.argmax(corrected @ x) == 1, f"{corrected=}, {x=}"
print("After one step:", corrected @ x)

# A second independent rounding error survives the same training example.
target = W.copy()
target[2, 2] = .94
assert np.allclose(quantize(target) * step, base), f"{base=}, {step=}"
assert np.allclose(target @ x, corrected @ x), f"{target=}, {x=}"
assert np.linalg.matrix_rank(target - base) == 2, f"{target=}, {base=}"
dock = np.array([0., 0., 1.])
gap = (corrected @ dock - target @ dock)[2]
assert np.isclose(gap, 0.06), f"{gap=}"
print(f"Remaining dock error: {gap:.2f}")

# Keep only the largest singular direction, this time fitting all columns.
delta = target - base
u, s, vt = np.linalg.svd(delta)
best = s[0] * np.outer(u[:, 0], vt[0])
residual = np.linalg.norm(delta - best)
assert np.allclose(best @ dock, delta @ dock), f"{best=}, {dock=}"
assert np.allclose(best @ x, 0), f"{best=}, {x=}"
assert np.isclose(residual, np.sqrt(2) * 0.01), f"{residual=}"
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


small = storage(3, 3)
assert small == (19, 18), f"Small layer bytes: {small}"
total, dense = storage(4096, 4096, r=RANK)
if RANK == 8:
    assert round(total/dense, 3) == .270, f"{total=}, {dense=}"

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
