# SPDX-License-Identifier: MIT
"""Lab 28. Exact writes, cross-talk and a filter gradient.

Try: Set KEEP to 1. What happens to the perpendicular and overlapping reads?
"""
import numpy as np

KEEP = .9

def write(S, k, v, beta=1., alpha=1.):
    base = alpha*S
    return base + beta*np.outer(v-base@k, k)

a = np.array([1., 0.])
S = write(np.zeros((1, 2)), a, np.array([2.]))
assert np.allclose(S @ a, 2), f"{S=}"
for cosine in [-.6, 0., .6, 1.]:
    b = np.array([cosine, np.sqrt(1-cosine**2)])
    if cosine == .6:
        before = (S@b).item()
        error = 5 - before
        print(f"before {before:.2f}, error {error:.2f}, old read shift {error*cosine:.2f}")
        assert np.allclose([before, error, error * cosine], [1.2, 3.8, 2.28]), f"{before=}, {error=}"
    new = write(S, b, np.array([5.]))
    print("cosine", cosine, "old and new reads", new@a, new@b)
    assert np.allclose(new @ b, 5), f"{new=}, {b=}"
    assert np.allclose(new @ a, 2 + (5 - 2 * cosine) * cosine), f"{new=}, {cosine=}"

perpendicular = np.array([0., 1.])
faded = write(S, perpendicular, np.array([5.]), alpha=KEEP)
assert np.allclose(faded, [[2*KEEP, 5.]]), f"{faded=}"
b = np.array([.6, .8])
gated = write(S, b, np.array([5.]), alpha=KEEP)
print("overlapping key with forgetting", gated[0])
assert np.allclose(gated@b, 5), f"{gated=}"
if KEEP == .9:
    assert np.allclose(faded, [[1.8, 5.]]), f"{faded=}"
    assert np.allclose(gated, [[4.152, 3.136]]), f"{gated=}"
print("with forgetting", faded[0])

long_key = 2*a
unit = long_key / np.linalg.norm(long_key)
read = write(S, unit, np.array([5.])) @ unit
print("normalized key read", read)
assert np.allclose(read, 5), f"{read=}"
for rate, expected in [(1., 8.), (.25, 5.)]:
    updated = write(S, long_key, np.array([5.]), beta=rate)
    assert np.allclose(updated @ long_key, expected), f"{updated=}, {long_key=}"
    print("norm two, write strength", rate, "read", updated@long_key)

def filter_end(x):
    h = 0.
    for u in x:
        h = .5*h + u
    return h

x = np.arange(4.)
e = np.array([1., 0., 0., 0.])
change = filter_end(x+e) - filter_end(x)
print(f"unit change {change:.6f}")
assert np.isclose(change, .5**3), f"{change=}"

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
