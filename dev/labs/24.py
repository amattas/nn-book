# SPDX-License-Identifier: MIT
"""Lab 24. Sparse gate gradients and capacity."""
import numpy as np

def gate(z, k, renorm=True):
    chosen = np.argsort(-z, kind="stable")[:k]
    active = np.zeros(len(z), dtype=bool)
    active[chosen] = True
    probs = np.exp(z-z.max())
    probs /= probs.sum()
    weights = probs * active
    return weights / weights.sum() if renorm else weights

def loss(z, k, renorm):
    # Fixed scalar expert outputs; target 1
    y = gate(z, k, renorm) @ np.array([2., -1., 4.])
    return 0.5*(y-1)**2

def difference(scores, coordinate, step, k=2, renorm=True):
    delta = np.zeros_like(scores)
    delta[coordinate] = step
    return (loss(scores+delta,k,renorm)-loss(scores-delta,k,renorm))/(2*step)

z = np.log([3., 1., 0.5])
for k, renorm, want in [(2, True, .140625), (1, True, 0.), (1, False, 4/27)]:
    grad = difference(z, 0, 1e-5, k, renorm)
    rule = "renormalized" if renorm else "original share"
    print(f"top-{k} {rule}, weights {gate(z,k,renorm).round(5)}, dL/dz[0] {grad:.6f}")
    assert np.isclose(grad, want)

near = z.copy()
near[2] = -.001
small = difference(near, 1, .0001)
large = difference(near, 1, .002)
print(f"second score, small and large steps: {small:.6f}, {large:.6f}")
assert np.isclose(small, -.140625) and abs(large) > 100

# Eight top-1 assignments and four queues. No rerouting.
loads = np.bincount([0, 0, 0, 0, 0, 1, 2, 3], minlength=4)
for factor, want in [(1,3), (1.5,2), (2.5,0)]:
    capacity = int(np.ceil(factor*loads.sum()/len(loads)))
    excess = (loads-capacity).clip(min=0).sum()
    print("slots per expert", capacity, "overflow", excess)
    assert excess == want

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
