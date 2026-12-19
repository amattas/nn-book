"""Sparse gate gradients and capacity. Run with Python 3 and NumPy."""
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

z = np.log([3., 1., 0.5])
for k, renorm, want in [(2, True, .140625), (1, True, 0.), (1, False, 4/27)]:
    h = np.array([1e-5, 0., 0.])
    grad = (loss(z+h,k,renorm)-loss(z-h,k,renorm))/(2*h[0])
    print("k", k, "renorm", renorm, "weights", gate(z,k,renorm), "gradient", grad)
    assert np.isclose(grad, want)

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
