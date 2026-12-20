# SPDX-License-Identifier: MIT
"""Lab 29. Two temporal reads and a sparse answer head. All parameters are synthetic."""
import numpy as np

def softmax(z):
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def answer(times, g=np.log(3.)):
    reads = softmax(np.eye(2)*np.log(3.)) @ np.array(times)
    d = 2*(reads[1]-reads[0])
    logits = np.array([g, 0., -2.])
    active = np.argsort(-logits)[:2]
    weights = softmax(logits[active])
    slopes = np.array([4., 2., -1.])
    z = weights @ (slopes[active]*d)
    return 1/(1+np.exp(-z))

rows = softmax(np.array([[1000., 999.], [1., 0.]]))
assert np.allclose(rows, [np.e/(1+np.e), 1/(1+np.e)])

x = [.2, .8]
p = answer(x)
for times in [x, x[::-1], [0., 0.], [10.2, 10.8], [.8, .8]]:
    print(f"{times} {answer(times):.7f}")
assert np.isclose(answer([.8, .8]), .5)
assert answer([.79, .8]) > .5 > answer([.81, .8])
assert np.isclose(answer([1.2, .8]), 1/(1+np.exp(1.4)))
assert np.allclose([answer(x[::-1]), answer([0., 0.]), answer([10.2, 10.8])], [1-p, .5, p])
g, h = np.log(3.), 1e-5
fd = (-np.log(answer(x, g+h))+np.log(answer(x, g-h)))/(2*h)
alpha = 1/(1+np.exp(-g))
gap = x[1] - x[0]
grad = (p-1)*(4-2)*gap*alpha*(1-alpha)
print(f"router derivative {fd:.6f} {grad:.6f}")
before, after = answer(x, -1.9), answer(x, -2.1)
skipped = (answer(x, -3+h)-answer(x, -3-h))/(2*h)
print(f"crossing the boundary {before:.6f} to {after:.6f}, skipped slope {skipped:.6f}")
assert round(before, 3) == .795 and round(after, 3) == .728 and skipped == 0
assert np.isclose(fd, grad) and np.isclose(p, .89090318)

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
