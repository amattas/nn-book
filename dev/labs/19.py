"""Shared graph convolution, finite differences and a relabeling test."""
import numpy as np


def normalize(a):
    a = a + np.eye(len(a))
    d = a.sum(axis=1)**(-.5)
    return d[:, None] * a * d[None, :]


a = np.array([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
x = np.array([[1.], [0.], [2.]])
s = normalize(a)
m = s @ x
w = 1.
p = np.eye(3)[[2, 0, 1]]
assert np.allclose(normalize(p @ a @ p.T) @ (p @ x), p @ m)
print("aggregated features", m.ravel())


def loss(w):
    return .5 * (m[1, 0] * w - 1)**2


def grad(w):
    return m[1, 0] * (m[1, 0] * w - 1)


eps = 1e-5
print("gradient", grad(w))
assert np.isclose(grad(w), (loss(w+eps)-loss(w-eps))/(2*eps))
for _ in range(20):
    w -= .3 * grad(w)
print("weight and predictions", w, (m*w).ravel())
assert loss(w) < 1e-10

# Compare a 6-cycle to disconnected triangles with constant input.
cycle = np.roll(np.eye(6), 1, axis=0)
tri = np.kron(np.eye(2), np.ones((3, 3))) - np.eye(6)
u = np.ones((6, 1))
assert np.allclose(normalize(cycle+cycle.T) @ u, normalize(tri) @ u)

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
