"""Exact writes, cross-talk and a filter gradient."""
import numpy as np

def write(S, k, v, beta=1., alpha=1.):
    base = alpha*S
    return base + beta*np.outer(v-base@k, k)

a = np.array([1., 0.])
S = write(np.zeros((1, 2)), a, np.array([2.]))
for cosine in [0., .6, 1.]:
    b = np.array([cosine, np.sqrt(1-cosine**2)])
    new = write(S, b, np.array([5.]))
    print("cosine", cosine, "old and new reads", new@a, new@b)
    assert np.allclose(new@b, 5)
    assert np.allclose(new@a, 2+(5-2*cosine)*cosine)

def filter_end(x):
    h = 0.
    for u in x:
        h = .5*h + u
    return h

x = np.arange(4.)
dx = np.array([1e-5, 0., 0., 0.])
slope = (filter_end(x+dx)-filter_end(x-dx))/(2*dx[0])
print("impulse derivative", slope)
assert np.isclose(slope, .5**3)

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
