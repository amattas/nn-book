"""Recover the principal line by differentiating a tied autoencoder."""
import numpy as np

X = np.array([[2., 2.], [-2., -2.], [1., -1.], [-1., 1.]])
v = np.array([1., 1.])/np.sqrt(2)
def train(w):
    for _ in range(200):
        h = X @ w
        err = np.outer(h, w) - X
        direct = err.T @ h
        via_code = X.T @ (err @ w)
        w = w - .05*(direct + via_code)/len(X)
    err = np.outer(X @ w, w) - X
    loss = (err**2).sum()/(2*len(X))
    print('w', w, 'alignment', abs(w @ v), 'loss', loss)
    return loss

assert np.isclose(train(np.array([.2, .1])), .5)
assert np.isclose(train(np.zeros(2)), 2.5)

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
