"""Train an XOR classifier and test every gradient by finite differences."""
import numpy as np

X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = np.array([0., 1., 1., 0.])
rng = np.random.default_rng(5)
# Four hidden units. Rows of X are examples, rows of W are units.
W = rng.normal(0, .6, (4, 2))
b = np.zeros(4)
v = rng.normal(0, .6, 4)
c = np.zeros(1)
params = [W, b, v, c]


def evaluate():
    h = np.tanh(X @ W.T + b)
    s = h @ v + c
    p = 1 / (1 + np.exp(-s))
    loss = np.mean(np.logaddexp(0., s) - y * s)
    ds = (p - y) / len(y)
    dz = np.outer(ds, v) * (1 - h*h)
    return loss, p, [dz.T @ X, dz.sum(axis=0), h.T @ ds,
                     np.array([ds.sum()])]


def check():
    eps, worst = 1e-5, 0.
    for param, grad in zip(params, evaluate()[2]):
        for i in np.ndindex(param.shape):
            old = param[i]
            param[i] = old + eps
            plus = evaluate()[0]
            param[i] = old - eps
            minus = evaluate()[0]
            param[i] = old
            worst = max(worst, abs((plus - minus) / (2*eps) - grad[i]))
    print("Worst gradient discrepancy", worst)
    assert worst < 1e-7


if __name__ == "__main__":
    check()
    for step in range(2000):
        loss, p, grads = evaluate()
        for param, grad in zip(params, grads):
            param -= .2 * grad
    loss, p, _ = evaluate()
    print("Mean loss", loss, "probabilities", p.round(4))
    assert loss < .02 and np.array_equal(p > .5, y)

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
