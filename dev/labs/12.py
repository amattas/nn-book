# SPDX-License-Identifier: MIT
"""Lab 12. Recover the principal line by differentiating a tied autoencoder.

Try changing the scale of the disagreeing sensor pair in experiment(3.).
"""

import numpy as np


def objective(X, w):
    err = np.outer(X @ w, w) - X
    return (err**2).sum() / (2 * len(X))


def gradient(X, w):
    h = X @ w
    err = np.outer(h, w) - X
    direct = err.T @ h
    via_code = X.T @ (err @ w)
    return (direct + via_code) / len(X)


def train(X, w, v):
    for _ in range(200):
        w = w - 0.05 * gradient(X, w)
    loss = objective(X, w)
    # Zero has no direction, so its cosine is undefined.
    angle = f"{abs(w @ v) / np.linalg.norm(w):.6f}" if w.any() else "undefined"
    print(
        "w", w.round(6), f"|cos angle to leading eigenvector| {angle} loss {loss:.6f}"
    )
    return w, loss


def experiment(scale):
    X = np.array([[2.0, 2.0], [-2.0, -2.0], [scale, -scale], [-scale, scale]])
    C = X.T @ X / len(X)
    eigenvalues, directions = np.linalg.eigh(C)
    v = directions[:, -1]
    start = np.array([0.2, 0.1])
    eps = 1e-5
    numeric = [
        (objective(X, start + d) - objective(X, start - d)) / (2 * eps)
        for d in eps * np.eye(2)
    ]
    assert np.allclose(gradient(X, start), numeric, atol=1e-8, rtol=0)
    w, loss = train(X, start, v)
    assert np.isclose(abs(w @ v), 1.0) and np.isclose(loss, eigenvalues[0] / 2)
    zero, initial = train(X, np.zeros(2), v)
    assert not zero.any() and np.isclose(initial, np.trace(C) / 2)
    if scale == 1:
        assert np.allclose(C, [[2.5, 1.5], [1.5, 2.5]])
        assert np.allclose(eigenvalues, [1.0, 4.0])
        assert np.allclose(X[2:] @ w, 0.0)
        short, stalled = train(X, np.array([0.3, -0.3]), v)
        assert np.isclose(stalled, 2.0) and np.isclose(short @ v, 0.0)
    if scale == 3:
        assert np.isclose(loss, 2.0) and np.isclose(initial, 6.5)
        assert np.allclose(X[:2] @ w, 0.0)


if __name__ == "__main__":
    # A single example checks the contribution from both uses of w.
    assert np.allclose(
        gradient(np.array([[2.0, 2.0]]), np.array([0.5, 0.0])), [-3.0, -3.5]
    )
    experiment(1.0)
    experiment(3.0)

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
