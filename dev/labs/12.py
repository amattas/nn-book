# SPDX-License-Identifier: MIT
"""Lab 12. Recover the principal line by differentiating a tied autoencoder.

Each run trains one tied linear unit with 200 full-batch gradient steps of
size 0.05 and prints its start, the learned weights, how well they align
with the leading eigenvector and the final loss.

Try: Change the scale in experiment(3.0) to 0.5–1.5 or 2.5–3.
Which direction wins? Near 2 the variances almost tie and 200 steps
may not suffice. Above about 3.16 the step of 0.05 can cause oscillation
and eventually overflow.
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


def train(X, w, v, label):
    start = w
    for _ in range(200):
        w = w - 0.05 * gradient(X, w)
    loss = objective(X, w)
    # Zero has no direction, so its cosine is undefined.
    angle = f"{abs(w @ v) / np.linalg.norm(w):.6f}" if w.any() else "undefined"
    print(
        f"{label}, start {start.round(2)}: w {w.round(6)}"
        f" |cos to leading eigenvector| {angle} loss {loss:.6f}"
    )
    return w, loss


def experiment(scale):
    X = np.array([[2.0, 2.0], [-2.0, -2.0], [scale, -scale], [-scale, scale]])
    C = X.T @ X / len(X)
    eigenvalues, directions = np.linalg.eigh(C)
    v = directions[:, -1]
    data = f"pairs ±(2,2), ±({scale:g},{-scale:g})"
    start = np.array([0.2, 0.1])
    eps = 1e-5
    numeric = [
        (objective(X, start + d) - objective(X, start - d)) / (2 * eps)
        for d in eps * np.eye(2)
    ]
    assert np.allclose(gradient(X, start), numeric, atol=1e-8, rtol=0), gradient(
        X, start
    )
    w, loss = train(X, start, v, data)
    assert np.isclose(abs(w @ v), 1.0), (w, v, eigenvalues)
    assert np.isclose(loss, eigenvalues[0] / 2), loss
    zero, initial = train(X, np.zeros(2), v, data)
    assert not zero.any(), zero
    assert np.isclose(initial, np.trace(C) / 2), initial
    if scale == 1:
        assert np.allclose(C, [[2.5, 1.5], [1.5, 2.5]]), C
        assert np.allclose(eigenvalues, [1.0, 4.0]), eigenvalues
        assert np.allclose(w, [np.sqrt(0.5), np.sqrt(0.5)]), w
        # The trained encoder gives both disagreeing pairs the same code, 0.
        assert np.allclose(X[2:] @ w, 0.0), X[2:] @ w
        short, stalled = train(X, np.array([0.3, -0.3]), v, data)
        assert np.isclose(stalled, 2.0), stalled
        assert np.isclose(short @ v, 0.0), (short, v)
        assert np.allclose(short, [np.sqrt(0.5), -np.sqrt(0.5)]), short
        # The stalled encoder keeps the difference: codes +1.414 and -1.414.
        assert np.allclose(X[2:] @ short, [np.sqrt(2), -np.sqrt(2)]), X[2:] @ short
        _, nudged = train(X, np.array([0.3, -0.29]), v, data)
        assert np.isclose(nudged, 0.5), nudged
    if scale == 3:
        assert np.isclose(loss, 2.0), loss
        assert np.isclose(initial, 6.5), initial
        assert np.allclose(X[:2] @ w, 0.0), X[:2] @ w


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def rbm_checks():
    """Check the one-unit RBM numbers worked in the chapter."""
    W, b = np.array([2.0, 2.0]), -3.0
    p = {v: sigmoid(b + W @ np.array(v)) for v in [(1, 1), (1, 0), (0, 1), (0, 0)]}
    assert [round(p[v], 2) for v in p] == [0.73, 0.27, 0.27, 0.05], p
    # One CD-1 step with one visible and one hidden unit, learning rate 0.1.
    eta, v0, h0, v1, h1 = 0.1, 1, 1, 0, 1
    dW, dc, db = eta * (h0 * v0 - h1 * v1), eta * (v0 - v1), eta * (h0 - h1)
    assert np.allclose([dW, dc, db], [0.1, 0.1, 0.0]), (dW, dc, db)
    print(
        "RBM unit, P(h=1|v) for both hot, one hot, neither:",
        f"{p[(1, 1)]:.2f} {p[(1, 0)]:.2f} {p[(0, 0)]:.2f};",
        f"CD-1 step dW {dW:.1f} dc {dc:.1f} db {db:.1f}",
    )


if __name__ == "__main__":
    # A single example checks the contribution from both uses of w.
    x1 = np.array([[2.0, 2.0]])
    w0 = np.array([0.5, 0.0])
    slope = gradient(x1, w0)
    assert np.allclose(slope, [-3.0, -3.5]), slope
    w1 = w0 - 0.1 * slope
    assert np.allclose(w1, [0.8, 0.35]), w1
    initial = objective(x1, w0)
    assert np.isclose(initial, 3.125), f"{initial=}"
    updated = objective(x1, w1)
    assert round(updated, 3) == 0.727, f"{updated=}"
    # Dropping the path through the code steps in a different direction and helps less.
    h = x1 @ w0
    decoder_only = (np.outer(h, w0) - x1).T @ h
    assert np.allclose(decoder_only, [-1.5, -2.0]), decoder_only
    partial = objective(x1, w0 - 0.1 * decoder_only)
    assert round(partial, 3) == 1.778 and partial > updated, f"{partial=}"
    experiment(1.0)
    experiment(3.0)
    rbm_checks()

# MIT License
#
# Copyright (c) 2026 Anthony Mattas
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
