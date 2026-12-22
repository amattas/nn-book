# SPDX-License-Identifier: MIT
"""Lab 20. Shared graph convolution, finite differences and a relabeling test.

Try: Build the four-node path 0-1-2-3 and mark node 0, then node 1.
How many nodes does the signal reach in two rounds from each?
"""

import numpy as np


def loss(w, m):
    return 0.5 * (m[1, 0] * w - 1) ** 2


def grad(w, m):
    return m[1, 0] * (m[1, 0] * w - 1)


def normalize(a):
    a = a + np.eye(len(a))
    d = a.sum(axis=1) ** (-0.5)
    return d[:, None] * a * d[None, :]


if __name__ == "__main__":
    a = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    x = np.array([[1.0], [0.0], [2.0]])
    s = normalize(a)
    m = s @ x
    # Endpoints have degree two and the center has degree three with loops.
    assert np.allclose(m[:, 0], [0.5, 3 / np.sqrt(6), 1.0]), m[:, 0]
    # Sort by name as in the opening: H1, H2, O.
    p = np.eye(3)[[0, 2, 1]]
    permuted = normalize(p @ a @ p.T) @ (p @ x)
    assert np.allclose(permuted, p @ m), f"{permuted=}, {p @ m=}"
    assert np.isclose(permuted.sum(), m.sum()), f"{permuted.sum()=}, {m.sum()=}"
    weights = np.random.default_rng(19).normal(size=(2, 1))
    states = np.tanh(m @ weights.T)
    shuffled = np.tanh(permuted @ weights.T)
    assert np.allclose(shuffled, p @ states), shuffled
    assert np.allclose(shuffled.sum(0), states.sum(0)), shuffled.sum(0)
    print(f"sum {m.sum():.6f}")
    print("aggregated features", m.ravel().round(6))
    # Reordered readings with a stale bond table change the sum here by accident.
    stale = s @ (p @ x)
    print(f"sum with a stale bond table {stale.sum():.3f}")
    assert np.isclose(stale.sum(), 3.208, atol=0.0005), stale.sum()

    # Gains with and without self-loops, length retention and oversmoothing.
    gains = np.linalg.eigvalsh(s)
    print("gains with self-loops", gains.round(4))
    assert np.allclose(gains, [-1 / 6, 0.5, 1.0]), gains
    d = a.sum(axis=1) ** (-0.5)
    plain = np.linalg.eigvalsh(d[:, None] * a * d[None, :])
    print("gains without self-loops", plain.round(4) + 0.0)  # + 0.0 prints -0 as 0
    assert np.allclose(plain, [-1.0, 0.0, 1.0]), plain
    for v, kept in [(np.ones(3), 0.995), (np.array([1.0, -1.0, 1.0]), 0.29)]:
        ratio = np.linalg.norm(s @ v) / np.linalg.norm(v)
        print(f"length kept {ratio:.3f}")
        assert np.isclose(ratio, kept, atol=0.005), ratio
    y = x[:, 0]
    ratios = []
    for _ in range(5):
        y = s @ y
        ratios.append(y[0] / y[2])
    print("endpoint ratios", np.round(ratios, 3))
    assert np.allclose(ratios, [0.5, 0.75, 0.864, 0.930, 0.964], atol=0.0005), ratios

    w = 1.0
    eps = 1e-5
    print(f"gradient {grad(w, m):.6f}")
    assert np.isclose(grad(w, m), 0.275, atol=0.0005), grad(w, m)
    assert np.isclose(
        grad(w, m), (loss(w + eps, m) - loss(w - eps, m)) / (2 * eps)
    ), grad(w, m)
    # Curvature m1^2 = 1.5, so each step multiplies the error in w by 0.55.
    assert np.isclose(1 - 0.3 * m[1, 0] ** 2, 0.55), m[1, 0]
    for _ in range(20):
        w -= 0.3 * grad(w, m)
    print(f"weight and predictions {w:.6f}", (m * w).ravel().round(6))
    assert loss(w, m) < 1e-10, (w, loss(w, m))
    assert np.isclose(w, 0.8165, atol=0.00005), w
    assert np.isclose(m[1, 0] * w, 1.0), m[1, 0] * w
    assert np.allclose((m * w).ravel(), [0.41, 1.0, 0.82], atol=0.005), (m * w).ravel()

    # Compare a 6-cycle to disconnected triangles with constant input.
    cycle = np.roll(np.eye(6), 1, axis=0)
    tri = np.kron(np.eye(2), np.ones((3, 3))) - np.eye(6)
    ring, triangles = normalize(cycle + cycle.T), normalize(tri)
    # A three-feature state per node. Use exactly the same weights in both graphs.
    rng = np.random.default_rng(19)
    h = k = np.ones((6, 3))
    for _ in range(5):
        W = rng.normal(size=(3, 3))
        h, k = np.tanh(ring @ h @ W.T), np.tanh(triangles @ k @ W.T)
        assert np.allclose(h, k), (h, k)
        assert np.allclose(h.sum(0), k.sum(0)), (h.sum(0), k.sum(0))
    print(
        "ring and triangle sums after five rounds", h.sum(0).round(4), k.sum(0).round(4)
    )
    # One marked node breaks the symmetry.
    marked = np.zeros((6, 1))
    marked[0] = 1.0
    for operator, expected in [(ring, 5), (triangles, 3)]:
        reached = np.count_nonzero(operator @ (operator @ marked))
        print("reached in two rounds", reached)
        assert reached == expected, reached
    # The reach count is a diagnostic. Without an activation the sums still tie,
    # because every column of S sums to one when each node has two neighbors.
    lin_ring = (ring @ ring @ marked).sum()
    lin_tri = (triangles @ triangles @ marked).sum()
    print(f"linear sums after two rounds {lin_ring:.4f} {lin_tri:.4f}")
    assert np.isclose(lin_ring, 1.0) and np.isclose(lin_tri, 1.0), (lin_ring, lin_tri)
    # Two tanh rounds with shared weights separate the states and the sums.
    rng = np.random.default_rng(19)
    h = k = np.repeat(marked, 3, axis=1)
    for _ in range(2):
        W = rng.normal(size=(3, 3))
        h, k = np.tanh(ring @ h @ W.T), np.tanh(triangles @ k @ W.T)
    print("marked ring and triangle sums", h.sum(0).round(4), k.sum(0).round(4))
    assert not np.allclose(h, k), (h, k)
    assert np.all(np.abs(h.sum(0) - k.sum(0)) > 0.05), (h.sum(0), k.sum(0))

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
