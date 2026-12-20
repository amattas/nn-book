# SPDX-License-Identifier: MIT
"""Lab 19. Shared graph convolution, finite differences and a relabeling test.

Try: Mark another node by changing marked[0]. How many nodes receive the signal in two rounds?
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
    w = 1.0
    p = np.eye(3)[[2, 0, 1]]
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

    eps = 1e-5
    print(f"gradient {grad(w, m):.6f}")
    assert np.isclose(grad(w, m), 0.275, atol=0.0005), grad(w, m)
    assert np.isclose(grad(w, m), (loss(w + eps, m) - loss(w - eps, m)) / (2 * eps)), grad(w, m)
    for _ in range(20):
        w -= 0.3 * grad(w, m)
    print(f"weight and predictions {w:.6f}", (m * w).ravel().round(6))
    assert loss(w, m) < 1e-10, (w, loss(w, m))

    # Compare a 6-cycle to disconnected triangles with constant input.
    cycle = np.roll(np.eye(6), 1, axis=0)
    tri = np.kron(np.eye(2), np.ones((3, 3))) - np.eye(6)
    u = np.ones((6, 1))
    cycle_mean = normalize(cycle + cycle.T) @ u
    triangle_mean = normalize(tri) @ u
    assert np.allclose(cycle_mean, triangle_mean), f"{cycle_mean=}, {triangle_mean=}"
    assert np.isclose(w, 0.8165, atol=0.00005), w
    assert np.isclose(m[1, 0] * w, 1.0), m[1, 0] * w
    assert np.allclose((m * w).ravel(), [0.41, 1.0, 0.82], atol=0.005), (m * w).ravel()
    # A three-feature state per node. Use exactly the same weights in both graphs.
    rng = np.random.default_rng(19)
    ring, triangles = normalize(cycle + cycle.T), normalize(tri)
    h = k = np.ones((6, 3))
    for _ in range(5):
        W = rng.normal(size=(3, 3))
        h, k = np.tanh(ring @ h @ W.T), np.tanh(triangles @ k @ W.T)
        assert np.allclose(h, k), (h, k)
        assert np.allclose(h.sum(0), k.sum(0)), (h.sum(0), k.sum(0))
    print(
        "ring and triangle sums after five rounds", h.sum(0).round(4), k.sum(0).round(4)
    )
    marked = np.zeros_like(u)
    marked[0] = 1.0
    for graph, expected in [(cycle + cycle.T, 5), (tri, 3)]:
        operator = normalize(graph)
        reached = np.count_nonzero(operator @ (operator @ marked))
        print("reached in two rounds", reached)
        assert reached == expected, reached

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
