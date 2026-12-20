# SPDX-License-Identifier: MIT
"""Lab 17. Learning from sound and speech. Column zero holds the CTC blank.

Try: Change PAUSES. Which transcript wins? Compare A with AA.
"""

from itertools import product

import numpy as np


def collapse(path):
    return tuple(k for t, k in enumerate(path) if k and (t == 0 or k != path[t - 1]))


def forward(p, target):
    """Return prefix masses and final probability for at least one frame."""
    z = np.zeros(2 * len(target) + 1, dtype=int)
    z[1::2] = target
    a = np.zeros((len(p), len(z)))
    a[0, :2] = p[0, z[:2]]
    for t in range(1, len(p)):
        for s, k in enumerate(z):
            mass = a[t - 1, s]
            if s >= 1:
                mass += a[t - 1, s - 1]
            if s >= 2 and k != 0 and k != z[s - 2]:
                mass += a[t - 1, s - 2]
            a[t, s] = p[t, k] * mass
    return a, a[-1, -2:].sum()


def backward(p, target):
    """Probability of completing target after a frame, excluding that emission."""
    z = np.zeros(2 * len(target) + 1, dtype=int)
    z[1::2] = target
    beta = np.zeros((len(p), len(z)))
    beta[-1, -2:] = 1
    for t in range(len(p) - 2, -1, -1):
        emission = p[t + 1, z] * beta[t + 1]
        for s, k in enumerate(z):
            beta[t, s] = emission[s]
            if s + 1 < len(z):
                beta[t, s] += emission[s + 1]
            if s + 2 < len(z) and z[s + 2] and z[s + 2] != k:
                beta[t, s] += emission[s + 2]
    return z, beta


def loss(logits, target):
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return -np.log(forward(p / p.sum(axis=1, keepdims=True), target)[1])


def check_gradient(p, target):
    alpha, prob = forward(p, target)
    z, beta = backward(p, target)
    posterior = alpha * beta / prob
    assert np.allclose(posterior.sum(axis=1), 1.0), posterior.sum(axis=1)
    gradient = p.copy()
    # Several positions in the expanded target can emit the same symbol.
    for s, k in enumerate(z):
        gradient[:, k] -= posterior[:, s]
    logits = np.log(p)
    for idx in np.ndindex(p.shape):
        delta = np.zeros_like(p)
        delta[idx] = 1e-5
        numeric = (loss(logits + delta, target) - loss(logits - delta, target)) / 2e-5
        assert np.isclose(gradient[idx], numeric, rtol=0, atol=1e-8), (idx, gradient[idx], numeric)
    return gradient


PAUSES = [0.5, 0.9]


if __name__ == "__main__":
    p = np.tile([0.6, 0.4], (3, 1))
    for path, expected in [(p.argmax(axis=1), ()), ((1, 1, 0), (1,)), ((1, 0, 1), (1, 1))]:
        decoded = collapse(path)
        assert decoded == expected, f"{path=}, {decoded=}, {expected=}"
    a, prob = forward(p, (1,))
    assert np.allclose(a, [[0.6, 0.4, 0], [0.36, 0.4, 0.24], [0.216, 0.304, 0.384]]), a
    scores = [forward(p, (1,) * n)[1] for n in range(3)]
    assert np.allclose(scores, [0.216, 0.688, 0.096]), scores
    assert np.isclose(sum(scores), 1), sum(scores)
    print("empty, A, AA:", np.round(scores, 3))

    # Can a stronger pause turn A into AA?
    reference = {0.5: [0.005, 0.590, 0.405], 0.9: [0.009, 0.262, 0.729]}
    for pause in PAUSES:
        frames = np.array([[0.1, 0.9], [pause, 1 - pause], [0.1, 0.9]])
        masses = [forward(frames, (1,) * n)[1] for n in range(3)]
        print("middle blank", pause, "empty, A, AA", np.round(masses, 3))
        if pause in reference:
            assert np.allclose(masses, reference[pause]), masses

    # Check every reachable transcript, including a direct jump from A to B.
    q = np.array([[0.3, 0.5, 0.2], [0.1, 0.3, 0.6], [0.6, 0.2, 0.2]])
    totals = {}
    for path in product(range(q.shape[1]), repeat=len(q)):
        y = collapse(path)
        totals[y] = totals.get(y, 0.0) + np.prod(q[np.arange(len(q)), path])
    assert np.isclose(sum(totals.values()), 1), sum(totals.values())
    for y, mass in totals.items():
        computed = forward(q, y)[1]
        assert np.isclose(computed, mass), f"{y=}, {computed=}, {mass=}"
    distinct = forward(q[:2], (1, 2))[1]
    repeated = forward(q[:2], (1, 1))[1]
    assert np.isclose(distinct, 0.30), f"{distinct=}"
    assert repeated == 0, f"{repeated=}"

    derivatives = check_gradient(p, (1,))
    assert np.allclose(derivatives[:, 0], [0.0419, 0.1814, 0.0419], atol=5e-5), derivatives[:, 0]
    grad = derivatives[1, 1]
    check_gradient(q, (1, 2))
    check_gradient(q, (1, 1))
    assert np.isclose(grad, 0.4 - 0.4 / prob), grad
    assert round(grad, 4) == -0.1814, round(grad, 4)
    print(f"middle A gradient: {grad:.4f}")
    nll = loss(np.log(p), (1,))
    assert round(nll, 3) == 0.374, round(nll, 3)
    print(f"A loss: {nll:.3f}")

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
