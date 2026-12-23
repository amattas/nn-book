# SPDX-License-Identifier: MIT
"""Lab 17. Reorder a sequence with soft reads, first from a free table, then from an additive scorer.

Try: Change the order in the second fit. Which input will the second row read? Compare the two maps.
Try: Set CODE = 0.0 to remove the position code from the notes. What do the scorer's reads become?
"""

import numpy as np

n = 4
# Rows of eye encode source symbols; target row i is source row n-1-i.
target = np.eye(n)[::-1]
SWAP = [0, 2, 1, 3]
CODE = 1.0


def read(scores):
    if not np.isfinite(scores).any(axis=1).all():
        raise ValueError("Each target needs at least one visible source position")
    ex = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)


def fit(target, lr=1.0):
    scores = np.zeros_like(target)
    for _ in range(100):
        scores -= lr * (read(scores) - target)
    return scores


# Part 2: an additive scorer z_j = w_a . tanh(W_s s + W_h h_j + b_a).
# A note h_j holds [value, one-hot position]; a query s is the one-hot output step.
SHARP, SCALE = 4.0, 3.0
W_s = SHARP * np.eye(n)[::-1]  # output step t asks for source position n-1-t
W_h = SHARP * np.hstack([np.zeros((n, 1)), np.eye(n)])  # reads only the position code
b_a = -1.5 * SHARP * np.ones(n)
w_a = SCALE * np.ones(n)


def make_notes(values, code=CODE):
    return np.hstack([np.asarray(values, float)[:, None], code * np.eye(n)])


def attend(s, H, W_s, W_h, b_a, w_a, squash=np.tanh):
    """One read: hidden vectors (rows u_j), scores z, weights alpha, context c."""
    hidden = squash(W_s @ s + H @ W_h.T + b_a)
    z = hidden @ w_a
    alpha = read(z[None, :])[0]
    return hidden, z, alpha, H.T @ alpha


def scorer_reads(H, **kw):
    params = dict(W_s=W_s, W_h=W_h, b_a=b_a, w_a=w_a) | kw
    rows = [attend(np.eye(n)[t], H, **params) for t in range(n)]
    return np.array([r[1] for r in rows]), np.array([r[2] for r in rows])


def gradients(s, H, y, W_s, W_h, b_a, w_a):
    """Loss 0.5*|c - y|^2 for one read; the chapter's formulas for every gradient."""
    hidden, z, alpha, c = attend(s, H, W_s, W_h, b_a, w_a)
    grad_c = c - y
    delta = alpha * ((H - c) @ grad_c)  # dL/dz_k = alpha_k grad_c.(h_k - c)
    rho = delta[:, None] * w_a * (1 - hidden**2)  # rows rho_k
    grads = {
        "w_a": delta @ hidden,
        "b_a": rho.sum(axis=0),
        "W_h": rho.T @ H,
        "W_s": np.outer(rho.sum(axis=0), s),
        "H": alpha[:, None] * grad_c + rho @ W_h,  # value path plus scorer path
        "s": W_s.T @ rho.sum(axis=0),
    }
    return 0.5 * np.sum((c - y) ** 2), delta, grads


if __name__ == "__main__":
    # The two-note example of the section on how translation errors teach attention where to look.
    z0 = np.array([[0.0, np.log(3)]])
    notes = np.array([1.0, 5.0])
    c = (read(z0) @ notes).item()
    gradient = read(z0)[0] * (c - 5) * (notes - c)
    assert np.allclose(gradient, [0.75, -0.75]), gradient

    def loss(scores):
        return 0.5 * ((read(scores) @ notes).item() - 5) ** 2

    for j, d in enumerate(1e-5 * np.eye(2)):
        numeric = (loss(z0 + d) - loss(z0 - d)) / 2e-5
        assert np.isclose(gradient[j], numeric), (gradient[j], numeric)

    # Part 1: a free table of scores can express any reordering.
    with np.testing.assert_raises(ValueError):
        read(np.array([[0.0, 1.0], [-np.inf, -np.inf]]))
    scores = fit(target)
    alignment = read(scores)
    print(
        "alignment (rows are outputs, columns are input positions)",
        np.round(alignment, 4),
    )
    values = np.array([5.0, -2.0, 9.0, 3.0])
    print("soft read", (alignment @ values).round(4))
    peaks = alignment.argmax(axis=1)
    assert np.array_equal(peaks, np.arange(n)[::-1]), f"{peaks=}"
    reverse_weights = np.diag(alignment[:, ::-1])
    assert np.allclose(reverse_weights, 0.9924, atol=0.0001), f"{reverse_weights=}"
    assert np.allclose(alignment @ values, [3.01, 8.95, -1.94, 4.99], atol=0.005), (
        alignment @ values
    )
    assert np.allclose(read(scores + 2), alignment), read(scores + 2)
    # From zero, the three off-target scores in a row get identical updates and stay equal.
    off_target = scores[0, :-1]
    assert np.allclose(off_target, off_target[0]), off_target
    masked = scores.copy()
    masked[:, -1] = -np.inf
    assert np.all(read(masked)[:, -1] == 0.0), read(masked)[:, -1]
    print("masked first row", read(masked)[0].round(4))
    assert np.allclose(read(masked)[0], [1 / 3, 1 / 3, 1 / 3, 0.0]), read(masked)[0]
    swap = read(fit(np.eye(n)[SWAP]))
    swapped = swap @ np.arange(1.0, 5.0)
    print("second read", swapped.round(2))
    if SWAP == [0, 2, 1, 3]:
        assert np.allclose(swapped, [1.02, 2.99, 2.01, 3.98], atol=0.005), swapped

    # Part 2: one set of scorer weights reverses any input whose notes carry positions.
    for inputs, expected in (
        ([5.0, -2.0, 9.0, 3.0], [3.01, 8.93, -1.92, 4.98]),
        ([1.0, 2.0, 3.0, 4.0], [3.98, 2.99, 2.01, 1.02]),
    ):
        H = make_notes(inputs)
        z, alpha = scorer_reads(H)
        result = alpha @ H[:, 0]
        print("scorer read of", inputs, result.round(2))
        if CODE == 1.0:
            assert np.allclose(np.diag(alpha[:, ::-1]), 0.9898, atol=0.0001), alpha
            assert np.allclose(result, expected, atol=0.005), result
    print("scorer scores for the first output", z[0].round(3))
    if CODE == 1.0:
        assert np.allclose(z[0], [-11.784, -11.784, -11.784, -6.108], atol=0.001), z[0]

    # Without the position code every note looks alike to the scorer: each read is the mean.
    _, flat = scorer_reads(make_notes(values, code=0.0))
    assert np.allclose(flat, 0.25), flat
    print("scorer read without positions", (flat @ values).round(2))

    # Finite-difference check of the scorer gradients on random small weights.
    rng = np.random.default_rng(17)
    d_a, d_h, d_s = 3, 5, 4
    P = {
        "W_s": rng.normal(0, 0.5, (d_a, d_s)),
        "W_h": rng.normal(0, 0.5, (d_a, d_h)),
        "b_a": rng.normal(0, 0.5, d_a),
        "w_a": rng.normal(0, 1.0, d_a),
    }
    s, H, y = rng.normal(size=d_s), rng.normal(size=(n, d_h)), rng.normal(size=d_h)
    loss0, delta, grads = gradients(s, H, y, **P)
    assert np.isclose(delta.sum(), 0.0), delta.sum()

    # Without tanh the query adds the same amount to every score, so it cannot move the read.
    linear = [attend(q, H, **P, squash=lambda x: x)[2] for q in (s, -3 * s)]
    assert np.allclose(linear[0], linear[1]) and np.ptp(linear[0]) > 0.1, linear
    curved = [attend(q, H, **P)[2] for q in (s, -3 * s)]
    assert not np.allclose(curved[0], curved[1], atol=0.01), curved
    print("linear scorer, two different queries", linear[0].round(3), linear[1].round(3))
    for name in ("w_a", "W_h", "W_s", "b_a", "H", "s"):
        base = {"H": H, "s": s}.get(name, P.get(name))
        numeric = np.zeros_like(base)
        for idx in np.ndindex(base.shape):
            for sign in (1, -1):
                bumped = base.copy()
                bumped[idx] += sign * 1e-6
                args = {**P, "H": H, "s": s} | {name: bumped}
                point = args.pop("s"), args.pop("H"), y
                numeric[idx] += sign * gradients(*point, **args)[0] / 2e-6
        assert np.allclose(grads[name], numeric, atol=1e-6), (
            name,
            grads[name],
            numeric,
        )
    print(
        "scorer gradients match finite differences for w_a, W_h, W_s, b_a, the notes and the state"
    )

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
