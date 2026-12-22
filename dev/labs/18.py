# SPDX-License-Identifier: MIT
"""Lab 18. Learning to recognize speech. Column zero holds the CTC blank.

Try: Change MIDDLE_BLANK. Which transcript wins? Compare A with AA.
"""

from itertools import product

import numpy as np


def collapse(path):
    """Squeeze runs of identical symbols, then erase blanks (symbol 0)."""
    return tuple(k for t, k in enumerate(path) if k and (t == 0 or k != path[t - 1]))


def extend(target):
    """Insert a blank before, between and after the target's symbols."""
    y_ext = np.zeros(2 * len(target) + 1, dtype=int)
    y_ext[1::2] = target
    return y_ext


def forward(p, target):
    """Return the forward table f and the target probability."""
    y_ext = extend(target)
    f = np.zeros((len(p), len(y_ext)))
    f[0, :2] = p[0, y_ext[:2]]
    for t in range(1, len(p)):
        for s, k in enumerate(y_ext):
            mass = f[t - 1, s]
            if s >= 1:
                mass += f[t - 1, s - 1]
            if s >= 2 and k != 0 and k != y_ext[s - 2]:
                mass += f[t - 1, s - 2]
            f[t, s] = p[t, k] * mass
    return f, f[-1, -2:].sum()


def log_forward(log_p, target):
    """The same recursion with log probabilities and log-sum-exp."""

    def logsumexp(values):
        m = max(values)
        if m == -np.inf:
            return -np.inf
        return m + np.log(sum(np.exp(v - m) for v in values))

    y_ext = extend(target)
    f = np.full((len(log_p), len(y_ext)), -np.inf)
    f[0, :2] = log_p[0, y_ext[:2]]
    for t in range(1, len(log_p)):
        for s, k in enumerate(y_ext):
            terms = [f[t - 1, s]]
            if s >= 1:
                terms.append(f[t - 1, s - 1])
            if s >= 2 and k != 0 and k != y_ext[s - 2]:
                terms.append(f[t - 1, s - 2])
            f[t, s] = log_p[t, k] + logsumexp(terms)
    return logsumexp(list(f[-1, -2:]))


def backward(p, target):
    """Probability of completing the target after a frame, excluding that emission."""
    y_ext = extend(target)
    beta = np.zeros((len(p), len(y_ext)))
    beta[-1, -2:] = 1
    for t in range(len(p) - 2, -1, -1):
        emission = p[t + 1, y_ext] * beta[t + 1]
        for s, k in enumerate(y_ext):
            beta[t, s] = emission[s]
            if s + 1 < len(y_ext):
                beta[t, s] += emission[s + 1]
            if s + 2 < len(y_ext) and y_ext[s + 2] and y_ext[s + 2] != k:
                beta[t, s] += emission[s + 2]
    return y_ext, beta


def prefix_beam_search(p, width):
    """Keep `width` prefixes, each with a total for paths ending in a blank and one ending in a letter."""
    beams = {(): (1.0, 0.0)}  # prefix -> (ends in blank, ends in letter)
    for row in p:
        new = {}

        def add(prefix, blank=0.0, letter=0.0):
            old_blank, old_letter = new.get(prefix, (0.0, 0.0))
            new[prefix] = (old_blank + blank, old_letter + letter)

        for prefix, (ends_blank, ends_letter) in beams.items():
            add(prefix, blank=(ends_blank + ends_letter) * row[0])
            for k in range(1, len(row)):
                if prefix and prefix[-1] == k:
                    add(prefix, letter=ends_letter * row[k])  # repeat merges
                    add(prefix + (k,), letter=ends_blank * row[k])  # blank separates
                else:
                    add(prefix + (k,), letter=(ends_blank + ends_letter) * row[k])
        ranked = sorted(new.items(), key=lambda item: -sum(item[1]))
        beams = dict(ranked[:width])
    best, masses = max(beams.items(), key=lambda item: sum(item[1]))
    return best, sum(masses)


def loss(logits, target):
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return -np.log(forward(p / p.sum(axis=1, keepdims=True), target)[1])


def check_gradient(p, target):
    """Gradient p - posterior from the two tables, checked by centered differences."""
    f, prob = forward(p, target)
    y_ext, beta = backward(p, target)
    posterior = f * beta / prob
    assert np.allclose(posterior.sum(axis=1), 1.0), posterior.sum(axis=1)
    gradient = p.copy()
    # Several positions in the extended target can emit the same symbol.
    for s, k in enumerate(y_ext):
        gradient[:, k] -= posterior[:, s]
    assert np.allclose(gradient.sum(axis=1), 0.0), gradient.sum(axis=1)
    logits = np.log(p)
    for idx in np.ndindex(p.shape):
        delta = np.zeros_like(p)
        delta[idx] = 1e-5
        numeric = (loss(logits + delta, target) - loss(logits - delta, target)) / 2e-5
        assert np.isclose(gradient[idx], numeric, rtol=0, atol=1e-8), (
            idx,
            gradient[idx],
            numeric,
        )
    return gradient


MIDDLE_BLANK = [0.5, 0.9]


if __name__ == "__main__":
    p = np.tile([0.6, 0.4], (3, 1))
    for path, expected in [
        (p.argmax(axis=1), ()),
        ((1, 1, 0), (1,)),
        ((1, 0, 1), (1, 1)),
    ]:
        decoded = collapse(path)
        assert decoded == expected, f"{path=}, {decoded=}, {expected=}"
    f, prob = forward(p, (1,))
    assert np.allclose(f, [[0.6, 0.4, 0], [0.36, 0.4, 0.24], [0.216, 0.304, 0.384]]), f
    scores = [forward(p, (1,) * n)[1] for n in range(3)]
    assert np.allclose(scores, [0.216, 0.688, 0.096]), scores
    assert np.isclose(sum(scores), 1), sum(scores)
    print("empty, A, AA:", np.round(scores, 3))

    # Decoding: one prefix behaves like the best path; two prefixes find A.
    for width, expected, mass in [(1, (), 0.216), (2, (1,), 0.688)]:
        best, total = prefix_beam_search(p, width)
        assert best == expected and np.isclose(total, mass), (width, best, total)
        print(f"prefix beam width {width}: {'A' * len(best) or 'empty'} {total:.3f}")

    # Does a likelier blank in the middle frame turn A into AA?
    def middle(blank):
        frames = np.array([[0.1, 0.9], [blank, 1 - blank], [0.1, 0.9]])
        return [forward(frames, (1,) * n)[1] for n in range(3)]

    reference = {0.5: [0.005, 0.590, 0.405], 0.9: [0.009, 0.262, 0.729]}
    for blank in MIDDLE_BLANK:
        masses = middle(blank)
        print("middle blank", blank, "empty, A, AA", np.round(masses, 3))
        if blank in reference:
            assert np.allclose(masses, reference[blank]), masses
    # A blank that only just beats A in the middle frame still loses to A.
    narrow = middle(0.6)
    assert narrow[1] > narrow[2], narrow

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
        assert np.isclose(log_forward(np.log(q), y), np.log(mass)), y
    distinct = forward(q[:2], (1, 2))[1]
    repeated = forward(q[:2], (1, 1))[1]
    assert np.isclose(distinct, 0.30), f"{distinct=}"
    assert repeated == 0, f"{repeated=}"

    # One minute at 50 frames per second: the plain table sinks to the bottom of
    # the double range and reports garbage; the log-space table stays accurate.
    long_p = np.tile([0.6, 0.4], (3000, 1))
    plain = forward(long_p, (1,))[1]
    logged = log_forward(np.log(long_p), (1,))
    assert plain < 1e-320 and np.log(plain) > logged + 700, (plain, logged)
    assert round(logged, 1) == -1523.8, logged
    print(f"3000 frames: plain {plain:.1e}, log {logged:.1f}")

    derivatives = check_gradient(p, (1,))
    assert np.allclose(
        derivatives[:, 0], [0.0419, 0.1814, 0.0419], atol=5e-5
    ), derivatives[:, 0]
    grad = derivatives[1, 1]
    assert np.isclose(grad, 0.4 - 0.4 / prob), grad
    assert round(grad, 4) == -0.1814, round(grad, 4)
    print(f"middle A gradient: {grad:.4f}")
    double = check_gradient(p, (1, 1))
    assert np.isclose(double[1, 1], 0.4), double[1, 1]
    print(f"middle A gradient for AA: {double[1, 1]:.4f}")
    check_gradient(q, (1, 2))
    check_gradient(q, (1, 1))
    nll = loss(np.log(p), (1,))
    assert round(nll, 3) == 0.374, round(nll, 3)
    print(f"A loss: {nll:.3f}")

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
