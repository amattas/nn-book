# SPDX-License-Identifier: MIT
"""Lab 05. Deterministic recall and an exact two-spin likelihood derivative.

Try: Which two-error cues will visits in the order 2, 1, 4, 3 repair?
In the loop over all 16 cues, add these lines just after computing distance:
        if distance == 2:
            print(cue, "->", recall(W, cue, order=[1, 0, 3, 2])[0])
"""

from itertools import product
import numpy as np


def recall(W, cue, order=None):
    if order is None:
        order = range(len(cue))
    s = cue.copy()
    energy = lambda: float(-0.5 * s @ W @ s)
    trace = [energy()]
    for _ in range(100):
        previous = s.copy()
        for i in order:
            f = W[i] @ s
            if f != 0 and np.sign(f) != s[i]:
                s[i] *= -1
                trace.append(energy())
                assert trace[-1] < trace[-2], f"{trace[-1]=}"
        if np.array_equal(previous, s):
            return s, trace
    raise RuntimeError("No convergence")


def log_prob(w):
    p = np.array([a * b for a, b in product((-1, 1), repeat=2)])
    return w - np.log(np.exp(w * p).sum())  # log P(+,+)


if __name__ == "__main__":
    memory = np.array([1, -1, 1, -1])
    W = np.outer(memory, memory) / len(memory)
    np.fill_diagonal(W, 0)
    for i in range(4):
        cue = memory.copy()
        cue[i] *= -1
        result, trace = recall(W, cue)
        print(cue, "->", result, "energies", trace)
        assert np.array_equal(result, memory), f"{result=}"
        assert np.allclose(trace, [0, -1.5]), f"{trace=}"
    cue = memory.copy()
    cue[:2] *= -1
    for order, expected in [(range(4), memory), (range(3, -1, -1), -memory)]:
        result, trace = recall(W, cue, order)
        print("Two errors, first visit", order[0] + 1, "->", result, "energies", trace)
        assert np.array_equal(result, expected), f"{result=}"
        assert trace[-1] == -1.5, f"{trace[-1]=}"
    # Compare the two sweep directions for every possible cue.
    outcomes = [[] for _ in range(5)]
    for bits in product((-1, 1), repeat=4):
        cue = np.array(bits)
        distance = np.count_nonzero(cue != memory)
        row = []
        for order in (range(4), range(3, -1, -1)):
            result, trace = recall(W, cue, order)
            assert trace[-1] == -1.5, f"{trace[-1]=}"
            row.append(np.array_equal(result, memory))
        outcomes[distance].append(row)
    print("Errors | cues | recovered forward | recovered backward | changed")
    for d, rows in enumerate(outcomes):
        forward, backward = np.array(rows).T
        changed = np.count_nonzero(forward != backward)
        print(d, len(rows), forward.sum(), backward.sum(), changed, sep=" | ")
        assert forward.sum() == backward.sum() == [1, 4, 3, 0, 0][d], f"{forward.sum()=}"
        assert changed == (4 if d == 2 else 0), f"{changed=}"
    W2 = np.array([[0, 1], [1, 0]])
    start = np.array([1, -1])
    step = np.sign(W2 @ start)
    assert np.array_equal(step, -start), f"{step=}"
    assert np.array_equal(np.sign(W2 @ step), start), f"{np.sign(W2 @ step)=}"
    result, trace = recall(W2, start)
    assert np.array_equal(result, [-1, -1]), f"{result=}"
    assert trace == [1.0, -1.0], f"{trace=}"
    print("sequential", result, "energies", trace)
    result, trace = recall(W2, start, order=[1, 0])
    assert np.array_equal(result, [1, 1]), f"{result=}"
    assert trace == [1.0, -1.0], f"{trace=}"
    print("second unit first", result, "energies", trace)
    result, trace = recall(np.zeros((2, 2)), start)
    assert np.array_equal(result, start), f"{result=}"
    assert trace == [0.0], f"{trace=}"
    eps = 1e-5
    w = np.log(3) / 2
    numerical = (log_prob(w + eps) - log_prob(w - eps)) / (2 * eps)
    pairs = np.array([a * b for a, b in product((-1, 1), repeat=2)])
    weights = np.exp(w * pairs)
    correlation = (weights @ pairs) / weights.sum()
    assert np.isclose(correlation, 0.5), f"{correlation=}"
    assert np.isclose(numerical, 1 - correlation), f"{numerical=}"
    print(f"P(+,+) {np.exp(log_prob(w)):.3f}, log gradient {numerical:.3f}")
    assert np.isclose(np.exp(log_prob(w)), 3 / 8), f"{np.exp(log_prob(w))=}"
    assert np.isclose(numerical, 1 - np.tanh(w)), f"{numerical=}"
    assert np.isclose(numerical, 0.5), f"{numerical=}"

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
