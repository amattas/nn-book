# SPDX-License-Identifier: MIT
"""Lab 11. Expected negative-sampling objective on a tiny weighted corpus.

Try: Predict which word will be closest to cat after the dog and bus counts swap.
"""

import numpy as np

words = ["cat", "dog", "bus", "car"]
contexts = ["eats", "sleeps", "stops", "parks"]
counts = np.array([[9, 7, 1, 1], [7, 9, 1, 1], [1, 1, 9, 7], [1, 1, 7, 9.0]])


def fit(width, counts):
    # One uniformly sampled negative per positive, averaged analytically.
    neg = counts.sum(axis=1, keepdims=True) / len(contexts)
    rng = np.random.default_rng(42)
    # E and U have one row per word and context respectively.
    E = rng.normal(0, 0.1, (len(words), width))
    U = rng.normal(0, 0.1, (len(contexts), width))

    def objective():
        scores = E @ U.T
        return (
            counts * np.logaddexp(0, -scores) + neg * np.logaddexp(0, scores)
        ).sum() / counts.sum()

    before = objective()
    for _ in range(1000):
        scores = E @ U.T
        gradient = ((counts + neg) / (1 + np.exp(-scores)) - counts) / counts.sum()
        E, U = E - 0.5 * (gradient @ U), U - 0.5 * (gradient.T @ E)
    assert np.allclose(E.T @ E, U.T @ U, atol=0.1), (E.T @ E, U.T @ U)
    unit = E / np.linalg.norm(E, axis=1, keepdims=True)
    return before, objective(), unit @ unit.T


if __name__ == "__main__":
    before, after, similarity = fit(2, counts)
    print(f"loss before {before:.6f}, after {after:.6f}")
    print("cosines", words)
    print(similarity.round(3))
    assert after < before, (before, after)
    assert similarity[0, 1] > similarity[0, 2] + 0.5, similarity[0]
    assert similarity[2, 3] > similarity[2, 0] + 0.5, similarity[2]
    assert np.allclose([before, after], [1.386, 1.197], atol=0.0005), [before, after]
    assert similarity[0, 1] > 0.99, similarity[0]
    assert np.isclose(similarity[0, 2], -0.386, atol=0.001), similarity[0, 2]
    wider = fit(3, counts)[2]
    print(f"cat and dog, width 3: {wider[0, 1]:.4f}")
    assert np.isclose(wider[0, 1], 0.884, atol=0.001), wider[0, 1]

    swapped = counts.copy()
    swapped[[1, 2]] = swapped[[2, 1]]
    sim = fit(2, swapped)[2]
    print(f"after swap, cat and bus {sim[0, 2]:.4f}, cat and dog {sim[0, 1]:.4f}")
    assert sim[0, 2] > sim[0, 1] + 0.5, sim[0]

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
