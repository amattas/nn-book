# SPDX-License-Identifier: MIT
"""Lab 11. Expected negative-sampling objective on a tiny weighted corpus.

Try: Predict the dog-sleeps score after that pair is held out of training.
Then predict which word will be closest to cat after the dog and bus counts swap.
"""

import numpy as np

words = ["cat", "dog", "bus", "car"]
contexts = ["eats", "sleeps", "stops", "parks"]
counts = np.array([[9, 7, 1, 1], [7, 9, 1, 1], [1, 1, 9, 7], [1, 1, 7, 9.0]])


def fit(width, counts, keep=None, steps=1000):
    """Return the loss before and after training, the cosines and the scores.

    keep is a 0/1 mask; a 0 removes that (word, context) cell from both the
    real and the noise term, so training never sees the pair at all.
    """
    if keep is None:
        keep = np.ones_like(counts)
    # One uniformly sampled negative per positive, averaged analytically.
    # A hidden cell also leaves the word's total, so it cannot set the noise rate.
    neg = (keep * counts).sum(axis=1, keepdims=True) / len(contexts)
    rng = np.random.default_rng(42)
    # E holds one row per word (the center vectors v), U one row per context
    # (the context vectors u). This U is not the chapter's output matrix.
    E = rng.normal(0, 0.1, (len(words), width))
    U = rng.normal(0, 0.1, (len(contexts), width))
    total = (keep * counts).sum()

    def objective():
        scores = E @ U.T
        return (
            keep * (counts * np.logaddexp(0, -scores) + neg * np.logaddexp(0, scores))
        ).sum() / total

    before = objective()
    for _ in range(steps):
        scores = E @ U.T
        gradient = keep * ((counts + neg) / (1 + np.exp(-scores)) - counts) / total
        E, U = E - 0.5 * (gradient @ U), U - 0.5 * (gradient.T @ E)
    # Gradient descent from small random values keeps the two tables balanced.
    assert np.allclose(E.T @ E, U.T @ U, atol=0.1), (E.T @ E, U.T @ U)
    unit = E / np.linalg.norm(E, axis=1, keepdims=True)
    return before, objective(), unit @ unit.T, E @ U.T


if __name__ == "__main__":
    before, after, similarity, scores = fit(2, counts)
    print(f"loss before {before:.6f}, after {after:.6f}")
    print("cosines", words)
    print(similarity.round(3))
    assert after < before, (before, after)
    assert similarity[0, 1] > similarity[0, 2] + 0.5, similarity[0]
    assert similarity[2, 3] > similarity[2, 0] + 0.5, similarity[2]
    assert np.allclose([before, after], [1.386, 1.197], atol=0.0005), [before, after]
    assert similarity[0, 1] > 0.99, similarity[0]
    assert np.isclose(similarity[0, 2], -0.386, atol=0.001), similarity[0, 2]

    # Best possible score for each cell on its own: log(real / expected noise).
    target = np.log(counts / (counts.sum(axis=1, keepdims=True) / len(contexts)))
    print("targets for cat", target[0].round(3), "width 2 scores", scores[0].round(3))
    assert np.allclose(target[0], [0.693, 0.442, -1.504, -1.504], atol=0.001)
    strengths = np.linalg.svd(target, compute_uv=False)
    print("pattern strengths (singular values)", strengths.round(2))
    assert np.allclose(strengths, [4.14, 1.87, 0.25, 0.25], atol=0.005), strengths
    # A plain rank-2 truncation of the targets; the count-weighted fit differs a little.
    left, _, right = np.linalg.svd(target)
    rank2 = (left[:, :2] * strengths[:2]) @ right[:2]
    assert np.allclose(rank2[0], [0.567, 0.567, -1.504, -1.504], atol=0.001), rank2[0]
    # Width 2 keeps the animal-vehicle split but averages the 9-versus-7 cells.
    assert np.allclose(scores[0], [0.575, 0.575, -1.504, -1.504], atol=0.001), scores[0]

    wider = fit(3, counts)[2]
    print(f"cat and dog, width 3: {wider[0, 1]:.4f}")
    assert np.isclose(wider[0, 1], 0.884, atol=0.001), wider[0, 1]

    # Hold dog-sleeps out of training completely, then ask how the model scores it.
    keep = np.ones_like(counts)
    keep[1, 1] = 0
    hidden = fit(2, counts, keep)[3]
    print("dog scores with dog-sleeps hidden", hidden[1].round(3))
    print(f"bus-sleeps {hidden[2, 1]:.3f}, cat-sleeps {hidden[0, 1]:.3f}")
    assert np.allclose(hidden[1], [1.135, 1.059, -0.811, -0.811], atol=0.001), hidden[1]
    assert np.isclose(hidden[2, 1], -1.504, atol=0.001), hidden[2, 1]
    assert np.isclose(hidden[0, 1], 0.442, atol=0.001), hidden[0, 1]
    # Sleeps ranks second for dog, far above the vehicle contexts.
    assert hidden[1, 0] > hidden[1, 1] > hidden[1, 2:].max() + 1.5, hidden[1]
    # Dog's row has half the noise draws, so its targets are log(n / 2.25).
    assert np.allclose(hidden[1, [0, 2]], np.log([7 / 2.25, 1 / 2.25]), atol=0.001), hidden[1]

    # Contrast: keep the cell in training with a zero count. Noise draws now
    # push dog-sleeps down, below both vehicle contexts.
    zero = counts.copy()
    zero[1, 1] = 0
    unseen = fit(2, zero)[3]
    print("dog scores with dog-sleeps counted as zero", unseen[1].round(3))
    assert np.allclose(unseen[1], [0.989, -3.768, -1.067, -1.067], atol=0.001), unseen[1]
    assert unseen[1, 1] < unseen[1, 2:].min(), unseen[1]
    # Its best score is log(0), so more steps push it lower still.
    longer = fit(2, zero, steps=2000)[3]
    assert longer[1, 1] < unseen[1, 1] - 0.5, longer[1]

    swapped = counts.copy()
    swapped[[1, 2]] = swapped[[2, 1]]
    sim = fit(2, swapped)[2]
    print(f"after swap, cat and bus {sim[0, 2]:.4f}, cat and dog {sim[0, 1]:.4f}")
    assert sim[0, 2] > sim[0, 1] + 0.5, sim[0]
    assert np.isclose(sim[0, 2], 1.0, atol=0.001), sim[0, 2]
    assert np.isclose(sim[0, 1], -0.384, atol=0.001), sim[0, 1]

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
