# SPDX-License-Identifier: MIT
"""Lab 21. Contrastive pairing with an intentionally misleading photo tag.

Try: Set TEMPERATURE to 1. How much does the swapped tag cost now?
"""
import numpy as np

TEMPERATURE = 0.5


def objective(scores):
    rows = np.arange(len(scores))
    # Consecutive pairs (0, 1), (2, 3), ... are views of the same file. Rows 0,1,2,3 get partners 1,0,3,2.
    partners = rows.reshape(-1, 2)[:, ::-1].ravel()
    logits = scores.copy()
    np.fill_diagonal(logits, -np.inf)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = weights / weights.sum(axis=1, keepdims=True)
    losses = -np.log(probs[rows, partners])
    grad = probs.copy()
    grad[rows, partners] -= 1
    return losses, grad

# Four rows of two features. Each row serves as query and candidate.
birds = np.eye(2)[[0, 0, 1, 1]]
original = birds @ birds.T / TEMPERATURE
losses, ds = objective(original)
partner = np.exp(-losses[0])
if TEMPERATURE == 0.5:
    assert np.isclose(partner, 0.787, atol=0.0005), partner
uniform = np.exp(-objective(np.ones((16, 16)))[0])
assert np.allclose(uniform, 1/15), f"{uniform=}"
h = 1e-5
for axis in range(2):
    step = np.zeros_like(birds)
    step[0, axis] = h
    plus = objective((birds+step) @ (birds+step).T / TEMPERATURE)[0]
    minus = objective((birds-step) @ (birds-step).T / TEMPERATURE)[0]
    slopes = (plus-minus)/(2*h)
    assert np.isclose(slopes[0], (ds @ birds / TEMPERATURE)[0, axis]), slopes
    if TEMPERATURE == 0.5:
        assert np.isclose(slopes[0], [-.426, .426][axis], atol=.0005), slopes
    # The transpose adds the losses in which the moving row is a candidate.
    assert np.isclose(slopes.sum(), ((ds + ds.T) @ birds / TEMPERATURE)[0, axis]), slopes.sum()
pair = np.zeros_like(original)
pair[0, 1] = pair[1, 0] = h
both = (objective(original+pair)[0].sum()-objective(original-pair)[0].sum())/(2*h)
assert np.isclose(both, 2 * (partner - 1)), both
views = np.column_stack([birds, birds])
for_view = {"bird": slice(0, 2), "tag": slice(2, 4)}
for swapped in (False, True):
    if swapped:
        views[[1, 3], 2:] = views[[3, 1], 2:]
    for name, columns in for_view.items():
        features = views[:, columns]
        scores = features @ features.T / TEMPERATURE
        loss, grad = objective(scores)
        print(f'{name}, swapped={swapped}: {loss.mean():.3f}')
        expected = np.log1p(2 * np.exp(-1 / TEMPERATURE))
        if swapped and name == "tag":
            expected += 1 / TEMPERATURE
        assert np.allclose(loss, expected), loss
        if TEMPERATURE == 0.5:
            printed = "2.240" if swapped and name == "tag" else "0.240"
            assert f"{loss.mean():.3f}" == printed, f"{name=}, {swapped=}, {loss.mean()=}"
        step = np.zeros_like(scores)
        step[0, 1] = 1e-5
        numerical = (objective(scores+step)[0][0]-objective(scores-step)[0][0])/2e-5
        assert np.isclose(numerical, grad[0, 1]), (numerical, grad[0, 1])
# A damaged crop can also break the bird match.
views[1, :2] = views[2, :2]
features = views[:, :2]
damaged = objective(features @ features.T / TEMPERATURE)[0][0]
assert np.isclose(damaged, np.log(3)), damaged
tied_losses = objective(np.ones((4, 4)))[0]
assert np.allclose(tied_losses, np.log(3)), f"{tied_losses=}"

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
