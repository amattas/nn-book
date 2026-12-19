"""Contrastive pairing with an intentionally misleading photo tag."""
import numpy as np

def objective(scores):
    rows = np.arange(len(scores))
    partners = rows ^ 1
    logits = scores.copy()
    np.fill_diagonal(logits, -np.inf)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = weights / weights.sum(axis=1, keepdims=True)
    losses = -np.log(probs[rows, partners])
    grad = probs.copy()
    grad[rows, partners] -= 1
    return losses, grad

birds = np.eye(2)[[0, 0, 1, 1]]
tags = birds.copy()
for swapped in (False, True):
    if swapped:
        tags[[1, 3]] = tags[[3, 1]]
    for name, features in [('bird', birds), ('tag', tags)]:
        scores = features @ features.T / .5
        loss, grad = objective(scores)
        expected = np.log1p(2*np.exp(-2)) + 2*(swapped and name == 'tag')
        assert np.allclose(loss, expected) and abs(loss.mean()-round(expected, 2)) < .0005
        step = np.zeros_like(scores)
        step[0, 1] = 1e-5
        numerical = (objective(scores+step)[0][0]-objective(scores-step)[0][0])/2e-5
        assert np.isclose(numerical, grad[0, 1])
        print(f'{name}, swapped={swapped}: {loss.mean():.3f}')
assert np.allclose(objective(np.ones((4, 4)))[0], np.log(3))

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
