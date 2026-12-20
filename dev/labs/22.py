# SPDX-License-Identifier: MIT
"""Lab 22. Two fixed-context probes trained on a balanced disambiguation task."""
import numpy as np

# ('the', hidden word, right clue), class 0 = bat, 1 = bank
samples = [('the', 'bat', 'flew'), ('the', 'bank', 'lent')] * 16
y = np.array([int(word == 'bank') for left, word, right in samples])
t = np.eye(2)[y]
left = np.ones((len(y), 1))
right = np.array([[1 if clue == 'lent' else -1]
                  for _, _, clue in samples])
for name, x in [('prefix', left), ('both_sides', np.hstack([left, right]))]:
    w = np.zeros((2, x.shape[1]))
    for step in range(201):
        logits = x @ w.T
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        loss = -np.log(p[np.arange(len(y)), y]).mean()
        if step < 200:
            w -= .5 * (p-t).T @ x / len(y)
    print(f"{name} {loss:.5f} nats, {np.exp(loss):.5f} effective alternatives")
    if name == "prefix":
        assert np.isclose(loss, np.log(2))
    else:
        assert round(loss, 3) == .005 and round(np.exp(loss), 3) == 1.005
        swapped = x.copy()
        swapped[:, 1] *= -1
        wrong = swapped @ w.T
        wrong_loss = (np.logaddexp.reduce(wrong, axis=1) - wrong[np.arange(len(y)), y]).mean()
        print(f"swapped verbs: {wrong_loss:.3f} nats")
        assert np.all(wrong.argmax(axis=1) != y) and round(wrong_loss, 3) == 5.294

# Illustrative equal-exponent compute allocation.
budget = 6e18
# Search a log grid before comparing with the analytic prediction.
sizes = np.logspace(7, 11, 81)
tokens = budget / (6 * sizes)
penalty = sizes**(-.5) + tokens**(-.5)
opt_n = sizes[penalty.argmin()]
assert np.isclose(opt_n, np.sqrt(budget/6))
opt_d = budget/(6*opt_n)
print("illustrative optimal parameters and tokens", opt_n, opt_d)
assert np.isclose(opt_n, 1e9) and np.isclose(opt_d, 1e9)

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
