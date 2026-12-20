# SPDX-License-Identifier: MIT
"""Lab 22. Two fixed-context probes trained on a balanced disambiguation task.

Try: Change STEPS to 300. How does the loss on swapped verbs change?
"""
import numpy as np

STEPS = 200

# ('the', hidden word, right clue), class 0 = bat, 1 = bank
samples = [('the', 'bat', 'flew'), ('the', 'bank', 'lent')] * 16
y = np.array([int(word == 'bank') for left, word, right in samples])
t = np.eye(2)[y]
left = np.ones((len(y), 1))
right = np.array([[1 if clue == 'lent' else -1]
                  for _, _, clue in samples])

def evaluate(x, w):
    logits = x @ w.T
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return p, -np.log(p[np.arange(len(y)), y]).mean()


for name, x in [('prefix', left), ('both_sides', np.hstack([left, right]))]:
    w = np.array([[1.0], [0.0]]) if name == 'prefix' else np.zeros((2, x.shape[1]))
    for step in range(STEPS + 1):
        p, loss = evaluate(x, w)
        if step == 0 and name == 'prefix':
            print(f"initial prefix loss {loss:.5f} nats")
            assert loss > np.log(2) + .1, f"{loss=}"
            assert np.array_equal(w[:, 0], [1., 0.]), w
            assert round(loss, 3) == .813, f"{loss=}"
        if step < STEPS:
            w -= .5 * (p-t).T @ x / len(y)
    print(f"{name} {loss:.5f} nats, {np.exp(loss):.5f} effective alternatives")
    if name == "prefix":
        accuracy = np.mean(p.argmax(axis=1) == y)
        print(f"prefix accuracy {accuracy:.3f}")
        assert accuracy == .5, f"{accuracy=}"
        if STEPS == 200:
            assert abs(loss - np.log(2)) < 1e-3, f"{loss=}"
    else:
        if STEPS == 200:
            assert round(loss, 3) == .005, f"{loss=}"
            assert round(np.exp(loss), 3) == 1.005, f"{loss=}"
        swapped = x.copy()
        swapped[:, 1] *= -1
        wrong, wrong_loss = evaluate(swapped, w)
        print(f"swapped verbs: {wrong_loss:.3f} nats")
        if STEPS == 200:
            assert np.all(wrong.argmax(axis=1) != y), f"{wrong=}"
            assert round(wrong_loss, 3) == 5.294, f"{wrong_loss=}"
        # Keep training on the original verbs, then test both sets again.
        for _ in range(STEPS):
            w -= .5 * (p-t).T @ x / len(y)
            p, longer_loss = evaluate(x, w)
        _, longer_wrong = evaluate(swapped, w)
        print(f"after {2*STEPS} steps: original {longer_loss:.5f}, swapped {longer_wrong:.3f} nats")
        assert longer_loss < loss and longer_wrong > wrong_loss
        if STEPS == 200:
            assert round(longer_loss, 5) == .00251, longer_loss
            assert round(longer_wrong, 3) == 5.988, longer_wrong

# Illustrative equal-exponent compute allocation.
budget = 6e18
# Search a log grid before comparing with the analytic prediction.
sizes = np.logspace(7, 11, 81)
tokens = budget / (6 * sizes)
penalty = sizes**(-.5) + tokens**(-.5)
opt_n = sizes[penalty.argmin()]
assert np.isclose(opt_n, np.sqrt(budget/6)), f"{opt_n=}"
opt_d = budget/(6*opt_n)
print(f"illustrative optimal parameters {opt_n:,.0f}, tokens {opt_d:,.0f}")
assert np.isclose(opt_n, 1e9), f"{opt_n=}"
assert np.isclose(opt_d, 1e9), f"{opt_d=}"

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
