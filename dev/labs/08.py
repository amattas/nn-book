# SPDX-License-Identifier: MIT
"""Lab 08. Train an Elman-style RNN by full BPTT on a one-bit delay.

Try: Compare the same two-step delay with truncate set to True and False.
"""

from itertools import product
import numpy as np

# Each row is a sequence. Each column is one time step.
X = np.array(list(product((-1.0, 1.0), repeat=6)))
Y = (X[:, :-1] + 1) / 2
rng = np.random.default_rng(7)
U = rng.normal(0, 0.35, (4, 1))
W = rng.normal(0, 0.35, (4, 4))
v = rng.normal(0, 0.35, 4)


def evaluate(reset=False, delay=1, truncate=False, X=X):
    target = (X[:, :-delay] + 1) / 2
    states = [np.zeros((len(X), len(v)))]
    for x in X.T:
        past = states[0] if reset else states[-1]
        states.append(np.tanh(x[:, None] @ U.T + past @ W.T))
    logits = np.stack(states[delay + 1 :], axis=1) @ v
    p = 1 / (1 + np.exp(-logits))
    loss = np.mean(np.logaddexp(0, logits) - target * logits)
    if reset:
        return loss, p, None
    # No supervision at t=1. Later losses can still train the first step.
    ds = np.zeros_like(X)
    ds[:, delay:] = (p - target) / target.size
    dU, dW, dv = np.zeros_like(U), np.zeros_like(W), np.zeros_like(v)
    da = np.zeros_like(states[0])
    for t in range(X.shape[1], 0, -1):
        dv += states[t].T @ ds[:, t - 1]
        dh = np.outer(ds[:, t - 1], v) + (0 if truncate else da @ W)
        da = dh * (1 - states[t] ** 2)
        dW += da.T @ states[t - 1]
        dU += da.T @ X[:, [t - 1]]
    return loss, p, (dU, dW, dv)


if __name__ == "__main__":
    initial = [param.copy() for param in (U, W, v)]
    for step in range(300):
        loss, p, grads = evaluate()
        for param, grad in zip((U, W, v), grads):
            param -= 0.35 * grad
    for reset in (False, True):
        loss, p, _ = evaluate(reset)
        acc = np.mean((p >= 0.5) == Y)
        print(f"Reset each step {reset}, loss {loss:.5f}, accuracy {acc:.4f}")
        assert acc == (0.5 if reset else 1.0)

    longer = np.random.default_rng(8).choice([-1.0, 1.0], size=(500, 50))
    _, p, _ = evaluate(X=longer)
    assert np.array_equal(p >= 0.5, longer[:, :-1] > 0)
    print("Longer sequences:", p.size, "correct out of", p.size)

    # Same forward states, different paths for the training signal.
    for truncate in (False, True):
        U, W, v = (param.copy() for param in initial)
        for step in range(600):
            _, _, grads = evaluate(delay=2, truncate=truncate)
            for param, grad in zip((U, W, v), grads):
                param -= 0.5 * grad
        _, p, _ = evaluate(delay=2)
        acc = np.mean((p >= 0.5) == (X[:, :-2] > 0))
        print(f"Two-step delay, truncate {truncate}, accuracy {acc:.4f}")
        assert acc == (198 / 256 if truncate else 1.0)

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
