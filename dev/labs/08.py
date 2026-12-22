# SPDX-License-Identifier: MIT
"""Lab 08. Train a simple RNN by full BPTT to recall the previous bit.

Try: At the end, compare the mean accuracies over the same 15 starts:
    for delay in (2, 3):
        runs = [compare(seed, delay) for seed in range(15)]
        print(delay, np.mean(runs, axis=0))
Does the full backward pass still reach 100% at delay 3? How does the
mean change when you truncate the backward pass?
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


def check_gradient(delay):
    eps = 1e-5
    worst = 0.0
    for param, grad in zip((U, W, v), evaluate(delay=delay)[2]):
        for i in np.ndindex(param.shape):
            old = param[i]
            param[i] = old + eps
            plus = evaluate(delay=delay)[0]
            param[i] = old - eps
            minus = evaluate(delay=delay)[0]
            param[i] = old
            numeric = (plus - minus) / (2 * eps)
            worst = max(worst, abs(numeric - grad[i]))
    assert worst < 1e-8, f"delay {delay}, largest gradient error {worst}"


def compare(seed, delay):
    # Give both training runs the same initial weights and forward loop.
    random = np.random.default_rng(seed)
    params = (U, W, v)
    initial = [random.normal(0, 0.35, param.shape) for param in params]
    scores = []
    for truncate in (False, True):
        for param, start in zip(params, initial):
            param[:] = start
        for step in range(600):
            _, _, grads = evaluate(delay=delay, truncate=truncate)
            for param, grad in zip(params, grads):
                param -= 0.5 * grad
        _, p, _ = evaluate(delay=delay)
        acc = np.mean((p >= 0.5) == (X[:, :-delay] > 0))
        scores.append(acc)
    return scores


if __name__ == "__main__":
    check_gradient(1)
    check_gradient(2)
    for step in range(300):
        loss, p, grads = evaluate()
        for param, grad in zip((U, W, v), grads):
            param -= 0.35 * grad
    for reset in (False, True):
        loss, p, _ = evaluate(reset)
        acc = np.mean((p >= 0.5) == Y)
        print(f"Memory wiped at every step {reset}, loss {loss:.5f}, accuracy {acc:.4f}")
        assert acc == (0.5 if reset else 1.0), f"{acc=}"

    longer = np.random.default_rng(8).choice([-1.0, 1.0], size=(500, 50))
    _, p, _ = evaluate(X=longer)
    correct = int(np.sum((p >= 0.5) == (longer[:, :-1] > 0)))
    print("Longer sequences:", correct, "correct out of", p.size)
    assert correct == p.size, f"only {correct} correct out of {p.size}"

    # Count packages: a rise is a +1 whose predicted previous sign is -1.
    counted = int(np.sum((longer[:, 1:] > 0) & (p < 0.5)))
    rises = int(np.sum((longer[:, 1:] > 0) & (longer[:, :-1] < 0)))
    print("Rises counted from the predictions:", counted, "of", rises)
    assert counted == rises, f"{counted=} {rises=}"

    # How much of a nudge to the state survives k steps later?
    states = [np.zeros((len(longer), len(v)))]
    for x in longer.T:
        states.append(np.tanh(x[:, None] @ U.T + states[-1] @ W.T))
    survive = {}
    for k in (1, 2, 5, 10):
        norms = []
        for i in range(len(longer)):
            J = np.eye(len(v))
            for t in range(30, 30 - k, -1):
                J = J @ ((1 - states[t][i] ** 2)[:, None] * W)
            norms.append(np.linalg.norm(J, 2))
        survive[k] = np.mean(norms)
        print(f"Nudge kept after {k} step{'' if k == 1 else 's'} (mean largest stretch): {survive[k]:.2e}")
    largest = np.linalg.svd(W, compute_uv=False)[0]
    print(f"Largest singular value of W: {largest:.2f}")
    assert largest > 2 and 0.3 < survive[1] < 0.4, f"{largest=} {survive[1]=}"
    assert survive[10] < 1e-6, f"{survive[10]=}"

    full, truncated = np.array([compare(seed, delay=2) for seed in range(15)]).T
    assert np.all(full == 1.0), f"full accuracies {full}"
    # Float rounding differs between machines and moves some predictions
    # across 0.5 after 600 updates, so check and print ranges, not values.
    assert 0.75 < truncated.mean() < 0.9, f"{truncated.mean()=}"
    assert truncated.min() < 0.75 and truncated.max() > 0.9, f"{truncated}"
    print(f"Delay 2, {len(full)} starts: full accuracy {full.min():.0%} on every start")
    print("Truncated: mean between 75% and 90%, lowest start below 75%, best above 90%")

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
