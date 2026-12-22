# SPDX-License-Identifier: MIT
"""Lab 06. Train an XOR classifier and test every gradient by finite differences.

Try: Compare the probabilities with and without the hidden nonlinearity.
"""

import numpy as np

X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = np.array([0.0, 1.0, 1.0, 0.0])
rng = np.random.default_rng(5)
# Four hidden units. Rows of X are examples, rows of W are units.
W = rng.normal(0, 0.6, (4, 2))
b = np.zeros(4)
v = rng.normal(0, 0.6, 4)
c = np.zeros(1)
params = [W, b, v, c]


def evaluate(linear=False):
    z = X @ W.T + b
    h = z if linear else np.tanh(z)
    s = h @ v + c
    p = 1 / (1 + np.exp(-s))
    loss = np.mean(np.logaddexp(0.0, s) - y * s)
    ds = (p - y) / len(y)
    dz = np.outer(ds, v) * (1 if linear else 1 - h * h)
    return loss, p, [dz.T @ X, dz.sum(axis=0), h.T @ ds, np.array([ds.sum()])]


def check(linear=False):
    eps, worst = 1e-5, 0.0
    for param, grad in zip(params, evaluate(linear)[2]):
        for i in np.ndindex(param.shape):
            old = param[i]
            param[i] = old + eps
            plus = evaluate(linear)[0]
            param[i] = old - eps
            minus = evaluate(linear)[0]
            param[i] = old
            worst = max(worst, abs((plus - minus) / (2 * eps) - grad[i]))
    print("Checking all gradients to absolute tolerance 1e-7")
    assert worst < 1e-7, f"{worst=}"


def grad_norm(linear=False):
    return np.sqrt(sum(np.sum(grad**2) for grad in evaluate(linear)[2]))


if __name__ == "__main__":
    initial = [param.copy() for param in params]

    def train(linear=False, steps=2000):
        check(linear)
        for step in range(steps):
            loss, p, grads = evaluate(linear)
            for param, grad in zip(params, grads):
                param -= 0.2 * grad
        loss, p, _ = evaluate(linear)
        print(f"Linear {linear}, mean loss {loss:.4f}")
        for row, prob, target in zip(X, p, y):
            print(f"({row[0]:.0f}, {row[1]:.0f}) -> {prob:.4f} (target {target:.0f})")
        return loss, p

    loss, p = train()
    helpers = np.maximum(0.0, X @ np.array([[1, -1], [-1, 1]]))
    learned = np.tanh(X @ W.T + b)
    print("Hand-built helpers", helpers, "Learned helpers", learned.round(2), sep="\n")
    assert np.array_equal(learned[:, :2] > 0, helpers > 0), f"{learned[:, :2] > 0=}"
    assert np.all(
        learned[:, :2][helpers > 0] > 0.8
    ), f"{learned[:, :2][helpers > 0] > 0.8=}"
    assert np.array_equal(
        learned[:, 2] > 0, [False, False, False, True]
    ), f"{learned[:, 2] > 0=}"
    assert np.array_equal(
        learned[:, 3] > 0, [True, False, False, False]
    ), f"{learned[:, 3] > 0=}"
    assert np.isclose(loss, 0.0063, atol=0.00005), f"{loss=}"
    assert loss < 0.02, f"{loss=}"
    assert np.array_equal(p > 0.5, y), f"{p=}"

    for param, old in zip(params, initial):
        param[:] = old
    loss, p = train(linear=True)
    assert np.allclose(p, 0.5, atol=1e-5), f"{p=}"
    assert np.isclose(loss, np.log(2)), f"{loss=}"
    # Seed 4 gives a different starting point with the same spread.
    rng = np.random.default_rng(4)
    W[:] = rng.normal(0, 0.6, W.shape)
    v[:] = rng.normal(0, 0.6, v.shape)
    b.fill(0)
    c.fill(0)
    print("New initialization, seed 4")
    start_norm = grad_norm()
    loss, p = train()
    # The run stalls on a plateau: rows (1, 0) and (1, 1) sit near p = 1/2,
    # so the loss is near 2 log 2 / 4 from those two rows alone.
    assert np.isclose(loss, 0.3509, atol=5e-5), f"{loss=}"
    assert np.sum((p > 0.5) != y) == 2, f"{np.sum((p > 0.5) != y)=}"
    assert abs(loss - np.log(2) / 2) < 0.01, f"{loss=}"
    assert np.all(np.abs(p[2:] - 0.5) < 0.01), f"{p[2:]=}"
    assert np.allclose(p[2:], [0.4986, 0.5018], atol=5e-5), f"{p[2:]=}"
    h = np.tanh(X @ W.T + b)
    stalled_norm = grad_norm()
    print(f"Plateau value 2 log 2 / 4 = {np.log(2) / 2:.4f}")
    print(
        f"Gradient size {start_norm:.4f} at the start, {stalled_norm:.4f} at step 2,000"
    )
    print("Hidden values for (1, 0):", h[2].round(2))
    print("Hidden values for (1, 1):", h[3].round(2))
    print(f"Largest tanh slope 1 - h^2 on these rows: {np.max(1 - h[2:] ** 2):.2f}")
    gap = h[2, 2] - h[3, 2]
    print(f"Unit 3 gap between the rows {gap:.3f}, so 1 / gap = {1 / gap:.0f}")
    # Each row's pull on unit 3's output weight v[2] is (p - y) h / n.
    pulls = (p - y)[2:] * h[2:, 2] / len(y)
    dv3 = evaluate()[2][2][2]
    print(
        f"Pulls on unit 3's output weight {pulls.round(4)}, total over all rows {dv3:.4f}"
    )
    # Both rows land on nearly the same saturated hidden vector.
    assert np.max(np.abs(h[2] - h[3])) < 0.05, f"{h[2:]=}"
    assert 0 < gap < 0.01 and 1 / gap > 100, f"{gap=}"
    assert np.all(np.abs(pulls) > 0.1) and pulls[0] * pulls[1] < 0, f"{pulls=}"
    assert abs(dv3) < 0.001, f"{dv3=}"
    assert np.max(1 - h[2:] ** 2) < 0.05, f"{1 - h[2:] ** 2=}"
    assert stalled_norm < start_norm / 5, f"{stalled_norm=}, {start_norm=}"
    assert np.isclose(start_norm, 0.0581, atol=5e-5), f"{start_norm=}"
    assert np.isclose(stalled_norm, 0.0060, atol=5e-5), f"{stalled_norm=}"
    assert np.allclose(h[2:, 2], [-0.98, -0.99], atol=0.005), f"{h[2:, 2]=}"
    escape = None
    for step in range(2000, 10000):
        loss, _, grads = evaluate()
        if escape is None and loss < 0.1:
            escape = step
        for param, grad in zip(params, grads):
            param -= 0.2 * grad
    loss, p, _ = evaluate()
    print(f"Loss first falls below 0.1 at step {escape:,}")
    print(f"Seed 4 after 10,000 steps, mean loss {loss:.4f}")
    h = np.tanh(X @ W.T + b)
    print("Hidden values for (1, 0):", h[2].round(2))
    print("Hidden values for (1, 1):", h[3].round(2))
    # The third unit now separates the two rows that shared a hidden vector.
    assert h[2, 2] - h[3, 2] > 1, f"{h[2:, 2]=}"
    assert escape == 2466, f"{escape=}"
    assert np.allclose(h[2:, 2], [0.94, -0.92], atol=0.005), f"{h[2:, 2]=}"
    assert np.array_equal(p > 0.5, y), f"{p=}"
    assert np.isclose(loss, 0.0017, atol=5e-5), f"{loss=}"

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
