# SPDX-License-Identifier: MIT
"""Lab 02. Estimate homework time and check the gradient by hand.

Try: Change EXTRA to add a different number of minutes to assignment D.
Which weights change? How much of the extra time reaches D's prediction?
"""

import numpy as np

EXTRA = 4

# Features are known before each assignment. Minutes come from the log.
X = np.array([[5, 1], [10, 1], [5, 3], [10, 3]], dtype=float)
y = np.array([12.0, 21.0, 32.0, 43.0])
w = np.array([2.0, 5.0])
assert (X @ w).shape == y.shape, f"{(X @ w).shape=}"
assert np.array_equal(X @ w, [15, 25, 25, 35]), f"{X @ w=}"
assert np.array_equal(X @ np.array([3.0, 4.0]), [19, 34, 27, 42]), f"{X @ np.array([3.0, 4.0])=}"
assert np.isclose(np.mean((X @ w - y) ** 2), 34.5), f"{np.mean((X @ w - y) ** 2)=}"
assert np.isclose(y.mean(), 27), f"{y.mean()=}"
assert np.isclose(y.var(), 135.5), f"{y.var()=}"


# The start-up rule from the opening: 2 minutes to start, 2 per problem,
# 10.5 per difficulty point above 1.
def startup(problems, difficulty):
    return 2 + 2 * problems + 10.5 * (difficulty - 1)


assert np.array_equal(startup(X[:, 0], X[:, 1]) - y, [0, 1, 1, 0]), f"{startup(X[:, 0], X[:, 1])=}"
assert startup(8, 3) == 39, f"{startup(8, 3)=}"

# Coded features: x1 and x2 with tildes in the chapter.
xt1, xt2 = ((X - X.mean(axis=0)) / X.std(axis=0)).T
assert np.allclose(X.std(axis=0), [2.5, 1]), f"{X.std(axis=0)=}"
assert np.array_equal(xt1, [-1, 1, -1, 1]), f"{xt1=}"
assert np.array_equal(xt2, [-1, -1, 1, 1]), f"{xt2=}"
Z = np.column_stack((np.ones(len(y)), xt1, xt2))
assert np.array_equal(Z.T @ Z, 4 * np.eye(3)), f"{Z.T @ Z=}"


def loss(theta):
    error = Z @ theta - y  # r = prediction minus target
    return 0.5 * np.mean(error**2)


def gradient(theta):
    return Z.T @ (Z @ theta - y) / len(y)


if __name__ == "__main__":
    start = np.array([y.mean(), 0.0, 0.0])
    g = gradient(start)
    h = 0.01
    numeric = np.array(
        [(loss(start + h * e) - loss(start - h * e)) / (2 * h) for e in np.eye(3)]
    )
    assert np.allclose(g, numeric, rtol=0, atol=1e-10), f"{g=}"
    assert np.array_equal(g, [0.0, -5.0, -10.5]), f"{g=}"
    half = start - 0.5 * g
    opt = start - g
    assert np.allclose(opt, np.linalg.lstsq(Z, y, rcond=None)[0]), f"{opt=}"
    assert np.array_equal(opt, [27.0, 5.0, 10.5]), f"{opt=}"
    assert np.array_equal(half, [27.0, 2.5, 5.25]), f"{half=}"
    later = y.copy()
    later[-1] += EXTRA
    later_fit = Z.T @ later / len(later)
    # D's row is all ones, so each of the three weights gains EXTRA / 4.
    assert np.allclose(later_fit - opt, EXTRA / 4), f"{later_fit=}"
    last_change = (Z @ later_fit - Z @ opt)[-1]
    assert np.isclose(last_change, 3 * EXTRA / 4), f"{last_change=}"
    if EXTRA != 4:
        print("New weights:", later_fit.tolist())
        print("Change in predicted minutes for D:", last_change)
    losses = [loss(t) for t in (start, half, opt)]
    assert np.allclose(losses, [67.75, 17.03125, 0.125]), f"{losses=}"

    # Giving the count column ten times its old scale changes the step.
    Z10 = Z * [1, 10, 1]
    g10 = Z10.T @ (Z10 @ start - y) / len(y)
    assert np.isclose((start - 0.5 * g10)[1], 25.0), f"{(start - 0.5 * g10)[1]=}"
    assert np.allclose(np.linalg.eigvalsh(Z10.T @ Z10 / 4), [1, 1, 100]), f"{np.linalg.eigvalsh(Z10.T @ Z10 / 4)=}"
    assert np.array_equal(gradient(opt), np.zeros(3)), f"{gradient(opt)=}"
    overshoot = start - 2 * g
    assert np.array_equal(overshoot - 2 * gradient(overshoot), start), f"{overshoot - 2 * gradient(overshoot)=}"

    # A fourth column, the interaction. Four weights on four rows fit exactly.
    extra = np.column_stack((Z, xt1 * xt2))
    assert np.linalg.matrix_rank(extra) == 4, f"{np.linalg.matrix_rank(extra)=}"
    full = np.linalg.lstsq(extra, y, rcond=None)[0]
    alpha = 1.0
    penalty = np.diag([0, 0, 0, alpha])
    shrunk = np.linalg.solve(extra.T @ extra / len(y) + penalty, extra.T @ y / len(y))
    assert np.allclose(shrunk, [27, 5, 10.5, 0.25]), f"{shrunk=}"
    assert np.allclose(full, [27, 5, 10.5, 0.5]), f"{full=}"
    assert np.allclose(extra @ full, y), f"{extra @ full=}"
    # The penalized weight is the unpenalized one divided by 1 + alpha.
    for a in (0.5, 1.0, 3.0):
        fit = np.linalg.solve(extra.T @ extra / len(y) + np.diag([0, 0, 0, a]), extra.T @ y / len(y))
        assert np.isclose(fit[3], full[3] / (1 + a)), f"{a=}, {fit=}"
    shrunk_train = np.mean((extra @ shrunk - y) ** 2)
    assert np.isclose(shrunk_train, 0.0625), f"{shrunk_train=}"
    valid = np.array([11.0, 22.0, 33.0, 42.0])
    # Fit to the held-out evenings, the interaction weight flips sign.
    assert np.allclose(np.linalg.lstsq(extra, valid, rcond=None)[0], [27, 5, 10.5, -0.5])
    shrunk_mse = np.mean((extra @ shrunk - valid) ** 2)
    assert np.isclose(shrunk_mse, 0.5625), f"{shrunk_mse=}"
    training = [np.mean((pred - y) ** 2) for pred in (Z @ opt, extra @ full)]
    assert np.allclose(training, [0.25, 0.0]), f"{training=}"
    print(f"Training MSE with 3 and 4 weights: {training[0]:.2f} and {training[1]:.2f}")
    scores = [np.mean((pred - valid) ** 2) for pred in (Z @ opt, extra @ full)]
    assert np.allclose(scores, [0.25, 1.0]), f"{scores=}"

    # The 40 proof days of the 100-day log, 30 of them late.
    ybar = 30 / 40
    entropy = -ybar * np.log(ybar) - (1 - ybar) * np.log(1 - ybar)
    pred = 0.5
    cross = -ybar * np.log(pred) - (1 - ybar) * np.log(1 - pred)
    excess = ybar * np.log(ybar / pred) + (1 - ybar) * np.log((1 - ybar) / (1 - pred))
    assert np.isclose(excess, cross - entropy), f"{excess=}"
    assert np.isclose(entropy, 0.562335, atol=1e-6), f"{entropy=}"
    assert np.isclose(excess, 0.130812, atol=1e-6), f"{excess=}"

    # Logistic regression on the homework table: the two proofs ran late.
    late = np.array([0.0, 0.0, 1.0, 1.0])

    def log_loss(theta):
        z = Z @ theta  # logits
        # -log sigma(z) on late rows, -log(1 - sigma(z)) on on-time rows
        return np.mean(late * np.logaddexp(0, -z) + (1 - late) * np.logaddexp(0, z))

    def log_gradient(theta):
        prob = 1 / (1 + np.exp(-(Z @ theta)))
        return Z.T @ (prob - late) / len(late)

    zero = np.zeros(3)
    log_numeric = np.array(
        [(log_loss(zero + h * e) - log_loss(zero - h * e)) / (2 * h) for e in np.eye(3)]
    )
    assert np.allclose(log_gradient(zero), [0.0, 0.0, -0.5]), f"{log_gradient(zero)=}"
    assert np.allclose(log_gradient(zero), log_numeric, rtol=0, atol=1e-5), f"{log_numeric=}"

    print("Gradient:", g.tolist())
    print("Loss at start, half step, full step:", loss(start), loss(half), loss(opt))
    print("Fitted weights:", opt.tolist())
    print(f"Validation MSE with 3 and 4 weights: {scores[0]:.2f} and {scores[1]:.2f}")
    print(f"Entropy: {entropy:.3f} nats. Excess at even odds: {excess:.3f} nats.")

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
