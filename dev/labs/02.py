"""Chapter 2. Estimate homework time and check the gradient by hand."""
import numpy as np

# Features are known before each assignment. Minutes come from the log.
X = np.array([[5, 1], [10, 1], [5, 3], [10, 3]], dtype=float)
y = np.array([12., 21., 32., 43.])
w = np.array([2., 5.])
assert (X @ w).shape == y.shape
assert np.array_equal(X @ w, [15, 25, 25, 35])
assert np.array_equal(X @ np.array([3., 4.]), [19, 34, 27, 42])
assert np.mean((X @ w - y)**2) == 34.5
assert y.mean() == 27 and y.var() == 135.5

p, q = ((X - X.mean(axis=0)) / X.std(axis=0)).T
Z = np.column_stack((np.ones(len(y)), p, q))
assert np.array_equal(Z.T @ Z, 4 * np.eye(3))


def loss(theta):
    residual = Z @ theta - y
    return 0.5 * np.mean(residual**2)


def gradient(theta):
    return Z.T @ (Z @ theta - y) / len(y)


start = np.array([y.mean(), 0., 0.])
g = gradient(start)
h = 0.01
numeric = np.array([(loss(start + h*e) - loss(start - h*e)) / (2*h)
                    for e in np.eye(3)])
assert np.allclose(g, numeric, rtol=0, atol=1e-10)
assert np.array_equal(g, [0., -5., -10.5])
half = start - 0.5 * g
opt = start - g
assert np.allclose(opt, np.linalg.lstsq(Z, y, rcond=None)[0])
assert np.array_equal(opt, [27., 5., 10.5])
assert np.array_equal(half, [27., 2.5, 5.25])
later = y.copy()
later[-1] += 4
assert np.array_equal(Z.T @ later / len(later), [28., 6., 11.5])
assert [loss(t) for t in (start, half, opt)] == [67.75, 17.03125, 0.125]
assert np.array_equal(gradient(opt), np.zeros(3))
overshoot = start - 2 * g
assert np.array_equal(overshoot - 2 * gradient(overshoot), start)

extra = np.column_stack((Z, p*q))
full = np.linalg.lstsq(extra, y, rcond=None)[0]
assert np.allclose(full, [27, 5, 10.5, 0.5])
assert np.allclose(extra @ full, y)
valid = np.array([11., 22., 33., 42.])
scores = [np.mean((pred - valid)**2) for pred in (Z @ opt, extra @ full)]
assert np.allclose(scores, [0.25, 1.])

# A separate group of 40 proof days, with 30 late finishes.
t = 30 / 40
entropy = -t * np.log(t) - (1-t) * np.log(1-t)
excess = np.log(2) - entropy
assert np.isclose(entropy, 0.562335, atol=1e-6)
assert np.isclose(excess, 0.130812, atol=1e-6)
print("Gradient:", g.tolist())
print("Loss at start, half step, full step:", loss(start), loss(half), loss(opt))
print("Fitted weights:", opt.tolist())
print(f"Validation MSE with 3 and 4 weights: {scores[0]:.2f} and {scores[1]:.2f}")
print(f"Entropy: {entropy:.3f} nats. Excess at even odds: {excess:.3f} nats.")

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
