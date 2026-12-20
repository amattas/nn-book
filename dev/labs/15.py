# SPDX-License-Identifier: MIT
"""Lab 15. A GAN for a one-dimensional shift. Use exact finite expectations.

Try changing the number of steps in spread_test to inspect the last 500 shifts.
"""

import numpy as np

noise = np.array([-1.0, 1.0])
real = noise + 2.0


def sigmoid(a):
    return np.exp(-np.logaddexp(0.0, -a))


def train(eta=0.1, steps=1200, saturating=False, theta0=0.0, w0=0.0):
    w, b, theta = w0, 0.0, theta0
    for step in range(steps):
        fake = theta + noise
        p, q = sigmoid(w * real + b), sigmoid(w * fake + b)
        w += eta * np.mean((1 - p) * real - q * fake)
        b += eta * np.mean(1 - p - q)
        # Refresh scores with updated discriminator; differentiate w.r.t. theta.
        q = sigmoid(w * fake + b)
        theta += eta * w * np.mean(q if saturating else 1 - q)
    return theta, w, b


def spread_test(steps=20000):
    # Give the discriminator a squared feature. G can shift but cannot scale.
    data = np.array([0.0, 4.0])
    theta = 0.0
    coef = np.zeros(3)

    def features(x):
        return np.column_stack((x, x**2, np.ones_like(x)))

    history = np.empty(steps)
    for i in range(steps):
        fake = noise + theta
        real_x, fake_x = features(data), features(fake)
        p, q = sigmoid(real_x @ coef), sigmoid(fake_x @ coef)
        coef += 0.1 * ((1 - p) @ real_x - q @ fake_x) / len(data)
        slope = coef[0] + 2 * coef[1] * fake
        theta += 0.1 * np.mean((1 - sigmoid(fake_x @ coef)) * slope)
        history[i] = theta
    return history[-500:]


if __name__ == "__main__":
    print("shift, slope, intercept")
    print(*(f"{value:.6g}" for value in train()))
    print("large step (rate 2)", *(f"{value:.6g}" for value in train(2.0)))
    assert np.allclose(train(), [2.0, 0.0, 0.0], atol=0.01)
    assert abs(train(2.0)[0]) > 1e3
    assert np.isclose(train()[0], 2.00003, atol=1e-5)
    assert np.isclose(train(steps=1)[1], 0.1)
    for saturating, expected in [(True, -6.0), (False, 1.984)]:
        shift, _, _ = train(steps=50, saturating=saturating, theta0=-6.0, w0=3.0)
        print("saturating" if saturating else "non-saturating", f"{shift:.3f}")
        assert np.isclose(shift, expected, atol=0.0005)
    recent = spread_test()
    print(
        f"quadratic critic, last 500 shifts: {recent.min():.3f} to {recent.max():.3f}"
    )
    assert np.ptp(recent) > 0.5
    assert np.mean((noise + 2) ** 2) == 5 and np.mean(np.array([0.0, 4.0]) ** 2) == 8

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
