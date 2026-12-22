# SPDX-License-Identifier: MIT
"""Lab 15. A GAN for a one-dimensional shift. Use exact finite expectations.

Try: Set STEPS to 10000. Does the shift settle in the last 500 steps?
"""

import numpy as np

noise = np.array([-1.0, 1.0])
real = noise + 2.0
STEPS = 20000


def sigmoid(a):
    return np.exp(-np.logaddexp(0.0, -a))


def train(eta=0.1, steps=1200, saturating=False, theta0=0.0, w0=0.0):
    w, b, theta = w0, 0.0, theta0
    for step in range(steps):
        fake = theta + noise
        d_real, d_fake = sigmoid(w * real + b), sigmoid(w * fake + b)
        w += eta * np.mean((1 - d_real) * real - d_fake * fake)
        b += eta * np.mean(1 - d_real - d_fake)
        # Refresh scores with updated discriminator; differentiate w.r.t. theta.
        d_fake = sigmoid(w * fake + b)
        theta += eta * w * np.mean(d_fake if saturating else 1 - d_fake)
    return theta, w, b


def spread_test(steps=20000):
    # Give the discriminator a squared feature. G can shift but cannot scale.
    data = np.array([0.0, 4.0])
    theta = 0.0
    coef = np.zeros(3)

    def features(x):
        return np.column_stack((x, x**2, np.ones_like(x)))

    fake_second_moment = features(noise + 2)[:, 1].mean()
    real_second_moment = features(data)[:, 1].mean()
    assert fake_second_moment == 5, f"{fake_second_moment=}"
    assert real_second_moment == 8, f"{real_second_moment=}"
    history = np.empty(steps)
    for i in range(steps):
        fake = noise + theta
        real_x, fake_x = features(data), features(fake)
        d_real, d_fake = sigmoid(real_x @ coef), sigmoid(fake_x @ coef)
        coef += 0.1 * ((1 - d_real) @ real_x - d_fake @ fake_x) / len(data)
        slope = coef[0] + 2 * coef[1] * fake
        theta += 0.1 * np.mean((1 - sigmoid(fake_x @ coef)) * slope)
        history[i] = theta
    return history[-500:], coef


def collapse_test(steps=500):
    # Freeze a discriminator that rates the middle highest: logit 2 - (x-2)^2/2.
    # The generator G(z) = theta + s*z may now scale as well as shift.
    def logit(x):
        return 2 - (x - 2) ** 2 / 2

    theta, s = 2.0, 4.0
    after_ten = None
    for step in range(steps):
        fake = theta + s * noise
        # Non-saturating loss: d(-log D)/dx = -(1 - D) * logit'(x).
        push = (1 - sigmoid(logit(fake))) * -(fake - 2)
        theta += 0.1 * np.mean(push)
        s += 0.1 * np.mean(push * noise)
        if step == 9:
            after_ten = theta + s * noise
    return after_ten, theta + s * noise


if __name__ == "__main__":
    print("shift, slope, intercept")
    standard = train()
    theta, w, b = standard
    both = np.concatenate((real, noise + theta))
    assert np.allclose(sigmoid(w * both + b), 0.5, atol=0.001), (w, b, both)
    large_step = train(2.0)
    print(*(f"{value:.6g}" for value in standard))
    print("large step (rate 2)", *(f"{value:.6g}" for value in large_step))
    assert np.allclose(standard, [2.0, 0.0, 0.0], atol=0.01), f"{standard=}"
    assert abs(large_step[0]) > 1e3, f"{large_step=}"
    assert np.isclose(standard[0], 2.00003, atol=1e-5), f"{standard[0]=}"
    first_slope = train(steps=1)[1]
    assert np.isclose(first_slope, 0.1), f"{first_slope=}"
    THETA0, W0 = -6.0, 3.0
    initial_scores = sigmoid(W0 * (noise + THETA0))
    assert np.all(initial_scores < 1e-6), f"{initial_scores=}"
    for saturating, expected in [(True, -6.0), (False, 1.984)]:
        shift, _, _ = train(steps=50, saturating=saturating, theta0=THETA0, w0=W0)
        print("saturating" if saturating else "non-saturating", f"{shift:.3f}")
        assert np.isclose(shift, expected, atol=0.0005), shift
    recent, coef = spread_test(STEPS)
    print(
        f"quadratic critic, last 500 shifts: {recent.min():.3f} to {recent.max():.3f}"
    )
    if STEPS == 20000:
        assert 2.6 < recent.min() < 2.8, recent.min()
        assert 3.3 < recent.max() < 3.5, recent.max()
        assert abs(recent.mean() - 3) < 0.1, recent.mean()
        assert coef[1] > 0, coef
    after_ten, collapsed = collapse_test()
    print(
        "frozen discriminator, fakes after 10 steps:", *(f"{x:.2f}" for x in after_ten)
    )
    print(
        "frozen discriminator, fakes after 500 steps:", *(f"{x:.3f}" for x in collapsed)
    )
    # Near the real pair 0 and 4 after ten steps, but the generator keeps going.
    assert np.allclose(after_ten, [0.18, 3.82], atol=0.005), after_ten
    # Both noise values now land on the discriminator's favorite point, 2.
    assert np.allclose(collapsed, [1.997, 2.003], atol=0.0005), collapsed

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
