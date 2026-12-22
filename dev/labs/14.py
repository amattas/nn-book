# SPDX-License-Identifier: MIT
"""Lab 14. Train a linear Gaussian encoder against a known Gaussian posterior.

Try: Change the observation variance passed to fit, then compare with the exact posterior.
The encoder outputs mu = a * x and one shared log variance rho (rho = log sigma^2).
"""

import numpy as np

x = np.array([-2.0, -1.0, 1.0, 2.0])
# Two equally weighted noise values with mean 0 and mean square 1. To use more draws,
# replace this module-level array (see the chapter).
noise = np.array([[-1.0], [1.0]])  # exact moments for this quadratic


def objective(a, rho, variance):
    mu = a * x
    sd = np.exp(rho / 2)
    residual = mu + sd * noise - x
    kl = (mu**2 + np.exp(rho) - 1 - rho) / 2
    loss = np.mean(0.5 * residual**2 / variance + kl)
    da = np.mean((residual / variance + mu) * x)
    drho = np.mean(residual * sd * noise / (2 * variance) + (np.exp(rho) - 1) / 2)
    return loss, np.array([da, drho])


def posterior_gap(mu, v, observation, variance):
    """KL divergence from an encoder with mean mu and variance v to the posterior."""
    posterior_mu = observation / (1 + variance)
    posterior_var = variance / (1 + variance)
    return 0.5 * (
        (v + (mu - posterior_mu) ** 2) / posterior_var - 1 + np.log(posterior_var / v)
    )


def fit(variance):
    theta = np.array([0.3, -0.4])
    delta = 1.0e-5 * np.eye(2)
    grad = [
        (objective(*(theta + d), variance)[0] - objective(*(theta - d), variance)[0])
        / 2.0e-5
        for d in delta
    ]
    assert np.allclose(grad, objective(*theta, variance)[1]), grad
    for _ in range(300):
        theta -= 0.15 * objective(*theta, variance)[1]
    a, rho = theta
    print(
        f"observation variance {variance:g}, slope {a:.6g}, code variance {np.exp(rho):.6g}"
    )
    expected_variance = variance / (variance + np.mean(noise**2))
    assert np.allclose(
        theta, [1 / (1 + variance), np.log(expected_variance)], atol=1.0e-7
    ), theta
    # Compare the exact expected quadratic with the noise average.
    mu, v = a * x, np.exp(rho)
    residual = mu + np.sqrt(v) * noise - x
    expected_square = (mu - x) ** 2 + v
    if np.isclose(noise.mean(), 0, atol=1e-12) and np.isclose(
        np.mean(noise**2), 1, rtol=1e-12
    ):
        mean_square = np.mean(residual**2, axis=0)
        assert np.allclose(mean_square, expected_square), f"{mean_square=}, {expected_square=}"
    # Restore the constant omitted in optimization before comparing densities.
    elbo = -0.5 * (
        np.log(2 * np.pi * variance) + expected_square / variance + mu**2 + v - 1 - rho
    )
    evidence = -0.5 * (np.log(2 * np.pi * (1 + variance)) + x**2 / (1 + variance))
    print("ELBO", elbo.round(4), "log evidence", evidence.round(4))
    gap = posterior_gap(mu, v, x, variance)
    assert np.allclose(evidence - elbo, gap), (evidence - elbo, gap)
    if variance == 1:
        assert np.allclose(evidence[[1, 0]], [-1.5155, -2.2655], atol=5e-5), evidence
        variance_penalty = posterior_gap(mu=1.0, v=1.0, observation=2.0, variance=variance)
        assert np.isclose(variance_penalty, 0.1534, atol=5e-5), f"{variance_penalty=}"
    if np.isclose(np.mean(noise**2), 1, rtol=1e-12):
        assert np.allclose(elbo, evidence), (elbo, evidence)


if __name__ == "__main__":
    fit(1.0)
    fit(4.0)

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
