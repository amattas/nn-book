"""Train an affine Gaussian encoder against a known Gaussian posterior."""
import numpy as np

x = np.array([-2., -1., 1., 2.])
noise = np.array([[-1.], [1.]])  # exact moments for this quadratic


def objective(a, ell):
    mu = a * x
    sd = np.exp(ell / 2)
    residual = mu + sd * noise - x
    kl = (mu**2 + np.exp(ell) - 1 - ell) / 2
    loss = np.mean(0.5 * residual**2 + kl)
    da = np.mean((residual + mu) * x)
    dell = np.mean(residual * sd * noise / 2 + (np.exp(ell) - 1) / 2)
    return loss, np.array([da, dell])


if __name__ == "__main__":
    theta = np.array([0., 0.])
    delta = 1.e-5 * np.eye(2)
    grad = [(objective(*(theta + d))[0] - objective(*(theta - d))[0])
            / 2.e-5 for d in delta]
    assert np.allclose(grad, objective(*theta)[1])
    for _ in range(300):
        theta -= .15 * objective(*theta)[1]
    print("slope, variance:", theta[0], np.exp(theta[1]))
    assert np.allclose(theta, [0.5, -np.log(2.)], atol=1.e-7)
