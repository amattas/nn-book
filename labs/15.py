"""A GAN for one-dimensional translation. Use exact finite expectations."""
import numpy as np

noise = np.array([-1., 1.])
real = noise + 2.


def sigmoid(a):
    return np.exp(-np.logaddexp(0., -a))


def train(eta=.1, steps=1200, saturating=False):
    w = b = theta = 0.
    for step in range(steps):
        fake = theta + noise
        p, q = sigmoid(w * real + b), sigmoid(w * fake + b)
        w += eta * np.mean((1 - p) * real - q * fake)
        b += eta * np.mean(1 - p - q)
        # Refresh scores with updated discriminator; differentiate w.r.t. theta.
        q = sigmoid(w * fake + b)
        theta += eta * w * np.mean(q if saturating else 1 - q)
    return theta, w, b


if __name__ == "__main__":
    print("shift, slope, intercept")
    print(*train())
    print("large step", *train(2.))
    assert np.allclose(train(), [2., 0., 0.], atol=.01)
