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
