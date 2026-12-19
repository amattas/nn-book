"""Fit two lines with a learned constant gate by Gaussian EM."""
import numpy as np

x = np.repeat(np.arange(-3., 4.), 4)
y = np.where(np.arange(x.size) % 4 == 3, -x, x)
X = np.column_stack((x, np.ones_like(x)))
sigma = 0.4

def fit(start):
    W = np.array([[start, 0.], [-start, 0.]])
    gate = np.array([.5, .5])
    trace = []
    for _ in range(25):
        err = y[:, None] - X @ W.T
        joint = gate * np.exp(-.5 * (err/sigma)**2)
        Z = joint.sum(axis=1, keepdims=True)
        trace.append(np.log(Z).sum())  # omit the constant Gaussian normalizer
        R = joint / Z
        gate = R.mean(axis=0)
        for k in range(2):
            s = np.sqrt(R[:, k])
            W[k] = np.linalg.lstsq(X*s[:, None], y*s, rcond=None)[0]
    assert min(np.diff(trace)) > -1e-9
    print('start', start, 'gate', gate, 'slopes', W[:, 0])
    return W[:, 0], gate

slopes, weights = fit(.3)
assert np.allclose(slopes, [1, -1], atol=.001)
assert abs(weights[0]-.75) < .001
slopes, _ = fit(0.)
assert np.allclose(slopes, [.5, .5])

# Soft traffic can conceal an unbalanced hard dispatch.
def entropy(prob):
    return -(prob*np.log(prob)).sum(axis=-1)
for G, expected in [(np.full((4, 2), .5), [4, 0]),
                    (np.repeat([[.99, .01],[.01,.99]], 2, axis=0), [2, 2])]:
    hard = np.bincount(np.argmax(G, axis=1), minlength=2)
    information = entropy(G.mean(axis=0)) - entropy(G).mean()
    print("soft", G.mean(axis=0), "hard", hard, "mutual information", information)
    assert np.allclose(G.mean(axis=0), .5) and np.array_equal(hard, expected)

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
