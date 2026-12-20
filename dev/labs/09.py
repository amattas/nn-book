# SPDX-License-Identifier: MIT
"""Lab 09. Fit two lines with a learned constant gate by Gaussian EM.

Try: Increase sigma in fit. When do the two fitted slopes coincide?
"""

import numpy as np

x = np.repeat(np.arange(-3.0, 4.0), 4)
y = np.where(np.arange(x.size) % 4 == 3, -x, x)
X = np.column_stack((x, np.ones_like(x)))


def fit(start, sigma=0.4):
    W = np.array([[start, 0.0], [-start, 0.0]])
    gate = np.array([0.5, 0.5])
    trace = []
    for _ in range(25):
        err = y[:, None] - X @ W.T
        # Shift each pair before exponentiating. At small sigma both raw
        # likelihoods can underflow, even though one expert is much closer.
        log_joint = np.log(gate) - 0.5 * (err / sigma) ** 2
        peak = log_joint.max(axis=1, keepdims=True)
        joint = np.exp(log_joint - peak)
        Z = joint.sum(axis=1, keepdims=True)
        trace.append((peak + np.log(Z)).sum())
        R = joint / Z
        assert np.allclose(R.sum(axis=1), 1.0)
        gate = R.mean(axis=0)
        for k in range(2):
            s = np.sqrt(R[:, k])
            W[k] = np.linalg.lstsq(X * s[:, None], y * s, rcond=None)[0]
    assert min(np.diff(trace)) > -1e-9
    print(
        f"Start {start}, sigma {sigma}, gate", gate.round(4), "slopes", W[:, 0].round(4)
    )
    assert np.allclose(R[x == 0], gate)
    return W[:, 0], gate


def local_experts():
    # The output is |x|. The left and right halves need opposite slopes.
    targets = np.abs(x)
    slopes = np.array([-0.3, 0.3])
    router = np.zeros(2)

    def softmax(a):
        e = np.exp(a - a.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    for _ in range(100):
        logits = np.outer(x, router)
        gate = softmax(logits)
        errors = targets[:, None] - np.outer(x, slopes)
        credit = softmax(logits - 0.5 * (errors / 0.4) ** 2)
        # One gradient step on the gate, then weighted fits through zero.
        router -= 0.25 * x @ (gate - credit) / len(x)
        slopes = ((x * targets) @ credit) / ((x * x) @ credit)
    gate = softmax(np.outer(x, router))
    assert np.allclose(slopes, [-1.0, 1.0], atol=0.001)
    assert np.allclose(gate[8:17:4, 0], [0.9497, 0.5, 0.0503], atol=0.00005)
    assert (gate[x < 0, 0] > 0.5).all() and (gate[x > 0, 1] > 0.5).all()
    assert np.allclose(gate[x == 0], 0.5)
    print(
        "Absolute value: slopes",
        slopes.round(4),
        "left expert shares at -1, 0, 1",
        gate[8:17:4, 0].round(4),
    )


# Soft traffic can conceal an unbalanced hard dispatch.
def entropy(prob):
    # A zero-probability event contributes zero to entropy.
    logp = np.log(prob, out=np.zeros_like(prob, dtype=float), where=prob > 0)
    return -(prob * logp).sum(axis=-1)


if __name__ == "__main__":
    slopes, weights = fit(0.3)
    assert np.allclose(slopes, [1, -1], atol=0.001)
    assert abs(weights[0] - 0.75) < 0.001
    assert np.isclose(weights @ (2 * slopes), 1, atol=0.001)
    swapped, gate = fit(-0.3)
    assert np.allclose(swapped, slopes[::-1]) and np.allclose(gate, weights[::-1])
    assert np.allclose(fit(0.3, sigma=3)[0], [0.5, 0.5])
    slopes, _ = fit(0.0)
    assert np.allclose(slopes, [0.5, 0.5])
    local_experts()

    assert entropy(np.array([0.0, 1.0])) == 0.0
    for G, expected in [
        (np.full((4, 2), 0.5), [4, 0]),
        (np.repeat([[0.99, 0.01], [0.01, 0.99]], 2, axis=0), [2, 2]),
    ]:
        hard = np.bincount(np.argmax(G, axis=1), minlength=2)
        information = entropy(G.mean(axis=0)) - entropy(G).mean()
        print(
            "soft",
            G.mean(axis=0),
            "hard",
            hard,
            f"mutual information {information:.4f} nats",
        )
        if expected == [4, 0]:
            assert np.isclose(information, 0.0)
        else:
            assert np.isclose(entropy(G).mean(), 0.056, atol=0.0005)
            assert np.isclose(information, 0.637, atol=0.0005)
        assert np.allclose(G.mean(axis=0), 0.5) and np.array_equal(hard, expected)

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
