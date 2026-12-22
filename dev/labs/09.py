# SPDX-License-Identifier: MIT
"""Lab 09. Fit two lines with a learned constant gate by Gaussian EM, train a
gate that depends on x so each expert owns one side of |x|, and compare soft
gate shares with hard dispatch counts.

Try: Run python -i labs/09.py and call fit(0.3, sigma=s) for s = 1, 1.5, 2.5 and 3.
Between which two values do the slopes merge?
"""

import numpy as np

x = np.repeat(np.arange(-3.0, 4.0), 4)
y = np.where(np.arange(x.size) % 4 == 3, -x, x)
X = np.column_stack((x, np.ones_like(x)))


def fit(start, sigma=0.4):
    W = np.array([[start, 0.0], [-start, 0.0]])
    gate = np.array([0.5, 0.5])
    trace = []
    for iteration in range(25):
        err = y[:, None] - X @ W.T
        # Shift each pair before exponentiating. At small sigma both raw
        # likelihoods can underflow, even though one expert is much closer.
        log_joint = np.log(gate) - 0.5 * (err / sigma) ** 2
        peak = log_joint.max(axis=1, keepdims=True)
        joint = np.exp(log_joint - peak)
        Z = joint.sum(axis=1, keepdims=True)
        trace.append((peak + np.log(Z)).sum())
        R = joint / Z
        assert np.allclose(R.sum(axis=1), 1.0), f"{R.sum(axis=1)=}"
        if start == 0:
            assert np.allclose(R, 0.5), f"unequal credits at iteration {iteration}: {R}"
        gate = R.mean(axis=0)
        for k in range(2):
            s = np.sqrt(R[:, k])
            W[k] = np.linalg.lstsq(X * s[:, None], y * s, rcond=None)[0]
        if iteration == 0:
            first = W.copy()
            if start == 0:
                assert np.allclose(first[:, 0], 0.5), f"{first[:, 0]=}"
            if start == 0.3 and sigma == 0.4:
                assert np.allclose(first[:, 0], [0.999, -0.990], atol=5e-4), f"{first[:, 0]=}"
                # Near zero, each stray point hands the wrong expert a small credit.
                near = np.abs(x) == 1
                assert np.allclose(R[near & (y == x), 1], 0.023, atol=5e-4), f"{R[near, 1]=}"
                assert np.allclose(R[near & (y == -x), 0], 0.023, atol=5e-4), f"{R[near, 0]=}"
                weight = (R * x[:, None] ** 2).sum(axis=0)
                assert np.allclose(weight, [83.9, 28.1], atol=0.05), f"{weight=}"
                print(
                    f"First fit: slopes {first[0, 0]:.3f} {first[1, 0]:.3f},",
                    f"stray credit {R[near & (y == x), 1].mean():.3f},",
                    "weights",
                    weight.round(1),
                )
    assert min(np.diff(trace)) > -1e-9, f"{min(np.diff(trace))=}"
    print(
        f"Start {start}, sigma {sigma}, gate", gate.round(4), "slopes", W[:, 0].round(4)
    )
    if sigma in (0.4, 3):
        # Other widths may need more than 25 passes before the gate settles.
        assert np.allclose(R[x == 0], gate), f"{R[x == 0]=}"
    return W, gate


def local_experts():
    # The output is |x|. The left and right halves need opposite slopes.
    targets = np.abs(x)
    slopes = np.array([-0.3, 0.3])
    router = np.zeros(2)

    def softmax(a):
        e = np.exp(a - a.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    for step in range(200):
        logits = np.outer(x, router)
        gate = softmax(logits)
        if step == 100:
            # Save the fit after 100 updates, before taking another 100.
            gate_100, slopes_100 = gate, slopes
        errors = targets[:, None] - np.outer(x, slopes)
        credit = softmax(logits - 0.5 * (errors / 0.4) ** 2)
        # One gradient step on the gate, then weighted fits through zero.
        router -= 0.25 * x @ (gate - credit) / len(x)
        slopes = ((x * targets) @ credit) / ((x * x) @ credit)
    gate_200 = softmax(np.outer(x, router))
    assert gate_200[8, 0] > gate_100[8, 0], f"gate at -1: {gate_200[8]}"
    assert gate_200[16, 0] < gate_100[16, 0], f"gate at 1: {gate_200[16]}"
    gate, slopes = gate_100, slopes_100
    assert np.allclose(slopes, [-1.0, 1.0], atol=0.001), f"{slopes=}"
    assert np.allclose(gate[8:17:4, 0], [0.9497, 0.5, 0.0503], atol=0.00005), f"{gate[8:17:4, 0]=}"
    assert (gate[x < 0, 0] > 0.5).all(), f"{gate[x < 0, 0]=}"
    assert (gate[x > 0, 1] > 0.5).all(), f"{gate[x > 0, 1]=}"
    assert np.allclose(gate[x == 0], 0.5), f"{gate[x == 0]=}"
    # Readout at x=1: the expert with the larger share is exact, the blend is not.
    assert np.isclose(slopes[np.argmax(gate[16])], 1.0, atol=0.001), f"{gate[16]=}"
    assert np.isclose(gate[16] @ slopes, 0.90, atol=0.001), f"{gate[16] @ slopes=}"
    print(
        "Absolute value: slopes",
        slopes.round(4),
        "falling expert shares at -1, 0, 1",
        gate[8:17:4, 0].round(4),
        f"blend at 1 {gate[16] @ slopes:.2f}",
    )


# Soft traffic can conceal an unbalanced hard dispatch.
def entropy(prob):
    # A zero-probability event contributes zero to entropy.
    logp = np.log(prob, out=np.zeros_like(prob, dtype=float), where=prob > 0)
    return -(prob * logp).sum(axis=-1)


if __name__ == "__main__":
    W, weights = fit(0.3)
    slopes = W[:, 0]
    pred = np.array([2.0, 1.0]) @ W.T
    assert np.allclose(pred, [2, -2], atol=0.002), f"{pred=}"
    assert np.isclose(weights @ pred, 1, atol=0.002), f"{weights @ pred=}"
    print("At x=2: experts", pred.round(3), f"blend {weights @ pred:.3f}")
    assert np.allclose(W[:, 1], 0, atol=1e-3), f"{W[:, 1]=}"
    assert np.allclose(slopes, [1, -1], atol=0.001), f"{slopes=}"
    assert abs(weights[0] - 0.75) < 0.001, f"{abs(weights[0] - 0.75)=}"
    swapped, gate = fit(-0.3)
    assert np.allclose(swapped, W[::-1]), f"{swapped=}"
    assert np.allclose(gate, weights[::-1]), f"{gate=}"
    broad, broad_gate = fit(0.3, sigma=3)
    broad_slopes = broad[:, 0]
    assert np.allclose(broad_gate, [0.5335, 0.4665], atol=5e-5), f"{broad_gate=}"
    assert np.allclose(broad_slopes, [0.5, 0.5]), f"{broad_slopes=}"
    merged, merged_gate = fit(0.0)
    assert np.allclose(merged_gate, 0.5), f"{merged_gate=}"
    assert np.allclose(merged[:, 0], [0.5, 0.5]), f"{merged[:, 0]=}"
    local_experts()

    assert entropy(np.array([0.0, 1.0])) == 0.0, f"{entropy(np.array([0.0, 1.0]))=}"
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
            f"mean row entropy {entropy(G).mean():.4f},",
            f"mutual information {information:.4f} nats",
        )
        if expected == [4, 0]:
            assert np.isclose(entropy(G).mean(), np.log(2)), f"{entropy(G).mean()=}"
            assert np.isclose(information, 0.0), f"{information=}"
        else:
            assert np.isclose(entropy(G).mean(), 0.056, atol=0.0005), f"{entropy(G).mean()=}"
            assert np.isclose(information, 0.637, atol=0.0005), f"{information=}"
        assert np.allclose(G.mean(axis=0), 0.5), f"{G.mean(axis=0)=}"
        assert np.array_equal(hard, expected), f"{hard=}"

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
